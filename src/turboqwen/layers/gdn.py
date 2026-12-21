from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.utils.import_utils import is_torchdynamo_exporting

from turboqwen.layers.norm import rmsnorm_gated


def gated_deltanet(x: torch.Tensor, weights:dict,P:str,config, state=None):
    # x is [Batch, seq_len, hidden]
    batch_size, seq_len, _ = x.shape

    key_dim = config.linear_key_head_dim * config.linear_num_key_heads
    value_dim = config.linear_value_head_dim * config.linear_num_value_heads

    # conv_state for the convolution when decode, last_recurrent_state is S[r] from the GDN
    conv_state, last_recurrent_state = state if state else (None, None)

    # [Batch, seq_len, query_dim+key_dim+value_dim]
    mixed_qkv = in_proj_(x, weights[P+'in_proj_qkv.weight'])

    # [Batch, seq_len, value_dim]
    z = in_proj_(x, weights[P+'in_proj_z.weight'])
    # [Batch, seq_len, num_heads, head_dim]
    z = z.reshape(batch_size, seq_len, -1, config.linear_value_head_dim)

    b = in_proj_(x, weights[P+'in_proj_b.weight'])
    a = in_proj_(x, weights[P+'in_proj_a.weight'])

    # [Batch, seq_len, query_dim+key_dim+value_dim]
    mixed_qkv, conv_state = conv1d(mixed_qkv, weights[P+'conv1d.weight'], conv_state)

    # each is [Batch, seq_len, query/key_dim=2048] or [Batch, seq_len, value_dim=4096]
    query, key, value = torch.split(
        mixed_qkv,
        [
            key_dim,
            key_dim,
            value_dim,
        ],
        dim=-1,
    )

    # [Batch, seq_len, num_heads, head_dim]
    query = query.reshape(batch_size, seq_len, -1, config.linear_key_head_dim)
    key = key.reshape(batch_size, seq_len, -1, config.linear_key_head_dim)
    value = value.reshape(batch_size, seq_len, -1, config.linear_value_head_dim)

    beta = b.sigmoid()
    decay= -weights[P+"A_log"].float().exp() * F.softplus(a.float() + weights[P+"dt_bias"])

    recurrent_state = last_recurrent_state # Cache

    if recurrent_state is not None and seq_len ==1: # decode
        # [B,seq_len,num_heads,head_dim] ; [B,seq_len,num_heads,head_dim]
        core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
            query,
            key,
            value,
            decay=decay,
            beta=beta,
            initial_state=recurrent_state,
            output_final_state=True,
        )
    else: # prefill + decode

        # Perform chunked computation
        core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
            query,
            key,
            value,
            decay=decay,
            beta=beta,
            initial_state=recurrent_state,
            output_final_state=True,
        )

    # reshape input data into 2D tensor
    core_attn_out = core_attn_out.reshape(-1, config.linear_value_head_dim)
    z = z.reshape(-1, config.linear_value_head_dim)
    rmsnorm_gated_weights = weights[P+"norm.weight"]
    core_attn_out = rmsnorm_gated(core_attn_out, rmsnorm_gated_weights , z, eps=config.rms_norm_eps)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

    output = F.linear(core_attn_out,weights[P+"out_proj.weight"])
    return output, (conv_state,last_recurrent_state)


def in_proj_(x: torch.Tensor, weight: torch.Tensor):
    return F.linear(x, weight)

def conv1d(x: torch.Tensor, weight: torch.Tensor, conv_state=None, dilation:int=1):
    """Gives back output, new conv_state"""
    # [B,T,C] -> [B,C,T]
    x = x.transpose(1, 2)

    if conv_state is None:
        conv_state = x.new_zeros(x.shape[0], x.shape[1], (weight.shape[-1] - 1) * dilation)  # [B, C, K-1], K:Kernel size

    x = torch.cat([conv_state,x], dim=-1)
    # one kernel per channel with groups=x.shape[1]
    output = F.silu(F.conv1d(x,weight,groups=x.shape[1], dilation=dilation))

    # output, new conv_state
    return output.transpose(1,2), x[:,:,-(weight.shape[-1] - 1)*dilation:]

def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    chunk_size: int = 64,
):
    """Computes the gated delta rule, by chunking along the sequence dimension."""

    # [batch_size, seq_len, num_heads, head_dim]
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]

    if num_v_heads != num_k_heads:
        # [batch_size, seq_len, num_heads, 2*head_dim_k = head_dim_v]
        query, key = query.repeat_interleave(num_v_heads//num_k_heads, dim=2), key.repeat_interleave(num_v_heads//num_k_heads, dim=2)

    query, key, value, beta, decay = [
        # [batch_size, num_heads, seq_len, head_dim]
        # beta and decay [B,H,T]
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]

    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)
    # And always normalize queries by the head dimension
    scaling = query.shape[-1] ** -0.5
    query = query * scaling

    # Pad sequence length to be a multiple of chunk_size
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    # [Batch, num_heads, N*C, head_dim] N=num_chunks C=chunk_size
    query, key, value = [F.pad(t, (0, 0, 0, pad_size)) for t in (query, key, value)]
    # [Batch, num_heads, N*C]
    beta, decay = F.pad(beta, (0, pad_size)), F.pad(decay, (0, pad_size))

    # unsqueeze beta to [B, H, T=NC, 1] for broadcasting
    k_beta, v_beta = key * beta.unsqueeze(-1), value * beta.unsqueeze(-1)

    # Split the token dim in 2 dims for chunk-wise operations [B, H, N, C, D]
    query, key, value, k_beta, v_beta = [t.reshape(batch_size, -1, num_chunks, chunk_size, t.shape[-1]) for t in (query, key, value, k_beta, v_beta)]
    # split in [B, H, N, C]
    decay = decay.reshape(batch_size, -1, num_chunks, chunk_size)

    # [C, C]
    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)

    # dim 3 = chunk space
    cum_decay = decay.cumsum(dim=3)
    # [B, H, N, C, 1] - [B, H, N, 1, C].
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    pairwise_decay = pairwise_decay.exp()  # with the exp, we exit log space, so we can apply this decay to the states

    # lhs of the system
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay

    if not is_torchdynamo_exporting():
        new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
        k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)
    else:
        raise NotImplementedError("Linear system solver not implemented")

    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    if initial_state is None:
        # [Batch_size, num_v_heads, k_head_dim, v_head_dim]
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
    else:
        # [B, H, d_k, d_v]
        last_recurrent_state = initial_state.to(new_values)

    # N = num_chunks
    # [B, H, N, C, d_v]
    core_attn_out = torch.zeros_like(new_values)

    query = query * cum_decay.exp().unsqueeze(-1)                           # line t : γ_t q_tᵀ
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)       # line i : (γ_C/γ_i) k_iᵀ
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]                 # γ_C, shape [B, H, N, 1, 1]

    for i in range(num_chunks):
        # Compute attention output for the current chunk: add the read of the previous recurrent state
        # (inter_chunk_attn) with the within-chunk attention (intra_chunk_attn)
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        # Update the recurrent state: new recurrent state (S_t+1) = decayed old state (S_t * (I-βkk^T)) + update (βvk^T)
        last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    # Discard the final state if not requested
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    core_attn_out = core_attn_out[:, :, :sequence_length]
    # [B, H, N, C, d_v] → [B, H, N·C, d_v] → [B, H, T, d_v]
    core_attn_out = core_attn_out.reshape(batch_size, num_v_heads, -1, v_head_dim)[:, :, :sequence_length]
    # Convert back to the original shape [batch_size, sequence_length, num_v_heads, v_head_dim] and dtype
    core_attn_out = core_attn_out.transpose(1, 2).to(query.dtype, memory_format=torch.contiguous_format)

    return core_attn_out, last_recurrent_state





def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool
):

    # [batch_size, seq_len, num_heads, head_dim]
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]

    if num_v_heads != num_k_heads:
        query, key = query.repeat_interleave(num_v_heads//num_k_heads, dim=2), key.repeat_interleave(num_v_heads//num_k_heads, dim=2)

    # Make sure all tensors are fp32 and reshape them to [batch_size, num_*_heads, seqlen, ...]
    query, key, value, beta, decay = [
        # [batch_size, num_heads, seq_len, head_dim]
        # beta and decay [B,H,T]
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]

    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)

    # Normalize query by the head dimension
    query = query / (query.shape[-1] ** 0.5)

    if initial_state is None:
        last_recurrent_state = torch.zeros((batch_size, num_v_heads, k_head_dim, v_head_dim),dtype=value.dtype,device=value.device)
    else:
        last_recurrent_state = initial_state.to(value) # i.e. move to the same device and dtype as value

    core_attn_out = torch.zeros_like(value)

    for i in range(sequence_length):
        # [B,H,d_k] for q_t,k_t and [B,H,d_v] for v_t
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        # decay_t is [B,H] ; decay_t[:,:,None,None] is [B,H,1,1]
        # last_recurrent_state is [B,H,d_k,d_v]
        # S is [B,H,d_k,d_v]
        # sum(-2) means scalar product
        S = last_recurrent_state * decay[:, :, i].exp()[..., None, None]
        # k_t[..., None] is [B, H, d_k, 1]
        # S*k_t[..., None] is [B, H, d_k, d_v]
        # delta is [B, H, d_v] because v_t is [B, H, d_v]
        delta = beta[:, :, i, None] * (v_t - (S * k_t[..., None]).sum(-2))
        # k_t[..., None] is [B, H, d_k, 1] delta[..., None, :] is [B, H, 1, d_v]
        # last_recurrent_state is [B, H, d_k, d_v]
        last_recurrent_state = S + k_t[..., None] * delta[..., None, :]
        # And use it to compute the attention output for the current token
        # core_attn_out[:, :, i] is [B, H, d_v]
        # q_t.unsqueeze(-1) is [B, H, d_k, 1]
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    last_recurrent_state = None if not output_final_state else last_recurrent_state
    # Convert back to the original shape [batch_size, sequence_length, num_v_heads, v_head_dim] and dtype
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(query.dtype)
    return core_attn_out, last_recurrent_state


def l2norm(x: torch.Tensor, dim: int, eps: float):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm
