import math

import torch
import torch.nn.functional as F

from qwen4_rt.layers.norm import rmsnorm


def qwen_sparse_attention(
    hidden_states: torch.Tensor,
    weights: dict,
    position_embeddings: tuple,
    P: str,
    config,
    cache=None,
):
    # hidden_states: [B, T, D]
    # input_shape: [B, T]
    input_shape = hidden_states.shape[:-1]
    B, T = input_shape
    head_dim = config.head_dim
    r = config.indexer_compress_ratio
    eps = config.rms_norm_eps

    # [B, T, 2*H_q*d_h] -> [B, T, H_q, 2*d_h] -> 2 x [B, T, H_q, d_h]
    q_proj = F.linear(hidden_states, weights[P + "q_proj.weight"]).view(*input_shape, -1, head_dim * 2)
    query_states, gate = torch.chunk(q_proj, 2, dim=-1)
    # [B, H_q, T, d_h]
    query_states = rmsnorm(x=query_states, weight=weights[P + "q_norm.weight"], eps=eps).transpose(1, 2)

    # [B, T, H_kv*d_h] -> [B, T, H_kv, d_h] -> [B, H_kv, T, d_h] (no AvgPool on core K)
    key_proj = F.linear(hidden_states, weights[P + "k_proj.weight"]).view(*input_shape, -1, head_dim)
    key_states = rmsnorm(x=key_proj, weight=weights[P + "k_norm.weight"], eps=eps).transpose(1, 2)

    # [B, T, H_kv*d_h] -> [B, T, H_kv, d_h] -> [B, H_kv, T, d_h]
    value = F.linear(hidden_states, weights[P + "v_proj.weight"]).view(*input_shape, -1, head_dim).transpose(1, 2)

    # [B, T, d_rot]
    cos, sin = position_embeddings
    # [B, H_q, T, d_h] and [B, H_kv, T, d_h]
    query, key = apply_rope(query_states, cos, sin, key_states, unsqueeze=1)

    past_len = 0 if cache is None else cache["k"].shape[-2]
    if cache is not None:
        # [B, H_kv, T_k, d_h] with T_k = past_len + T
        key = torch.cat([cache["k"], key], dim=-2)
        value = torch.cat([cache["v"], value], dim=-2)

    # --- Indexer (Eq. 12-15) ---
    q_ln_w = weights[P + "indexer.q_layernorm.weight"]
    k_ln_w = weights[P + "indexer.k_layernorm.weight"]
    d_idx = q_ln_w.shape[0]
    d_rot = cos.shape[-1]

    # [B, T, (H_idx + 1)*d_idx]
    qk_idx = F.linear(hidden_states, weights[P + "indexer.index_qk_proj.weight"])
    H_idx = qk_idx.shape[-1] // d_idx - 1
    q_idx, k_idx = qk_idx.split([H_idx * d_idx, d_idx], dim=-1)

    # [B, T, H_idx, d_idx]
    q_idx = rmsnorm(x=q_idx.view(*input_shape, H_idx, d_idx), weight=q_ln_w, eps=eps)
    q_idx = apply_rope(q_idx, cos, sin, unsqueeze=2)

    # Pack (k_idx, cos, sin) in the tail so PRoPE at block start p_b = b*r works across decode steps
    # [B, T, d_idx + 2*d_rot]
    k_pack = torch.cat([k_idx, cos.expand(B, -1, -1), sin.expand(B, -1, -1)], dim=-1)
    if cache is not None and cache["idx_tail"].shape[1] > 0:
        k_pack = torch.cat([cache["idx_tail"], k_pack], dim=1)

    K_new = k_pack.shape[1] // r
    idx_tail = k_pack[:, K_new * r :]
    if K_new > 0:
        # [B, K_new, d_idx]
        k_new = average_pooling(k_pack[:, : K_new * r, :d_idx], block_size=r)
        k_new = rmsnorm(x=k_new, weight=k_ln_w, eps=eps)
        # [B, K_new, d_rot] at block start positions p_b = b*r
        cos_k = k_pack[:, : K_new * r : r, d_idx : d_idx + d_rot]
        sin_k = k_pack[:, : K_new * r : r, d_idx + d_rot :]
        k_new = apply_rope(k_new.unsqueeze(1), cos_k, sin_k, unsqueeze=1).squeeze(1)
        # [B, K_g, d_idx]
        k_comp = k_new if cache is None else torch.cat([cache["k_idx"], k_new], dim=1)
    else:
        k_comp = k_idx.new_empty(B, 0, d_idx) if cache is None else cache["k_idx"]

    topk_vals, topk_indices = indexer(q_idx, k_comp, config, past_len=past_len)

    # [B, H_q, T, d_h]
    attention_output = attention(query, key, value, topk_vals, topk_indices, config, past_len=past_len)
    # [B, T, H_q, d_h] * [B, T, H_q, d_h] -> [B, T, H_q*d_h]
    attention_output = (attention_output.transpose(1, 2) * torch.sigmoid(gate)).reshape(*input_shape, -1)
    # [B, T, D]
    attention_output = F.linear(attention_output, weights[P + "o_proj.weight"])

    new_cache = {"k": key, "v": value, "k_idx": k_comp, "idx_tail": idx_tail}
    return attention_output, new_cache


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_vals: torch.Tensor | None,
    topk_indices: torch.Tensor | None,
    config,
    past_len: int = 0,
):
    # query: [B, H_q, T, d_h], key/value: [B, H_kv, T_k, d_h]
    B, _, T, _ = query.shape
    T_k = key.shape[-2]
    device = query.device

    q_pos = torch.arange(past_len, past_len + T, device=device)
    k_pos = torch.arange(T_k, device=device)

    if topk_indices is None:
        # [1, 1, T, T_k]
        selection_mask = (k_pos[None, :] <= q_pos[:, None]).view(1, 1, T, T_k)
    else:
        r = config.indexer_compress_ratio
        K_g = T_k // r
        # [B, T, K_g] -> expand blocks to tokens [B, T, K_g*r] -> pad [B, T, T_k]
        block_mask = torch.zeros(B, T, K_g, dtype=torch.bool, device=device)
        block_mask.scatter_(-1, topk_indices, torch.isfinite(topk_vals))
        token_mask = block_mask.repeat_interleave(r, dim=-1)
        if K_g * r < T_k:
            token_mask = F.pad(token_mask, (0, T_k - K_g * r), value=False)

        # Current tail tokens {r*floor((i+1)/r), ..., i}
        tail_start = ((q_pos + 1) // r) * r
        tail_mask = (k_pos[None, :] >= tail_start[:, None]) & (k_pos[None, :] <= q_pos[:, None])
        # [B, 1, T, T_k]
        selection_mask = (token_mask | tail_mask[None, :, :]).unsqueeze(1)

    return F.scaled_dot_product_attention(query, key, value, attn_mask=selection_mask, enable_gqa=True)


def average_pooling(key: torch.Tensor, block_size: int):
    # key: [B, T, ...] -> [B, K_g, ...]
    K_g = key.shape[1] // block_size
    return (
        key[:, : K_g * block_size]
        .reshape(key.shape[0], K_g, block_size, *key.shape[2:])
        .float()
        .mean(dim=2)
        .to(key.dtype)
    )


def indexer(query: torch.Tensor, key: torch.Tensor, config, past_len: int = 0):
    # query: [B, T, H_idx, d_idx], key: [B, K_g, d_idx]
    T, K_g = query.shape[1], key.shape[1]
    r = config.indexer_compress_ratio
    budget = getattr(config, "indexer_budget", getattr(config, "token_budget", 2048))
    K_B = math.ceil(budget / r)

    if K_g <= K_B:
        return None, None

    q_pos = torch.arange(past_len, past_len + T, device=query.device)
    block_end = (torch.arange(K_g, device=query.device) + 1) * r - 1
    # [1, T, K_g]
    mask = torch.where(block_end[None, :] <= q_pos[:, None], 0.0, float("-inf")).unsqueeze(0)

    # [B, T, H_idx, K_g] -> [B, T, K_g]
    scores = torch.einsum("bqhd,bkd->bqhk", query.float(), key.float()).relu().sum(dim=-2) + mask
    return torch.topk(scores, K_B, dim=-1)


def apply_rope(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    unsqueeze: int = 1,
):
    # [B, 1, T, d_rot] if unsqueeze=1, [B, T, 1, d_rot] if unsqueeze=2
    cos = cos.unsqueeze(unsqueeze)
    sin = sin.unsqueeze(unsqueeze)

    rotary_dim = cos.shape[-1]
    # [B, H_q, T, d_rot] and [B, H_q, T, d_h - d_rot]
    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]

    # [B, H_q, T, d_rot] * [B, 1, T, d_rot] -> [B, H_q, T, d_rot]
    q_rope = (q_rope * cos) + (rotate_half(q_rope) * sin)
    q_rotated = torch.cat([q_rope, q_nope], dim=-1)

    if k is not None:
        # [B, H_kv, T, d_rot] and [B, H_kv, T, d_h - d_rot]
        k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
        k_rope = (k_rope * cos) + (rotate_half(k_rope) * sin)
        k_rotated = torch.cat([k_rope, k_nope], dim=-1)
        return q_rotated, k_rotated
    else:
        return q_rotated


def rotate_half(x: torch.Tensor):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rotary_emb(pos_ids: torch.Tensor, config):
    rope_params = config.rope_parameters
    base = rope_params["rope_theta"] if isinstance(rope_params, dict) else rope_params.rope_theta
    partial_factor = (
        rope_params["partial_rotary_factor"] if isinstance(rope_params, dict) else rope_params.partial_rotary_factor
    )

    rotary_dim = int(config.head_dim * partial_factor)

    # [d_rot // 2]
    inv_freq = 1.0 / (
        base ** (torch.arange(0, rotary_dim, 2, dtype=torch.int64, device=pos_ids.device).float() / rotary_dim)
    )
    # [B, T, d_rot // 2]
    freqs = pos_ids.float().unsqueeze(-1) * inv_freq
    # [B, T, d_rot]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()
