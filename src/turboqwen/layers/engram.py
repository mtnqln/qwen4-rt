import math

import torch
import torch.nn.functional as F

from turboqwen.layers.gdn import conv1d
from turboqwen.layers.norm import rmsnorm


def ple(inputs_ids:torch.Tensor, hidden_states:torch.Tensor, engram_info, weights:dict, P, config, state=None, conv_mask:torch.Tensor|None=None):
    conv_state,cache = state if state else (None,None)

    hidden_size = config.hidden_size
    M = config.hc_count

    # embeddings_ids shape is [B, T, H_tot] H_tot total number of heads (for all ngrams)
    embeddings_ids,cache = engram(inputs_ids, weights, P, config, cache)
    # embeddings shape is [B, T, H_tot, d_H] d_H is the embedding size for one head
    embeddings = engram_lookup(embeddings_ids, *engram_info)
    # [B, T, D_ple]
    embeddings = embeddings.view(*inputs_ids.shape, -1)

    # [B, T, D_hc]
    key_proj = F.linear(embeddings,weights[P+"key_proj.weight"])
    # [B, T, M, D] , D=hidden_size
    key_normed = rmsnorm(key_proj.unflatten(-1,(M,hidden_size)),weights[P+"norm_key.weight"].unflatten(-1, (M, hidden_size)),eps=config.rms_norm_eps)
    # [B, T, D_hc]
    value = F.linear(embeddings,weights[P+"value_proj.weight"])
    # [B, T, M, D]
    query_normed = rmsnorm(hidden_states.unflatten(-1,(M,hidden_size)),weights[P+"norm_query.weight"].unflatten(-1, (M, hidden_size)),eps=config.rms_norm_eps)

    # scalar product of the rmsnorms
    # [B, T, M, 1]
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    # [B, T, M, D]
    gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
    # [B, T, D_hc]
    gated_value_normed = rmsnorm(gated_value,weights[P+"norm_conv.weight"].unflatten(-1,(M,hidden_size)),eps=config.rms_norm_eps).flatten(-2)
    # [B, T, M, D] -> [B, T, D_hc]
    gated_value = gated_value.flatten(-2) # flatten(start_dim, end_dim=-1)

    # [B, T, D_hc] for output
    output,conv_state = short_conv(gated_value_normed, weights[P+"conv1d.weight"], conv_state, dilation=config.ngram_size)
    output = output + gated_value

    return output.to(hidden_states.dtype),(conv_state,cache)

def short_conv(hidden_states:torch.Tensor, weight, conv_state,dilation):
    output, conv_state = conv1d(hidden_states,weight,conv_state,dilation)
    return output,conv_state

def engram_lookup(ids, shards, scale, shard_rows):
    rows = []
    for r in ids.flatten().tolist():
        s, local_r = divmod(r, shard_rows)
        rows.append(shards[s][local_r : local_r + 1][0].float())
    return (torch.stack(rows) * scale).reshape(*ids.shape, -1).to(ids.device)

def engram(input_ids:torch.Tensor, weights: dict, P, config, cache):
    input_ids = input_ids.long()

    ngram_size = config.ngram_size
    context_len = ngram_size - 1
    eos_token_id = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    heads_per_ngram = config.heads_per_ngram

    ngram_head_vocab_sizes = weights[P+"ple_embedding.ngram_heads_vocab_sizes"]
    ngram_head_offsets = weights[P+"ple_embedding.ngram_heads_offsets"]
    layer_multipliers = weights[P+"ple_embedding.layer_multipliers"]

    if cache is not None:
        previous_context = cache.clone()
    else:
        previous_context = input_ids.new_full((input_ids.shape[0], context_len), eos_token_id)

    token_history = torch.cat([previous_context, input_ids], dim=-1)  # [B, T + C]
    cache = token_history[:, -context_len:].clone() # [B, C]

    shifted_tokens = [
           shift_right_ignore_eos(token_history, shift,eos_token_id) for shift in range(ngram_size)
       ]

    blocks = []
    for ngram in range(2, ngram_size + 1):
        start_idx = (ngram - 2) * heads_per_ngram
        end_idx = start_idx + heads_per_ngram
        mixed_ids = shifted_tokens[0] * layer_multipliers[0]

        for position in range(1, ngram):
            mixed_ids = torch.bitwise_xor(
                mixed_ids,
                shifted_tokens[position] * layer_multipliers[position],
            )
        ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), ngram_head_vocab_sizes[start_idx:end_idx].view(1, 1, -1))
        blocks.append(ngram_ids + ngram_head_offsets[start_idx:end_idx].view(1, 1, -1))

    ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]

    return ngram_ids,cache



def shift_right_ignore_eos(token_ids:torch.Tensor,shift:int,eos_token_id:int):
    if shift==0:
        return token_ids
    # [B, seq_len]
    batch_size, seq_len = token_ids.shape
    positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
    eos_positions = torch.where(token_ids == eos_token_id, positions, -1)
    previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
    previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
    segment_start = previous_eos + 1
    position_in_segment = positions.unsqueeze(0) - segment_start
    source_positions = positions - shift
    gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
    shifted = token_ids.gather(dim=1, index=gather_positions)
    valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, token_ids.new_full((), eos_token_id))
