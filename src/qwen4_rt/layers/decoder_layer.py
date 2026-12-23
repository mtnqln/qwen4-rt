import torch

from qwen4_rt.layers.engram import ple
from qwen4_rt.layers.gdn import gated_deltanet
from qwen4_rt.layers.hc import hyper_connections
from qwen4_rt.layers.moe import sparse_moe_block
from qwen4_rt.layers.qsa import qwen_sparse_attention


def decoder_layer(hidden_states:torch.Tensor, position_embeddings:tuple, weights:dict, P:str, layer_idx:int, state:dict, config, engram_info:tuple|None=None, input_ids: torch.Tensor|None=None):
    # PLE
    if layer_idx == 1 and engram_info is not None and input_ids is not None:
        output,(conv_state_ple,cache_ple) = ple(inputs_ids=input_ids,hidden_states=hidden_states,engram_info=engram_info,weights=weights,P=P+"ple_embedding.ngram_embedding.",config=config,state=state["ple"])
        state["ple"] = (conv_state_ple,cache_ple)
        hidden_states = hidden_states + output

    # Hyper connections
    hidden_states, hyper_input, injection_weights = hyper_connections(hyper_input=hidden_states,weights=weights,block_inject_weight=weights[P + "attn_hyper_connection." + "block_inject_weight.weight"],P=P + "attn_hyper_connection.",config=config)

    # Attention / Linear Attention
    if config.layer_types[layer_idx]=="linear_attention":
        hidden_states, (conv_state_gdn,last_recurrent_state_gdn) = gated_deltanet(x=hidden_states, weights=weights, P=P+"linear_attn.", config=config, state=state["gdn"])
        state["gdn"] = (conv_state_gdn,last_recurrent_state_gdn)
    else:
        hidden_states, cache_qsa = qwen_sparse_attention(hidden_states=hidden_states, weights=weights, position_embeddings=position_embeddings, P=P+"self_attn.", config=config, cache=state["qsa"])
        state["qsa"] = cache_qsa

    injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    hidden_states = hyper_input + injection.flatten(-2)

    hidden_states, hyper_input, injection_weights = hyper_connections(hyper_input=hidden_states,weights=weights,block_inject_weight=weights[P + "mlp_hyper_connection." + "block_inject_weight.weight"],P=P + "mlp_hyper_connection.",config=config)
    hidden_states = sparse_moe_block(x=hidden_states,weights=weights,P=P+"mlp.",config=config)

    injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    hidden_states = hyper_input + injection.flatten(-2)

    return hidden_states
