import torch

from turboqwen.layers.engram import ple
from turboqwen.layers.gdn import gated_deltanet
from turboqwen.layers.hc import hyper_connections


def decoder_layer(hidden_states:torch.Tensor,layer):
    # PLE
    if layer.ple_active:
        hidden_states = hidden_states + ple(input_ids,hidden_states)

    # Hyper connections
    hidden_states, hyper_input, injection_weights = hyper_connections(hidden_states)

    # Attention / Linear Attention
    if layer.layer_type=="linear_attention":
        hidden_states = gated_deltanet()
    else:
        hidden_states = self_attention
