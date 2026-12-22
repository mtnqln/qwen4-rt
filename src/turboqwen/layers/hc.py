import torch
import torch.nn.functional as F

from turboqwen.layers.norm import rmsnorm


def hyper_connections(hyper_input:torch.Tensor, weights:dict, block_inject_weight:torch.Tensor|None, P:str, config):
    """Hyper connections layer"""
    # hyper_input is [B,T,M*D]
    hc_count = config.hc_count
    hidden_size = config.hidden_size
    if hyper_input.shape[-1] != hc_count * hidden_size:
        raise ValueError(f"hyper_input shape {hyper_input.shape} does not match hc_count {hc_count} * hidden_size {hidden_size}")

    # hyper_input_normed is [B,T,M*D] but normalized per hc_count M
    hyper_input_normed = rmsnorm(hyper_input.unflatten(-1,(hc_count,hidden_size)), weights[P+"hc_norm.weight"].unflatten(-1,(hc_count,hidden_size)), config.rms_norm_eps).flatten(-2)
    input_mix_weight = F.silu(F.linear(hyper_input_normed, weights[P+"input_mix_weight_down.weight"])/hc_count)
    input_mix_weight = torch.sigmoid(F.linear(input_mix_weight, weights[P+"input_mix_weight_up.weight"]))
    # input_mix_weight is [B,T,M,D]
    input_mix_weight = input_mix_weight.unflatten(-1, (hc_count, hidden_size))

    # mixed_input is H_pre*x size [B,T,D]
    mixed_input = (input_mix_weight * hyper_input_normed.unflatten(-1, (hc_count, hidden_size))).mean(
        dim=-2
    )
    if block_inject_weight is None:
        return mixed_input
    # injection_weights is H_post size [B,T,M]
    injection_weights = 2 * torch.sigmoid(F.linear(hyper_input_normed, block_inject_weight) / hc_count)

    # H_res is identity [B,T,M*D]
    return mixed_input, hyper_input, injection_weights
