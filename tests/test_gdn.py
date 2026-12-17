import os

import torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextGatedDeltaNet,
    Qwen4MoeTextRMSNormGated,
)

from turboqwen.layers.gdn import gated_deltanet
from turboqwen.layers.norm import rmsnorm_gated
from turboqwen.utils.load_layer import load_layer

MODEL_DIR = f"{os.getcwd()}/qwen/qwen4-35b-a3b-fp8"
P = "model.language_model.layers.0.linear_attn."  # layer 0 = linear_attention
cfg = AutoConfig.from_pretrained(MODEL_DIR).text_config
w = {k: v.float() for k, v in load_layer(MODEL_DIR, 0).items()}
torch.manual_seed(0)


def hf_gdn():
    m = Qwen4MoeTextGatedDeltaNet(cfg, layer_idx=0).float().eval()
    # k[len(P):] and not k because the name of the keys are relative to Qwen4MoeTextGatedDeltaNet position and not the full path
    # do m.state_dict().keys()
    m.load_state_dict({k[len(P):]: v for k, v in w.items() if k.startswith(P)})
    return m


def test_rmsnorm_gated():
    d = cfg.linear_value_head_dim
    ref = Qwen4MoeTextRMSNormGated(d, eps=cfg.rms_norm_eps, activation=cfg.output_gate_type)
    ref.weight.data = w[P + "norm.weight"]
    x, z = torch.randn(2, 5, 32, d), torch.randn(2, 5, 32, d)
    out = rmsnorm_gated(x, w[P + "norm.weight"], z, eps=cfg.rms_norm_eps)
    torch.testing.assert_close(out, ref(x, z))


@torch.no_grad()
def test_gdn_prefill():
    # [Batch, seq_len, hidden]
    x = torch.randn(1, 100, cfg.hidden_size)  # > 64 and not a multiple: tests padding
    out, _ = gated_deltanet(x=x,weights=w,P=P,config=cfg)
    torch.testing.assert_close(out, hf_gdn()(x), rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_gdn_decode():
    # [Batch, seq_len, hidden]
    x = torch.randn(1, 32, cfg.hidden_size)
    full, _ = gated_deltanet(x=x, weights=w, config=cfg, P=P)
    out, state = gated_deltanet(x=x[:, :31], weights=w, config=cfg, P=P)
    last, _ = gated_deltanet(x=x[:, 31:], weights=w, config=cfg, P=P, state=state)
    torch.testing.assert_close(torch.cat([out, last], dim=1), full, rtol=1e-4, atol=1e-4)
