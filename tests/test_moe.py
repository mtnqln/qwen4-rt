import os

import torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextSparseMoeBlock,
)

from turboqwen.layers.moe import SparseMoeBlock
from turboqwen.utils.load_layer import load_layer

MODEL_DIR = f"{os.getcwd()}/qwen/qwen4-35b-a3b-fp8"
print(MODEL_DIR)
P = "model.language_model.layers.0.mlp."
cfg = AutoConfig.from_pretrained(MODEL_DIR).text_config
w = {k: v.float() for k, v in load_layer(MODEL_DIR, 0).items()}   # layer 0, float32


def hf_moe(cfg, w):
    """HF reference MoE block with the layer-0 weights"""
    m = Qwen4MoeTextSparseMoeBlock(cfg).float()
    E = cfg.num_experts
    gate = torch.stack([w[f"{P}experts.{e}.gate_proj.weight"] for e in range(E)])
    up = torch.stack([w[f"{P}experts.{e}.up_proj.weight"] for e in range(E)])
    down = torch.stack([w[f"{P}experts.{e}.down_proj.weight"] for e in range(E)])
    m.load_state_dict({
        "gate.weight": w[P + "gate.weight"],
        "experts.gate_up_proj": torch.cat([gate, up], dim=1),   # HF fuses gate and up, gate first
        "experts.down_proj": down,
        "shared_expert.gate_proj.weight": w[P + "shared_expert.gate_proj.weight"],
        "shared_expert.up_proj.weight": w[P + "shared_expert.up_proj.weight"],
        "shared_expert.down_proj.weight": w[P + "shared_expert.down_proj.weight"],
        "shared_expert_gate.weight": w[P + "shared_expert_gate.weight"],
    })
    return m


def test_moe():
    torch.manual_seed(0)
    x = torch.randn(1, 16, cfg.hidden_size)

    turboqwen_moe = SparseMoeBlock(weights=w,config=cfg,p=P)
    with torch.inference_mode():
        expected = hf_moe(cfg, w)(x)
        out = turboqwen_moe.forward(x)

    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
