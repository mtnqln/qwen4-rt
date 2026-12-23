from pathlib import Path

import pytest
import torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextSparseMoeBlock,
    Qwen4MoeTextTopKRouter,
)

from qwen4_rt.layers.moe import moe_experts_router, sparse_moe_block
from qwen4_rt.utils.load_layer import load_layer

MODEL_DIR = Path.cwd() / "qwen/qwen4-35b-a3b-fp8"
P = "model.language_model.layers.0.mlp."


@pytest.fixture(scope="module")
def moe_data():
    cfg = AutoConfig.from_pretrained(str(MODEL_DIR)).text_config
    w = load_layer(str(MODEL_DIR), 0)
    w = {k: v.float() for k, v in w.items() if k.startswith(P)}
    return cfg, w


@torch.inference_mode()
def test_moe_routing(moe_data):
    cfg, w = moe_data
    torch.manual_seed(7)
    x = torch.randn(2 * 16, cfg.hidden_size)

    ref = Qwen4MoeTextTopKRouter(cfg).float().eval()
    ref.load_state_dict({"weight": w[P + "gate.weight"]})
    _, expected_weights, expected_indices = ref(x)

    scores, indices = moe_experts_router(
        x,
        weight=w[P + "gate.weight"],
        top_k=cfg.num_experts_per_tok,
        norm_topk_prob=cfg.norm_topk_prob,
    )

    assert torch.equal(indices, expected_indices)
    torch.testing.assert_close(
        scores, expected_weights, rtol=1e-5, atol=1e-5
    )


@torch.inference_mode()
def test_moe(moe_data):
    cfg, w = moe_data
    torch.manual_seed(0)
    x = torch.randn(2, 16, cfg.hidden_size)

    ref = Qwen4MoeTextSparseMoeBlock(cfg).float().eval()
    for name, param in ref.named_parameters():
        if not name.startswith("experts."):
            param.copy_(w[P + name])

    # HF stores gate and up in a single tensor, gate first.
    for e in range(cfg.num_experts):
        prefix = f"{P}experts.{e}."
        gate, up = ref.experts.gate_up_proj[e].chunk(2, dim=0)
        gate.copy_(w[prefix + "gate_proj.weight"])
        up.copy_(w[prefix + "up_proj.weight"])
        ref.experts.down_proj[e].copy_(
            w[prefix + "down_proj.weight"]
        )

    expected = ref(x)
    del ref

    out = sparse_moe_block(x=x, weights=w, P=P, config=cfg)

    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
