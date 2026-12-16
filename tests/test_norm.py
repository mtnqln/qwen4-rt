import os

import torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextRMSNorm,
)

from turboqwen.utils.load_layer import load_layer

MODEL_DIR = f"{os.getcwd()}/qwen/qwen4-35b-a3b-fp8"
P = "model.language_model.layers.0.mlp."

cfg = AutoConfig.from_pretrained(MODEL_DIR).text_config
w = {k: v.float() for k, v in load_layer(MODEL_DIR, 0).items()}   # layer 0, float32

def test_rmsnorm():
    from turboqwen.layers.norm import rmsnorm
    torch.manual_seed(0)
    ref = Qwen4MoeTextRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    torch.nn.init.normal_(ref.weight, std=0.1)                  # non-zero weights, otherwise (1 + w) is not tested
    x = torch.randn(4, cfg.hidden_size)
    out = rmsnorm(x=x, weight=ref.weight.detach(), eps=cfg.rms_norm_eps)

    torch.testing.assert_close(out, ref(x))
