import os

import torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

from turboqwen.layers.hc import hyper_connections
from turboqwen.utils.load_layer import load_layer

MODEL_DIR = f"{os.getcwd()}/qwen/qwen4-35b-a3b-fp8"
P = "model.language_model.layers.0.attn_hyper_connection."
cfg = AutoConfig.from_pretrained(MODEL_DIR).text_config
w = {k: v.float() for k, v in load_layer(MODEL_DIR, 0).items()}  # layer 0, float32


def hf_hc(cfg, w, use_combine: bool = True):
    """HF reference GatedResidual with layer-0 weights."""
    m = Qwen4MoeTextGatedResidual(cfg, use_combine=use_combine).float()
    sd = {k[len(P):]: v for k, v in w.items() if k.startswith(P)}
    if not use_combine:
        sd.pop("block_inject_weight.weight", None)
    m.load_state_dict(sd)
    return m.eval()


@torch.inference_mode()
def test_hc():
    torch.manual_seed(0)
    h = torch.randn(2, 16, cfg.hc_count * cfg.hidden_size)

    ref_mixed, ref_res, ref_inj = hf_hc(cfg, w, use_combine=True)(h)
    mixed, res, inj = hyper_connections(
        hyper_input=h,
        weights=w,
        block_inject_weight=w[P + "block_inject_weight.weight"],
        P=P,
        config=cfg,
    )

    torch.testing.assert_close(mixed, ref_mixed, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(res, ref_res, rtol=0, atol=0)
    torch.testing.assert_close(inj, ref_inj, rtol=1e-4, atol=1e-4)


@torch.inference_mode()
def test_hc_final_mixer():
    torch.manual_seed(0)
    h = torch.randn(2, 16, cfg.hc_count * cfg.hidden_size)

    expected = hf_hc(cfg, w, use_combine=False)(h)
    out = hyper_connections(
        hyper_input=h,
        weights=w,
        block_inject_weight=None,
        P=P,
        config=cfg,
    )

    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
