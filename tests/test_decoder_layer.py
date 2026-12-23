"""Integration tests for the GDN and QSA decoder layers without PLE."""

from pathlib import Path

import pytest
import torch
from transformers import AutoConfig
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextRotaryEmbedding,
)

from qwen4_rt.layers.decoder_layer import decoder_layer
from qwen4_rt.utils.load_layer import load_layer

MODEL_DIR = Path.cwd() / "qwen/qwen4-35b-a3b-fp8"
RTOL = ATOL = 1e-4


def new_state():
    return {"gdn": None, "qsa": None, "ple": None}


def run_layer(x, w, P, cfg, layer_idx, pos, state):
    out = decoder_layer(
        hidden_states=x,
        position_embeddings=pos,
        weights=w,
        P=P,
        layer_idx=layer_idx,
        state=state,
        config=cfg,
    )
    assert out.shape == x.shape
    assert state["ple"] is None
    if cfg.layer_types[layer_idx] == "linear_attention":
        assert state["qsa"] is None
        assert state["gdn"] is not None
        conv_state, recurrent_state = state["gdn"]
        assert conv_state is not None
        assert recurrent_state is not None
    else:
        assert state["gdn"] is None
        assert state["qsa"] is not None
    return out


@torch.no_grad()
def hf_layer(cfg, w, P, layer_idx):
    """Load split checkpoint experts directly into HF's fused parameters."""
    m = Qwen4MoeTextDecoderLayer(cfg, layer_idx=layer_idx).float().eval()
    state = {k[len(P):]: v for k, v in w.items() if k.startswith(P)}
    experts = m.mlp.experts
    for e in range(cfg.num_experts):
        prefix = f"mlp.experts.{e}."
        gate, up = experts.gate_up_proj[e].chunk(2, dim=0)
        gate.copy_(state.pop(prefix + "gate_proj.weight"))
        up.copy_(state.pop(prefix + "up_proj.weight"))
        experts.down_proj[e].copy_(state.pop(prefix + "down_proj.weight"))

    state["mlp.experts.gate_up_proj"] = experts.gate_up_proj
    state["mlp.experts.down_proj"] = experts.down_proj
    m.load_state_dict(state, strict=True)
    return m


@pytest.fixture(scope="module", params=[0, 3], ids=["gdn", "qsa"])
def layer_data(request):
    """Keep only one layer in memory at a time."""
    idx = request.param
    cfg = AutoConfig.from_pretrained(MODEL_DIR).text_config
    cfg._attn_implementation = "eager"
    assert idx + 1 not in cfg.ple_layer_ids
    if idx == 3:
        cfg.indexer_budget = 16  # Force sparse selection on a short sequence.

    P = f"model.language_model.layers.{idx}."
    w = load_layer(str(MODEL_DIR), idx)
    for k, v in w.items():
        if v.is_floating_point():
            w[k] = v.float()
    return cfg, w, P, idx, hf_layer(cfg, w, P, idx)


def make_inputs(cfg, idx, B, T):
    torch.manual_seed(0)
    # Independent streams catch mixing, broadcasting and flattening errors.
    x = torch.randn(B, T, cfg.hc_count * cfg.hidden_size, dtype=torch.float32)
    if idx == 0:
        return x, None, None

    pos_ids = torch.arange(T).unsqueeze(0).expand(B, -1)
    embeds = x[..., :cfg.hidden_size].contiguous()
    pos = Qwen4MoeTextRotaryEmbedding(cfg)(embeds, pos_ids)
    mask = create_compression_mask(
        config=cfg, inputs_embeds=embeds, attention_mask=None, cache=None
    )
    return x, pos, mask


@torch.inference_mode()
def test_decoder_layer_prefill(layer_data):
    """Check all residual streams and the active cache after prefill."""
    cfg, w, P, idx, ref = layer_data
    x, pos, mask = make_inputs(cfg, idx, B=2, T=67 if idx == 0 else 43)
    expected = ref(x, position_embeddings=pos, attention_mask=mask, cache=None)
    out = run_layer(x.clone(), w, P, cfg, idx, pos, new_state())
    torch.testing.assert_close(out, expected, rtol=RTOL, atol=ATOL)


@torch.inference_mode()
def test_decoder_layer_decode(layer_data):
    """Reuse the same mutable state across prefill and every decode step."""
    cfg, w, P, idx, ref = layer_data
    # Exercise multiple recurrent updates and the QSA boundary at 40 tokens.
    T, split = (34, 31) if idx == 0 else (43, 38)
    x, pos, mask = make_inputs(cfg, idx, B=2, T=T)
    expected = ref(x, position_embeddings=pos, attention_mask=mask, cache=None)
    full = run_layer(x.clone(), w, P, cfg, idx, pos, new_state())

    def slice_pos(start, end):
        return None if pos is None else tuple(t[:, start:end] for t in pos)

    # The full-sequence baseline must never seed the incremental cache.
    state = new_state()
    prefix = run_layer(
        x[:, :split].contiguous(), w, P, cfg, idx, slice_pos(0, split), state
    )
    torch.testing.assert_close(prefix, full[:, :split], rtol=RTOL, atol=ATOL)
    steps = [prefix]
    for t in range(split, T):
        step = run_layer(
            x[:, t:t+1].contiguous(), w, P, cfg, idx, slice_pos(t, t+1), state
        )
        torch.testing.assert_close(
            step, full[:, t:t+1], rtol=RTOL, atol=ATOL,
            msg=lambda detail: f"Layer {idx}, decode token {t}: {detail}",
        )
        steps.append(step)

    decoded = torch.cat(steps, dim=1)
    torch.testing.assert_close(decoded, expected, rtol=RTOL, atol=ATOL)
