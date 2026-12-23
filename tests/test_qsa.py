import copy
import os

import torch
from transformers import AutoConfig
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention,
    Qwen4MoeTextRotaryEmbedding,
)

from qwen4_rt.layers.qsa import qwen_sparse_attention, rotary_emb
from qwen4_rt.utils.load_layer import load_layer

MODEL_DIR = f"{os.getcwd()}/qwen/qwen4-35b-a3b-fp8"
LAYER_IDX = 3  # first QSA layer (3x GDN + 1x QSA)
P = f"model.language_model.layers.{LAYER_IDX}.self_attn."
cfg = AutoConfig.from_pretrained(MODEL_DIR).text_config
w = {k: v.float() if v.is_floating_point() else v for k, v in load_layer(MODEL_DIR, LAYER_IDX).items()}


def hf_attn(cfg, w):
    """HF reference QSA layer with layer-3 weights."""
    c = copy.deepcopy(cfg)
    c._attn_implementation = "eager"
    m = Qwen4MoeTextAttention(c, layer_idx=LAYER_IDX).float()
    m.load_state_dict({k[len(P):]: v for k, v in w.items() if k.startswith(P)})
    return m.eval()


def causal_mask(T: int) -> torch.Tensor:
    m = torch.full((T, T), torch.finfo(torch.float32).min)
    return torch.triu(m, diagonal=1)[None, None]  # [1, 1, T, T]


def slice_pos(pos: tuple[torch.Tensor, torch.Tensor], s: int, e: int):
    return pos[0][:, s:e], pos[1][:, s:e]


@torch.inference_mode()
def test_rope():
    B, T = 2, 43
    x = torch.empty(B, T, cfg.hidden_size)
    pos_ids = torch.arange(T).unsqueeze(0).expand(B, -1)

    ref_cos, ref_sin = Qwen4MoeTextRotaryEmbedding(cfg)(x, pos_ids)
    cos, sin = rotary_emb(pos_ids, cfg)

    torch.testing.assert_close(cos, ref_cos, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sin, ref_sin, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_qsa_prefill():
    """Short prompt (T <= indexer_budget): validates GQA, QK-Norm, Partial RoPE, output gate."""
    torch.manual_seed(0)
    B, T = 2, 32
    x = torch.randn(B, T, cfg.hidden_size)
    pos_ids = torch.arange(T).unsqueeze(0).expand(B, -1)
    pos = Qwen4MoeTextRotaryEmbedding(cfg)(x, pos_ids)

    mask = create_compression_mask(config=cfg, inputs_embeds=x, attention_mask=None, cache=None)
    expected = hf_attn(cfg, w)(x, position_embeddings=pos, attention_mask=mask)[0]
    out, _ = qwen_sparse_attention(x, weights=w, position_embeddings=pos, P=P, config=cfg, cache=None)

    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


@torch.inference_mode()
def test_qsa_sparse_selection():
    """Forces indexer top-k selection (16 tokens = 4 blocks out of 10) + incomplete tail of 3 tokens."""
    torch.manual_seed(0)
    B, T = 2, 43
    cfg_sparse = copy.deepcopy(cfg)
    cfg_sparse.indexer_budget = 16  # 4 complete blocks of 4 tokens

    x = torch.randn(B, T, cfg.hidden_size)
    pos_ids = torch.arange(T).unsqueeze(0).expand(B, -1)
    pos = Qwen4MoeTextRotaryEmbedding(cfg_sparse)(x, pos_ids)

    mask = create_compression_mask(config=cfg_sparse, inputs_embeds=x, attention_mask=None, cache=None)
    expected = hf_attn(cfg_sparse, w)(x, position_embeddings=pos, attention_mask=mask)[0]
    out, _ = qwen_sparse_attention(x, weights=w, position_embeddings=pos, P=P, config=cfg_sparse, cache=None)

    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


@torch.inference_mode()
def test_qsa_decode():
    """Prefill + 1-token decode matches full prefill (dense path)."""
    torch.manual_seed(0)
    B, T = 2, 32
    x = torch.randn(B, T, cfg.hidden_size)
    pos_ids = torch.arange(T).unsqueeze(0).expand(B, -1)
    pos = Qwen4MoeTextRotaryEmbedding(cfg)(x, pos_ids)

    full, _ = qwen_sparse_attention(x, weights=w, position_embeddings=pos, P=P, config=cfg, cache=None)
    out, cache = qwen_sparse_attention(x[:, :31], weights=w, position_embeddings=slice_pos(pos, 0, 31), P=P, config=cfg, cache=None)
    last, _ = qwen_sparse_attention(x[:, 31:], weights=w, position_embeddings=slice_pos(pos, 31, 32), P=P, config=cfg, cache=cache)

    torch.testing.assert_close(torch.cat([out, last], dim=1), full, rtol=1e-4, atol=1e-4)


@torch.inference_mode()
def test_qsa_decode_sparse():
    """Decode across a micro-block boundary (38 -> 43) with active top-k selection."""
    torch.manual_seed(0)
    B, T = 2, 43
    cfg_sparse = copy.deepcopy(cfg)
    cfg_sparse.indexer_budget = 16

    x = torch.randn(B, T, cfg.hidden_size)
    pos_ids = torch.arange(T).unsqueeze(0).expand(B, -1)
    pos = Qwen4MoeTextRotaryEmbedding(cfg_sparse)(x, pos_ids)

    full, _ = qwen_sparse_attention(x, weights=w, position_embeddings=pos, P=P, config=cfg_sparse, cache=None)

    out, cache = qwen_sparse_attention(x[:, :38], weights=w, position_embeddings=slice_pos(pos, 0, 38), P=P, config=cfg_sparse, cache=None)
    steps = [out]
    for t in range(38, T):
        step, cache = qwen_sparse_attention(
            x[:, t : t + 1], weights=w, position_embeddings=slice_pos(pos, t, t + 1), P=P, config=cfg_sparse, cache=cache
        )
        steps.append(step)

    torch.testing.assert_close(torch.cat(steps, dim=1), full, rtol=1e-4, atol=1e-4)
