import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from turboqwen.layers.engram import engram, ple
from turboqwen.utils.load_layer import load_engram_table, load_layer

MODEL_DIR = f"{os.getcwd()}/qwen/qwen4-35b-a3b-fp8"
P = "model.language_model.layers.1.ple."  # ple_layer_ids = [2] (1-based) -> layer index 1
TABLE = P + "ple_embedding.ngram_embedding."
cfg = AutoConfig.from_pretrained(MODEL_DIR).text_config
w = {k: v.float() if v.is_floating_point() else v for k, v in load_layer(MODEL_DIR, 1).items()}
EOS = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
torch.manual_seed(0)

# engram_info = (shards, scale, shard_rows)
engram_info = load_engram_table(MODEL_DIR, TABLE, n_shards=128)

class IdEmbedding(nn.Module):
    """Returns the n-gram ids instead of the rows, to compare the hashing alone."""
    def __init__(self):
        super().__init__()
        self.weight = torch.empty(0)  # HF reads .weight.device

    def forward(self, ids):
        return ids.unsqueeze(-1)

class RowEmbedding(nn.Module):
    def __init__(self, model_dir: str, prefix: str, n_shards: int = 128):
        super().__init__()
        wm = json.loads(Path(model_dir, "model.safetensors.index.json").read_text())["weight_map"]
        keys = [f"{prefix}shard_{i}.weight" for i in range(n_shards)]

        # Open each safetensors file once and keep handles alive for slices
        self._files = {f: safe_open(f"{model_dir}/{f}", "pt") for f in {wm[k] for k in keys}}
        self.shards = [self._files[wm[k]].get_slice(k) for k in keys]
        self.shard_rows = self.shards[0].get_shape()[0]

        scale_key = f"{prefix}weight_scale"
        with safe_open(f"{model_dir}/{wm[scale_key]}", "pt") as f:
            self.scale = f.get_tensor(scale_key).float().item()
        self.weight = torch.empty(0)  # HF reads .weight.device

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: [B, T, H_tot] -> out: [B, T, H_tot, d_h]
        rows = []
        for r in ids.flatten().tolist():
            s, local_r = divmod(r, self.shard_rows)
            rows.append(self.shards[s][local_r : local_r + 1][0].float())
        return (torch.stack(rows) * self.scale).reshape(*ids.shape, -1).to(ids.device)

def fix_buffers(m):
    # Built on meta, the buffers have no values: recompute them like HF's _init_weights
    m.layer_multipliers = hf._build_layer_multipliers(m.unigram_vocab_size, m.ngram_size, m.ple_layer_index, m.seed)
    m.ngram_heads_vocab_sizes = torch.tensor(m.head_vocab_sizes)
    m.ngram_heads_offsets = torch.tensor(m.head_offsets)


def hf_ngram_ids(ids):
    with torch.device("meta"):  # never allocate the full table
        m = hf.Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, layer_idx=1, ple_layer_index=0)
    m.ngram_embedding = IdEmbedding()  # ty: ignore[invalid-assignment]
    fix_buffers(m)
    return m(ids, None)


def hf_ple():
    with torch.device("meta"):
        m = hf.Qwen4MoeTextPLELayer(cfg, layer_idx=1, ple_layer_index=0)
    # Changing the default Embedding class to avoid loading the engram on the cpu ram
    m.ple_embedding.ngram_embedding = RowEmbedding(MODEL_DIR, P + "ple_embedding.ngram_embedding.")  # ty: ignore[invalid-assignment]
    m.to_empty(device="cpu")
    missing = m.load_state_dict({k[len(P):]: v for k, v in w.items() if k.startswith(P)}, strict=False).missing_keys
    assert all(k.startswith("ple_embedding.") for k in missing), missing
    fix_buffers(m.ple_embedding)
    return m.eval()


def make_ids(T):
    ids = torch.randint(0, cfg.vocab_size, (2, T))
    ids[0, T // 2] = EOS  # tests the reset at document boundaries
    return ids


def test_ngram_ids():
    ids = make_ids(40)
    out, _ = engram(input_ids=ids,weights=w, P=P, config=cfg, cache=None)
    assert torch.equal(out, hf_ngram_ids(ids))


def test_ngram_ids_decode():
    ids = make_ids(40)
    full, _ = engram(input_ids=ids,weights=w, P=P, config=cfg, cache=None)
    out, prev = engram(input_ids=ids[:, :39],weights=w, P=P, config=cfg, cache=None)
    last, _ = engram(input_ids=ids[:, 39:],weights=w, P=P, config=cfg, cache=prev)
    assert torch.equal(torch.cat([out, last], dim=1), full)


@torch.no_grad()
def test_ple():
    ids = make_ids(40)
    h = torch.randn(2, 40, cfg.hc_count * cfg.hidden_size)
    out, _ = ple(inputs_ids=ids, hidden_states=h, engram_info=engram_info, weights=w, P=P, config=cfg)
    torch.testing.assert_close(out, hf_ple()(h, ids, None), rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_ple_decode():
    ids = make_ids(40)
    h = torch.randn(2, 40, cfg.hc_count * cfg.hidden_size)
    full, _ = ple(inputs_ids=ids, hidden_states=h, engram_info=engram_info, weights=w, P=P, config=cfg, state=None)
    out, state = ple(hidden_states=h[:, :39], inputs_ids=ids[:, :39], engram_info=engram_info, weights=w, P=P, config=cfg, state=None)
    last, _ = ple(inputs_ids=ids[:, 39:], hidden_states=h[:,39:], engram_info=engram_info, weights=w, P=P, config=cfg,state=state)
    torch.testing.assert_close(torch.cat([out, last], dim=1), full, rtol=1e-4, atol=1e-4)
