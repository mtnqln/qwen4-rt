import json
from pathlib import Path

import torch
from safetensors import safe_open


def load_config(model_dir:str="qwen/qwen4-35b-a3b-fp8"):
    model_path = Path(model_dir)
    return json.loads((model_path / "config.json").read_text())


def load_layer(model_dir, i, block=128)->dict[str,torch.Tensor]:
    model_dir = Path(model_dir)
    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]

    # read every tensor of layer i
    tensors = {}
    for name, file in weight_map.items():
        if f"model.language_model.layers.{i}." in name and "ngram_embedding" not in name:
            with safe_open(model_dir / file, "pt") as f:
                tensors[name] = f.get_tensor(name)

    # dequantize FP8 weights with their scales
    weights = {}
    for name, t in tensors.items():
        if name.endswith("_scale_inv"):
            continue                                  # scales are not weights
        if t.dtype == torch.float8_e4m3fn:
            t = dequant_fp8(t, tensors[name + "_scale_inv"], block)
        weights[name] = t
    return weights


def dequant_fp8(w, scale, block=128):
    # one scale per 128x128 block: expand it to one scale per element
    scale = scale.repeat_interleave(block, dim=-2).repeat_interleave(block, dim=-1)
    scale = scale[..., : w.shape[-2], : w.shape[-1]]  # edge blocks can be smaller
    return (w.float() * scale.float()).to(torch.bfloat16)


def load_engram_table(model_dir:str, table:str, n_shards:int):
    wm = json.loads(Path(model_dir, "model.safetensors.index.json").read_text())["weight_map"]
    keys = [f"{table}shard_{i}.weight" for i in range(n_shards)]

    # Open each safetensors file once and keep handles alive for slices
    files = {f: safe_open(f"{model_dir}/{f}", "pt") for f in {wm[k] for k in keys}}
    shards = [files[wm[k]].get_slice(k) for k in keys]
    shard_rows = shards[0].get_shape()[0]

    scale_key = f"{table}weight_scale"
    with safe_open(f"{model_dir}/{wm[scale_key]}", "pt") as f:
        scale = f.get_tensor(scale_key).float().item()
    return shards, scale, shard_rows
