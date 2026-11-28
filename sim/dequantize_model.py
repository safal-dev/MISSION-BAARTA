#!/usr/bin/env python3
"""Properly dequantize an MLX-quantized model (the kind mlx_lm.fuse/convert leave quantized)
into plain float16 safetensors that llama.cpp's convert_hf_to_gguf.py can read.

mlx_lm.convert without -q does NOT do this (confirmed: it just re-saves the model still
quantized). This does it manually via mx.dequantize using the per-tensor scales/biases that
MLX's quantized save format stores alongside each quantized weight.
"""
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
from safetensors import safe_open
from safetensors.mlx import save_file

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)

config = json.loads((src / "config.json").read_text())
qcfg = config.get("quantization", config.get("quantization_config"))
group_size, bits = qcfg["group_size"], qcfg["bits"]
print(f"dequantizing: group_size={group_size} bits={bits}")

# find all safetensors shards
index_path = src / "model.safetensors.index.json"
if index_path.exists():
    weight_map = json.loads(index_path.read_text())["weight_map"]
    shard_files = sorted(set(weight_map.values()))
else:
    shard_files = ["model.safetensors"]

all_tensors = {}
for shard in shard_files:
    with safe_open(str(src / shard), framework="numpy") as f:
        for k in f.keys():
            all_tensors[k] = mx.array(f.get_tensor(k))

# group quantized triplets: <name>, <name>.scales, <name>.biases -> dequantize to <name>
base_names = set()
for k in all_tensors:
    if k.endswith(".scales"):
        base_names.add(k[: -len(".scales")])

print(f"found {len(base_names)} quantized tensors, {len(all_tensors)} total tensors")

out_tensors = {}
consumed = set()
for name in base_names:
    weight_key = name + ".weight"
    w = all_tensors[weight_key]
    scales = all_tensors[name + ".scales"]
    biases_key = name + ".biases"
    biases = all_tensors.get(biases_key)
    deq = mx.dequantize(w, scales=scales, biases=biases, group_size=group_size, bits=bits)
    out_tensors[weight_key] = deq.astype(mx.float16)
    consumed.update({weight_key, name + ".scales"})
    if biases is not None:
        consumed.add(biases_key)

for k, v in all_tensors.items():
    if k not in consumed:
        out_tensors[k] = v.astype(mx.float16) if v.dtype == mx.float32 else v

mx.eval(list(out_tensors.values()))
save_file(out_tensors, str(dst / "model.safetensors"))

# config without quantization info
new_config = {k: v for k, v in config.items() if k not in ("quantization", "quantization_config")}
(dst / "config.json").write_text(json.dumps(new_config, indent=2))

for f in src.iterdir():
    if f.name not in ("config.json", "model.safetensors", "model.safetensors.index.json") and f.is_file():
        shutil.copy(f, dst / f.name)

print(f"done -> {dst}")
