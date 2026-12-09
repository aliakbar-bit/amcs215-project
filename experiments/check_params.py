"""Instantiate the language model (on the meta device: no memory) and check parameter counts and shapes.

    python experiments/check_params.py     # needs transformers 5.8.0 and the cached Qwen/Qwen3.5-0.8B
"""
import glob
import math
import re
from collections import defaultdict

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

path = snapshot_download("Qwen/Qwen3.5-0.8B")
cfg = AutoConfig.from_pretrained(path).text_config
with torch.device("meta"):
    model = Qwen3_5ForCausalLM(cfg)

params = dict(model.named_parameters())  # tied weights are listed once
total = sum(p.numel() for p in params.values())
print(f"total parameters (tied embedding counted once): {total:,}  (draft table: 752,393,024)")
print(f"lm_head shares the embedding: {model.lm_head.weight is model.model.embed_tokens.weight}")

groups = defaultdict(int)
for n, p in params.items():
    kind = "deltanet layer" if ".linear_attn." in n else "attention layer" if ".self_attn." in n else None
    if kind:
        groups[kind + " mixer"] += p.numel()
    elif ".mlp." in n:
        groups["mlp"] += p.numel()
    elif "layernorm" in n:
        groups["two layer norms"] += p.numel()
    else:
        groups[n] += p.numel()
for k, v in groups.items():
    print(f"  {k:28s} all layers {v:>13,}")
print(f"  per DeltaNet mixer {groups['deltanet layer mixer'] // 18:,} | per attention mixer "
      f"{groups['attention layer mixer'] // 6:,} | per MLP {groups['mlp'] // 24:,}")

print("\nshapes in layer 0 (DeltaNet) and layer 3 (attention):")
for n, p in params.items():
    if re.match(r"model\.layers\.[03]\.", n):
        print(f"  {n:55s} {tuple(p.shape)}")

# compare with the real checkpoint
ckpt = {}
for f in glob.glob(f"{path}/*.safetensors"):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            ckpt[k] = tuple(s.get_slice(k).get_shape())
lm = {k: v for k, v in ckpt.items() if k.startswith("model.language_model.")}
mine = {"model.language_model." + n[len("model."):] if n.startswith("model.") else n: tuple(p.shape)
        for n, p in params.items()}
print(f"\ncheckpoint tensors: {len(ckpt)} total, {len(lm)} language model, "
      f"{sum(1 for k in ckpt if k.startswith('mtp'))} mtp, {sum(1 for k in ckpt if '.visual.' in k)} vision")
print("language-model parameters in checkpoint:", f"{sum(math.prod(v) for v in lm.values()):,}")
print("names only in checkpoint:", sorted(set(lm) - set(mine))[:5])
print("names only in model:", sorted(set(mine) - set(lm))[:5])
print("shape mismatches:", [k for k in set(lm) & set(mine) if lm[k] != mine[k]][:5])
