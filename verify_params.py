"""Check the parameter counts and tensor shapes in the architecture section against the real model.

    python verify_params.py                      # downloads only config.json from the Hub
    python verify_params.py path/to/config_dir   # or a local directory containing config.json

The model is built on the "meta" device, so no weights are loaded and no GPU or memory is needed.
The script does not depend on attribute names that differ between transformers versions: layer types come from
config.json, and the parts of a layer are recognised by their class (norm / MLP / token mixer).
"""
import sys

import torch
import transformers
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

src = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-0.8B"
cfg = AutoConfig.from_pretrained(src).text_config

with torch.device("meta"):
    model = Qwen3_5ForCausalLM(cfg)

print(f"transformers {transformers.__version__}")


def count(module):
    return sum(p.numel() for p in module.parameters())


def parts(layer):
    """Split a decoder layer into its token mixer, MLP and norms by class name."""
    d = {"mixer": None, "mlp": None, "norms": []}
    for name, m in layer.named_children():
        cls = type(m).__name__
        print(f"    child {name!r:28s} {cls}") if parts.verbose else None
        if "Norm" in cls:
            d["norms"].append(m)
        elif "MLP" in cls:
            d["mlp"] = m
        else:
            d["mixer"] = m
    return d


parts.verbose = False

# parameters() lists a shared (tied) tensor only once
total = count(model)
tied = model.lm_head.weight is model.model.embed_tokens.weight
print(f"tied embedding/head: {tied}")
print(f"total parameters:    {total:,}")

types = list(cfg.layer_types)
print("layer types:", "".join("A" if t == "full_attention" else "G" for t in types))
layers = model.model.layers
i_gdn, i_att = types.index("linear_attention"), types.index("full_attention")
gdn, att = layers[i_gdn], layers[i_att]

for title, layer, idx in [("Gated DeltaNet", gdn, i_gdn), ("Attention", att, i_att)]:
    print(f"\n{title} block (layer index {idx}): children")
    parts.verbose = True
    parts(layer)
    parts.verbose = False
    print(f"{title} block, parameter shapes:")
    for name, p in layer.named_parameters():
        print(f"  {name:36s} {tuple(p.shape)}  {p.numel():,}")

pg, pa = parts(gdn), parts(att)
got = {
    "embedding": count(model.model.embed_tokens),
    "GDN mixer": count(pg["mixer"]),
    "ATT mixer": count(pa["mixer"]),
    "MLP": count(pg["mlp"]),
    "block norms": sum(count(n) for n in pg["norms"]),
    "final norm": count(model.model.norm),
    "GDN block": count(gdn),
    "ATT block": count(att),
    "total": total,
}
expected = {
    "embedding": 254_279_680,
    "GDN mixer": 10_543_264,
    "ATT mixer": 7_340_544,
    "MLP": 11_010_048,
    "block norms": 2_048,
    "final norm": 1_024,
    "GDN block": 21_555_360,
    "ATT block": 18_352_640,
    "total": 752_393_024,
}
# also check the whole stack from the layer types
n_g, n_a = types.count("linear_attention"), types.count("full_attention")
assert total == count(model.model.embed_tokens) + n_g * got["GDN block"] + n_a * got["ATT block"] + got["final norm"]

print("\ncomponent        computed       expected   ok")
for k in expected:
    print(f"{k:12s} {got[k]:>12,} {expected[k]:>14,}   {got[k] == expected[k]}")
assert got == expected, "mismatch between the report and the model"
print("\nAll counts match the report.")