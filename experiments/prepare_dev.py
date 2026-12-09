"""Make a development set from the MATH *training* split, so that nothing is tuned on MATH-500."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "starter"))
from score import last_boxed  # noqa: E402

from datasets import get_dataset_config_names, load_dataset  # noqa: E402

REPO, PER_SUBJECT = "EleutherAI/hendrycks_math", 15

rows = []
for subject in sorted(get_dataset_config_names(REPO)):
    items = [(i, x) for i, x in enumerate(load_dataset(REPO, subject, split="train")) if last_boxed(x["solution"])]
    for i, x in random.Random(0).sample(items, PER_SUBJECT):
        rows.append({"id": f"train/{subject}/{i}", "problem": x["problem"], "answer": last_boxed(x["solution"]),
                     "subject": subject, "level": int(x["level"].split()[-1]) if x["level"][-1].isdigit() else 0})
Path("data").mkdir(exist_ok=True)
with open("data/dev.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "problems written to data/dev.jsonl")
