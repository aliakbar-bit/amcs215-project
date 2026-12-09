"""Print "<cue> <budget>" of the configuration with the highest accuracy on the development set."""
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "starter"))
from score import accuracy_per_problem, read_jsonl  # noqa: E402

best = max(sorted(Path(sys.argv[1]).glob("*.jsonl")),
           key=lambda f: mean(accuracy_per_problem(read_jsonl(f)).values()))
print(*best.stem.split("_"))
