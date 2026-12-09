# Reproducing the results

All commands are run from the project root.

## 1. Baseline loop analysis (no GPU; needs matplotlib)

```bash
python analysis/analyze_baseline.py
```

Writes `analysis/out/results.md` and `analysis/out/loops.png`.

## 2. Forced end of thinking (Ibex, one A100)

Put the project in `/ibex/user/$USER/amcs215` (the scripts assume this path and `~/miniconda3`).
Run the setup once on a login node. It creates the environment, builds the dev set and downloads the model.

```bash
bash experiments/setup_env.sh
```

```bash
sbatch experiments/force_think.sbatch
```

The job runs a smoke test, the dev baseline, 6 budgets x 2 cues on dev, picks the best dev setting
(`select_config.py`) and evaluates only that one on MATH-500.

## 3. Recompute the metrics from saved runs

```bash
python starter/score.py runs/test_force/boxed_15000.jsonl --baseline baseline/math500.jsonl.gz
```

```bash
python starter/score.py runs/dev_force/*.jsonl --baseline runs/dev_baseline/dev.jsonl
```

## 4. Check the parameter counts (Ibex environment; builds the model on the meta device)

```bash
python experiments/check_params.py
```

Prints 752,393,024 parameters and compares every tensor name and shape with the downloaded checkpoint.

## Results (job 57350025, 2026-12-06, seed 0)

| MATH-500, k = 2 | baseline | forced (boxed cue, B = 15,000) |
|---|---|---|
| accuracy | 9.1% ± 1.1 | 48.4% ± 2.0 |
| hit a length limit | 90.7% | 50.6% |
| mean generated tokens | 15,722 | 15,071 |

Paired difference: +39.3 ± 1.9 points over 500 problems.

## Notes for the write-up

- The method continues from the first B tokens of the saved baseline text; thinking is not regenerated.
- After `</think>` at most 1,024 new tokens are generated, with the baseline sampling settings.
- For forced samples, "hit a length limit" means the answer after `</think>` reached that limit.
- Of 910 forced samples, 503 hit the limit, 112 wrote more than one box (the grader takes the last) and
  2 had no gradable box.
- The dev optimum is at the largest budget tried; 12,288 is practically tied (38.6% vs 39.0%).
- Package versions used: torch 2.10.0, transformers 5.8.0, vllm 0.19.1, math-verify 0.8.0, datasets 5.2.0.
- Reruns may differ slightly with GPU and numerical precision.
