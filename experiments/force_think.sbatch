#!/bin/bash
#SBATCH --job-name=amcs215-force
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail
ROOT=/ibex/user/$USER/amcs215
cd "$ROOT"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$ROOT/env"
export PYTHONNOUSERSITE=1 HF_HOME="$ROOT/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$ROOT/cache"
nvidia-smi

echo "== smoke test"
python experiments/force_think.py --source baseline/math500.jsonl.gz --limit 4 --budgets 2048 \
    --cues plain boxed --outdir runs/smoke

echo "== baseline on the development set"
python starter/generate.py --data data/dev.jsonl --out runs/dev_baseline/dev.jsonl

echo "== forced thinking budgets on the development set"
python experiments/force_think.py --source runs/dev_baseline/dev.jsonl --budgets 1024 2048 4096 8192 12288 15000 \
    --cues plain boxed --outdir runs/dev_force

read -r CUE BUDGET <<< "$(python experiments/select_config.py runs/dev_force)"
echo "== selected on dev: cue=$CUE budget=$BUDGET; evaluating once on MATH-500"
python experiments/force_think.py --source baseline/math500.jsonl.gz --budgets "$BUDGET" --cues "$CUE" \
    --outdir runs/test_force
