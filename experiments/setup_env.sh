set -euo pipefail
ROOT=/ibex/user/$USER/amcs215
source $HOME/miniconda3/etc/profile.d/conda.sh
export CONDA_PKGS_DIRS=$ROOT/conda_pkgs PIP_CACHE_DIR=$ROOT/pip_cache HF_HOME=$ROOT/hf XDG_CACHE_HOME=$ROOT/cache PYTHONNOUSERSITE=1
conda create -y -p $ROOT/env python=3.12
conda activate $ROOT/env
pip install -r $ROOT/requirements.txt
python experiments/prepare_dev.py
python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('Qwen/Qwen3.5-0.8B'))"
echo SETUP_DONE
