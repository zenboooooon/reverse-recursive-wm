#!/bin/bash
#SBATCH --output=runs/solo196_width512/slurm-%x-%j.log
#SBATCH --open-mode=append
#SBATCH --time=1-00:00:00

set -euo pipefail
seed=${1:?Pass one of the six training seeds}
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
mkdir -p runs/solo196_width512
python_bin="$PWD/.venv/bin/python"
printf 'job=%s node=%s partition=%s seed=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$SLURM_JOB_PARTITION" "$seed"
"$python_bin" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(), flush=True)'
"$python_bin" -u run_196x512.py train --device cuda --seed "$seed"
"$python_bin" -u run_196x512.py validate --device cuda --seed "$seed"
