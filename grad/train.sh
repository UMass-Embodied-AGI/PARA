set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m verl.trainer.main config=grad/config.yaml trainer.n_gpus_per_node=8 "$@"
