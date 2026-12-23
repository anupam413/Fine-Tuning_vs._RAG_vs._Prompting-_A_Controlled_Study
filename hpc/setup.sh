#!/usr/bin/env bash
# One-time setup on a LOGIN node (it has internet; compute nodes often do not): venv with ftstudy and the
# training extras, and the base model of configs/gpu.yaml in the Hugging Face cache on scratch.
#   bash hpc/setup.sh
# PyPI's Linux torch wheels bundle a recent CUDA. If the cluster's driver is older (torch then reports no GPU),
# install a wheel for an older CUDA first, e.g.:  TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 bash hpc/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source hpc/common.sh

ensure_venv
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then pip install --quiet torch --index-url "$TORCH_INDEX_URL"; fi
pip install --quiet -e ".[train,tracking]"

model=$(python -c 'import yaml; print(yaml.safe_load(open("configs/gpu.yaml"))["model"]["name"])')
echo "downloading $model to $HF_HOME"
python -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$model"
python -c 'import torch, transformers, peft; print("torch", torch.__version__, "CUDA build", torch.version.cuda,
"| transformers", transformers.__version__, "| peft", peft.__version__)'
echo "ready: sbatch hpc/study.sbatch"
