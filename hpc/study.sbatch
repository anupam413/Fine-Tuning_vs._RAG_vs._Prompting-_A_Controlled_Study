#!/usr/bin/env bash
# The whole study on one GPU with configs/gpu.yaml: LoRA sweep -> study with the best LoRA settings ->
# ablations from those settings -> drift-monitoring simulation of the served arm. MLflow logs to mlflow.db.
#   sbatch hpc/study.sbatch
#   STAGES="study drift" SWEEP=hpc-123-sweep sbatch hpc/study.sbatch    # reuse an earlier sweep
# Partition, account and GPU type: pass them to sbatch or set SBATCH_* (see hpc/common.sh).
#SBATCH --job-name=ftstudy
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=hpc/logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source hpc/common.sh
activate_venv
mkdir -p hpc/logs
export HF_HUB_OFFLINE=1  # the model was cached by hpc/setup.sh; compute nodes may have no internet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less fragmentation between training and generation
gpu_report

CONFIG="${CONFIG:-configs/gpu.yaml}"
python - "$CONFIG" <<'PY'
import sys, torch, yaml
dtype = yaml.safe_load(open(sys.argv[1]))["model"]["dtype"]
if not torch.cuda.is_available():
    sys.exit(f"torch {torch.__version__} (CUDA build {torch.version.cuda}) sees no GPU: driver too old for this wheel? "
             "Reinstall torch with TORCH_INDEX_URL (see hpc/setup.sh).")
if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
    sys.exit(f"{torch.cuda.get_device_name()} has no bfloat16 (e.g. V100, T4): set model.dtype: float32 in {sys.argv[1]}")
print("GPU", torch.cuda.get_device_name(), "| torch", torch.__version__, "| dtype", dtype)
PY

tag="hpc-${SLURM_JOB_ID:-local}"
SWEEP="${SWEEP:-$tag-sweep}"
for stage in ${STAGES:-sweep study ablate drift}; do
  echo "== $stage"
  case "$stage" in
    sweep)  ftstudy sweep -c "$CONFIG" --run-id "$SWEEP" ;;
    study)  ftstudy study -c "$CONFIG" --lora-from "$SWEEP" --run-id "$tag-study" ;;
    ablate) ftstudy ablate -c "$CONFIG" --lora-from "$SWEEP" --run-id "$tag-ablate" ;;
    drift)  ftstudy drift -c "$CONFIG" --lora-from "$SWEEP" --run-id "$tag-drift" ;;
    *) die "unknown stage $stage (sweep, study, ablate, drift)" ;;
  esac
done
echo "reports: results/$tag-*/report.md   MLflow: mlflow ui --backend-store-uri sqlite:///mlflow.db"
