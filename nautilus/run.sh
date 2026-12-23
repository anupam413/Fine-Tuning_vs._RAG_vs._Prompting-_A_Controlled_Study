#!/usr/bin/env bash
# The whole study as a Nautilus (NRP) GPU job: sweep -> study -> ablations -> drift with configs/gpu.yaml. Results,
# adapters and the MLflow database stay on the shared volume and come back with fetch. Settings: nautilus/nrp.sh.
#
#   export NRP_NAMESPACE=<your namespace>
#   ./nautilus/run.sh submit                                   # all four stages
#   STAGES="study drift" SWEEP=<earlier>-sweep ./nautilus/run.sh submit    # reuse a sweep already on the volume
#   CONFIG=configs/other.yaml / TORCH_INDEX_URL=<torch wheel index> ./nautilus/run.sh submit
#   ./nautilus/run.sh logs [RUN_ID]                            # follow the newest (or the named) run
#   ./nautilus/run.sh status
#   ./nautilus/run.sh gpus                                     # free GPUs this job could get right now
#   ./nautilus/run.sh fetch               # results/, adapters/, mlflow.db into this repo; logs into nautilus/logs/
#   ./nautilus/run.sh stop RUN_ID
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${1:-}" = submit ] && [ "$#" -gt 1 ]; then
  echo "error: submit takes no arguments here; choose with STAGES, SWEEP, CONFIG (see the top of this file)" >&2
  exit 2
fi

APP=ftstudy                       # Job label and results folder (state/ftstudy/ on the volume)
MAIN=study                        # the Job's main container
TEMPLATE=nautilus/study-job.yaml
CODE=("code.tgz:.")               # what the run's ConfigMap carries, key:directory
EXTRA_EXCLUDES=(--exclude=./data --exclude=./mlartifacts)   # generated locally; the job has its own on the volume
FORWARD=(STAGES SWEEP CONFIG TORCH_INDEX_URL)               # environment variables passed on to the job
SIDECARS=0
GPU_MIN_COMPUTE=8                 # what the job needs from a GPU: bfloat16 training needs Ampere or newer
GPU_MIN_GB=19                     # LoRA on the 1.5B model peaked near 16 GiB (A10, 2026-12-22): 16 GB cards are too small

source nautilus/nrp.sh
nrp_main "$@"
