#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
flock -s "$experiment_dir/results_extended_cpu.lock" true
CUDA_VISIBLE_DEVICES='' python -u "$experiment_dir/expand.py" --phase rqvae
CUDA_VISIBLE_DEVICES="${BETA_GPU_INDEX:-2}" python -u "$experiment_dir/expand.py" --phase gpu
