#!/bin/bash
#SBATCH --job-name=spec_attn_probe
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
# One-query attention probe on frozen spectral encoders (RQ3, 2026-12-01). From the sac-ssamba root:
#   sbatch --nice=100 scripts/diag/spec_attn_probe.sbatch <out.jsonl> <kind:path> ...
set -euo pipefail
OUT=$1; shift
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "${REPO_ROOT}/env.sh"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "${REPO_ROOT}/src"
${PYTHON} -u ../scripts/diag/spec_attn_probe.py --out "$OUT" --models "$@"
echo "$(date) done"
