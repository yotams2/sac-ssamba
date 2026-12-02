#!/bin/bash
#SBATCH --job-name=sid_room_check
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Yotam 2026-12-02 17:45: SID room/speaker confound + clean-mono duplicate check (CPU only, diagnostic).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "${REPO_ROOT}/env.sh"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local}"
${PYTHON} -u "${REPO_ROOT}/scripts/diag/sid_room_check.py"
echo "$(date) done"
