#!/bin/bash
#SBATCH --job-name=mono_draw_check
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Yotam 2026-12-02 18:45: check the mono-probe SID / ER fix (old vs new draws, mono == binaural ids). CPU only.
# Usage, from the sac-ssamba root: sbatch scripts/diag/mono_draw_check.sbatch <old pretrain_probe.py>
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "${REPO_ROOT}/env.sh"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
${PYTHON} -u "${REPO_ROOT}/scripts/diag/mono_draw_check.py" "$1"
echo "$(date) done"
