#!/bin/bash
#SBATCH --job-name=amba_mono_probe
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Yotam 2026-12-02 16:15: our mono amba s1-s3 on CLEAN MONO, same protocol / readouts as the official-weights table
# (official_ssamba_probe.sbatch mono: sac_probe_mismatch.py asis + attn1 + eGeMAPS R², restaged probe subsets).
# Their binaural-mid rows are in exp/_probes/sac_probe_mismatch.jsonl. Usage, from the sac-ssamba root:
#   sbatch --nice=100 scripts/diag/amba_mono_probe.sbatch
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "${REPO_ROOT}/env.sh"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) git $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
cd "${REPO_ROOT}/src"
${PYTHON} -u ../scripts/diag/sac_probe_mismatch.py --audio mono --runs amba_s1,amba_s2,amba_s3 \
	--out /scratch200/yotams2/sac-ssamba/exp/_probes/amba_mono.jsonl
echo "$(date) done"
