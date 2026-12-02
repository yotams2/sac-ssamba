#!/bin/bash
#SBATCH --job-name=clean_mono_v2_probe
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,284,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Yotam 2026-12-02 18:45: the six clean-mono probes rerun with the FIXED mono draw (pretrain_probe.draw_subsets: SID / ER
# = the binaural draw, mapped to clean files, asserted): official ssamba_base_{250,300,400} + amba s1-s3, same readouts as
# official_ssamba_probe.sbatch / amba_mono_probe.sbatch (sac_probe_mismatch.py asis + attn1 + eGeMAPS R²). New output
# file; the 17:38 outputs (official_ssamba_mono.jsonl, amba_mono.jsonl) are kept, SID / ER superseded.
# Usage, from the sac-ssamba root: sbatch --nice=100 [--dependency=afterok:<extract>] scripts/diag/clean_mono_v2_probe.sbatch
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "${REPO_ROOT}/env.sh"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) git $(git -C "$REPO_ROOT" rev-parse --short HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo -dirty)"
R=/scratch200/yotams2/sac-ssamba/pretrained/ssamba_official/runs
cd "${REPO_ROOT}/src"
${PYTHON} -u ../scripts/diag/sac_probe_mismatch.py --audio mono --runs amba_s1,amba_s2,amba_s3,ssamba_base_250,ssamba_base_300,ssamba_base_400 \
	--extra ssamba_base_250=$R/ssamba_base_250 ssamba_base_300=$R/ssamba_base_300 ssamba_base_400=$R/ssamba_base_400 \
	--out /scratch200/yotams2/sac-ssamba/exp/_probes/clean_mono_v2.jsonl
echo "$(date) done"
