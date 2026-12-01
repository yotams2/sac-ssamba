#!/bin/bash
#SBATCH --job-name=sac_probe_mismatch
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "${REPO_ROOT}/env.sh"
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd "${REPO_ROOT}/src"
${PYTHON} -u ../scripts/diag/sac_probe_mismatch.py --out /scratch200/yotams2/sac-ssamba/exp/_probes/sac_probe_mismatch.jsonl --runs sac_eg18_s1,amba_s1,sac_eg18_s2,amba_s2,sac_eg18_s3,amba_s3
echo "$(date) done"
