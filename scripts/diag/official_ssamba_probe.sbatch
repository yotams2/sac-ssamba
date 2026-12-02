#!/bin/bash
#SBATCH --job-name=official_ssamba_probe
#SBATCH --account=public-users_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --exclude=compute-0-[18,53,58,282,283,291,300,376,419,420]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
# Yotam 2026-12-02 15:00: official pretrained SSAMBA base weights (ssamba_base_{250,300,400}.pth), FROZEN, on the RQ3
# probe subsets (pretrain_probe sets; asis = the standard linear readout, attn1, eGeMAPS cue R²) via sac_probe_mismatch.py,
# with the checkpoints' own official front end (kaldi fbank 128 x 1024, AudioSet norm -4.2677 / 4.5690).
# Usage, from the sac-ssamba root: sbatch --nice=100 scripts/diag/official_ssamba_probe.sbatch <binaural_mid|mono>
set -euo pipefail
AUDIO=$1
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "${REPO_ROOT}/env.sh"
W=/scratch200/yotams2/sac-ssamba/pretrained/ssamba_official; R=$W/runs
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) git $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
cd "${REPO_ROOT}/src"
N=(ssamba_base_250 ssamba_base_300 ssamba_base_400)
if [ ! -f "$R/ssamba_base_400/models/audio_model.final.pth" ]; then
	${PYTHON} -u ../scripts/diag/official_ssamba_prep.py --out "$R" --ckpts $(for n in "${N[@]}"; do echo "$W/$n.pth"; done)
fi
X=(); for n in "${N[@]}"; do X+=("$n=$R/$n"); done
${PYTHON} -u ../scripts/diag/sac_probe_mismatch.py --audio "$AUDIO" --out /scratch200/yotams2/sac-ssamba/exp/_probes/official_ssamba_${AUDIO}.jsonl \
	--runs "$(IFS=,; echo "${N[*]}")" --extra "${X[@]}"
echo "$(date) done"
