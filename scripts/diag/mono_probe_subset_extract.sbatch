#!/bin/bash
#SBATCH --job-name=mono_subset_extract
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-351
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Yotam 2026-12-02 15:15 (option 1): restage ONLY the clean-mono probe-subset files (~6.5k) from the moshe archives into
# $SAC_DATA_ROOT/mono (same layout as extract_mono_downstream.sbatch; its .done_* markers are NOT set: partial copy).
set -euo pipefail
REPO_ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "${REPO_ROOT}/env.sh"
SRC=/moshe-data/blaufer-data/yotams2/data; M=${SAC_DATA_ROOT}/mono; L=$M/.probe_subset
echo "$(date) $(hostname) job ${SLURM_JOB_ID:-local}"; ls "$SRC" >/dev/null
"${PYTHON}" -u "${REPO_ROOT}/scripts/diag/mono_probe_subset_paths.py" "$L"
mkdir -p "$M/speech_commands_v0.02"
tar -xzf "$SRC/speech_commands_v0.02.tar.gz" -C "$M/speech_commands_v0.02" -T "$L/members_speechcommands.txt"; echo "sc2 done $(date)"
tar -xf "$SRC/IEMOCAP.tar" -C "$M" -T "$L/members_iemocap.txt"; echo "iemocap done $(date)"
tar -xzf "$SRC/voxceleb1.tar.gz" -C "$M" -T "$L/members_voxceleb1.txt"; echo "voxceleb1 done $(date)"
n=0; for k in speechcommands iemocap voxceleb1; do d=$M; [ $k = speechcommands ] && d=$M/speech_commands_v0.02
	while read -r m; do [ -f "$d/$m" ] || { echo "MISSING $d/$m"; n=$((n+1)); }; done < "$L/members_$k.txt"; done
[ $n -eq 0 ] || { echo "$n files missing"; exit 1; }
du -sh "$M"; touch "$L/.done"; echo "$(date) done"
