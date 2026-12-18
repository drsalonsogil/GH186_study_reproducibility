#!/bin/bash
#SBATCH --job-name=PeOpgD_AIM_ALL
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=aim_all.%A_%a.out
#SBATCH --error=aim_all.%A_%a.err
set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${GPU4PYSCF_VENV:-$HOME/venvs/gpu4pyscf-cu12}/bin/activate"
unset PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export AIM_ROOT="$PWD/aim_selected" AIM_TAG=medium GRID_OPTION=2
export MANIFEST="$(realpath "${AIM_PENDING:?Specify AIM_PENDING manifest}")"
test -x "${MULTIWFN_EXE:?Set MULTIWFN_EXE}"
export Multiwfnpath="${Multiwfnpath:-$(dirname "$MULTIWFN_EXE")}"
GROUP=${AIM_GROUP:-5}
[[ "$GROUP" =~ ^[1-9][0-9]*$ ]]
mapfile -t FRAMES < "$MANIFEST"
(( ${#FRAMES[@]} > 0 ))
FIRST=$(( (SLURM_ARRAY_TASK_ID-1)*GROUP+1 ))
LAST=$(( FIRST+GROUP-1 ))
(( FIRST<=${#FRAMES[@]} ))
if (( LAST>${#FRAMES[@]} )); then LAST=${#FRAMES[@]}; fi
fails=0
for ((i=FIRST;i<=LAST;i++)); do
    frame=${FRAMES[i-1]}
    [[ "$frame" =~ ^[0-9]{2}_[0-9]{3,}$ ]]
    mkdir -p "$AIM_ROOT/$frame"
    if (
        flock -n 9 || exit 3
        python -u pbmetad_finish.py aim-export "$frame" || exit 4
        # The installed pilot runner reads a single entry by its manifest index.
        SLURM_ARRAY_TASK_ID="$i" bash run_multiwfn_aim.sbatch
    ) 9>"$AIM_ROOT/$frame/.aim_batch.lock"; then
        echo "PASS/EXISTING $frame"
    else
        echo "FAILED $frame" >&2
        fails=$((fails+1))
    fi
done
echo "$fails failed frame(s)"
(( fails == 0 ))
