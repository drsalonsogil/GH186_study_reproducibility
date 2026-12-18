#!/bin/bash
#SBATCH --job-name=free-PC
#SBATCH --partition=gpu
#SBATCH --nodelist=tryptophane
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --mem=16G
#SBATCH --output=free-PC.%j.out
#SBATCH --error=free-PC.%j.err

set -eo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$ROOT"

MDIN="$ROOT/qmmm.in"
TOP="$ROOT/system.prmtop"
START="$ROOT/start.rst7"

OUT="$ROOT/PeOpgD_QMMM_free-PC.out"
RST="$ROOT/PeOpgD_QMMM_free-PC.rst7"
NC="$ROOT/PeOpgD_QMMM_free-PC.nc"
INFO="$ROOT/PeOpgD_QMMM_free-PC.mdinfo"


# ============================================================
# AMBER 22 + GPU4PySCF
# ============================================================

set +u

source /software/amber22/amber.sh

VENV="${GPU4PYSCF_VENV:-$HOME/venvs/gpu4pyscf-cu12}"
source "$VENV/bin/activate"

set -u

PY="$VENV/bin/python"


# ============================================================
# PLUMED 2.8 + MPI runtime
# ============================================================

PLUMED_ROOT="/software/PLUMED_2.8.0"
PLUMED_LIB="$PLUMED_ROOT/lib"

export PLUMED_KERNEL="$PLUMED_LIB/libplumedKernel.so"

MPI_LIB="$(
    find \
        /usr/lib64 \
        /usr/lib \
        /usr/local/lib64 \
        /usr/local/lib \
        /lib64 \
        /lib \
        /opt \
        /software \
        -name 'libmpi.so.40' \
        -print -quit 2>/dev/null
)"

MPI_LIBDIR="$(dirname "$(readlink -f "$MPI_LIB")")"

export LD_LIBRARY_PATH="$MPI_LIBDIR:$PLUMED_LIB:${LD_LIBRARY_PATH:-}"


# ============================================================
# CUDA
# ============================================================

export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4


# ============================================================
# QM_eMMa
# ============================================================

QMEMMA="/home/santi/PeOpgD/qmmm/QM_eMMa-main"

export PYTHONPATH="$QMEMMA${PYTHONPATH:+:$PYTHONPATH}"

export QM_EMMA_USE_DF=1
export QM_EMMA_DM_PREDICTOR=previous
export QM_EMMA_CONV_TOL=1e-9
export QM_EMMA_GRID_LEVEL=2
export QM_EMMA_MAX_CYCLE=200

export QM_EMMA_SYNC_TIMING=0
export QM_EMMA_CHECKPOINT_STRIDE=100
export QM_EMMA_LIVE_STRIDE=10
export QM_EMMA_BRIDGE_TIMEOUT=900


# ============================================================
# QM_eMMa daemon
# ============================================================

STATE="$ROOT/.qm_emma_free-PC"
mkdir -p "$STATE/bin"

ln -sfn "$QMEMMA/bin/qm_emma" "$STATE/bin/terachem"
export PATH="$STATE/bin:$PATH"

REQ="$STATE/request.fifo"
DONE="$STATE/done.fifo"
RESULT="$STATE/result.fifo"

ERR="$STATE/error.log"
READY="$STATE/ready.json"
METRICS="$STATE/metrics.json"
LIVE="$STATE/live.json"
LOG="$STATE/daemon.log"

rm -f \
    "$REQ" "$DONE" "$RESULT" \
    "$ERR" "$READY" "$METRICS" "$LIVE" "$LOG"

mkfifo "$REQ" "$DONE" "$RESULT"

export QM_EMMA_BRIDGE_REQ_FIFO="$REQ"
export QM_EMMA_BRIDGE_DONE_FIFO="$DONE"
export QM_EMMA_BRIDGE_RESULT_FIFO="$RESULT"
export QM_EMMA_BRIDGE_ERROR_FILE="$ERR"

"$PY" -u -m qm_emma.daemon \
    --request-fifo "$REQ" \
    --done-fifo "$DONE" \
    --result-fifo "$RESULT" \
    --error-file "$ERR" \
    --ready-file "$READY" \
    --metrics "$METRICS" \
    --live "$LIVE" \
    > "$LOG" 2>&1 &

DAEMON_PID=$!

export QM_EMMA_BRIDGE_PID="$DAEMON_PID"

while [[ ! -s "$READY" ]]; do
    sleep 0.1
done


# ============================================================
# Run QM/MM MD
# ============================================================

echo "============================================================"
echo " PeOpgD free-PC QM/MM"
echo " Node: $(hostname)"
echo " GPU:"
nvidia-smi -L
echo " MPI library: $MPI_LIB"
echo "============================================================"

"$AMBERHOME/bin/sander" \
    -O \
    -i "$MDIN" \
    -o "$OUT" \
    -p "$TOP" \
    -c "$START" \
    -r "$RST" \
    -x "$NC" \
    -inf "$INFO"


# ============================================================
# Stop QM_eMMa
# ============================================================

printf '__STOP__\n' > "$REQ" 2>/dev/null || true
wait "$DAEMON_PID" 2>/dev/null || true

rm -f "$REQ" "$DONE" "$RESULT"

echo
echo "============================================================"
echo " free-PC finished"
echo " Restart:    $RST"
echo " Trajectory: $NC"
echo "============================================================"
