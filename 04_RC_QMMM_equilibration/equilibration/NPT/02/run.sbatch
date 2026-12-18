#!/bin/bash
#SBATCH --job-name=PeOpgD_NPT02
#SBATCH --partition=gpu
#SBATCH --nodelist=tryptophane
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=NPT02.%j.out
#SBATCH --error=NPT02.%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

ROOT="$PWD"
STATE="$ROOT/.qm_emma_npt02"
mkdir -p "$STATE/bin"

set +u
source /software/amber22/amber.sh
VENV="${GPU4PYSCF_VENV:-$HOME/venvs/gpu4pyscf-cu12}"
source "$VENV/bin/activate"
set -u

find_runtime_lib() {
    local libname="$1"
    local hit=""
    if command -v ldconfig >/dev/null 2>&1; then
        hit="$(ldconfig -p 2>/dev/null | awk -v x="$libname" '$1==x {print $NF; exit}')"
    fi
    if [[ -z "$hit" || ! -e "$hit" ]]; then
        hit="$(find /usr/lib64 /usr/lib /usr/local/lib64 /usr/local/lib /lib64 /lib /opt /software \
            -name "$libname" -print -quit 2>/dev/null || true)"
    fi
    printf '%s' "$hit"
}

add_libdir() {
    local libpath="$1"
    local d
    d="$(dirname "$(readlink -f "$libpath")")"
    case ":${LD_LIBRARY_PATH:-}:" in
        *":$d:"*) ;;
        *) LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
}

PLUMED_ROOT="/software/PLUMED-2.9.0-libtorch/plumed-2.9.0"
PLUMED_LIB="$PLUMED_ROOT/src/lib"
export PLUMED_KERNEL="$PLUMED_LIB/libplumedKernel.so"

[[ -f "$PLUMED_KERNEL" ]] || { echo "ERROR: PLUMED kernel not found"; exit 10; }

for LIB in libmpi.so.40 libfftw3.so.3 liblapack.so.3 libblas.so.3; do
    HIT="$(find_runtime_lib "$LIB")"
    [[ -n "$HIT" && -e "$HIT" ]] || { echo "ERROR: could not find $LIB"; exit 11; }
    add_libdir "$HIT"
    echo "$LIB -> $HIT"
done

export LD_LIBRARY_PATH
export PATH="$PLUMED_LIB:$PATH"
export LD_LIBRARY_PATH="$PLUMED_LIB:$LD_LIBRARY_PATH"

if ldd "$PLUMED_KERNEL" | grep -q "not found"; then
    echo "ERROR: unresolved PLUMED libraries:"
    ldd "$PLUMED_KERNEL" | grep "not found"
    exit 12
fi

export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

PY="$VENV/bin/python"

TOP="$ROOT/system.prmtop"
START="$ROOT/start.rst7"
MDIN="$ROOT/qmmm.in"
PLUMED_INPUT="$ROOT/plumed.dat"

QMEMMA="/home/santi/PeOpgD/qmmm/QM_eMMa-main"

for f in "$TOP" "$START" "$MDIN" "$PLUMED_INPUT" \
         "$QMEMMA/bin/qm_emma" "$QMEMMA/qm_emma/daemon.py"; do
    [[ -e "$f" ]] || { echo "ERROR: missing $f"; exit 20; }
done

export PYTHONPATH="$QMEMMA${PYTHONPATH:+:$PYTHONPATH}"
chmod +x "$QMEMMA/bin/qm_emma"
ln -sfn "$QMEMMA/bin/qm_emma" "$STATE/bin/terachem"
export PATH="$STATE/bin:$PATH"

export QM_EMMA_USE_DF=1
export QM_EMMA_DM_PREDICTOR=previous
export QM_EMMA_CONV_TOL=1e-9
export QM_EMMA_GRID_LEVEL=2
export QM_EMMA_MAX_CYCLE=200
export QM_EMMA_SYNC_TIMING=0
export QM_EMMA_CHECKPOINT_STRIDE=100
export QM_EMMA_LIVE_STRIDE=10
export QM_EMMA_BRIDGE_TIMEOUT=900

echo "============================================================================"
echo " PeOpgD | QM/MM NPT continuation | segment 02"
echo "============================================================================"
echo "Node              : $(hostname)"
echo "Working directory : $ROOT"
echo "Start              : $START"
echo "Duration           : 10000 steps x 1 fs = 10 ps"
echo "Temperature        : 300 K"
echo "Pressure           : 1 atm"
echo "QM                 : PBE/def2-SVP, DF, qmmm_int=1, qmcut=12 A"
echo "SCF                : conv_tol=1e-9, max_cycle=200"
echo "============================================================================"

nvidia-smi -L || true

REQ="$STATE/request.fifo"
DONE="$STATE/done.fifo"
RESULT="$STATE/result.fifo"
ERR="$STATE/error.log"
READY="$STATE/ready.json"
METRICS="$STATE/metrics.json"
LIVE="$STATE/live.json"
LOG="$STATE/daemon.log"

rm -f "$REQ" "$DONE" "$RESULT" "$ERR" "$READY" "$METRICS" "$LIVE" "$LOG"
mkfifo "$REQ" "$DONE" "$RESULT"

export QM_EMMA_BRIDGE_REQ_FIFO="$REQ"
export QM_EMMA_BRIDGE_DONE_FIFO="$DONE"
export QM_EMMA_BRIDGE_RESULT_FIFO="$RESULT"
export QM_EMMA_BRIDGE_ERROR_FILE="$ERR"

DAEMON_PID=""

cleanup() {
    set +e
    if [[ -n "${DAEMON_PID:-}" ]] && kill -0 "$DAEMON_PID" 2>/dev/null; then
        printf '__STOP__\n' > "$REQ" 2>/dev/null || true
        wait "$DAEMON_PID" 2>/dev/null || true
    fi
    rm -f "$REQ" "$DONE" "$RESULT"
}

trap cleanup EXIT

"$PY" -u -m qm_emma.daemon \
    --request-fifo "$REQ" \
    --done-fifo "$DONE" \
    --result-fifo "$RESULT" \
    --error-file "$ERR" \
    --ready-file "$READY" \
    --metrics "$METRICS" \
    --live "$LIVE" > "$LOG" 2>&1 &

DAEMON_PID=$!
export QM_EMMA_BRIDGE_PID="$DAEMON_PID"

for _ in $(seq 1 3000); do
    [[ -s "$READY" ]] && break
    kill -0 "$DAEMON_PID" 2>/dev/null || {
        echo "ERROR: QM_eMMa daemon died before ready"
        cat "$LOG"
        exit 30
    }
    sleep 0.1
done

[[ -s "$READY" ]] || {
    echo "ERROR: QM_eMMa daemon not ready"
    cat "$LOG"
    exit 31
}

OUT="PeOpgD_QMMM_NPT02.out"
RST="PeOpgD_QMMM_NPT02.rst7"
NC="PeOpgD_QMMM_NPT02.nc"
INFO="PeOpgD_QMMM_NPT02.mdinfo"

set +e
"$AMBERHOME/bin/sander" -O \
    -i "$MDIN" \
    -o "$OUT" \
    -p "$TOP" \
    -c "$START" \
    -r "$RST" \
    -x "$NC" \
    -inf "$INFO"
RC=$?
set -e

cleanup
DAEMON_PID=""
trap - EXIT

if [[ "$RC" -ne 0 ]]; then
    echo "ERROR: sander exited with rc=$RC"
    tail -200 "$OUT" || true
    [[ -f "$ERR" ]] && cat "$ERR"
    exit "$RC"
fi

echo "Completed successfully."
echo "Restart    : $ROOT/$RST"
echo "Trajectory : $ROOT/$NC"
