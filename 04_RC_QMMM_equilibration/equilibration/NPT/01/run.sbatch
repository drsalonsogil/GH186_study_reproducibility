#!/bin/bash
#SBATCH --job-name=PeOpgD_NPT50
#SBATCH --partition=gpu
#SBATCH --nodelist=tryptophane
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=NPT50.%j.out
#SBATCH --error=NPT50.%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

ROOT="$PWD"
STATE="$ROOT/.qm_emma_npt50"
mkdir -p "$STATE/bin"


# =====================================================================
# Amber + GPU4PySCF environment
# =====================================================================

set +u
source /software/amber22/amber.sh

VENV="${GPU4PYSCF_VENV:-$HOME/venvs/gpu4pyscf-cu12}"
source "$VENV/bin/activate"

set -u


# =====================================================================
# Runtime library helpers
# =====================================================================

find_runtime_lib() {
    local libname="$1"
    local hit=""

    if command -v ldconfig >/dev/null 2>&1; then
        hit="$(ldconfig -p 2>/dev/null | \
            awk -v x="$libname" '$1==x {print $NF; exit}')"
    fi

    if [[ -z "$hit" || ! -e "$hit" ]]; then
        hit="$(find \
            /usr/lib64 /usr/lib \
            /usr/local/lib64 /usr/local/lib \
            /lib64 /lib \
            /opt /software \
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


# =====================================================================
# PLUMED
# =====================================================================

PLUMED_ROOT="/software/PLUMED-2.9.0-libtorch/plumed-2.9.0"
PLUMED_LIB="$PLUMED_ROOT/src/lib"

export PLUMED_KERNEL="$PLUMED_LIB/libplumedKernel.so"

[[ -f "$PLUMED_KERNEL" ]] || {
    echo "ERROR: PLUMED kernel not found: $PLUMED_KERNEL"
    exit 10
}


for LIB in \
    libmpi.so.40 \
    libfftw3.so.3 \
    liblapack.so.3 \
    libblas.so.3
do
    HIT="$(find_runtime_lib "$LIB")"

    [[ -n "$HIT" && -e "$HIT" ]] || {
        echo "ERROR: could not find $LIB"
        exit 11
    }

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


# =====================================================================
# CUDA / CPU threads
# =====================================================================

export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4


PY="$VENV/bin/python"


# =====================================================================
# Input files
# =====================================================================

TOP="$ROOT/system.prmtop"
START="$ROOT/PeOpgD_min04_TIP3P_oct10_v2.rst7"
MDIN="$ROOT/qmmm.in"
PLUMED_INPUT="$ROOT/plumed.dat"

QMEMMA="/home/santi/PeOpgD/qmmm/QM_eMMa-main"


for f in \
    "$TOP" \
    "$START" \
    "$MDIN" \
    "$PLUMED_INPUT" \
    "$QMEMMA/bin/qm_emma" \
    "$QMEMMA/qm_emma/daemon.py"
do
    [[ -e "$f" ]] || {
        echo "ERROR: missing $f"
        exit 20
    }
done


# =====================================================================
# QM_eMMa setup
# =====================================================================

export PYTHONPATH="$QMEMMA${PYTHONPATH:+:$PYTHONPATH}"

chmod +x "$QMEMMA/bin/qm_emma"

ln -sfn "$QMEMMA/bin/qm_emma" "$STATE/bin/terachem"

export PATH="$STATE/bin:$PATH"


# GPU4PySCF / QM_eMMa settings
export QM_EMMA_USE_DF=1
export QM_EMMA_DM_PREDICTOR=previous

export QM_EMMA_CONV_TOL=1e-9
export QM_EMMA_GRID_LEVEL=2
export QM_EMMA_MAX_CYCLE=100

export QM_EMMA_SYNC_TIMING=0
export QM_EMMA_CHECKPOINT_STRIDE=100
export QM_EMMA_LIVE_STRIDE=10
export QM_EMMA_BRIDGE_TIMEOUT=900


echo "=========================================================================="
echo " PeOpgD | QM/MM NPT equilibration | 50 ps"
echo "=========================================================================="
echo "Node              : $(hostname)"
echo "Working directory : $ROOT"
echo "QM_eMMa            : $QMEMMA"
echo "Start              : $START"
echo
echo "Duration           : 50000 steps x 1 fs = 50 ps"
echo "Trajectory         : ntwx=100 -> 10 frames/ps"
echo "Restart            : ntwr=1000 -> every 1 ps"
echo
echo "Ensemble           : NPT"
echo "Temperature        : 300 K"
echo "Pressure           : 1 atm"
echo "taup               : 2 ps"
echo
echo "QM                 : charge 0, singlet"
echo "Method             : PBE/def2-SVP"
echo "Density fitting    : ON"
echo "SCF guess          : previous density"
echo "Electronic embed.  : qmmm_int=1"
echo
echo "Sugar 520 QM frag. : C3,H3,O3,H3O,C4,H4,O4,H4O"
echo "PLUMED             : diagnostics only -- NO restraints"
echo "=========================================================================="

nvidia-smi -L || true


# =====================================================================
# QM_eMMa FIFOs
# =====================================================================

REQ="$STATE/request.fifo"
DONE="$STATE/done.fifo"
RESULT="$STATE/result.fifo"

ERR="$STATE/error.log"
READY="$STATE/ready.json"
METRICS="$STATE/metrics.json"
LIVE="$STATE/live.json"
LOG="$STATE/daemon.log"


rm -f \
    "$REQ" \
    "$DONE" \
    "$RESULT" \
    "$ERR" \
    "$READY" \
    "$METRICS" \
    "$LIVE" \
    "$LOG"


mkfifo "$REQ" "$DONE" "$RESULT"


export QM_EMMA_BRIDGE_REQ_FIFO="$REQ"
export QM_EMMA_BRIDGE_DONE_FIFO="$DONE"
export QM_EMMA_BRIDGE_RESULT_FIFO="$RESULT"
export QM_EMMA_BRIDGE_ERROR_FILE="$ERR"


DAEMON_PID=""


cleanup() {
    set +e

    if [[ -n "${DAEMON_PID:-}" ]] && \
       kill -0 "$DAEMON_PID" 2>/dev/null
    then
        printf '__STOP__\n' > "$REQ" 2>/dev/null || true
        wait "$DAEMON_PID" 2>/dev/null || true
    fi

    rm -f "$REQ" "$DONE" "$RESULT"
}


trap cleanup EXIT


# =====================================================================
# Start persistent QM_eMMa daemon
# =====================================================================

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


# Wait up to ~300 s for daemon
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


echo
echo "QM_eMMa daemon READY"
cat "$READY" || true
echo


# =====================================================================
# Output files
# =====================================================================

OUT="$ROOT/PeOpgD_QMMM_NPT50.out"
RST="$ROOT/PeOpgD_QMMM_NPT50.rst7"
NC="$ROOT/PeOpgD_QMMM_NPT50.nc"
INFO="$ROOT/PeOpgD_QMMM_NPT50.mdinfo"


# =====================================================================
# Run Amber QM/MM
# =====================================================================

echo "Starting sander..."
echo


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


# =====================================================================
# Shut down daemon cleanly
# =====================================================================

cleanup

DAEMON_PID=""
trap - EXIT


# =====================================================================
# Error handling
# =====================================================================

if [[ "$RC" -ne 0 ]]; then

    echo
    echo "ERROR: sander exited with rc=$RC"

    echo
    echo "Last 200 lines of Amber output:"
    tail -200 "$OUT" || true

    if [[ -f "$ERR" ]]; then
        echo
        echo "QM_eMMa error log:"
        cat "$ERR"
    fi

    if [[ -f "$LOG" ]]; then
        echo
        echo "Last 100 lines of QM_eMMa daemon log:"
        tail -100 "$LOG"
    fi

    exit "$RC"
fi


# =====================================================================
# Success
# =====================================================================

echo
echo "=========================================================================="
echo "Completed successfully"
echo "=========================================================================="
echo "Amber output       : $OUT"
echo "Restart            : $RST"
echo "Trajectory         : $NC"
echo "MD info            : $INFO"
echo
echo "Catalytic geometry : $ROOT/COLVAR_CATALYTIC"
echo "Proton relay       : $ROOT/COLVAR_RELAY"
echo "Critical H-bonds   : $ROOT/COLVAR_CRITICAL"
echo "Alternative state  : $ROOT/COLVAR_ALTERNATIVE"
echo "Local geometry     : $ROOT/COLVAR_LOCAL"
echo
echo "QM_eMMa metrics    : $METRICS"
echo "QM_eMMa log        : $LOG"
echo "=========================================================================="
