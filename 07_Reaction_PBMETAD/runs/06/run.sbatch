#!/bin/bash
#SBATCH --job-name=PeOpgD_PBMTD06
#SBATCH --partition=gpu
#SBATCH --nodelist=tryptophane
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --mem=16G
#SBATCH --output=PBMTD06.%j.out
#SBATCH --error=PBMTD06.%j.err

set -eo pipefail


# ======================================================================
# Working directory
# ======================================================================

ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$ROOT"

STATE="$ROOT/.qm_emma"
mkdir -p "$STATE/bin"


# ======================================================================
# Input / output files
# ======================================================================

MDIN="$ROOT/qmmm.in"
TOP="$ROOT/system.prmtop"
START="$ROOT/start.rst7"

OUT="$ROOT/PeOpgD_QMMM_PBMTD06_40ps.out"
RST="$ROOT/PeOpgD_QMMM_PBMTD06_40ps.rst7"
NC="$ROOT/PeOpgD_QMMM_PBMTD06_40ps.nc"
INFO="$ROOT/PeOpgD_QMMM_PBMTD06_40ps.mdinfo"


# ======================================================================
# AMBER 22 + GPU4PySCF
# ======================================================================

set +u

source /software/amber22/amber.sh

VENV="${GPU4PYSCF_VENV:-$HOME/venvs/gpu4pyscf-cu12}"
source "$VENV/bin/activate"

set -u


# ======================================================================
# Helper functions for runtime libraries
# ======================================================================

find_runtime_lib() {

    local libname="$1"
    local hit=""

    if command -v ldconfig >/dev/null 2>&1; then

        hit="$(
            ldconfig -p 2>/dev/null \
            | awk -v x="$libname" '$1==x {print $NF; exit}'
        )"

    fi

    if [[ -z "$hit" || ! -e "$hit" ]]; then

        hit="$(
            find \
                /usr/lib64 \
                /usr/lib \
                /usr/local/lib64 \
                /usr/local/lib \
                /lib64 \
                /lib \
                /opt \
                /software \
                -name "$libname" \
                -print -quit 2>/dev/null \
            || true
        )"

    fi

    printf '%s' "$hit"
}


add_libdir() {

    local libpath="$1"
    local d

    d="$(dirname "$(readlink -f "$libpath")")"

    case ":${LD_LIBRARY_PATH:-}:" in

        *":$d:"*)
            ;;

        *)
            LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            ;;

    esac
}


# ======================================================================
# PLUMED 2.8
# ======================================================================

PLUMED_ROOT="/software/PLUMED_2.8.0"
PLUMED_LIB="$PLUMED_ROOT/lib"

export PLUMED_KERNEL="$PLUMED_LIB/libplumedKernel.so"

if [[ ! -s "$PLUMED_KERNEL" ]]; then

    echo "ERROR: PLUMED kernel not found or empty:"
    echo "$PLUMED_KERNEL"

    exit 10
fi


# ======================================================================
# Resolve MPI dependency required by PLUMED 2.8
# ======================================================================

echo "============================================================"
echo "Resolving PLUMED 2.8 runtime dependencies"
echo "============================================================"

MPI_LIB="$(find_runtime_lib libmpi.so.40)"

if [[ -z "$MPI_LIB" || ! -e "$MPI_LIB" ]]; then

    echo "ERROR: could not locate libmpi.so.40"
    exit 11
fi

echo "Found libmpi.so.40:"
echo "  $MPI_LIB"

add_libdir "$MPI_LIB"


case ":${LD_LIBRARY_PATH:-}:" in

    *":$PLUMED_LIB:"*)
        ;;

    *)
        LD_LIBRARY_PATH="$PLUMED_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ;;

esac

export LD_LIBRARY_PATH


# ======================================================================
# CUDA
# ======================================================================

export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"


# ======================================================================
# Threads
# ======================================================================

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4


# ======================================================================
# Verify PLUMED runtime libraries
# ======================================================================

echo
echo "============================================================"
echo "PLUMED 2.8"
echo "============================================================"

echo "PLUMED_ROOT:"
echo "  $PLUMED_ROOT"

echo
echo "PLUMED_KERNEL:"
echo "  $PLUMED_KERNEL"

echo
echo "MPI library:"
echo "  $MPI_LIB"

echo
echo "PLUMED shared-library dependencies:"
echo "------------------------------------------------------------"

ldd "$PLUMED_KERNEL"

MISSING_LIBS="$(
    ldd "$PLUMED_KERNEL" 2>/dev/null \
    | grep 'not found' \
    || true
)"

if [[ -n "$MISSING_LIBS" ]]; then

    echo
    echo "ERROR: PLUMED still has unresolved runtime libraries:"
    echo "$MISSING_LIBS"

    exit 12
fi

echo
echo "OK: all PLUMED runtime libraries are resolved."


# ======================================================================
# QM_eMMa
# ======================================================================

QMEMMA="/home/santi/PeOpgD/qmmm/QM_eMMa-main"
PY="$VENV/bin/python"

export PYTHONPATH="$QMEMMA${PYTHONPATH:+:$PYTHONPATH}"

chmod +x "$QMEMMA/bin/qm_emma"

ln -sfn "$QMEMMA/bin/qm_emma" "$STATE/bin/terachem"

export PATH="$STATE/bin:$PATH"


# ======================================================================
# QM_eMMa configuration
# ======================================================================

export QM_EMMA_USE_DF=1
export QM_EMMA_DM_PREDICTOR=previous
export QM_EMMA_CONV_TOL=1e-9
export QM_EMMA_GRID_LEVEL=2
export QM_EMMA_MAX_CYCLE=200

export QM_EMMA_SYNC_TIMING=0
export QM_EMMA_CHECKPOINT_STRIDE=100
export QM_EMMA_LIVE_STRIDE=10
export QM_EMMA_BRIDGE_TIMEOUT=900


# ======================================================================
# Check required input files
# ======================================================================

for FILE in \
    "$MDIN" \
    "$TOP" \
    "$START" \
    "$ROOT/plumed.dat" \
    "$ROOT/PATH_3CV_REFERENCE.dat" \
    "$QMEMMA/bin/qm_emma" \
    "$QMEMMA/qm_emma/daemon.py"
do

    if [[ ! -s "$FILE" ]]; then

        echo "ERROR: missing or empty file:"
        echo "$FILE"

        exit 20
    fi

done


# ======================================================================
# Check PBMetaD definition
# ======================================================================

echo
echo "============================================================"
echo "PLUMED input"
echo "============================================================"

echo
echo "Parallel-bias well-tempered metadynamics:"

grep -nE '^pb:[[:space:]]+PBMETAD' "$ROOT/plumed.dat" || {

    echo "ERROR: PBMETAD action is not present in plumed.dat"
    exit 21
}

grep -n 'ARG=spath,cv3new' "$ROOT/plumed.dat" || {

    echo "ERROR: PBMetaD must bias spath and cv3new"
    exit 22
}

grep -n 'BIASFACTOR=23' "$ROOT/plumed.dat" || {

    echo "ERROR: expected BIASFACTOR=23 not found"
    exit 23
}

echo
echo "3D path:"
grep -nE '^path:|^s:|^spath:' "$ROOT/plumed.dat" || true

echo
echo "CV3new:"
grep -nE '^d5:|^d6:|^q6:|^d11:|^d12:|^qasp:|^cv3new:' "$ROOT/plumed.dat" || true

echo
echo "Walls:"
grep -nE '^wall_s_lo:|^wall_s_hi:|^wall_z:|^wall_d5:|^wall_d6:|^wall_d11:|^wall_d12:' "$ROOT/plumed.dat" || true

echo
echo "Checking AMBER restart controls:"

grep -Eiq 'irest[[:space:]]*=[[:space:]]*1' "$MDIN" || {
    echo "ERROR: qmmm.in must contain irest=1."
    exit 24
}

grep -Eiq 'ntx[[:space:]]*=[[:space:]]*5' "$MDIN" || {
    echo "ERROR: qmmm.in must contain ntx=5."
    exit 25
}

# Continuation PBMetaD: HILLS from phase 01 must already have been
# copied into this directory and renamed with the _06 suffix.
for H in "$ROOT/HILLS_SP_PBMTD_06" "$ROOT/HILLS_CV3_PBMTD_06"; do
    if [[ ! -s "$H" ]]; then
        echo "ERROR: missing/empty continuation HILLS file:"
        echo "  $H"
        echo "Copy the corresponding HILLS from phase 01 before submitting."
        exit 26
    fi
done

grep -n 'RESTART=YES' "$ROOT/plumed.dat" || {
    echo "ERROR: continuation run requires RESTART=YES on PBMETAD."
    exit 27
}


# ======================================================================
# GPU allocation information
# ======================================================================

echo
echo "============================================================"
echo "GPU allocation"
echo "============================================================"

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-UNSET}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-UNSET}"
echo "SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-UNSET}"

echo

nvidia-smi -L || true

echo

nvidia-smi || true


# ======================================================================
# QM_eMMa FIFOs
# ======================================================================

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


# ======================================================================
# Cleanup
# ======================================================================

cleanup() {

    set +e

    if [[ -n "${DAEMON_PID:-}" ]] && \
       kill -0 "$DAEMON_PID" 2>/dev/null; then

        printf '__STOP__\n' > "$REQ" 2>/dev/null || true
        wait "$DAEMON_PID" 2>/dev/null || true

    fi

    rm -f "$REQ" "$DONE" "$RESULT"
}


trap cleanup EXIT INT TERM


# ======================================================================
# Start QM_eMMa daemon
# ======================================================================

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


# ======================================================================
# Wait for QM_eMMa daemon
# ======================================================================

for _ in $(seq 1 3000); do

    if [[ -s "$READY" ]]; then
        break
    fi

    if ! kill -0 "$DAEMON_PID" 2>/dev/null; then

        echo "ERROR: QM_eMMa daemon died before becoming ready"

        echo
        echo "Daemon log:"
        cat "$LOG" || true

        exit 30
    fi

    sleep 0.1

done


if [[ ! -s "$READY" ]]; then

    echo "ERROR: QM_eMMa daemon did not become ready"

    echo
    echo "Daemon log:"
    cat "$LOG" || true

    exit 31
fi


# ======================================================================
# Run information
# ======================================================================

echo
echo "============================================================"
echo "PeOpgD QM/MM 3D PATH + CV3new PBMETAD - PBMTD_06"
echo "============================================================"

echo "Job ID:           ${SLURM_JOB_ID:-N/A}"
echo "Node:             $(hostname)"
echo "Start:            $(date)"

echo
echo "Topology:         $TOP"
echo "Initial restart:  $START"
echo "MD input:         $MDIN"

echo
echo "AMBERHOME:        $AMBERHOME"
echo "sander:           $AMBERHOME/bin/sander"

echo
echo "GPU4PySCF venv:   $VENV"
echo "Python:           $PY"
echo "QM_eMMa:          $QMEMMA"

echo
echo "PLUMED root:      $PLUMED_ROOT"
echo "PLUMED kernel:    $PLUMED_KERNEL"

echo
echo "Requested GPU:    1 x NVIDIA H200 NVL FULL GPU"

echo
echo "Metadynamics:"
echo "  type             = parallel-bias well-tempered metadynamics"
echo "  path dimensions  = CV1,d3,d4"
echo "  independent CV   = CV3new=q6+qasp"
echo "  biased CVs       = spath,cv3new"
echo "  path nodes       = 81"
echo "  3D path length   = 4.342697121 A"
echo "  LAMBDA           = 781.405711"
echo "  HEIGHT           = 1.0 kcal/mol"
echo "  SIGMA(spath)     = 0.15 A"
echo "  SIGMA(CV3new)    = 0.20 A"
echo "  BIASFACTOR       = 23"
echo "  TEMP             = 300 K"
echo "  PACE             = 150 steps"
echo "  PACE time        = 0.150 ps"

echo
echo "Longitudinal sampling:"
echo "  s >= 0.0"
echo "  s <= 1.0"
echo "  spath = 4.342697121*s"

echo
echo "Path tube:"
echo "  path.z <= 0.20 before harmonic penalty"

echo
echo "Relay corridor:"
echo "  d5,d6   <= 2.00 A"
echo "  d11,d12 <= 1.85 A"

echo
echo "Physical walls:"
echo "  d1 <= 2.0 A"
echo "  d2 <= 2.0 A"
echo "  d3 <= 3.7 A"
echo "  d4 <= 3.7 A"
echo "  d_alt >= 1.35 A"

echo
echo "Expected MD:"
echo "  timestep = 1 fs"
echo "  nstlim   = 40000"
echo "  total    = 40 ps"

echo "============================================================"


# ======================================================================
# QM_eMMa daemon ready
# ======================================================================

echo
echo "QM_eMMa daemon ready:"
echo "------------------------------------------------------------"

cat "$READY" || true


# ======================================================================
# Run AMBER + QM_eMMa + PLUMED
# ======================================================================

echo
echo "============================================================"
echo "Starting sander"
echo "============================================================"
echo

set +e

"$AMBERHOME/bin/sander" \
    -O \
    -i "$MDIN" \
    -o "$OUT" \
    -p "$TOP" \
    -c "$START" \
    -r "$RST" \
    -x "$NC" \
    -inf "$INFO"

RC=$?

set -e


# ======================================================================
# Stop QM_eMMa daemon
# ======================================================================

cleanup

DAEMON_PID=""

trap - EXIT INT TERM


# ======================================================================
# Check AMBER result
# ======================================================================

if [[ "$RC" -ne 0 ]]; then

    echo
    echo "============================================================"
    echo "ERROR: sander exited with rc=$RC"
    echo "============================================================"

    if [[ -f "$OUT" ]]; then

        echo
        echo "Last 200 lines of AMBER output:"
        echo "------------------------------------------------------------"

        tail -200 "$OUT" || true
    fi

    if [[ -f "$ERR" ]]; then

        echo
        echo "QM_eMMa error log:"
        echo "------------------------------------------------------------"

        cat "$ERR" || true
    fi

    if [[ -f "$LOG" ]]; then

        echo
        echo "Last 100 lines of QM_eMMa daemon log:"
        echo "------------------------------------------------------------"

        tail -100 "$LOG" || true
    fi

    exit "$RC"
fi


# ======================================================================
# Successful completion
# ======================================================================

echo
echo "============================================================"
echo "Completed successfully: PeOpgD PBMTD_06"
echo "============================================================"

echo "Finished:          $(date)"

echo
echo "AMBER output:      $OUT"
echo "Restart:           $RST"
echo "Trajectory:        $NC"
echo "MD info:           $INFO"

echo
echo "Path COLVAR:       $ROOT/COLVAR_PBMTD_06"
echo "Relay COLVAR:      $ROOT/COLVAR_RELAY_PBMTD_06"
echo "Puckering COLVAR:  $ROOT/COLVAR_PUCK_PBMTD_06"
echo "HILLS spath:       $ROOT/HILLS_SP_PBMTD_06"
echo "HILLS CV3new:      $ROOT/HILLS_CV3_PBMTD_06"

echo "============================================================"

exit 0

