#!/bin/bash
#SBATCH --job-name=PeOpgD_NVT10_auto
#SBATCH --partition=gpu
#SBATCH --nodelist=tryptophane
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=NVT_AUTO.%j.out
#SBATCH --error=NVT_AUTO.%j.err

# One SLURM allocation, automatically chained NVT segments.
# Goal: accumulate exactly 10.000 ps (=10000 x 1 fs) of accepted NVT MD.
# If a segment dies (e.g. SCF failure), continue automatically from the
# latest periodic restart written by Amber, using a fresh QM_eMMa state.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

BASE="$PWD"
NPT2="$BASE/../NVT/00"
TOP_SOURCE="$NPT2/system.prmtop"
INITIAL_RST="$NPT2/PeOpgD_QMMM_NVT01.rst7"
PLUMED_SOURCE="$BASE/plumed.dat"

TOTAL_STEPS=10000
DT_PS=0.001

# For automatic recovery only. This does NOT alter the dynamics.
# 100 steps = checkpoint every 0.1 ps.
NTWR=100

[[ -f "$TOP_SOURCE" ]]  || { echo "ERROR: missing $TOP_SOURCE"; exit 10; }
[[ -f "$INITIAL_RST" ]] || { echo "ERROR: missing $INITIAL_RST"; exit 11; }
[[ -f "$PLUMED_SOURCE" ]] || { echo "ERROR: missing $PLUMED_SOURCE"; exit 12; }

# ----------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------
set +u
source /software/amber22/amber.sh
VENV="${GPU4PYSCF_VENV:-$HOME/venvs/gpu4pyscf-cu12}"
source "$VENV/bin/activate"
set -u

PY="$VENV/bin/python"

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
[[ -f "$PLUMED_KERNEL" ]] || { echo "ERROR: PLUMED kernel not found"; exit 13; }

for LIB in libmpi.so.40 libfftw3.so.3 liblapack.so.3 libblas.so.3; do
    HIT="$(find_runtime_lib "$LIB")"
    [[ -n "$HIT" && -e "$HIT" ]] || { echo "ERROR: could not find $LIB"; exit 14; }
    add_libdir "$HIT"
done

export PATH="$PLUMED_LIB:$PATH"
export LD_LIBRARY_PATH="$PLUMED_LIB:${LD_LIBRARY_PATH:-}"

export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

QMEMMA="/home/santi/PeOpgD/qmmm/QM_eMMa-main"
[[ -e "$QMEMMA/bin/qm_emma" ]] || { echo "ERROR: missing QM_eMMa"; exit 15; }
[[ -e "$QMEMMA/qm_emma/daemon.py" ]] || { echo "ERROR: missing daemon.py"; exit 16; }

export PYTHONPATH="$QMEMMA${PYTHONPATH:+:$PYTHONPATH}"
chmod +x "$QMEMMA/bin/qm_emma"

export QM_EMMA_USE_DF=1
export QM_EMMA_DM_PREDICTOR=previous
export QM_EMMA_CONV_TOL=1e-9
export QM_EMMA_GRID_LEVEL=2
export QM_EMMA_MAX_CYCLE=200
export QM_EMMA_SYNC_TIMING=0
export QM_EMMA_CHECKPOINT_STRIDE=100
export QM_EMMA_LIVE_STRIDE=10
export QM_EMMA_BRIDGE_TIMEOUT=900

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
get_rst_time() {
    local f="$1"
    # Amber NetCDF restart: line normally looks like " time = 12.3 ;"
    ncdump -v time "$f" 2>/dev/null | awk '
        /time =/ {
            x=$3
            gsub(/[,;]/,"",x)
            print x
            exit
        }'
}

make_mdin() {
    local steps="$1"
    local outfile="$2"

    cat > "$outfile" <<EOF
PeOpgD QM/MM NVT automatic continuation

&cntrl
  imin=0,
  irest=1,
  ntx=5,
  ntxo=2,

  nstlim=${steps},
  dt=0.001,

  ntpr=100,
  ntwx=100,
  ntwr=${NTWR},
  ioutfm=1,

  ntr=0,

  ntt=3,
  temp0=300.0,
  gamma_ln=1.0,
  ig=-1,

  ntb=1,
  ntp=0,

  ntc=1,
  ntf=1,

  cut=10.0,
  iwrap=1,

  ifqnt=1,

  plumed=1,
  plumedfile='plumed.dat',
/

&qmmm
  qmmask='(:258@CB,HB2,HB3,CG,OD1,OD2)|(:317@CB,HB2,HB3,CG,HG2,HG3,CD,HD2,HD3,NE,HE,CZ,NH1,HH11,HH12,NH2,HH21,HH22)|(:346@CB,HB2,HB3,CG,OD1,OD2,HD2)|(:500@C2,H2,O2)|(:501)|(:502)|(:503@C1,H1,O5,C5,H5)|(:520@C3,H3,O3,H3O,C4,H4,O4,H4O)|(:521@C2,H2,O2)|(:522)|(:715)|(:786)',
  qmcharge=0,
  spin=1,
  qm_theory='EXTERN',
  qmmm_int=1,
  qmcut=10.0,
  qm_ewald=0,
  qmshake=0,
  writepdb=1,
  lnk_method=1,
  adjust_q=2,
  qxd=.true.,
/

&tc
  method='pbe',
  basis='def2-svp',
/
EOF
}

stop_daemon() {
    set +e
    if [[ -n "${DAEMON_PID:-}" ]] && kill -0 "$DAEMON_PID" 2>/dev/null; then
        printf '__STOP__\n' > "$REQ" 2>/dev/null || true
        wait "$DAEMON_PID" 2>/dev/null || true
    fi
    rm -f "${REQ:-}" "${DONE:-}" "${RESULT:-}"
    set -e
}

# ----------------------------------------------------------------------
# Automatic segment loop
# ----------------------------------------------------------------------
CURRENT_RST="$INITIAL_RST"
ACCEPTED_STEPS=0
SEGNO=1
MAX_SEGMENTS=50

printf "segment\trequested_steps\taccepted_steps\tcumulative_steps\tstart_time_ps\tend_time_ps\treturn_code\n" \
    > "$BASE/NVT_PROGRESS.tsv"

echo "============================================================================"
echo " PeOpgD automatic NVT accumulation"
echo " Target       : 10000 accepted steps = 10.000 ps"
echo " dt           : 1 fs"
echo " qmcut        : 10 A"
echo " max_cycle    : 200"
echo " conv_tol     : 1e-9"
echo " restart      : every ${NTWR} steps = 0.1 ps"
echo " initial rst  : $INITIAL_RST"
echo "============================================================================"

while (( ACCEPTED_STEPS < TOTAL_STEPS )); do
    if (( SEGNO > MAX_SEGMENTS )); then
        echo "ERROR: exceeded MAX_SEGMENTS=$MAX_SEGMENTS"
        exit 70
    fi

    REMAINING=$((TOTAL_STEPS - ACCEPTED_STEPS))
    SEG=$(printf "%02d" "$SEGNO")
    DIR="$BASE/$SEG"

    if [[ -e "$DIR" ]]; then
        echo "ERROR: $DIR already exists. Refusing to overwrite."
        exit 71
    fi

    mkdir -p "$DIR"
    cp "$TOP_SOURCE" "$DIR/system.prmtop"
    cp "$CURRENT_RST" "$DIR/start.rst7"
    cp "$PLUMED_SOURCE" "$DIR/plumed.dat"
    make_mdin "$REMAINING" "$DIR/qmmm.in"

    START_TIME="$(get_rst_time "$DIR/start.rst7")"
    [[ -n "$START_TIME" ]] || { echo "ERROR: could not read restart time"; exit 72; }

    cd "$DIR"

    TAG="NVT${SEG}"
    STATE="$DIR/.qm_emma_${TAG}"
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

    rm -f "$REQ" "$DONE" "$RESULT" "$ERR" "$READY" "$METRICS" "$LIVE" "$LOG"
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
        --live "$LIVE" > "$LOG" 2>&1 &

    DAEMON_PID=$!
    export QM_EMMA_BRIDGE_PID="$DAEMON_PID"

    for _ in $(seq 1 3000); do
        [[ -s "$READY" ]] && break
        kill -0 "$DAEMON_PID" 2>/dev/null || {
            echo "ERROR: daemon died before ready in segment $SEG"
            cat "$LOG"
            exit 73
        }
        sleep 0.1
    done

    [[ -s "$READY" ]] || {
        echo "ERROR: daemon not ready in segment $SEG"
        cat "$LOG"
        exit 74
    }

    OUT="PeOpgD_QMMM_${TAG}.out"
    RST="PeOpgD_QMMM_${TAG}.rst7"
    NC="PeOpgD_QMMM_${TAG}.nc"
    INFO="PeOpgD_QMMM_${TAG}.mdinfo"

    echo
    echo "--------------------------------------------------------------------"
    echo "Starting segment $SEG"
    echo "Requested steps : $REMAINING"
    echo "Start time      : $START_TIME ps"
    echo "--------------------------------------------------------------------"

    set +e
    "$AMBERHOME/bin/sander" -O \
        -i qmmm.in \
        -o "$OUT" \
        -p system.prmtop \
        -c start.rst7 \
        -r "$RST" \
        -x "$NC" \
        -inf "$INFO"
    RC=$?
    set -e

    stop_daemon
    DAEMON_PID=""

    if [[ ! -f "$RST" ]]; then
        echo "ERROR: segment $SEG produced no restart."
        [[ -f "$ERR" ]] && cat "$ERR"
        exit 75
    fi

    END_TIME="$(get_rst_time "$RST")"
    [[ -n "$END_TIME" ]] || { echo "ERROR: could not read end restart time"; exit 76; }

    SEG_STEPS="$("$PY" - "$START_TIME" "$END_TIME" <<'PY'
import sys
a=float(sys.argv[1])
b=float(sys.argv[2])
print(int(round((b-a)/0.001)))
PY
)"

    if (( SEG_STEPS < 0 )); then
        echo "ERROR: negative progress detected."
        exit 77
    fi
    if (( SEG_STEPS > REMAINING )); then
        SEG_STEPS=$REMAINING
    fi

    ACCEPTED_STEPS=$((ACCEPTED_STEPS + SEG_STEPS))

    printf "%s\t%d\t%d\t%d\t%s\t%s\t%d\n" \
        "$SEG" "$REMAINING" "$SEG_STEPS" "$ACCEPTED_STEPS" \
        "$START_TIME" "$END_TIME" "$RC" >> "$BASE/NVT_PROGRESS.tsv"

    echo "Segment $SEG return code : $RC"
    echo "Accepted this segment    : $SEG_STEPS steps"
    echo "Cumulative accepted      : $ACCEPTED_STEPS / $TOTAL_STEPS steps"

    if (( ACCEPTED_STEPS >= TOTAL_STEPS )); then
        echo
        echo "============================================================================"
        echo " SUCCESS: accumulated 10.000 ps of accepted NVT QM/MM MD"
        echo " Final restart: $DIR/$RST"
        echo " Progress log : $BASE/NVT_PROGRESS.tsv"
        echo "============================================================================"
        exit 0
    fi

    # If the run returned success but somehow did not reach the requested end,
    # treat it as abnormal and continue only if forward progress exists.
    if (( SEG_STEPS == 0 )); then
        echo "ERROR: no forward checkpoint progress in segment $SEG."
        echo "Stopping to avoid an infinite restart loop."
        [[ -f "$ERR" ]] && cat "$ERR"
        exit 78
    fi

    echo "Segment $SEG did not finish the full target."
    echo "Automatically continuing from latest valid restart."
    [[ -f "$ERR" ]] && {
        echo "--- QM_eMMa error for segment $SEG ---"
        tail -50 "$ERR" || true
        echo "--------------------------------------"
    }

    CURRENT_RST="$DIR/$RST"
    SEGNO=$((SEGNO + 1))
    cd "$BASE"
done
