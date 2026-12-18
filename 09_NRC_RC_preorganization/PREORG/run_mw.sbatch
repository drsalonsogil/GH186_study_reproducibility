#!/bin/bash
#SBATCH --job-name=PeOpgD_OPES_MW
#SBATCH --partition=gpu
#SBATCH --nodelist=tryptophane
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --mem=32G
#SBATCH --output=preorg_mw.%j.out
#SBATCH --error=preorg_mw.%j.err

set -eo pipefail

ROOT="$SLURM_SUBMIT_DIR"
MODE="${1:-smoke}"

case "$MODE" in
    smoke)      STEPS=401 ;;
    production) STEPS=20000 ;;
    *) echo "Invalid mode: $MODE"; exit 1 ;;
esac

export RUN_ROOT="$ROOT/${MODE}_${SLURM_JOB_ID}"

mkdir "$RUN_ROOT"

# AMBER and GPU4PySCF environment
source /software/amber22/amber.sh

VENV="$HOME/venvs/gpu4pyscf-cu12"
source "$VENV/bin/activate"

export CUDA_HOME=/usr/local/cuda-12.1

export PLUMED_ROOT=/software/PLUMED_2.8.0
export PLUMED_KERNEL="$PLUMED_ROOT/lib/libplumedKernel.so"

export PATH="/software/openmpi/bin:$CUDA_HOME/bin:$PLUMED_ROOT/bin:$PATH"

export LD_LIBRARY_PATH="$PLUMED_ROOT/lib:/software/openmpi/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export QMEMMA="$HOME/PeOpgD/qmmm/QM_eMMa-main"
export PYTHONPATH="$QMEMMA${PYTHONPATH:+:$PYTHONPATH}"

PY="$VENV/bin/python"

# CPU threads
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

# Preserve QM_eMMa production settings
export QM_EMMA_USE_DF=1
export QM_EMMA_DM_PREDICTOR=previous
export QM_EMMA_CONV_TOL=1e-9
export QM_EMMA_GRID_LEVEL=2
export QM_EMMA_MAX_CYCLE=200
export QM_EMMA_SYNC_TIMING=0
export QM_EMMA_CHECKPOINT_STRIDE=100
export QM_EMMA_LIVE_STRIDE=10
export QM_EMMA_BRIDGE_TIMEOUT=900

declare -a DAEMON_PIDS=()

cleanup() {
    set +e

    for pid in "${DAEMON_PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done

    for pid in "${DAEMON_PIDS[@]}"; do
        wait "$pid" 2>/dev/null || true
    done

    for W in W1 W2; do
        rm -f "$RUN_ROOT/$W/.qm_emma/"{request,done,result}.fifo
    done
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Mode: $MODE"
echo "Steps per walker: $STEPS"
echo "Working directory: $RUN_ROOT"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-UNSET}"

nvidia-smi

# Prepare isolated walker directories
for W in W1 W2; do

    mkdir -p "$RUN_ROOT/$W/.qm_emma/bin"

    for F in system.prmtop start.rst7 qmmm.in plumed.dat \
             RC_reference.pdb PATH_3CV_REFERENCE.dat
    do
        cp "$ROOT/$W/$F" "$RUN_ROOT/$W/"
    done

    sed -i -E \
        "s/nstlim[[:space:]]*=[[:space:]]*[0-9]+/nstlim=$STEPS/" \
        "$RUN_ROOT/$W/qmmm.in"

    STATE="$RUN_ROOT/$W/.qm_emma"

    ln -s "$QMEMMA/bin/qm_emma" "$STATE/bin/terachem"

    mkfifo "$STATE/request.fifo"
    mkfifo "$STATE/done.fifo"
    mkfifo "$STATE/result.fifo"

done

# Both ranks read the same groupfile, but each rank
# resolves these relative paths in its own directory.

cat > "$RUN_ROOT/groupfile" <<'GROUPFILE'
-O -i qmmm.in -p system.prmtop -c start.rst7 -o preorg.out -r preorg.rst7 -x preorg.nc -inf preorg.mdinfo
-O -i qmmm.in -p system.prmtop -c start.rst7 -o preorg.out -r preorg.rst7 -x preorg.nc -inf preorg.mdinfo
GROUPFILE

# Start two independent QM_eMMa daemons
for W in W1 W2; do

    STATE="$RUN_ROOT/$W/.qm_emma"

    (
        cd "$RUN_ROOT/$W"

        exec "$PY" -u -m qm_emma.daemon \
            --request-fifo "$STATE/request.fifo" \
            --done-fifo "$STATE/done.fifo" \
            --result-fifo "$STATE/result.fifo" \
            --error-file "$STATE/error.log" \
            --ready-file "$STATE/ready.json" \
            --metrics "$STATE/metrics.json" \
            --live "$STATE/live.json"

    ) > "$STATE/daemon.log" 2>&1 &

    PID=$!
    DAEMON_PIDS+=("$PID")

    echo "$PID" > "$STATE/daemon.pid"

done

# Wait for both daemons
for W in W1 W2; do

    STATE="$RUN_ROOT/$W/.qm_emma"
    PID="$(cat "$STATE/daemon.pid")"

    for ((i=0; i<3000; i++)); do

        kill -0 "$PID" 2>/dev/null || {
            cat "$STATE/daemon.log"
            exit 30
        }

        [[ -s "$STATE/ready.json" ]] && break

        sleep 0.1

    done

    test -s "$STATE/ready.json" || exit 31

    echo "$W daemon ready"
    cat "$STATE/ready.json"

done

# Launch both AMBER ranks within the same MPI world
/software/openmpi/bin/mpirun -np 2 \
    --bind-to none \
    "$ROOT/launch_rank.sh" \
    > "$RUN_ROOT/mpi.log" 2>&1

echo "Multisander finished successfully"
echo "Results: $RUN_ROOT"

nvidia-smi
