#!/bin/bash
#SBATCH --job-name=PeOpgD_V3_SCF
#SBATCH --array=9-10%2
#SBATCH --partition=gpu
#SBATCH --nodelist=methionine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=v3scf.%A_%a.out
#SBATCH --error=v3scf.%A_%a.err
set -Eeuo pipefail
trap 'rc=$?; echo "ERROR rc=$rc line=$LINENO command=$BASH_COMMAND directory=$PWD" >&2; for log in sander.log rerun.out plumed_relay.log plumed_original.log .qm_emma/error.log .qm_emma/daemon.log; do if [[ -s "$log" ]]; then echo "=== $log ===" >&2; tail -n 25 "$log" >&2; fi; done; exit "$rc"' ERR
ROOT=$(realpath "${SLURM_SUBMIT_DIR:?}")
BASE=${MTD_ROOT:-/home/santi/PeOpgD/newqmmm/OPES_1D/MTD_WT}
ORIGINAL=${QMEMMA_ORIGINAL:-/home/santi/PeOpgD/qmmm/QM_eMMa-main}
MODE=${MODE:-production}; HIRSHFELD=0; CHUNK=${CHUNK:-25}
printf -v SEG '%02d' "${SLURM_ARRAY_TASK_ID:?Submit as a SLURM array}"
[[ "$SEG" =~ ^(09|10)$ ]] || exit 2
[[ "$MODE" == smoke || "$MODE" == production ]] || exit 2
[[ "$HIRSHFELD" == 0 || "$HIRSHFELD" == 1 ]] || exit 2
[[ "$CHUNK" =~ ^[1-9][0-9]*$ ]] || exit 2
set +u
source /software/amber22/amber.sh
VENV=${GPU4PYSCF_VENV:-$HOME/venvs/gpu4pyscf-cu12}
source "$VENV/bin/activate"
unset PYTHONPATH
set -u
PY="$VENV/bin/python"
export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:/software/PLUMED_2.8.0/bin:$PATH"
export PLUMED_KERNEL=/software/PLUMED_2.8.0/lib/libplumedKernel.so
export LD_LIBRARY_PATH="$(dirname "$PLUMED_KERNEL"):$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
# Resolve PLUMED runtime dependencies in the same manner as PBMTD job.
for LIB in libmpi.so.40 libfftw3.so.3 liblapack.so.3 libblas.so.3; do
  hit=$(ldconfig -p 2>/dev/null | awk -v x="$LIB" '$1==x&&!seen{print $NF;seen=1}' || true)
  if [[ ! -e "$hit" ]]; then hit=$(find /usr/lib /usr/lib64 /lib /lib64 /opt /software -name "$LIB" -print -quit 2>/dev/null || true); fi
  if [[ -e "$hit" ]]; then export LD_LIBRARY_PATH="$(dirname "$(readlink -f "$hit")"):$LD_LIBRARY_PATH"; fi
done
[[ -s "$PLUMED_KERNEL" ]] || { echo 'No PLUMED 2.8 kernel'; exit 10; }
if ldd "$PLUMED_KERNEL" | grep 'not found'; then exit 11; fi
PLUMED=/software/PLUMED_2.8.0/bin/plumed
[[ -x "$PLUMED" ]] || { echo "Missing PLUMED driver: $PLUMED"; exit 10; }
command -v cpptraj
"$PY" -c 'import numpy, scipy, parmed, pyscf, gpu4pyscf, cupy; print("GPU devices visible:",cupy.cuda.runtime.getDeviceCount()); assert cupy.cuda.runtime.getDeviceCount()==1'
if [[ "$HIRSHFELD" == 1 ]]; then "$PY" -c 'from pyscf.scf.hirshfeld import hirshfeld_charges, cm5_charges'; fi
nvidia-smi -L
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export QM_EMMA_USE_DF=1 QM_EMMA_DM_PREDICTOR=previous QM_EMMA_CONV_TOL=1e-9 QM_EMMA_GRID_LEVEL=2 QM_EMMA_MAX_CYCLE=200
export QM_EMMA_SYNC_TIMING=0 QM_EMMA_CHECKPOINT_STRIDE=100 QM_EMMA_LIVE_STRIDE=1 QM_EMMA_BRIDGE_TIMEOUT=900 QM_EMMA_SOFT_ACCEPT=0
export RELAY_HIRSHFELD="$HIRSHFELD"
# Unique job-local copy. Never edit the production QM_eMMa repository.
COPY="$ROOT/code_${SLURM_JOB_ID}_${SEG}"
"$PY" "$ROOT/patch_copy.py" "$ORIGINAL" "$COPY"
export PYTHONPATH="$COPY${PYTHONPATH:+:$PYTHONPATH}"
chmod +x "$COPY/bin/qm_emma"
RESULTS="$ROOT/results_${MODE}_v3"
mkdir -p "$RESULTS"
# Prevent concurrent writes to a given result set.
mkdir -p "$RESULTS/$SEG"
exec 9>"$RESULTS/$SEG/.lock"
flock -n 9 || { echo 'Result set already in use'; exit 12; }
codehash=$(find "$ORIGINAL/qm_emma" "$ORIGINAL/bin" -type f \( -name "*.py" -o -name "qm_emma" \) -print0 | sort -z | xargs -0 sha256sum; sha256sum "$ROOT/electronic_hook.py" "$ROOT/patch_copy.py" "$ROOT/relay.py" "$ROOT/run_relay_0910.sbatch" "$ROOT/prune_checkpoints.py")
if [[ -f "$RESULTS/$SEG/code_hashes.txt" && "$(cat "$RESULTS/$SEG/code_hashes.txt")" != "$codehash" ]]; then echo "Code changed; use new analysis directory or archive old results"; exit 17; fi
printf "%s\n" "$codehash" > "$RESULTS/$SEG/code_hashes.txt"
if [[ "$MODE" == production ]]; then
  if [[ -f "$RESULTS/$SEG/chunk_size" && "$(cat "$RESULTS/$SEG/chunk_size")" != "$CHUNK" ]]; then echo "Do not change CHUNK when resuming"; exit 15; fi
  printf "%s\n" "$CHUNK" > "$RESULTS/$SEG/chunk_size"
fi
if [[ "$MODE" == production && ! -s "$ROOT/results_smoke_v3/$SEG/SMOKE_OK" && "${ALLOW_UNTESTED_SEGMENT:-0}" != 1 ]]; then echo "Run smoke on $SEG first (or explicitly set ALLOW_UNTESTED_SEGMENT=1)"; exit 13; fi
DAEMON_PID=''
cleanup() {
  if [[ -n "$DAEMON_PID" ]]; then
    if kill -0 "$DAEMON_PID" 2>/dev/null; then timeout 3 bash -c 'printf "__STOP__\n" > "$1"' _ "$REQ" || true; kill "$DAEMON_PID" 2>/dev/null || true; fi
    wait "$DAEMON_PID" 2>/dev/null || true; DAEMON_PID=''
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for seg in "$SEG"; do
  SRC="$BASE/$seg"
  [[ -s "$SRC/qmmm.in" && -s "$SRC/system.prmtop" && -s "$SRC/start.rst7" && -s "$SRC/plumed.dat" ]]
  # Explicit selection if multiple NetCDF files. Never guess between trajectories.
  if [[ -f "$ROOT/trajectories.tsv" ]]; then
    mapfile -t files < <(awk -F '\t' -v s="$seg" '$1==s{print $2}' "$ROOT/trajectories.tsv")
    [[ ${#files[@]} == 1 ]] || { echo "Missing/ambiguous mapping for $seg"; exit 14; }
    NC="${files[0]}"; [[ "$NC" = /* ]] || NC="$SRC/$NC"
  else
    shopt -s nullglob; files=("$SRC"/*.nc); shopt -u nullglob
    [[ ${#files[@]} == 1 ]] || { echo "Need trajectories.tsv for $seg; candidates: ${files[*]}"; exit 14; }
    NC="${files[0]}"
  fi
  [[ -s "$NC" ]]
  mkdir -p "$RESULTS/$seg"
  provenance=$(printf "%s\n" "$NC"; stat -c "%s %Y" "$NC"; sha256sum "$SRC/system.prmtop" "$SRC/qmmm.in" "$SRC/plumed.dat" "$SRC/start.rst7")
  if [[ -f "$RESULTS/$seg/provenance.txt" && "$(cat "$RESULTS/$seg/provenance.txt")" != "$provenance" ]]; then echo "Source changed for $seg; use a new result directory"; exit 16; fi
  printf "%s\n" "$provenance" > "$RESULTS/$seg/provenance.txt"
  COUNT=$("$PY" "$ROOT/relay.py" count "$NC")
  [[ "$COUNT" -gt 0 ]]
  echo "Segment $seg: $COUNT total frames in $NC"
  if [[ "$MODE" == smoke ]]; then LIMIT=$((COUNT<3?COUNT:3)); STEP=3; else LIMIT=$COUNT; STEP=$CHUNK; fi
  echo "Mode=$MODE: analyzing $LIMIT frames of $COUNT"
  for ((FIRST=1;FIRST<=LIMIT;FIRST+=STEP)); do
    LAST=$((FIRST+STEP-1)); (( LAST<=LIMIT )) || LAST=$LIMIT
    D="$RESULTS/$seg/$(printf '%07d_%07d' "$FIRST" "$LAST")"
    if [[ -f "$D/COMPLETE" ]]; then "$PY" "$ROOT/prune_checkpoints.py" "$D"; echo "Skip $D"; continue; fi
    if [[ -e "$D" ]]; then mv "$D" "${D}.failed.$(date +%s).${SLURM_JOB_ID}"; fi
    mkdir -p "$D"; cd "$D"
    printf 'trajin %s %s %s 1\ntrajout frames.nc netcdf\nrun\nquit\n' "$NC" "$FIRST" "$LAST" > cpptraj.in
    cpptraj -p "$SRC/system.prmtop" -i cpptraj.in > cpptraj.log 2>&1
    "$PY" "$ROOT/relay.py" prepare "$SRC" "$D/frames.nc" "$D"
    "$PLUMED" driver --plumed relay.dat --ixyz frames.xyz --length-units A > plumed_relay.log 2>&1
    "$PLUMED" driver --plumed original.dat --ixyz frames.xyz --length-units A > plumed_original.log 2>&1
    STATE="$D/.qm_emma"; mkdir -p "$STATE/bin" "$D/capture"
    ln -s "$COPY/bin/qm_emma" "$STATE/bin/terachem"
    OLD_PATH="$PATH"; export PATH="$STATE/bin:$PATH"
    REQ="$STATE/request.fifo"; DONE="$STATE/done.fifo"; RES="$STATE/result.fifo"; ERR="$STATE/error.log"; READY="$STATE/ready.json"
    mkfifo "$REQ" "$DONE" "$RES"
    export QM_EMMA_BRIDGE_REQ_FIFO="$REQ" QM_EMMA_BRIDGE_DONE_FIFO="$DONE" QM_EMMA_BRIDGE_RESULT_FIFO="$RES" QM_EMMA_BRIDGE_ERROR_FILE="$ERR"
    export RELAY_CAPTURE_DIR="$D/capture"
    "$PY" -u -m qm_emma.daemon --request-fifo "$REQ" --done-fifo "$DONE" --result-fifo "$RES" --error-file "$ERR" --ready-file "$READY" --metrics "$STATE/metrics.json" --live "$STATE/live.json" > "$STATE/daemon.log" 2>&1 &
    DAEMON_PID=$!; export QM_EMMA_BRIDGE_PID="$DAEMON_PID"
    for ((i=0;i<3000;i++)); do [[ -s "$READY" ]] && break; kill -0 "$DAEMON_PID" || exit 30; sleep 0.1; done
    [[ -s "$READY" ]]
    # Use ORIGINAL segment start for PME initialization, not the chunk start.
    echo "Starting AMBER rerun $seg $FIRST-$LAST"
    "$AMBERHOME/bin/sander" -O -i rerun.in -o rerun.out -p "$SRC/system.prmtop" -c "$SRC/start.rst7" -y frames.nc -r rerun.rst7 -x rerun.nc -inf rerun.mdinfo > sander.log 2>&1
    cleanup; export PATH="$OLD_PATH"
    "$PY" "$ROOT/relay.py" finish "$D" "$NC" "$FIRST" "$LAST" "$seg"
    "$PY" "$ROOT/prune_checkpoints.py" "$D"
    # Keep all electronic outputs, provenance and logs; remove large temporary copies only after validation.
    rm -f frames.xyz frames.nc rerun.nc
    echo "COMPLETE $seg $FIRST-$LAST"
  done
done
if [[ "$MODE" == smoke ]]; then printf '%s\n' "$SLURM_JOB_ID" > "$RESULTS/$SEG/SMOKE_OK"; fi
