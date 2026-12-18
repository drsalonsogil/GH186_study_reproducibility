#!/bin/bash
# Usage:
#   ./make_nvt_segment.sh SEGMENT REMAINING_PS START_RST7
#
# Examples:
#   ./make_nvt_segment.sh 01 10 ../NPT/02/PeOpgD_QMMM_NPT02.rst7
#   ./make_nvt_segment.sh 02 5  01/PeOpgD_QMMM_NVT01.rst7
#   ./make_nvt_segment.sh 03 2  02/PeOpgD_QMMM_NVT02.rst7

set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 SEGMENT REMAINING_PS START_RST7"
    exit 2
fi

SEG="$1"
PS="$2"
START="$3"

ROOT="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$ROOT/qmmm_template.in"
PLUMED="$ROOT/plumed.dat"
SBATCH="$ROOT/run.sbatch"

[[ -f "$TEMPLATE" ]] || { echo "ERROR: missing $TEMPLATE"; exit 3; }
[[ -f "$PLUMED" ]] || { echo "ERROR: missing $PLUMED"; exit 3; }
[[ -f "$SBATCH" ]] || { echo "ERROR: missing $SBATCH"; exit 3; }
[[ -f "$START" ]] || { echo "ERROR: missing restart $START"; exit 4; }

if ! [[ "$PS" =~ ^[0-9]+$ ]] || (( PS < 1 )); then
    echo "ERROR: REMAINING_PS must be a positive integer."
    exit 5
fi

STEPS=$((PS * 1000))
DIR="$ROOT/$SEG"
mkdir -p "$DIR"

if [[ -f "$ROOT/system.prmtop" ]]; then
    cp "$ROOT/system.prmtop" "$DIR/system.prmtop"
elif [[ -f "$ROOT/../NPT/02/system.prmtop" ]]; then
    cp "$ROOT/../NPT/02/system.prmtop" "$DIR/system.prmtop"
else
    echo "ERROR: cannot find system.prmtop"
    exit 6
fi

cp "$START" "$DIR/start.rst7"
cp "$PLUMED" "$DIR/plumed.dat"
cp "$SBATCH" "$DIR/run.sbatch"

sed \
  -e "s/TARGET_PS/${PS}/g" \
  -e "s/NSTLIM_STEPS/${STEPS}/g" \
  "$TEMPLATE" > "$DIR/qmmm.in"

chmod +x "$DIR/run.sbatch"

echo
echo "Prepared NVT segment $SEG"
echo "  directory : $DIR"
echo "  target    : $PS ps"
echo "  nstlim    : $STEPS"
echo "  start     : $START"
echo
echo "Submit with:"
echo "  cd $DIR"
echo "  sbatch run.sbatch"
