#!/bin/bash
set -euo pipefail

ROOT="$PWD"
OUT="$ROOT/RMSD_ALL"
mkdir -p "$OUT"

TOP="$ROOT/NPT/01/system.prmtop"
REF="$ROOT/NPT/01/PeOpgD_min04_TIP3P_oct10_v2.rst7"

get_time () {
    ncdump -v time "$1" 2>/dev/null | awk '
    /time =/ {
        x=$3
        gsub(/[,;]/,"",x)
        print x
        exit
    }'
}

accepted_frames () {
    local start="$1"
    local end="$2"

    local t0
    local t1

    t0=$(get_time "$start")
    t1=$(get_time "$end")

    python3 - "$t0" "$t1" <<'PY'
import sys
t0=float(sys.argv[1])
t1=float(sys.argv[2])

# trajectory output every 100 steps * 0.001 ps = 0.1 ps
print(int(round((t1-t0)/0.1)))
PY
}

echo "============================================================"
echo " Building accepted QM/MM trajectory"
echo "============================================================"

cat > "$OUT/make_combined.in" <<EOF2
parm $TOP

# NPT/01: accepted 8.0 ps
trajin $ROOT/NPT/01/PeOpgD_QMMM_NPT50.nc 1 80 1

# NPT/02: accepted 3.0 ps
trajin $ROOT/NPT/02/PeOpgD_QMMM_NPT02.nc 1 30 1
EOF2

TOTAL_FRAMES=110

# ------------------------------------------------------------
# NVT/00
# Old NVT/01 renamed to 00, therefore filenames still say NVT01
# ------------------------------------------------------------
if [[ -f "$ROOT/NVT/00/PeOpgD_QMMM_NVT01.nc" && \
      -f "$ROOT/NVT/00/start.rst7" && \
      -f "$ROOT/NVT/00/PeOpgD_QMMM_NVT01.rst7" ]]; then

    N=$(accepted_frames \
        "$ROOT/NVT/00/start.rst7" \
        "$ROOT/NVT/00/PeOpgD_QMMM_NVT01.rst7")

    echo "NVT/00 accepted frames: $N"

    echo "trajin $ROOT/NVT/00/PeOpgD_QMMM_NVT01.nc 1 $N 1" \
        >> "$OUT/make_combined.in"

    TOTAL_FRAMES=$((TOTAL_FRAMES + N))
fi

# ------------------------------------------------------------
# NVT/01
# ------------------------------------------------------------
if [[ -f "$ROOT/NVT/01/PeOpgD_QMMM_NVT01.nc" && \
      -f "$ROOT/NVT/01/start.rst7" && \
      -f "$ROOT/NVT/01/PeOpgD_QMMM_NVT01.rst7" ]]; then

    N=$(accepted_frames \
        "$ROOT/NVT/01/start.rst7" \
        "$ROOT/NVT/01/PeOpgD_QMMM_NVT01.rst7")

    echo "NVT/01 accepted frames: $N"

    echo "trajin $ROOT/NVT/01/PeOpgD_QMMM_NVT01.nc 1 $N 1" \
        >> "$OUT/make_combined.in"

    TOTAL_FRAMES=$((TOTAL_FRAMES + N))
fi

# ------------------------------------------------------------
# NVT/02
# ------------------------------------------------------------
if [[ -f "$ROOT/NVT/02/PeOpgD_QMMM_NVT02.nc" && \
      -f "$ROOT/NVT/02/start.rst7" && \
      -f "$ROOT/NVT/02/PeOpgD_QMMM_NVT02.rst7" ]]; then

    N=$(accepted_frames \
        "$ROOT/NVT/02/start.rst7" \
        "$ROOT/NVT/02/PeOpgD_QMMM_NVT02.rst7")

    echo "NVT/02 accepted frames: $N"

    echo "trajin $ROOT/NVT/02/PeOpgD_QMMM_NVT02.nc 1 $N 1" \
        >> "$OUT/make_combined.in"

    TOTAL_FRAMES=$((TOTAL_FRAMES + N))
fi

cat >> "$OUT/make_combined.in" <<EOF2

trajout $OUT/PeOpgD_accepted_combined.nc netcdf

run
quit
EOF2

echo
echo "Total accepted frames : $TOTAL_FRAMES"

python3 - "$TOTAL_FRAMES" <<'PY'
import sys
n=int(sys.argv[1])
print(f"Total QM/MM time      : {n*0.1:.1f} ps")
PY

echo
echo "CPPTRAJ input:"
cat "$OUT/make_combined.in"

echo
echo "Creating combined trajectory..."
cpptraj -i "$OUT/make_combined.in" > "$OUT/make_combined.log"

# ============================================================
# RMSD analyses
# ============================================================

cat > "$OUT/rmsd_all.in" <<EOF2
parm $TOP
trajin $OUT/PeOpgD_accepted_combined.nc

reference $REF [MIN04]

# ============================================================
# 1. Protein C-alpha
# ============================================================
autoimage
rms Protein_CA ref [MIN04] :1-493@CA \
    out $OUT/RMSD_protein_CA.dat
run
clear actions

# ============================================================
# 2. Protein heavy atoms
# ============================================================
autoimage
rms Protein_noH ref [MIN04] :1-493&!@H= \
    out $OUT/RMSD_protein_noH.dat
run
clear actions

# ============================================================
# 3. Long carbohydrate chain
# ============================================================
autoimage
rms Sugar1_noH ref [MIN04] :494-522&!@H= \
    out $OUT/RMSD_sugar1_noH.dat
run
clear actions

# ============================================================
# 4. Short carbohydrate chain
# ============================================================
autoimage
rms Sugar2_noH ref [MIN04] :523-529&!@H= \
    out $OUT/RMSD_sugar2_noH.dat
run
clear actions

# ============================================================
# 5. Total solute heavy atoms
# ============================================================
autoimage
rms Total_noH ref [MIN04] :1-529&!@H= \
    out $OUT/RMSD_total_noH.dat
run
clear actions

# ============================================================
# 6. Total heavy atoms after protein C-alpha alignment
# ============================================================
autoimage
rms Protein_CA_fit ref [MIN04] :1-493@CA
rms Total_noH_protfit ref [MIN04] :1-529&!@H= nofit \
    out $OUT/RMSD_total_noH_protein_aligned.dat
run

quit
EOF2

echo
echo "Calculating RMSDs..."
cpptraj -i "$OUT/rmsd_all.in" > "$OUT/rmsd_all.log"

echo
echo "============================================================"
echo " RMSD analysis complete"
echo "============================================================"

wc -l "$OUT"/RMSD_*.dat

echo
echo "Files written to:"
echo "$OUT"
