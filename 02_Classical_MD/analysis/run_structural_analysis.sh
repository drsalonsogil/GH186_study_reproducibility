#!/bin/bash
set -euo pipefail

TOP="topology/PeOpgD_min04_TIP3P_oct10_v2.prmtop"
REF="minimization/solvent/min06_unrestrained.rst7"

INFO="analysis/glucan_resinfo.txt"

mapfile -t GMOL < <(
    awk '$1 ~ /^[0-9]+$/ && $1>=494 && $1<=529 {print $7}' "$INFO" |
    sort -nu
)

if [ "${#GMOL[@]}" -ne 2 ]; then
    echo "ERROR: expected exactly 2 glucan molecules, found ${#GMOL[@]}"
    printf 'Molecules: %s\n' "${GMOL[*]}"
    exit 1
fi

M1="${GMOL[0]}"
M2="${GMOL[1]}"

RANGE1=$(awk -v m="$M1" '
    $1 ~ /^[0-9]+$/ && $1>=494 && $1<=529 && $7==m {
        if(min=="" || $1<min) min=$1
        if(max=="" || $1>max) max=$1
    }
    END {print min "-" max}
' "$INFO")

RANGE2=$(awk -v m="$M2" '
    $1 ~ /^[0-9]+$/ && $1>=494 && $1<=529 && $7==m {
        if(min=="" || $1<min) min=$1
        if(max=="" || $1>max) max=$1
    }
    END {print min "-" max}
' "$INFO")

echo "Glucan chain 1: molecule $M1, residues $RANGE1"
echo "Glucan chain 2: molecule $M2, residues $RANGE2"

IN="analysis/rmsd_rmsf_full_equil.in"

cat > "$IN" <<EOT
parm $TOP

reference $REF [MIN]

# Canonical continuous equilibration only
trajin equilibration/heat01b_10to300_relay.nc
trajin equilibration/npt01_300K_relay5.nc
trajin equilibration/npt03_300K_relay_flat.nc
trajin equilibration/npt04_300K_relay_distang.nc

autoimage anchor :1-493

# ============================================================
# GLOBAL ALIGNMENT: protein backbone -> minimized model
# This transformation is inherited by subsequent nofit analyses.
# ============================================================

rms ProtBB ref [MIN] :1-493@C,CA,N \
    out analysis/rmsd_protein_backbone_vs_min.dat

rms ProtHeavy ref [MIN] :1-493&!@H= nofit \
    out analysis/rmsd_protein_heavy_vs_min.dat

# ============================================================
# GLUCAN CHAINS RELATIVE TO PROTEIN
# no extra fit: detects movement/reorientation relative to enzyme
# ============================================================

rms Chain1_ProtFit ref [MIN] ^${M1}&:494-529&!@H= nofit \
    out analysis/rmsd_glucan_chains_protfit.dat

rms Chain2_ProtFit ref [MIN] ^${M2}&:494-529&!@H= nofit \
    out analysis/rmsd_glucan_chains_protfit.dat

# ============================================================
# INTERNAL GLUCAN RMSD
# Best fit each glucan itself; nomod leaves trajectory unchanged
# ============================================================

rms Chain1_Self ref [MIN] ^${M1}&:494-529&!@H= nomod \
    out analysis/rmsd_glucan_chains_self.dat

rms Chain2_Self ref [MIN] ^${M2}&:494-529&!@H= nomod \
    out analysis/rmsd_glucan_chains_self.dat

# ============================================================
# RMSF AFTER PROTEIN-BACKBONE ALIGNMENT
# ============================================================

atomicfluct ProtRMSF \
    out analysis/rmsf_protein_heavy_byres.dat \
    :1-493&!@H= byres

atomicfluct SugarRMSF \
    out analysis/rmsf_sugars_heavy_byres.dat \
    :494-529&!@H= byres

atomicfluct StructuralRMSF \
    out analysis/rmsf_structural_model_1-798_byres.dat \
    :1-798&!@H= byres

atomicfluct CrystalWaterRMSF \
    out analysis/rmsf_crystal_waters_O_byres.dat \
    :531-798@O byres

atomicfluct CaRMSF \
    out analysis/rmsf_Ca.dat \
    :530 byatom

atomicfluct SodiumRMSF \
    out analysis/rmsf_Na.dat \
    :799-810 byatom

# ============================================================
# PER-RESIDUE RMSD VS MINIMIZED STRUCTURE
# no per-residue refit; protein-aligned coordinate frame
# ============================================================

rms PerResVsMin ref [MIN] :1-798&!@H= nofit \
    perres \
    perresout analysis/rmsd_perres_vs_min_timeseries.dat \
    perresavg analysis/rmsd_perres_vs_min_average.dat \
    range 1-798 \
    perresmask "&!@H="

EOT

# Individual sugar RMSD, all 36 carbohydrate residues.
# Two definitions:
#   _rel  = position/orientation relative to protein
#   _self = internal distortion of that monosaccharide
for r in $(seq 494 529); do
    echo "rms G${r}_rel ref [MIN] :${r}&!@H= nofit out analysis/rmsd_sugar_subunits_protfit.dat" >> "$IN"
    echo "rms G${r}_self ref [MIN] :${r}&!@H= nomod out analysis/rmsd_sugar_subunits_self.dat" >> "$IN"
done

cat >> "$IN" <<'EOT'

run
EOT

cpptraj -i "$IN" > analysis/rmsd_rmsf_full_equil.log

echo
echo "Structural analysis finished."
echo "Chain 1: molecule $M1 residues $RANGE1"
echo "Chain 2: molecule $M2 residues $RANGE2"
