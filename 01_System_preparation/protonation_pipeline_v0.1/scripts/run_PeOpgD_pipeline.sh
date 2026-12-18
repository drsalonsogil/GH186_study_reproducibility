#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p reports work

python scripts/00_audit_pdb.py input/raw/PeOpgD.pdb \
    --json reports/PeOpgD_stage0_audit.json \
    | tee reports/PeOpgD_stage0_audit.txt

python scripts/01_build_system.py \
    --pdb input/raw/PeOpgD.pdb \
    --audit reports/PeOpgD_stage0_audit.json \
    --config config/PeOpgD.yaml \
    --output reports/PeOpgD_stage1_system.json \
    | tee reports/PeOpgD_stage1_system.txt

python scripts/02_prepare_working_pdb.py \
    --pdb input/raw/PeOpgD.pdb \
    --system reports/PeOpgD_stage1_system.json \
    --output work/PeOpgD_selective_stripped.pdb \
    --report reports/PeOpgD_stage2_prepare.json \
    | tee reports/PeOpgD_stage2_prepare.txt

python scripts/03_build_fixed_h.py \
    --pdb work/PeOpgD_selective_stripped.pdb \
    --stage2-report reports/PeOpgD_stage2_prepare.json \
    --system reports/PeOpgD_stage1_system.json \
    --output work/PeOpgD_fixedH_unresolved.pdb \
    --report reports/PeOpgD_stage3_fixedH.json \
    --tleap-log reports/PeOpgD_stage3_tleap.log \
    --work-prefix work/PeOpgD_stage3 \
    | tee reports/PeOpgD_stage3_fixedH.txt

python scripts/04_build_polar_network.py \
    --pdb work/PeOpgD_fixedH_unresolved.pdb \
    --reference-pdb input/raw/PeOpgD.pdb \
    --system reports/PeOpgD_stage1_system.json \
    --config config/PeOpgD.yaml \
    --stage3-report reports/PeOpgD_stage3_fixedH.json \
    --output reports/PeOpgD_stage4_sites.json \
    --graphml reports/PeOpgD_stage4_network.graphml \
    | tee reports/PeOpgD_stage4_network.txt

python scripts/05_score_optimize.py \
    --pdb work/PeOpgD_fixedH_unresolved.pdb \
    --reference-pdb input/raw/PeOpgD.pdb \
    --sites reports/PeOpgD_stage4_sites.json \
    --system reports/PeOpgD_stage1_system.json \
    --config config/PeOpgD.yaml \
    --output reports/PeOpgD_stage5_scored.json \
    --best-pdb work/PeOpgD_stage5_best.pdb \
    --graphml reports/PeOpgD_stage5_network.graphml \
    | tee reports/PeOpgD_stage5_scored.txt

echo
echo "PeOpgD protonation pipeline complete."
echo "Inspect: work/PeOpgD_stage5_best.pdb"
