#!/usr/bin/env bash
# Run from the prepared directory, not the source US/04.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode=${1:---dry-run}
[[ "$mode" == --dry-run || "$mode" == --submit ]] || { echo "Use --dry-run or --submit"; exit 2; }
for f in run.sbatch qmmm.in system.prmtop plumed.dat start.rst7 RC_reference.pdb PATH_3CV_REFERENCE.dat preorg_settings.json auxiliary_contacts.csv; do
  [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
if [[ -e submitted.jobid || -e HILLS_PREORG || -e COLVAR_PREORG ]]; then
  echo "This folder already contains a run or submission. Refusing duplicate job."
  exit 1
fi
if grep -En '^[[:space:]]*[[:alnum:]_]+:[[:space:]]*(UPPER_WALLS|LOWER_WALLS|RESTRAINT|MOVINGRESTRAINT|PBMETAD)\b' plumed.dat; then
  echo "Unexpected restraint/bias detected"; exit 1
fi
if grep -En 'MTD_WT/(0[1-9]|10)(/|\b)|MTD_WT/US/|HILLS|COLVAR_PBMTD|\bcd[[:space:]]+\.\.' run.sbatch; then
  echo "Review copied launcher's hard-coded paths/history before submitting."; exit 1
fi
# A typed Slurm GRES requests the H200 NVL model, not an arbitrary GPU.
args=(--partition=gpu --nodelist=tryptophane --gres=gpu:nvidia_h200_nvl:1 --time="${PREORG_WALLTIME:-48:00:00}" --job-name=PeOpgD_PREORG --chdir="$PWD" --output="$PWD/preorg.%j.out" --error="$PWD/preorg.%j.err" --parsable "$PWD/run.sbatch")
printf 'sbatch '; printf '%q ' "${args[@]}"; printf '\n'
if [[ "$mode" == --submit ]]; then
  job=$(sbatch "${args[@]}")
  printf '%s\n' "$job" > submitted.jobid
  echo "Submitted PeOpgD_PREORG: $job"
fi
