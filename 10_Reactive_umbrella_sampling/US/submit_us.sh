#!/usr/bin/env bash
# Run from MTD_WT/US. Uses user's proven QM/MM GPU launcher per window.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mode=${1:---dry-run}
[[ "$mode" == --dry-run || "$mode" == --submit ]] || { echo "Use --dry-run or --submit"; exit 2; }
mapfile -t wins < <(awk -F, 'NR==1{for(i=1;i<=NF;i++)if($i=="window")c=i;next}{gsub(/\r/,"",$c); print $c}' windows.csv)
[[ ${#wins[@]} -gt 0 ]] || exit 1
for w in "${wins[@]}"; do
  [[ "$w" =~ ^[0-9]+$ ]] || exit 1
  d="$PWD/$w"
  for f in run.sbatch qmmm.in system.prmtop plumed.dat start.rst7 PATH_3CV_REFERENCE.dat; do
    [[ -s "$d/$f" ]] || { echo "Missing $d/$f"; exit 1; }
  done
  if [[ -e "$d/COLVAR_US" || -e "$d/submitted.jobid" ]]; then
    echo "Already started/submitted: $d; refusing duplicate execution"; exit 1
  fi
  # Absolute segment-specific paths and reading old HILLS are red flags.
  if grep -En 'MTD_WT/(0[1-9]|10)(/|\b)|HILLS|COLVAR_PBMTD|\bcd[[:space:]]+\.\.' "$d/run.sbatch"; then
    echo "Review hard-coded/restart references in $d/run.sbatch before submitting."; exit 1
  fi
done
for w in "${wins[@]}"; do
  d="$PWD/$w"
  args=(--partition=gpu --nodelist=tryptophane --gres=gpu:nvidia_h200_nvl:1 --job-name="PeOpgD_US_$w" --chdir="$d" --output="$d/us.%j.out" --error="$d/us.%j.err" --parsable "$d/run.sbatch")
  if [[ "$mode" == --submit ]]; then
    job=$(sbatch "${args[@]}")
    printf '%s\n' "$job" > "$d/submitted.jobid"
    echo "$w $job"
  else
    printf 'sbatch '; printf '%q ' "${args[@]}"; printf '\n'
  fi
done
