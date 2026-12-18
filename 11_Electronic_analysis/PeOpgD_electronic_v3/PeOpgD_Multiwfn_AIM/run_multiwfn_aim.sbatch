#!/bin/bash
#SBATCH --job-name=PeOpgD_AIM_MW
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=1-3%3
#SBATCH --output=aim_mw.%A_%a.out
#SBATCH --error=aim_mw.%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
base=$PWD
root=$(realpath "${AIM_ROOT:-aim_selected}")
manifest=${MANIFEST:-aim_frames.txt}
tag=${AIM_TAG:-medium}
quality=${GRID_OPTION:-2}
[[ $tag =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
case "$quality" in 2|3) ;; *) echo 'GRID_OPTION must be 2 or 3'; exit 2;; esac
mapfile -t frames < <(awk 'NF && $1 !~ /^#/ {print $1}' "$manifest")
i=${SLURM_ARRAY_TASK_ID:?}
(( i>=1 && i<=${#frames[@]} )) || exit 2
frame=${frames[i-1]}
[[ $frame =~ ^[0-9]{2}_[0-9]{3,}$ ]] || exit 2
exe=${MULTIWFN_EXE:?Export MULTIWFN_EXE before sbatch}
exe=$(realpath "$exe"); test -x "$exe"
export Multiwfnpath="${Multiwfnpath:-$(dirname "$exe")}"; test -d "$Multiwfnpath"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OMP_STACKSIZE=256M MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -s unlimited
src="$root/$frame"
for f in embedded.molden atom_mapping.csv metadata.json; do test -s "$src/$f"; done
out="$src/multiwfn_$tag"
if [[ -f "$out/COMPLETE" ]]; then echo "Already complete: $out"; exit 0; fi
# Use a clean working directory to avoid Multiwfn reuse prompts and preserve failed logs.
mkdir -p "$out"
work=$(mktemp -d "$out/attempt_${SLURM_JOB_ID}_${i}_XXXXXX")
cd "$work"
ln -s "$src/embedded.molden" embedded.molden
printf '17\n1\n1\n%s\n7\n2\n1\n-10\nq\n' "$quality" > menu.in
printf 'executable=%s\nMultiwfnpath=%s\nthreads=%s\nframe=%s\ngrid_option=%s\n' "$exe" "$Multiwfnpath" "$OMP_NUM_THREADS" "$frame" "$quality" > run_info.txt
sha256sum "$exe" "$src/embedded.molden" >> run_info.txt
if [[ -f "$Multiwfnpath/settings.ini" ]]; then sha256sum "$Multiwfnpath/settings.ini" >> run_info.txt; fi
/usr/bin/time -v "$exe" embedded.molden -nt "$OMP_NUM_THREADS" < menu.in > multiwfn.out 2> multiwfn.err
args=(); if [[ $quality == 2 ]]; then args=(--expect-spacing 0.1); fi
python3 "$base/parse_aim.py" multiwfn.out --mapping "$src/atom_mapping.csv" --metadata "$src/metadata.json" --out . "${args[@]}"
for f in aim_charges.csv aim_quality.json; do cp "$f" "$out/$f.tmp"; mv "$out/$f.tmp" "$out/$f"; done
printf '%s\n' "$work" > "$out/COMPLETE"
echo "PASS $frame: $out"
