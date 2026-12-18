# PeOpgD RESP production

CPU-only, single-stage, heavy-atom hyperbolic restraint, b=0.1, a=0, 0.0001, 0.0005, 0.001. Uses the identical V3 ESP shell construction and embedded QM density. No SCF, no Molden export, no atom equivalence constraints. The target is the QM-only electrostatic potential of the embedded density, not the combined QM/MM potential. Objective uses 1/2 times the sum of squared residuals (not their mean).

Copy `resp_fit.py`, `resp_production.py` and `run_resp.sbatch` into the existing V3 directory alongside the already patched `advanced.py`. Do not replace any V3 code. Activate the existing PySCF environment, unset PYTHONPATH. Run the synthetic test with `python resp_fit.py --self-test`.

## Cluster pilot
```
python resp_production.py prepare --pilot --manifest pilot.json
sbatch --array=1 --export=ALL,RESP_MANIFEST=pilot.json run_resp.sbatch
# after successful completion:
python resp_production.py merge --manifest pilot.json
```
Confirm 3/3 strict frames, 339 atomic rows, and compare the values to `aim_selected/*/resp_48.csv`. The same output root is used for production, so pilot caches are reused. The pilot merge writes the same merged filenames as production; save a separate copy if desired.

## Production
```
python resp_production.py prepare --chunk 50 --manifest manifest.json
N=$(python -c 'import json; print(len(json.load(open("results_resp_v1/manifest.json"))["tasks"]))')
sbatch --array=1-${N}%8 --export=ALL run_resp.sbatch
# monitor: squeue -u "$USER"
python resp_production.py merge --allow-partial
# after completion, require all strict frames:
python resp_production.py merge
```
Discovery uses completed V3 chunks, `relay_electronic.csv` and its selected `population_file`. Non-strict SCF frames are listed as excluded, not silently used. Strict frames missing a checkpoint abort manifest creation. Wavefunction/capture geometry, nuclear charges, energies, mapping, embedding, density trace and all charge fits are checked. The original V3 ESP is compared against `advanced_standard_v3fix/<checkpoint-stem>.json` when present at the same grid resolution; unavailable comparisons are explicitly flagged. The program writes per-frame PASS/FAIL JSON atomically, reruns failures, skips already matching PASS records, and retains tracebacks. Do not edit source inputs while running. SLURM jobs use four cores and 12 GB memory. All merged output lives in `results_resp_v1`; partial merges are explicitly incomplete, and production does not overwrite V3.

For future segments, rerun prepare using a NEW manifest name (e.g. `--manifest through09.json`) after their V3 wavefunctions are available. Submit with `--export=ALL,RESP_MANIFEST=through09.json`, and merge with `--manifest through09.json`. Existing PASS records are reused. To test 96 directions per atom and shell, use a separate output root `--out results_resp_96` and pass `RESP_OUT=results_resp_96` at submission. The restraint strength relative to data changes with the number of grid points because the objective uses a sum; grid sensitivity should take this into account. A fresh grid does not compare directly with the old 48-direction fit.

Validation here: Python compilation, bash syntax, synthetic constrained fit, mock V3 chunk discovery, merge with actual three pilot charge tables, rejection of a missing frame. PySCF is not installed in the authoring environment and the complete production path has not run on the cluster. Run the pilot first. No additional GPU calculations needed.
