# PeOpgD — finish PBMETAD electronic descriptors, segments 01–10

This add-on intentionally uses the **already installed, cluster-tested** V3, RESP,
export_qtaim and Multiwfn scripts. Do not re-extract the original V3 archive over
your installation: that would undo the PySCF compatibility fixes and invalidate
existing cache/protocol hashes. No changes are made to trajectories, existing
validated chunks, or existing charge results.

## Install / census

Download and transfer the archive to the HPC. From MTD_WT:

```bash
cd /home/santi/PeOpgD/newqmmm/OPES_1D/MTD_WT
tar -xzf ~/PeOpgD_PBMETAD_finish.tar.gz
cp PeOpgD_PBMETAD_finish/{pbmetad_finish.py,run_aim_batch.sbatch} PeOpgD_electronic_v3/
cd PeOpgD_electronic_v3
source ~/venvs/gpu4pyscf-cu12/bin/activate
unset PYTHONPATH
python pbmetad_finish.py audit
squeue -u "$USER"
```

Check the exact NetCDF frames, provenance, strictly converged vs provisional SCF,
retained wavefunctions (WF), successful advanced V3 records, RESP PASS and AIM PASS.
If the census reports changed source provenance, missing original checkpoints,
ambiguous NC filenames, or gaps in 01–08, inspect before proceeding. A unique NC
per folder suffices; otherwise complete trajectories.tsv using segment + tab +
filename (one entry per segment). Do not alter source files to match hashes.
Freeze all ten trajectories before analysis.

## 09–10: new SCF checkpoints, GPU only

```bash
python pbmetad_finish.py prepare-gpu
bash -n run_relay_0910.sbatch
SMOKE=$(sbatch --parsable --array=9-10%2 --export=ALL,MODE=smoke run_relay_0910.sbatch)
SMOKE=${SMOKE%%;*}
echo "$SMOKE"
sacct -j "$SMOKE" --format=JobID,State,Elapsed,ExitCode
```

The smoke must complete for both segments (three frames each).
The copied launcher keeps the installed original GPU, Hamiltonian, selection,
geometry and duplicate audit protocol. It requests methionine and one GPU per task,
as in original V3. Choose a different node/GRES only after checking its compatibility.
The copied launcher changes only the array/segment guard and the runner hash path;
it does not alter 01–08. If only one of 09–10 is incomplete, submit that index alone.
If the installed launcher isn't recognized, stop rather than patching blindly.

```bash
GPU_JOB=$(sbatch --parsable --array=9-10%2 --export=ALL,MODE=production,CHUNK=25 run_relay_0910.sbatch)
GPU_JOB=${GPU_JOB%%;*}
POP_JOB=$(sbatch --parsable --partition=cpu --array=9-10%2 --dependency=aftercorr:$GPU_JOB --export=ALL,MODE=production,TAG=standard_v3fix run_analysis.sbatch)
echo "$GPU_JOB $POP_JOB"
```

Only after both corresponding GPU and CPU tasks complete, use:

```bash
python pbmetad_finish.py audit
python merge_v3.py results_production_v3 --tag standard_v3fix --segments 01 02 03 04 05 06 07 08 09 10
```

This merges the existing V3 standardfix data and new 09–10 records. If any earlier
segment lacks advanced results but its SCF is complete, submit only that segment
with `run_analysis.sbatch` and TAG=standard_v3fix, after confirming the old job is
stopped. Do not change the standard_v3fix script or PySCF hashes. All frames,
including alternative protonation structures, are retained. The final coverage
requires all ten segments, while provisional SCF records remain flagged.

## RESP: all strictly converged frames without a new SCF

After all V3 checkpoints are ready, choose a new manifest name if it already exists:

```bash
python resp_production.py prepare --segments 01 02 03 04 05 06 07 08 09 10 --chunk 50 --manifest through10_final.json
N=$(python -c 'import json;print(len(json.load(open("results_resp_v1/through10_final.json"))["tasks"]))')
sbatch --array=1-${N}%4 --export=ALL,RESP_MANIFEST=through10_final.json run_resp.sbatch
```

After completion:

```bash
python resp_production.py merge --manifest through10_final.json
```

PASS caches with matching source spec are skipped. The three RESP restraint
strengths and original ESP points are preserved. No SCF is repeated. If the
protocol/hash check fails, do not overwrite config.json; check the installed
version, otherwise use a separate result directory. If any strict checkpoint is
missing, resolve it before submission. One can first complete 01–08 using a
distinct manifest and wait for that job to finish before the final 01–10 manifest.

## AIM / QTAIM: all strict frames, CPU only, export on demand

The three previously validated AIM results are reused from aim_selected
if the frame identity and checkpoint match. The existing Multiwfn mixed-grid
refined-boundary protocol and parser are unchanged (medium, 0.1 bohr).
The previous validated durations were 12:41, 14:32 and 13:35 per frame on 8 CPU.
~3000 frames would cost ~680 serial job-hours, or ~5400 CPU-core-hours before
overheads. Four concurrent jobs use 32 CPU; use more only if capacity permits.
The archive does not attempt to redo basin integration with Critic2.

```bash
export MULTIWFN_EXE="$HOME/software/multiwfn/Multiwfn_2026.11.29_bin_Linux_noGUI/Multiwfn_noGUI"
test -x "$MULTIWFN_EXE"
export Multiwfnpath="$(dirname "$MULTIWFN_EXE")"
python pbmetad_finish.py prepare-aim --segments 01 02 03 04 05 06 07 08 --name aim_0108
```

One short pilot array task (up to five frames) is recommended first. Choose a
fresh manifest name if coverage changes; manifests are immutable. If the pending
manifest is empty, do not submit any jobs.

```bash
export AIM_PENDING=aim_0108_pending.txt AIM_GROUP=5
P=$(wc -l < "$AIM_PENDING")
N=$(( (P+AIM_GROUP-1)/AIM_GROUP ))
echo "Pending frames=$P, array blocks=$N"
sbatch --array=1 --export=ALL run_aim_batch.sbatch
```

Inspect the pilot's output/error and new per-frame quality file. When the pilot
completes successfully, submit the entire array (the five successful frames skip):

```bash
sbatch --array=1-${N}%4 --export=ALL run_aim_batch.sbatch
```

Each task processes up to five frames sequentially, with one lock per frame and
one clean Multiwfn attempt per calculation. A failed frame is recorded and the
task continues with its other frames. Each export is generated from the saved
embedded, strictly converged occupied density; no fresh QM calculation or GPU.
An existing invalid/partial export or invalid COMPLETE is not overwritten.
Rerun an incomplete block or use a new pending manifest; ensure no overlapping
AIM jobs using the same frame/tag. Five frames typically take ~1.1 hours per task.
The CPU runner does not impose a new wall-time limit; local partition policies apply.

Once V3 09–10 are complete and previous AIM arrays have stopped:

```bash
python pbmetad_finish.py prepare-aim --segments 01 02 03 04 05 06 07 08 09 10 --name aim_0110
export AIM_PENDING=aim_0110_pending.txt AIM_GROUP=5
P=$(wc -l < "$AIM_PENDING")
N=$(( (P+AIM_GROUP-1)/AIM_GROUP ))
echo "Pending frames=$P, array blocks=$N"
# Only run if P > 0:
sbatch --array=1-${N}%4 --export=ALL run_aim_batch.sbatch
# At completion:
python merge_aim.py --manifest aim_0110_all.txt
```

The original 3 pilot frames remain in the full manifest; the pending manifest
only schedules missing strict AIM frames. The original parser retains raw and
normalized AIM charges and checks electron conservation, all 113 basins and
unassigned charge. A provisional/non-strict SCF frame is listed separately in
the excluded manifest, not silently discarded or accepted as strict. Individual
grid convergence remains to be confirmed on selected RC/TS/PC geometries; the
medium grid passing charge conservation is not proof of atom-level convergence.

IBO/ELF cubes should still be generated only for representative geometries
(large outputs). Bond-critical-point topology is distinct from AIM basin charges;
do not infer BCP descriptors from AIM populations.

## Export final merged results

After all jobs stop, confirm every coverage table:

```bash
python pbmetad_finish.py audit
python merge_v3.py results_production_v3 --tag standard_v3fix --segments 01 02 03 04 05 06 07 08 09 10
python resp_production.py merge --manifest through10_final.json
python merge_aim.py --manifest aim_0110_all.txt
tar -czf PeOpgD_PBMETAD_electronic_01-10.tar.gz \
  results_production_v3/COMBINED_V3_standard_v3fix.csv \
  results_production_v3/ATOMIC_V3_standard_v3fix.csv \
  results_production_v3/COVERAGE_standard_v3fix.csv \
  results_production_v3/SCF_RETRY.csv \
  results_resp_v1/RESP_ATOMIC.csv \
  results_resp_v1/RESP_QUALITY.csv \
  results_resp_v1/RESP_COVERAGE.csv \
  aim_selected/AIM_ATOMIC_medium.csv \
  aim_selected/AIM_QUALITY_medium.csv \
  aim_0110_all.txt aim_0110_excluded_nonstrict.txt
```

## Validation

Python compilation, bash syntax, synthetic NetCDF census, source guard, original
launcher preservation, strict-only AIM manifest, missing checkpoint rejection,
manifest idempotency, and mocked batch-index mapping tested locally. Actual
AMBER, PySCF, Multiwfn and SLURM execution must be verified on methionine.
