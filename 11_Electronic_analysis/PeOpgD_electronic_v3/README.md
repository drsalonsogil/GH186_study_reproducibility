# PeOpgD electronic analysis V3 — all frames, segments 01–08

## Scope

Separate the GPU SCF reruns (one GPU and one task per segment) from CPU-only density analysis. All original V2 charges, bond orders, geometries and relay descriptors are retained. The QM region, original AMBER QM/MM Hamiltonian, electrostatic embedding, PBE/def2-SVP settings, SCF target and geometry/duplicate checks are inherited from V2. No protonation-state filter is applied. A finite soft-accepted SCF density is tagged `provisional_nonconverged`; if one duplicate is strictly converged it is preferred. A genuinely failed SCF, nonfinite density, wrong geometry or inconsistent converged duplicate still stops that chunk rather than fabricating a result.

This is a new directory, not an in-place migration of the V2 results. The engine is copied into a job-local directory before patching. The two small electronic captures are retained per frame, but only the selected wavefunction is retained after a chunk is validated. Incomplete chunks are archived on restart. Do not mix protocols or chunk sizes in a single result directory. Use the same command to resume; only incomplete chunks are rerun. No unsafe SCF caching is introduced: AMBER can call the engine twice per frame, and the original duplicate audit is retained.

## Install and source inventory

Place the archive in the MTD_WT directory and extract it, or copy it there from your laptop.

```bash
cd /home/santi/PeOpgD/newqmmm/OPES_1D/MTD_WT
tar -xzf ~/PeOpgD_electronic_v3.tar.gz
cd PeOpgD_electronic_v3
source ~/venvs/gpu4pyscf-cu12/bin/activate
unset PYTHONPATH
python preflight.py
python validate_local.py
sinfo -N -n methionine -o '%N %c %m %G %t'
df -h .
```

If a segment has multiple NetCDF files, provide `trajectories.tsv` with one tab-separated line per segment, e.g. `01<TAB>PeOpgD_QMMM_WT01_40ps.nc`. The runner refuses ambiguous trajectories. The exact segment 08 file and frame count are detected on the cluster, not assumed. Check disk quota and availability of 32 CPU cores, 128 GB host memory and eight GPU allocations before production. An example 1051-AO/218-occupied-orbital checkpoint takes ~10.67 MB before overhead. The eight-segment run may need ~22 GB of selected wavefunctions if 08 has 500 frames; allow ample additional space for logs, temporary duplicate checkpoints and interrupted chunks (40–60 GB recommended).

## Smoke tests

```bash
SMOKE=$(sbatch --parsable --array=1-8%8 --export=ALL,MODE=smoke run_relay.sbatch)
SMOKE=${SMOKE%%;*}
echo "$SMOKE"
sacct -j "$SMOKE" --format=JobID,State,Elapsed,ExitCode
```

When the SCF smoke tasks finish, run the CPU stage. The CPU partition is intentionally not hardcoded; the default partition may work or specify `--partition=<your CPU partition>`. `sinfo -o '%P %a %l %D %G'` lists partitions. No GPU is requested in run_analysis.sbatch.

```bash
sbatch --array=1-8%8 --export=ALL,MODE=smoke run_analysis.sbatch
# after completion
python merge_v3.py results_smoke_v3
# grid sensitivity on identical wavefunctions; does not repeat SCF
sbatch --array=1-8%8 --export=ALL,MODE=smoke,GRID_LEVEL=4,ESP_POINTS=96,TAG=fine run_analysis.sbatch
# after completion
python compare_grids.py results_smoke_v3
```

The smoke uses 3 frames per segment. Inspect `v3scf.*.err`, `v3pop.*.err`, coverage, method statuses, ESP fit diagnostics and timings. If fine grid sensitivity is large for C1 or O5, choose a denser setting for production before comparing charges. A smoke restricted to early frames cannot validate every reactive geometry.

## Production (one GPU per segment)

```bash
GPU_JOB=$(sbatch --parsable --array=1-8%8 --export=ALL,MODE=production,CHUNK=25 run_relay.sbatch)
GPU_JOB=${GPU_JOB%%;*}
echo "$GPU_JOB"
# CPU tasks can start as soon as the corresponding GPU task completes:
POP_JOB=$(sbatch --parsable --array=1-8%8 --dependency=aftercorr:$GPU_JOB --export=ALL,MODE=production run_analysis.sbatch)
echo "$POP_JOB"
```

Specify `--partition` and/or `--time` at submission if necessary according to local policies. Each GPU task requests 1 GPU, 4 CPU cores and 16 GB RAM. Each CPU task requests 4 CPU cores and 12 GB RAM. The GPU runner uses SLURM's GPU visibility and never sets CUDA_VISIBLE_DEVICES manually. SLURM schedules actual concurrency; `%8` is a maximum, not a reservation guarantee. `aftercorr` requires successful corresponding array tasks. On failure, relaunch only affected task indices, then submit corresponding CPU tasks after their successful completion. `--retry-failed` repeats CPU method errors from saved density, not SCF. If a method/configuration changes, use a distinct TAG (merge with `--tag`). Never start a second worker on the same segment and tag. Avoid running merge concurrently with workers; use progress.py during execution.

```bash
squeue -u "$USER"
python progress.py results_production_v3
du -sh results_production_v3
# once all tasks finish
python merge_v3.py results_production_v3
```

For partial merge after jobs are stopped: `python merge_v3.py results_production_v3 --allow-partial`. Production coverage audit checks every frame against the source trajectory. A CPU method failure retains the frame and explicit error text, then exits nonzero; the merge does not silently treat it as complete. ESP quality is separately flagged even if the fit exists.

## Methods and interpretation

* Mulliken, meta-Löwdin, Mayer, Wiberg, dipole: inherited V2 definitions.
* Hirshfeld: quadrature of the actual embedded QM density using neutral spherical atomic HF reference densities in the same molecular AO basis. PySCF numerical grid level 3 by default; charge/electron conservation checked without forced normalization (0.02 e tolerance), grid sensitivity should be tested. CM5: native PySCF if available, otherwise CM5PAC parameters for H/C/N/O/S (Marenich et al., DOI 10.1021/ct200866d). The supplied V2 archive has H/C/O only. No package upgrade is required solely for the newer native Hirshfeld module.
* IAO: orthonormalized MINAO IAOs via PySCF, charge conservation, and saved-MO/density consistency check. If saved MOs differ from the actual idempotent captured density, construct its occupied natural orbitals; nonidempotent cases flagged. 2s/2p populations are atom-resolved IAO populations, not a formal hybridization assignment or NBO populations.
* ESP: deterministic multisphere surface sampling (48 directions per atom at 1.4, 1.6, 1.8 vdW radii; buried points excluded). Total charge constrained least squares; fit RMSE, relative RMS, rank, condition number and grid size exported. Fit is to the *QM-region* nuclear plus electronic potential of the embedded density, not to the total QM+MM potential. Not RESP and not exact Gaussian MK/CHELPG; use diagnostics especially for buried C1. Link hydrogen charges remain separate.
* C1 pyramidalization: distance to the plane through C2, O5, H1, and sum of the three angles at C1. Derived directly from verified QM coordinates.
* All atom charges and fragment sums use the original atom mapping; both fixed water and smooth relay-H-assigned sums are retained. All alternative protonation events are included. SCF status and method status must be used for downstream statistical sensitivity analyses.
* Checkpoint: actual AO density, occupied MO coefficients, full orbital occupations/energies, serialized molecular basis/geometry, XC and SCF status. MM coordinates/charges/zetas saved when exposed by the engine object; the source provenance and original inputs are always retained, but a checkpoint is not necessarily a standalone reconstruction of the entire embedding Hamiltonian.

## Selected-frame analysis without a new SCF

For example, the alternative protonation event in segment 04 frame 221:

```bash
python selected_orbitals.py results_production_v3 04 221 \
  --out selected/04_221 --elf --density
```

Run on CPU compute allocation, not login node. `--orbital 1 2` exports selected IBO cube files (indices are arbitrary; identify chemically relevant orbitals first from `ibo_atomic_populations.csv`). The occupied space is validated. ELF and density cubes can be imported in VMD. ELF is closed-shell, density cutoff 1e-8 e/bohr³. The default 0.25 bohr mesh is for visualization; refine with `--resolution 0.15` for selected calculations. IBO localization can be expensive for hundreds of occupied orbitals. Do not infer lone-pair identities merely from orbital numbers across frames; use atomic populations and spatial overlap. QTAIM is not implemented here; density cubes can be passed to a dedicated topological analyzer after assessing grid convergence.

## Result files

* `results_production_v3/COMBINED_V3_standard.csv` — frame-level descriptors and quality flags
* `results_production_v3/ATOMIC_V3_standard.csv` — all atom charges and 2s/2p populations
* `results_production_v3/COVERAGE_standard.csv` — expected/processed coverage
* `results_production_v3/SCF_RETRY.csv` — provisional SCF frames
* `results_production_v3/COMBINED.csv`, `COMBINED_ATOMIC_CHARGES.csv` — V2-style controls
* `results_production_v3/SEG/CHUNK/wavefunctions/` — selected per-frame wavefunctions
* `results_production_v3/SEG/CHUNK/advanced_standard/` — incremental CPU results and per-frame method errors

```bash
tar -czf PeOpgD_electronic_results_v3_01-08.tar.gz \
  results_production_v3/COMBINED_V3_standard.csv \
  results_production_v3/ATOMIC_V3_standard.csv \
  results_production_v3/COVERAGE_standard.csv \
  results_production_v3/SCF_RETRY.csv
```

## Validation and limitations

Local syntax and synthetic numerical tests are included (see validation_local.txt). Source V2 code and previous duplicate/flagged-SCF patches were inspected; actual V2 archive confirmed 113 centers, 436 electrons, H/C/O elements, and C1 H1 mapping. No PySCF, CUDA, AMBER or SLURM integration execution is possible in the authoring environment. Smoke tests on the actual cluster are essential. The engine API and segment 08 inputs are not independently verified. The CPU stage will run only after the GPU wavefunctions have been written; CPU timing and GPU throughput require measurement on methionine. No changes were made to V2 or original trajectory files.
