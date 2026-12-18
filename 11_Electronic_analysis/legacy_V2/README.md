# PeOpgD — complete catalytic electronic analysis + proton relay (v2)

V2: corrects AMBER input validation by setting `gamma_ln=0.0` together with `ntt=0`, removes the external O3 (8380) from dedicated relay descriptors, retains the alternate O4 branch and original geometric CV definitions, adds topology-resolved pyranose ring and second catalytic acid oxygen, and writes all atomic charges to a separate CSV. The run retains original QM/MM settings and reads original inputs without modification.

Experimental offline AMBER22/EXTERN rerun workflow. Original MTD_WT/01–07 inputs and trajectories are read-only. One SLURM GPU on methionine. A job-local copy of QM_eMMa receives an AST-checked hook after the converged SCF and gradient calculation. No new MD is performed; AMBER `imin=5,maxcyc=1` reevaluates saved frames and only the original geometries are accepted for electronic analysis. AMBER may write a separate rerun geometry; it is never used as input for subsequent analyses. Smoke test mandatory: the AMBER22 EXTERN combination has not been exercised here. If it sends multiple or zero requests per frame, the run stops without marking the chunk complete.

## Install / run

Extract into a new directory alongside the segments:

```bash
cd /home/santi/PeOpgD/newqmmm/OPES_1D/MTD_WT
mkdir -p ELECTRONIC_ANALYSIS_CATALYSIS_V2
cd ELECTRONIC_ANALYSIS_CATALYSIS_V2
tar -xzf /path/to/PeOpgD_catalysis_v2.tar.gz
# check that there is precisely one .nc per segment:
for s in 01 02 03 04 05 06 07; do ls -lh ../$s/*.nc; done
sbatch run_relay.sbatch
```

If any segment has multiple `.nc` files, create `trajectories.tsv` with one **tab-separated** row per segment (no header), e.g. `01<TAB>PeOpgD_QMMM_WT01_40ps.nc`. Use the actual file names; do not assume these names for segments 02–07. Only analyze closed, completed trajectory files. If a segment is still running, defer it. `SEGMENTS='01 02'` can restrict a job, but smoke-test every segment before including it in production.

Monitor: `squeue -u santi`; `tail -f relay.<JOBID>.out`; inspect `results_smoke_h0/<segment>/<chunk>/.qm_emma/daemon.log`, `rerun.out`, `plumed_original.log`, `plumed_relay.log`, `relay_electronic.csv`. All seven segments should have a COMPLETE marker and three frames each (or fewer if the file itself contains fewer than three). Inspect the regenerated original CVs against matching COLVAR values before committing a large allocation. Confirm the actual QM/MM cutoff, PME/embedding, charge, basis and region from `rerun.in` and `rerun.out`. `energy_Eh` is the energy returned by the embedded QM engine, not the total AMBER energy or a free energy.

```bash
# optional: test available Hirshfeld/CM5 API on same snapshots (CPU integration)
sbatch --export=ALL,HIRSHFELD=1 run_relay.sbatch
# after smoke, choose ONE production variant; h0 baseline or h1 including Hirshfeld/CM5
sbatch --export=ALL,MODE=production,HIRSHFELD=0,CHUNK=50 run_relay.sbatch
# OR, if h1 smoke succeeds and its cost is reasonable:
# sbatch --export=ALL,MODE=production,HIRSHFELD=1,CHUNK=50 run_relay.sbatch
python3 merge.py results_production_h0
```

Repeat the same production submission to resume. Keep `CHUNK` and source/code unchanged. Completed blocks are skipped, failed blocks archived and retried. Do not submit both production variants simultaneously; one GPU is sufficient. `COMBINED.csv` can be generated during a run and contains validated chunks only. All per-frame matrices are compressed NumPy `.npz` files. No dependency installation is performed automatically. Python venv must have NumPy/SciPy/ParmEd/PySCF/GPU4PySCF/CuPy. If ParmEd is missing, use an isolated local dependency directory or install into a dedicated analysis environment; do not modify the live simulation environment without reviewing dependencies. PLUMED executable assumed `/software/PLUMED_2.8.0/bin/plumed`; adjust if actual binary is elsewhere. The kernel and runtime library handling follow existing PBMetaD scripts. Source NetCDF must be AMBER NetCDF classic/64-bit-offset with full coordinates, box and time (SciPy reader). The original `plumed.dat` parser is intentionally fail-closed for unknown actions; inspect original input and add pure geometric actions explicitly if needed. Only original printed geometric columns are recomputed; no biases or HILLS are loaded. If original PLUMED requires masses, a reference with another filename, a special action, or another path, adapt the copied analysis configuration, not the original.

## Output and interpretation

- `relay_electronic.csv`: segment/frame (1-based) and actual NC time; original CVs prefixed `cv_`, 49 O–H and 21 O–O relay distances in Å, 42 relay angles in radians, 42 relay proton-transfer differences (donor minus acceptor distances) in Å, soft coordination counts with r0=1.25 Å exponent 8, closest O (unassigned beyond 1.45 Å), selected charges and bond orders.
- `capture/*.npz`: all atomic Mulliken/meta-Löwdin charges, full Mayer and symmetric Löwdin-basis Wiberg-like bond order matrices, coordinates, atomic numbers, embedded QM energy and dipole in e Å relative to first QM centre; optional Hirshfeld/CM5. Link atoms retained explicitly. `atom_mapping.csv` maps physical QM centres and caps (caps do not have AMBER atom IDs). All selected electronic properties use a strictly converged RKS density. Soft acceptance disabled and hook checks `mf.converged`.
- Fixed water charge sums preserve the original atom IDs, regardless of transfer. `smooth_relayH` is an exploratory fractional assignment using normalized exp[-12*(r-rmin)] over seven O centres and seven tracked H, only if min r <=1.45 Å; this is not an independent electronic partitioning method. Partial QM residue sums are not the total charges of truncated residues; link charges stored separately. The external O3 is excluded from dedicated descriptors. Alternative O4/H4O outside the QM mask have only geometrical information and NaN electronic values. The script validates topology names, element identities, residue IDs of waters and core QM inclusion.
- The reactive distances, angles and Mayer/Wiberg indices include C1–O5, C1–leaving O, C1–nucleophile, ring bonds, both acid oxygen–H distances and additional catalytic geometry. `catalytic_atoms.json` records topology-resolved IDs. `atomic_charges.csv` contains one row per QM atom (including caps) per frame; `merge.py` also writes `COMBINED_ATOMIC_CHARGES.csv`. Full bond-order matrices remain in NPZ. Original path geometry variables are recomputed with the original pure geometry definitions. No reweighting or interpolation is performed. Segment/time/frame provenance stays explicit (NC time can reset on restart). Proton-transfer times shorter than the trajectory output interval cannot be resolved. Use geometric/BO agreement and independent events for claims; don't equate fractional coordination or closest-O crossing with a stable intermediate.
- Full frame count, original/subset coordinates and box, physical QM centre order and positions (PBC relative to first centre), and independently calculated O–H distances must match. If not, stop and send the log. This verifies coordinate correspondence, not all details of the electrostatic embedding; compare input and original run settings, including the PME box. The original start restart is used for initializing AMBER PME. No advanced QTAIM/IBO/NBO/MBIS or functional changes in this first pass. Gradient calculation is retained because EXTERN still expects forces.

## Testing status

V2 Python compilation, shell syntax and a synthetic namelist rewrite check passed in the authoring environment. Topology-resolved atoms and the AMBER rerun still require validation on HPC. No actual AMBER/PLUMED/GPU4PySCF run or inspection of the installed engine has occurred. `patch_copy.py` is intentionally conservative and stops if engine.py differs structurally from the recovered QMEMMAEngine.compute code. If a smoke fails, send `relay.<job>.out/.err` and the failed chunk's `sander.log`, `rerun.out`, `plumed*.log`, `.qm_emma/daemon.log` (if present). Don't bypass verification to force production.
