# Reproduce the reported cluster-model analysis

Work in new writable scratch directories; archived scripts overwrite outputs
with the same basename. The following commands reproduce calculations, not a
new optimization of the DFT transition state. They are assembled from archived
source scripts and summaries. Review the build notes, recorded frozen masks,
and actual model hashes first. Do not assume the current environment equals
the historical one. All lengths are in Angstrom; all indices are zero-based.

Set paths (replace the checkpoint path with an authorized file whose SHA-256
matches the specific row of provenance/model_checkpoints.tsv):

```bash
export SECTION="$(realpath /path/to/GH186_study_reproducibility/14_Cluster_models)"
export SRC="$SECTION/source/orca-clusters/opt-mace"
export MODEL="/path/to/mace-mh-0.model"
sha256sum "$MODEL"
export RUN="$HOME/GH186_cluster_replay_$(date +%Y%m%d_%H%M%S)"
mkdir "$RUN"
python --version
python -c 'import ase, torch, mace; print(ase.__version__, torch.__version__, getattr(mace,"__version__","unknown"))'
```

The archived model was local; the exact file is required. If the hash table
contains different checksums, use each calculation's recorded checkpoint,
not a single substitute. Do not download or use an unverified model.

## Reproduce isolated optimizations

The files below are first archived FIRE frames, exported by the builder only
when ASE was present and the last L-BFGS frame matched the optimized geometry.
They are **derived replay inputs**; inspect matching_named_original_inputs in
provenance/optimization_initial_frames.tsv for verified original-input matches.
If absent, extract first frames from the archived .traj with ASE using the
original optimization summary's frozen indices, and compare the final frame
with the reported geometry before using. The original construction intermediates and atom mapping are archived in source/construction/ and CONSTRUCTION.md. The exact construction-to-initial-frame comparison is recorded in provenance/construction/construction_to_optimizer.tsv.

```bash
for role in MC PC-1 PC-2; do
    mkdir "$RUN/$role"
    (
        cd "$RUN/$role" || exit 1
        test -f "$SECTION/replay_inputs/${role}_FIRE_frame0.extxyz" || exit 1
        python "$SRC/opt-mh1/optimize_with_local_mh0_rgd1.py" \
          --input "$SECTION/replay_inputs/${role}_FIRE_frame0.extxyz" \
          --frozen-indices "$SECTION/provenance/frozen_indices/${role}_0based.txt" \
          --model-path "$MODEL" --head rgd1_b3lyp --dtype float64 --device cpu \
          --charge 0 --spin 1 --fire-steps 150 --fire-fmax 0.10 \
          --max-steps 1200 --fmax 0.03 --basename enzyme_local_mh0_rgd1_opt
    ) || exit 1
done
```

FIRE fmax 0.10 above is the archived optimizer script default (the isolated
summary records the final target, not this initial threshold). Read the raw
FIRE log for actual termination. Do not silently substitute a different frozen
set; original scripts prioritize frozen or move_flag arrays over the command
line, and exported replay inputs contain the summary's exact frozen mask.

## Replay the original combined-coordinate scan

```bash
mkdir "$RUN/scan-2"
cd "$RUN/scan-2" || exit 1
python "$SRC/opt-mh1/scan-2/scan_cv3_local_mh0_rgd1.py" \
    --input "$SRC/opt-mh1/scan-2/enzyme_MC_local_mh0_rgd1_opt_optimized.extxyz" \
    --frozen-indices "$SECTION/provenance/frozen_indices/scan2_seed_0based.txt" \
    --model-path "$MODEL" --head rgd1_b3lyp --device cpu --dtype float64 \
    --charge 0 --spin 1 --pair1-a 531 --pair1-b 541 --coeff1 1 \
    --pair2-a 224 --pair2-b 531 --coeff2 -1 --pair3-a 541 --pair3-b 766 --coeff3 -1 \
    --start -4.18 --stop 0.82 --nsteps 101 --scan-type relaxed \
    --prepare-mode split --carry-forward --fire-steps 150 --fire-fmax 0.08 \
    --max-steps 800 --fmax 0.02 --constraint-epsilon 1e-7
```

The archived step 43 is verified against the seed of the refined path; the
archived step 95 is verified against the input of the later ten-term scan.
Using archived seeds isolates the replay of each segment from cumulative
numerical deviations.

## Replay the discrete greedy refinement

```bash
mkdir "$RUN/path-search"
cd "$RUN/path-search" || exit 1
python "$SRC/path-search/mep_3cv_greedy_scan_local_mh0_rgd1.py" \
    --input "$SRC/path-search/enzyme_local_mh0_rgd1_cv3scan_step043.extxyz" \
    --frozen-indices "$SECTION/provenance/frozen_indices/path_search_seed_0based.txt" \
    --model-path "$MODEL" --head rgd1_b3lyp --device cpu --dtype float64 \
    --charge 0 --spin 1 --pair1-a 531 --pair1-b 541 \
    --pair2-a 224 --pair2-b 531 --pair3-a 541 --pair3-b 766 \
    --nsteps 49 --delta 0.025 --d1-mode current \
    --x-values "0 0.0125 0.025" --y-values "0 0.0125 0.025" \
    --fire-steps 150 --fire-fmax 0.08 --max-steps 800 --fmax 0.02 \
    --constraint-epsilon 1e-7 --prepare-cycles 5
```

There are 49 completed historical macro-steps. The exact original complete
runtime command/summary is missing because the run stopped during step 50;
the candidate CSVs establish the distance grid and lowest-energy selection,
and the archived script establishes the algorithm. The current mode follows
the observed prior actual d1 + 0.025. The CPU, prepare cycles and constraint
epsilon are script defaults/consistent settings; review against any scheduler
or runtime record before asserting exact execution history. Explicit masks
are recovered from seed arrays if present; if missing, the builder flags the
source fallback and any unconfirmed explicit override. A numerically identical
rerun is not guaranteed across ASE/MACE/PyTorch versions.

## Replay product-side ten-term scan

```bash
mkdir "$RUN/scan3"
cd "$RUN/scan3" || exit 1
python "$SRC/opt-mh1/scan3/scan_cv4_local_mh0_rgd1.py" \
    --input "$SRC/opt-mh1/scan3/frame_095.extxyz" \
    --frozen-indices "$SECTION/provenance/frozen_indices/scan3_seed_0based.txt" \
    --model-path "$MODEL" --head rgd1_b3lyp --device cpu --dtype float64 \
    --charge 0 --spin 1 --start -1.34 --stop 5.2 --nsteps 132 \
    --scan-type relaxed --prepare-mode split --carry-forward \
    --fire-steps 150 --fire-fmax 0.08 --max-steps 800 --fmax 0.02 \
    --constraint-epsilon 1e-7
```

The ten terms are embedded in the archived script and verified against its
runtime summary. No residue-mapping inference is needed to reproduce the CV.

## Replay DFT single points

Use the original ORCA version and compatible MPI libraries from the original
output/launchers. ORCA is not redistributed. Reuse exactly the archived inputs,
including all numerical and solvation settings, but adapt scheduler paths to
your licensed installation. Work on a compute node/allocation, not a login
node. Example for the selected DFT TS, with an absolute ORCA executable:

```bash
export ORCA="/path/to/orca"
mkdir "$RUN/dft_mep009"
cp "$SECTION/source/path-search/mep-009/mep-009.inp" "$RUN/dft_mep009/"
cp "$SECTION/source/path-search/mep-009/mep-009.xyz" "$RUN/dft_mep009/"
cd "$RUN/dft_mep009" || exit 1
"$ORCA" mep-009.inp > mep-009.out
grep 'FINAL SINGLE POINT ENERGY' mep-009.out | tail -1
grep 'ORCA TERMINATED NORMALLY' mep-009.out
```

Repeat on other archived inputs as required. Original .gbw / density files
are not needed for a fresh single point if the input specifies independent
SCF initialization; examine the complete input for any external dependencies.
The stage preserves any incomplete path calculation as incomplete; do not
substitute hypothetical energies. The scripts do not automatically submit jobs.


## Reproduce construction annotation

See CONSTRUCTION.md and run scripts/audit_construction.py on the archived originals.
