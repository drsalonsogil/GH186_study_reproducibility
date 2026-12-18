# 14 — PeOpgD cluster-model calculations

## Scope and scientific status

This is the curated, reproducible calculation archive for the PeOpgD GH186
cluster-model study. Original calculation files are unchanged under
`source/`. `geometries/` contains the six selected **ORCA input geometries**
(copy, no coordinate changes), and `results/` contains regenerated tables.
The archive is not a DFT optimization, Hessian, or IRC study.

The MLIP route was obtained from a relaxed combined-coordinate scan (101
points), followed by a discrete greedy three-distance search from scan step 43
(49 complete macro-steps, nine candidates each). The lowest-energy constrained
MLIP candidate is carried to the next macro-step. This is not a globally
optimized or symmetrically refined minimum-energy path. The ten-distance
product-side scan (132 points) starts from original scan step 95. No assignment
of the product-side terminal scan frame to a separately optimized product is
made merely from its energy or filename.

DFT single points were evaluated on the matched MLIP geometries using the
original ORCA inputs. The archived completed path points are 1–13; inputs for
points 14–23 are retained and explicitly marked incomplete if no normal final
single point exists. Steps 24–49 are MLIP only unless further data are
documented. The local maximum of completed DFT points is step 9, 21.10336
kcal/mol above MC. The MLIP maximum is step 10; these maxima refer to distinct
geometries. No first-order stationary-point classification, full activation
free energy, or global DFT barrier is established by these data.

| Selected label | MLIP source | DFT source |
|---|---|---|
| MC | opt-MC optimized structure | MC-orca |
| preTSclu | step 8, candidate 0 | mep-008 |
| TSclu | step 9, candidate 0 | mep-009 |
| postTSclu | step 10, candidate 6 | mep-010 |
| PC-1 | opt-PC-1 optimized structure (Asp304 (D304) base, confirmed by construction mapping) | PC-1-orca |
| PC-2 | opt-mh1 optimized structure (Glu389 (E389) alternative base, author-confirmed) | PC-2-orca |

## Units and definitions

Coordinates and distances: Angstrom. Indices below are **zero-based**;
add one for one-based XYZ positions.

- d1 = d(O531,C541): glycosidic C–O cleavage.
- d2 = d(H224,O531): proton transfer to leaving group.
- d3 = d(O216,H224): acid donor O–H, monitored rather than constrained.
- d4 = d(C541,O766): nucleophilic approach.

The original CV3 code/CSV calls the nucleophile approach distance `d3`;
the derived tables call it `d4` consistently with the SI. The initial combined
CV is d1−d2−d4. The product-side ten-term CV is defined exactly in the archived
script and summary, including both glycosidic distances. Residue names and the labelled construction structure are provided in CONSTRUCTION.md and provenance/construction/. Do not infer residue identities from unlabelled XYZ atom order alone.

MLIP potential energies are read from runtime CSV/JSON; DFT energies are the
last `FINAL SINGLE POINT ENERGY` of normal ORCA outputs. **Both derived relative
columns use the same verified MC geometry**, with separate energy zeros for
each method (eV × 23.060547830619, Eh × 627.509474). The original first relaxed
scan point was a different energy reference; the difference is recorded in
`provenance/reference_energies.json`. Missing DFT entries are empty, not zero.

## Method and evidence

MACE-MH-0, requested `rgd1_b3lyp` head, float64, neutral singlet, nonperiodic
1144-atom clusters. MC and products used FIRE (up to 150 steps) then LBFGS
(up to 1200 steps, 0.03 eV/Angstrom target). The scan/path scripts use the
archived settings (FIRE up to 150, 0.08 target; LBFGS up to 800, 0.02 target).
The actual optimization summary and logs take precedence over script defaults.

ORCA inputs specify PBE/def2-SVP, TightSCF, DEFGRID2, RI and CPCM; compare the
complete archived input and `provenance/orca_input_signatures.tsv` for actual
CPCM settings and any differences. Original site launchers are not portable.
The selected-state geometries are checked against the original MLIP outputs
using a proper rigid-body Kabsch RMSD with matching element sequence and
reactive-distance checks. Same element sequence is not in itself proof of
atom-to-residue identity; preserve original atom ordering.

The 41 frozen indices differ between some optimization summaries. The exact
lists and the geometry-based spatial comparison are recorded under
`provenance/frozen_indices/`, `frozen_boundary_summary.tsv` and
`frozen_boundary_matches.tsv`. An unmatched boundary is not repaired or
silently harmonized. Consult the review notes; a same-position/same-element
match supports but does not independently prove equivalent residue mapping.
Reproduction applies the recorded per-calculation restrictions.

## Contents

- `source/construction/`: original PDB/XYZ preparation intermediates;
  `CONSTRUCTION.md` and `provenance/construction/`: residue mapping, catalytic Asp392 restoration,
  fixed-atom identity, and construction-to-optimization validation.
- `source/orca-clusters/opt-mace/opt-mh1/`: optimization evidence, raw source
  scripts, two original scans and their CSV, summary, trajectories and logs.
- `source/orca-clusters/opt-mace/path-search/`: original seed, greedy search
  script, all 49 complete candidate tables, 441 individual optimized candidate
  geometries and FIRE/LBFGS logs, 49 selected geometries and selected aggregate.
- `source/orca-clusters/` and `source/path-search/`: ORCA XYZ, inputs, logs
  for MC, products and all 23 path evaluations, original manifest and available
  small submission scripts/diagnostics.
- `replay_inputs/`: derived first FIRE frames if ASE was available; their
  source and matches are recorded explicitly, not represented as original input
  files unless validated.
- `results/`: selected structures, matched MLIP/DFT profile, all-candidate
  data and the two scan profiles.
- `provenance/source_files.tsv`: original-to-staged file map and SHA-256,
  `model_checkpoints.tsv`: exact required checkpoint hashes;
  `review_notes.txt` and `build_summary.json`: validation and outstanding issues.
- `SHA256SUMS`: every staged file except the checksum list itself.
- `REPLAY.md`, `scripts/`: reconstruction, analysis, verification, replay.

The redundant all-candidate aggregate (individual candidates retained), the
incomplete step 50, large ORCA wavefunctions/density/restart files, and
optimizer pickle restarts are not necessary for replaying this recorded route
and are not redistributed. They remain in the untouched original archive.
The exact checkpoint is not copied by default: obtain it by its recorded
SHA-256 and confirm the model license before redistribution; include a single
copy per distinct hash only where permitted. Do not execute arbitrary pickle
files. The finished optimization geometries, raw outputs and scripts allow
verification without loading any model or running new electronic calculations.

## Verify and regenerate plots

From this section:

```bash
python scripts/verify_cluster_section.py --section .
python scripts/plot_profiles.py --section . --out /path/to/fresh/figures
```

Python >=3.10 and NumPy are required for verification; matplotlib for plotting.
ASE with MACE/PyTorch and the exact licensed model checkpoint are required for
MLIP replay, and the original ORCA version and its dependencies for DFT replay.
The archived software versions should be verified before an exact rerun; an
environment installed now is not proof of the historical environment.

## Publication checklist

Review the build notes; confirm physical frozen-boundary equivalence or
explicitly describe differences; the labelled input and atom-to-residue mapping are archived (see CONSTRUCTION.md);
exact original extraction/capping commands and any unresolved optimizer input
provenance remain to be documented; inspect source paths and
license before public release; provide model access by hash; keep the SI consistent with the DFT-selected TSclu at step 9, not step 10. Do not publish a claim that the
DFT maximum is a Hessian-validated transition state. Retain all original data
on the HPC or an institutional archive.

