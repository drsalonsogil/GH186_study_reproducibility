# 15. Monte Carlo conformational study

This archive preserves the three original calculation trees (under `source/`) with
their original paths relative to the author's MC_GH186 directory. It contains
structural comparisons and free-chain geometric preorganization models, not
enzyme trajectories or chemical rate calculations.

| Original tree | Role |
|---|---|
| GH186_MonteCarbo | Original, aligned and prepared crystal complexes, NAC candidate, structural analysis CSVs, plots and steric benchmark |
| GlucanMC | Exploratory V1 free-segment closure model; 10 million histories per DP and a GPU smoke run |
| GlucanMC_V2/GlucanMC_GPU_v2 | V2 intact-chain cyclization model; rectangular/fixed-N run, guided X=29 run, CPU validation, GPU smoke run, island checkpoints and analysis scripts |

## Method and archived outcomes

V1 treats the donor at the reducing end; V2 includes the actual leaving oxygen
of residue X+1 and a remaining linear tail y, with N=X+y. V2 employs sequential
importance sampling with generalized Rosenbluth weights, systematic resampling,
independent islands and an optional positive importance guide. See original
READMEs and code for estimator details and limitations.

Both models use a rigid glucose template, a provisional periodic local
torsional potential (not a fitted PMF), 300 K, 3.4 Å nonneighbor ring-center
exclusion, and a 2.7–4.0 Å O6–C1 distance and >=145° attack angle for the
strict near-attack conformation (NAC). They omit the enzyme and explicit solvent.
The archived V2 code/model hashes match the metadata. Both versions use the
same model bytes. V1 code provenance is supported by archive hashes, not a
run-recorded code hash.

V2 plain run: 177 X:y pairs, 64 islands of 8192 particles, 24 trial links,
seed 20261126. Guided X29: nine pairs, same island size/count/trials, seed
20261127, terminal guide corrected by importance weights. CuPy 13.4.1.
The archived GPU smoke run has four islands and is not production evidence.
The plain run passes its heuristic screening at 39 of 177 pairs; the guided
run passes at 9 of 9 pairs. This is not a demonstration of convergence.
Plain and guided results are distinct runs; do not silently pool them.

The kinetic comparison CSVs are exploratory: most kcat values are inferred
from activity using the Xcc conversion factor; PeOpgD2 activity is interpolated,
not measured. NAC free-energy differences are geometric conditional estimates,
not chemical activation barriers or product selectivities.

## Provenance and limitations

See REPLAY.md for commands and provenance/ for the audited inventory and
file-level hashes. All inventoried files are retained because together they
occupy only about 26 MiB, including diagnostic runs and small checkpoints.
Historical metadata and original READMEs are unchanged; their paths may be
from the author's former working directory. Supporting figures are archived;
the exact mapping to final manuscript/SI figure panels has not been verified.

The structural preparation, alignment, structural analysis and original
MonteCarbo figure-generation scripts were not present in the supplied inventory;
02_MC_free contained no inventoried regular files. Prepared PDB/NPZ inputs,
mapping tables, benchmark results and figures are preserved, but this part
cannot yet be replayed end-to-end from the original PDBs. If the original
scripts are recovered, archive them separately with provenance and verify
against these tables. Check redistribution rights for original structures
before public deposition. No new simulation is claimed.
