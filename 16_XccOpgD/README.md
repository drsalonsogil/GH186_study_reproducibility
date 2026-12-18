# 16. XccOpgD computational comparison

This section preserves original inputs, CV time series, QM-region PDBs, selected
restart states, topology files, run evidence, and conformational FES. The
author classifies MC as the initial non-reactive complex (NRC), prod-chair as
the undistorted product complex (PC), and product as the distorted product
complex (PC'). The react directory was intentionally excluded.

## Reactive sampling

| Series | Available window inputs | Requested duration per window |
|---|---:|---:|
| PBE/def2-SVP small | 34 | 6 ps |
| PBE/def2-SVP normal | 16 (18–25, 27–34) | 6 ps |
| PM6 normal | 34 | 10 ps |
| PM6 big | 34 | 10 ps |

Input settings: 300 K, 1 fs, Langevin thermostat (gamma 20 ps^-1), 1.0 nominal
pressure (AMBER pres0=1.0; refer to original engine convention), NPT, classical
cutoff 12 Å, harmonic restraints on three nonperiodic CVs with KAPPA=100 in
PLUMED native units kcal/mol and Å (CV3 dimensionless). CV1=dx-d2, CV2=d3-d4,
CV3=c2-c1 (coordination difference); exact definitions and centers in inputs
and provenance/windows.tsv. Full scalar traces retained; actual time span,
restarts and completeness must be checked in provenance/*/series_summary.tsv.
The four Hamiltonians are distinct and must not be pooled as a single WHAM/
MBAR ensemble. Historical analysis series US-rinv, US-new, results-pm6-* are
retained independently. Check provenance/*/analysis_series_matches.tsv to
establish exact duplicates or subsets; partial matching is not a proof of
historical analysis protocol.

QM region assignments from original AMBER masks: PBE-normal and PM6-normal add
five atoms from AMBER residue 1018 (C6,H62,H61,O6,H6O) relative to PBE-small.
PM6-big additionally includes side chains of AMBER residues 825 and 851
(excludes N,H,CA,HA,C,O). The original PDB numbering must be identified from
structural mapping rather than inferred from the AMBER indices. The PLUMED
atom map and QM-region PDB counts are in provenance/*/. PBE/def2-SVP is
recorded in the TeraChem job inputs, charge -1, singlet, MM/QM cutoff 12 Å.
PM6 QM cutoff 10 Å, charge -1. See source inputs for exact settings.

Historical presentation: PBE-small barrier 32 and reaction free energy 9
kcal/mol; PBE-normal barrier 30 kcal/mol (reaction energy unspecified); PM6-normal
barrier 36 and reaction free energy 10 kcal/mol. These are figure annotations,
not independently recomputed values. Original PNG panel bytes and slide notes
are included under figures/presentation and provenance/presentation_evidence.md.
The numeric reactive PMFs and original WHAM/MBAR scripts were not found in
either audited tree. Original classical RMSD numeric trajectories were also not
found; the archived RMSD image and its caption are evidence, not the raw data.

## Puckering

Not umbrella sampling: the three successive PLUMED inputs describe well-tempered
metadynamics of puck.phi and puck.theta (six-membered ring -1), T=300 K, bias
factor 10, sigma 0.1,0.1, pace 100 steps; height 1.0 kcal/mol initially and
0.5 kcal/mol in restarts 02 and 03. Original HILLS, HILLS_conv, PUCK, FES grids
and backup FES grids are retained. The final grid is pucker/03/fes.dat; whether
its convergence was quantitatively assessed and which HILLS variant generated
it are not independently established. No new calculation is claimed.

## Data layout and scope

- inputs/<dataset>/ preserves readable input files and QM region PDBs.
- objects/ stores lossless gzip-compressed original bytes, deduplicated by
  SHA256 across both datasets. provenance/<dataset>/source_map.tsv records
  original path, role, original byte count and hash; recover original hierarchy
  using scripts/prepare_xcc.py restore (see REPLAY.md).
- All available US, PUCK, REACTION, HYD, OTHER, HILLS and historical scalar
  series selected, including recorded backups. No full molecular trajectories;
  no scratch orbitals, redundant gradients, or wavefunction checkpoint files.
- All available restart seed candidates; nominal umbrella final restarts are
  retained only for endpoint/branch windows 01, 26, 34 or when explicitly
  named by a literal -c argument in a retained submission script. This is
  a storage choice, not a proof of the exact historical starting frame.
  Omitted final restarts are listed in not_retained.tsv. The complete historical
  continuation state may not be recoverable.
- No transition-state window is asserted from pairwise projections. Selection
  of TS-region coordinates needs a 3D free-energy path or independently
  documented TS CV coordinates. No trajectory extraction has been performed.

Original data may contain historical paths and machine-specific settings.
Check redistribution rights and sensitive execution metadata before publication.
