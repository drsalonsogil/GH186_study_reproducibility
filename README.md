# GH186 study reproducibility

Computational study of PeOpgD.

This repository contains selected simulation inputs, intermediate and final scientific results, and reduced trajectories. Reduced trajectories are for visualization/analysis only and are not restartable full solvent simulations. Atom and residue numbering changes after stripping; use the provided maps. Original full-system inputs and required restarts must be retained for exact reproduction.

Initial calculations including R363 in the QM region are method development, not the final reaction protocol. Systems A (NRC) and reactive RC/PC calculations are kept separate.

## Contents

- [00_Provenance](00_Provenance/): Provenance manifests, checksums and software versions.
- [01_System_preparation](01_System_preparation/): Topology, parameterization, coordinates, loop modeling and the PeOpgD protonation pipeline informed by cluster models.
- [02_Classical_MD](02_Classical_MD/): Classical minimization, equilibration and MD relevant to the study.
- [03_NRC_preparation](03_NRC_preparation/): System A only: preparation and QM/MM equilibration of the NRC.
- [04_RC_QMMM_equilibration](04_RC_QMMM_equilibration/): Initial QM/MM equilibration with R363 in the QM region.
- [05_Reaction_path_development](05_Reaction_path_development/): Method development: SMD/SMD2/US and initial path-based MTD_01.
- [06_RC_conformational_sampling](06_RC_conformational_sampling/): RC conformational sampling by well-tempered metadynamics.
- [07_Reaction_PBMETAD](07_Reaction_PBMETAD/): Reaction PBMetaD runs 01–10, preserving run history.
- [08_PC_QMMM_MD](08_PC_QMMM_MD/): QM/MM MD of the product complex.
- [09_NRC_RC_preorganization](09_NRC_RC_preorganization/): NRC–RC preorganization: PREORG and PREORG_B20; preserve walkers.
- [10_Reactive_umbrella_sampling](10_Reactive_umbrella_sampling/): Final reactive umbrella sampling; verify all 20 windows.
- [11_Electronic_analysis](11_Electronic_analysis/): Electronic structure and charge analysis.
- [12_Statistical_analysis](12_Statistical_analysis/): Statistical analyses, free-energy profiles and convergence.
- [13_Representative_structures](13_Representative_structures/): Paper representative structures and visualization inputs.
- [14_Cluster_models](14_Cluster_models/): Pending: cluster models.
- [15_Monte_Carlo](15_Monte_Carlo/): Pending: Monte Carlo study.
- [16_XccOpgD](16_XccOpgD/): Pending: XccOpgD.

## Reproduction

TODO: supply versions, commands, dependencies, exact CV definitions, file links, citation, license, and external data DOI before public release.

## Trajectory export

31 reduced trajectories, 10,290 frames, 8,562 atoms per frame. Keep mask in the original Amber topology: `:1-529,715,786`. Only protein, glycan and the two catalytic waters are retained; calcium, other waters and ions are excluded from reduced trajectories. Original full-system inputs remain unchanged. No autoimaging was applied; periodic metadata is preserved where available. See 00_Provenance/frame_mapping.tsv and the per-trajectory atom/residue maps.

Use scripts/restore_input_layout.py to reconstruct the selected original directory layout in a separate working directory. Raw trajectories and unselected files are not restored.
