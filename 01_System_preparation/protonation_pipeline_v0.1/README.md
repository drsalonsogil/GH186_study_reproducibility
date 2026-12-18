# PeOpgD protonation pipeline

## Purpose

This pipeline was developed to prepare the reactive protonation
state of PeOpgD using structural information and constraints
informed by cluster-model calculations.

The workflow reconstructs fixed hydrogen atoms, identifies
unresolved protonation and hydrogen-orientation states, builds
the polar interaction network, and scores candidate configurations.

## Workflow

| Stage | Description |
| --- | --- |
| 0 | Audit the initial PDB structure |
| 1 | Define the system and protonation constraints |
| 2 | Prepare the working structure |
| 3 | Reconstruct fixed hydrogen atoms using Amber LEaP |
| 4 | Build the polar interaction network |
| 5 | Score and optimize protonation configurations |

## Reproduction

The configuration is provided in config/PeOpgD.yaml.

Inspect pyproject.toml and config/dev_env.sh for dependencies
and environment settings. AmberTools LEaP is required.

Run the following command from a separate working copy:

    bash scripts/run_PeOpgD_pipeline.sh

This avoids overwriting the archived results.

The final optimized structure is:

    work/PeOpgD_stage5_best.pdb

## Historical provenance

The original Stage 3 reports contain legacy GH92 names for
temporary LEaP intermediate files. The recorded input and
output structures are PeOpgD files, whose SHA-256 checksums
were verified during repository curation.

The historical reports are preserved without modification.
The ambiguous intermediate files are not included in this
deposit. The supplied PeOpgD runner explicitly uses the
work/PeOpgD_stage3 prefix.

The GH92-specific Stage 0b water-analysis script and unrelated
GH92 datasets are excluded. Shared implementation code is
retained to preserve the original computational workflow.
