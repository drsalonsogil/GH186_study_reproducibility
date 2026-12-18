# Cluster construction and residue mapping

The supplied coordinate assembly was prepared from the PeOpgD D392N mutant
(Pesp_a3768_DP21_PeOpgD.pdb). During cluster preparation the catalytic Asp392
was restored in its protonated form (ASH392; ND2 of Asn392 replaced by OD2 at
the same position, with HD2). This is the donor O–H for descriptor d3. The
PC-1 base is Asp304 (D304), and PC-2 is the manually constructed alternative
with Glu389 (E389) as base, confirmed by the author.

The labelled assembly contains 1,146 atoms, whereas new-neutral2.xyz,
premin-neutral.xyz and min-neutral.xyz contain 1,144 (C309 H614 N26 O194 S).
The 530 non-hydrogen atoms of new-neutral2.xyz retain the element sequence
and coordinates of the labelled assembly (maximum difference < 0.000005 Å).
The full cluster retains 36 protein residue fragments in chain A, 25 complete
BGC glucopyranose units (chain C, BGC4–BGC28), a terminal fragment of BGC3,
35 waters and unlabelled caps. The water-selection file contains 38 waters;
HOH926, HOH994 and HOH1066 are absent from the assembly.

## Files

* `source/construction/`: the 12 original PDB and XYZ construction files,
  including parent, selected protein, hydrogenated protein, glucan, water,
  labelled assembly, new-neutral and premin/min-neutral intermediates.
* `provenance/construction/atom_map.tsv`: final 1,144-atom construction
  indices (zero- and one-based); exact PDB heavy-atom identity, and
  separately flagged inferred nearest heavy-atom parent for H.
* `residue_inventory.tsv`, `reactive_atom_map.tsv`: composition and
  verified construction residue/atom IDs; the relay heavy atoms are O6 of
  BGC28, HOH1056, HOH985, O4 of BGC8 and OD2 of Asp304.
* `MC_construction_frozen.tsv`: the 41 fixed carbon positions established
  by comparing new-neutral2.xyz with min-neutral.xyz; indices agree with
  the reviewed MC optimization summary.
* `actual_frozen_atom_mapping.tsv`, `actual_frozen_boundary_summary.tsv`:
  position-based mapping of the archived endpoint fixed atoms, separately
  for each optimization's first FIRE frame and final geometry. Only a
  unique same-element raw-coordinate match within 0.001 Å is assigned.
  Unmatched rows are deliberately not assigned by index.
* `construction_to_optimizer.tsv`: direct and fitted comparisons with
  archived endpoint input/output frames; no exact connection is claimed
  unless the geometry match passes the stated tolerances.
* `PC_base_proton_distances.tsv`: nearest H distances at the proposed base
  oxygen indices, only when element sequence is identical. These distances
  are conditional on atom ordering and are not an independent proof of
  residue identity in a reordered geometry.
* `reference_frozen_masks.json`: extracted lists from the three reviewed
  optimization summaries; original summary files remain under
  `source/orca-clusters/` and are compared during the audit.
* `construction_summary.json`, `source_files.tsv`: numerical validation,
  limitations and SHA-256 for the 12 construction files.

The exact original selection/capping/proton editing commands and the
identities of the two removed hydrogens were not recovered. Source
intermediates are retained rather than a fabricated construction script.
The MC, PC-1 and PC-2 masks share only 23 numerical indices. The original
spatial comparison reported different or unresolved frozen sets for MC vs
PC-1/PC-2 but equivalent raw spatial sets for the three scan seeds. Do not
change any recorded masks or claim physical equivalence of product masks
unless confirmed by the new positional mapping.

## Regenerate these tables

With Python 3 and NumPy, from the section root:

```bash
python -B scripts/audit_construction.py \
    --construction-root source/construction \
    --reference-masks provenance/construction/reference_frozen_masks.json \
    --section . \
    --out /path/to/fresh/construction_audit
```

Compare the regenerated tables with the archived provenance. No optimization,
DFT work or model checkpoint is needed for this audit.
