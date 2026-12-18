#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import yaml

from protonate.geometry import (
    distance_A,
    dihedral_deg,
    place_internal_coordinate,
    place_planar_nh,
    rotate_polar_hydrogen,
    water_orientations,
    xyz_list,
)
from protonate.network import (
    build_site_graph,
    component_summary,
)
from protonate.pdbio import (
    Atom,
    ResidueID,
    group_residues,
    is_hydrogen,
    parse_pdb,
    sha256_file,
)


WATER_NAMES = {"WAT", "HOH", "TIP3", "TIP3P", "SOL"}

PROTEIN_POLAR_GEOMETRY = {
    "SER": {
        "donor_atom": "OG",
        "parent_atom": "CB",
        "bond_length_A": 0.96,
        "angle_deg": 109.5,
    },
    "THR": {
        "donor_atom": "OG1",
        "parent_atom": "CB",
        "bond_length_A": 0.96,
        "angle_deg": 109.5,
    },
    "TYR": {
        "donor_atom": "OH",
        "parent_atom": "CZ",
        "bond_length_A": 0.96,
        "angle_deg": 109.5,
    },
    "CYS": {
        "donor_atom": "SG",
        "parent_atom": "CB",
        "bond_length_A": 1.34,
        "angle_deg": 96.0,
    },
    "CYM": {
        "donor_atom": "SG",
        "parent_atom": "CB",
        "bond_length_A": 1.34,
        "angle_deg": 96.0,
    },
}

CARBOXYL_GEOMETRY = {
    "ASH": {
        "carbon": "CG",
        "oxygens": ("OD1", "OD2"),
        "bond_length_A": 0.98,
        "angle_deg": 108.0,
    },
    "GLH": {
        "carbon": "CD",
        "oxygens": ("OE1", "OE2"),
        "bond_length_A": 0.98,
        "angle_deg": 108.0,
    },
}

HISTIDINE_GEOMETRY = {
    "ND1": ("CG", "CE1"),
    "NE2": ("CD2", "CE1"),
}


def atom_key(atom: Atom):
    return (
        atom.name,
        round(atom.x, 3),
        round(atom.y, 3),
        round(atom.z, 3),
    )


def coord_key(atom: Atom):
    return (
        round(atom.x, 3),
        round(atom.y, 3),
        round(atom.z, 3),
    )


def residue_identity(residue: ResidueID):
    return (
        residue.chain,
        residue.resseq,
        residue.icode,
        residue.resname,
        residue.instance,
    )


def record_identity(
    record: dict,
    name_field: str = "resname",
):
    return (
        record.get("chain", ""),
        int(record["resseq"]),
        record.get("icode", ""),
        record[name_field],
        int(record.get("instance", 1)),
    )


def selection_identity(record: dict):
    return (
        record.get("chain", ""),
        int(record["resseq"]),
        record.get("icode", ""),
        int(record.get("instance", 1)),
    )


def find_atom(
    atoms: list[Atom],
    name: str,
) -> Atom:
    matches = [
        atom for atom in atoms
        if atom.name == name
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one atom named {name}; "
            f"found {len(matches)}"
        )

    return matches[0]


def nearest_parent_heavy(
    donor: Atom,
    heavy_atoms: list[Atom],
    max_distance_A: float = 1.95,
) -> Atom:
    ranked = sorted(
        (
            (distance_A(donor.xyz, atom.xyz), atom)
            for atom in heavy_atoms
            if atom is not donor
        ),
        key=lambda x: x[0],
    )

    if not ranked or ranked[0][0] > max_distance_A:
        nearest = (
            ranked[0][0]
            if ranked
            else float("inf")
        )

        raise RuntimeError(
            f"Cannot infer heavy parent for "
            f"{donor.residue.label()}:{donor.name}; "
            f"nearest heavy atom is {nearest:.3f} A."
        )

    return ranked[0][1]


def map_final_to_reference(
    final_atoms: list[Atom],
    reference_atoms: list[Atom],
):
    """Map final LEaP residues back to original PDB residue identities."""
    reference_by_key = defaultdict(list)

    for atom in reference_atoms:
        if is_hydrogen(atom):
            continue
        reference_by_key[atom_key(atom)].append(atom)

    final_groups = group_residues(final_atoms)

    origin_for_final = {}
    final_for_origin = {}

    unmatched = []
    ambiguous = []

    for final_residue, atoms in final_groups.items():
        origins = []

        for atom in atoms:
            if is_hydrogen(atom):
                continue

            matches = reference_by_key.get(
                atom_key(atom),
                [],
            )

            if len(matches) == 0:
                unmatched.append(
                    {
                        "final_residue": final_residue.label(),
                        "atom": atom.name,
                        "xyz": xyz_list(atom.xyz, 3),
                    }
                )
                continue

            if len(matches) > 1:
                ambiguous.append(
                    {
                        "final_residue": final_residue.label(),
                        "atom": atom.name,
                        "xyz": xyz_list(atom.xyz, 3),
                        "n_matches": len(matches),
                    }
                )
                continue

            origins.append(matches[0].residue)

        if not origins:
            continue

        unique = set(origins)

        if len(unique) != 1:
            raise RuntimeError(
                f"Final residue {final_residue.label()} maps to "
                f"multiple original residues: "
                f"{[x.label() for x in unique]}"
            )

        origin = next(iter(unique))

        origin_for_final[final_residue] = origin

        if origin in final_for_origin:
            raise RuntimeError(
                f"Original residue {origin.label()} maps to more "
                "than one final residue."
            )

        final_for_origin[origin] = final_residue

    if unmatched:
        raise RuntimeError(
            "Stage-4 identity mapping found unmatched final heavy "
            f"atoms. First cases: {unmatched[:10]}"
        )

    if ambiguous:
        raise RuntimeError(
            "Stage-4 identity mapping is ambiguous. "
            f"First cases: {ambiguous[:10]}"
        )

    n_final_heavy = sum(
        not is_hydrogen(a)
        for a in final_atoms
    )
    n_reference_heavy = sum(
        not is_hydrogen(a)
        for a in reference_atoms
    )

    if n_final_heavy != n_reference_heavy:
        raise RuntimeError(
            "Final/reference heavy-atom count mismatch: "
            f"{n_final_heavy} vs {n_reference_heavy}"
        )

    return origin_for_final, final_for_origin


def protein_record_map(system: dict):
    return {
        (
            record.get("chain", ""),
            int(record["resseq"]),
            record.get("icode", ""),
            record["original_resname"],
            int(record.get("instance", 1)),
        ): record
        for record in system["protein_states"]
    }


def glycan_record_map(system: dict):
    return {
        record_identity(record): record
        for record in system["glycan"]
    }


def special_water_record_map(system: dict):
    return {
        record_identity(record): record
        for record in system["special_waters"]
    }


def candidate(
    candidate_id: str,
    label: str,
    hydrogen_positions: list[dict],
    metadata: dict | None = None,
):
    return {
        "id": candidate_id,
        "label": label,
        "hydrogens": hydrogen_positions,
        "metadata": metadata or {},
    }


def hydrogen_record(
    name: str,
    parent_atom: str,
    xyz,
):
    return {
        "name": name,
        "parent_atom": parent_atom,
        "xyz": xyz_list(xyz),
    }


def make_rotatable_site(
    residue: ResidueID,
    atoms: list[Atom],
    record: dict,
    n_orientations: int,
):
    base = record["base_residue"]
    geom = PROTEIN_POLAR_GEOMETRY[base]

    donor = find_atom(
        atoms,
        geom["donor_atom"],
    )
    parent = find_atom(
        atoms,
        geom["parent_atom"],
    )

    candidates = []

    for index in range(n_orientations):
        azimuth = (
            360.0 * index / n_orientations
        )

        hxyz = rotate_polar_hydrogen(
            donor.xyz,
            parent.xyz,
            geom["bond_length_A"],
            geom["angle_deg"],
            azimuth,
        )

        candidates.append(
            candidate(
                candidate_id=f"rot_{index:02d}",
                label=f"azimuth_{azimuth:.1f}",
                hydrogen_positions=[
                    hydrogen_record(
                        "Hpolar",
                        donor.name,
                        hxyz,
                    )
                ],
                metadata={
                    "azimuth_deg": azimuth,
                    "bond_length_A": geom[
                        "bond_length_A"
                    ],
                    "parent_donor_h_angle_deg": geom[
                        "angle_deg"
                    ],
                },
            )
        )

    return {
        "id": (
            f"protein_rotatable|{residue.label()}|"
            f"{donor.name}"
        ),
        "type": "protein_rotatable",
        "residue_label": residue.label(),
        "role": record.get("role"),
        "priority": bool(record.get("role")),
        "anchors": [
            {
                "atom": donor.name,
                "xyz": xyz_list(donor.xyz),
            }
        ],
        "parent_atom": parent.name,
        "candidate_states": candidates,
        "n_candidates": len(candidates),
    }


def make_carboxylic_acid_site(
    residue: ResidueID,
    atoms: list[Atom],
    record: dict,
):
    state = record["selected_state"]
    geom = CARBOXYL_GEOMETRY[state]

    carbon = find_atom(
        atoms,
        geom["carbon"],
    )

    o1 = find_atom(
        atoms,
        geom["oxygens"][0],
    )
    o2 = find_atom(
        atoms,
        geom["oxygens"][1],
    )

    candidates = []

    # Candidate 1: proton on O1, using O2-C-O1-H = 0 deg.
    h1 = place_internal_coordinate(
        o2.xyz,
        carbon.xyz,
        o1.xyz,
        geom["bond_length_A"],
        geom["angle_deg"],
        0.0,
    )

    measured_h1_dihedral = dihedral_deg(
        o2.xyz,
        carbon.xyz,
        o1.xyz,
        h1,
    )

    if abs(measured_h1_dihedral) > 1.0e-5:
        raise RuntimeError(
            f"Carboxylic-acid syn placement failed for "
            f"{residue.label()}:{o1.name}; measured "
            f"O-C-O-H={measured_h1_dihedral:.6f} deg."
        )

    candidates.append(
        candidate(
            candidate_id=f"{state}_{o1.name}_syn",
            label=f"proton_on_{o1.name}_syn",
            hydrogen_positions=[
                hydrogen_record(
                    "Hacid",
                    o1.name,
                    h1,
                )
            ],
            metadata={
                "protonated_oxygen": o1.name,
                "O_C_O_H_dihedral_deg": 0.0,
                "measured_O_C_O_H_dihedral_deg": float(
                    measured_h1_dihedral
                ),
                "bond_length_A": geom[
                    "bond_length_A"
                ],
            },
        )
    )

    # Candidate 2: proton on O2, using O1-C-O2-H = 0 deg.
    h2 = place_internal_coordinate(
        o1.xyz,
        carbon.xyz,
        o2.xyz,
        geom["bond_length_A"],
        geom["angle_deg"],
        0.0,
    )

    measured_h2_dihedral = dihedral_deg(
        o1.xyz,
        carbon.xyz,
        o2.xyz,
        h2,
    )

    if abs(measured_h2_dihedral) > 1.0e-5:
        raise RuntimeError(
            f"Carboxylic-acid syn placement failed for "
            f"{residue.label()}:{o2.name}; measured "
            f"O-C-O-H={measured_h2_dihedral:.6f} deg."
        )

    candidates.append(
        candidate(
            candidate_id=f"{state}_{o2.name}_syn",
            label=f"proton_on_{o2.name}_syn",
            hydrogen_positions=[
                hydrogen_record(
                    "Hacid",
                    o2.name,
                    h2,
                )
            ],
            metadata={
                "protonated_oxygen": o2.name,
                "O_C_O_H_dihedral_deg": 0.0,
                "measured_O_C_O_H_dihedral_deg": float(
                    measured_h2_dihedral
                ),
                "bond_length_A": geom[
                    "bond_length_A"
                ],
            },
        )
    )

    locked_oxygen = record.get("protonated_oxygen")
    if locked_oxygen is not None:
        candidates = [
            cand for cand in candidates
            if cand["metadata"]["protonated_oxygen"] == locked_oxygen
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                f"Locked protonated oxygen {locked_oxygen} for "
                f"{residue.label()} produced {len(candidates)} candidates."
            )

    return {
        "id": (
            f"carboxylic_acid|{residue.label()}|"
            f"{state}"
        ),
        "type": "carboxylic_acid",
        "residue_label": residue.label(),
        "role": record.get("role"),
        "priority": True,
        "anchors": [
            {
                "atom": o1.name,
                "xyz": xyz_list(o1.xyz),
            },
            {
                "atom": o2.name,
                "xyz": xyz_list(o2.xyz),
            },
        ],
        "central_atom": carbon.name,
        "candidate_states": candidates,
        "n_candidates": len(candidates),
    }


def make_histidine_site(
    residue: ResidueID,
    atoms: list[Atom],
    record: dict,
):
    nd1 = find_atom(atoms, "ND1")
    ne2 = find_atom(atoms, "NE2")

    nd1_neighbors = HISTIDINE_GEOMETRY["ND1"]
    ne2_neighbors = HISTIDINE_GEOMETRY["NE2"]

    h_nd1 = place_planar_nh(
        nd1.xyz,
        find_atom(
            atoms,
            nd1_neighbors[0],
        ).xyz,
        find_atom(
            atoms,
            nd1_neighbors[1],
        ).xyz,
    )

    h_ne2 = place_planar_nh(
        ne2.xyz,
        find_atom(
            atoms,
            ne2_neighbors[0],
        ).xyz,
        find_atom(
            atoms,
            ne2_neighbors[1],
        ).xyz,
    )

    by_state = {
        "HID": [
            hydrogen_record(
                "HD1",
                "ND1",
                h_nd1,
            )
        ],
        "HIE": [
            hydrogen_record(
                "HE2",
                "NE2",
                h_ne2,
            )
        ],
        "HIP": [
            hydrogen_record(
                "HD1",
                "ND1",
                h_nd1,
            ),
            hydrogen_record(
                "HE2",
                "NE2",
                h_ne2,
            ),
        ],
    }

    candidates = []

    for state in record["candidate_states"]:
        candidates.append(
            candidate(
                candidate_id=state,
                label=state,
                hydrogen_positions=by_state[state],
                metadata={
                    "formal_state": state,
                },
            )
        )

    return {
        "id": f"histidine|{residue.label()}",
        "type": "histidine",
        "residue_label": residue.label(),
        "role": record.get("role"),
        "priority": bool(record.get("role")),
        "anchors": [
            {
                "atom": "ND1",
                "xyz": xyz_list(nd1.xyz),
            },
            {
                "atom": "NE2",
                "xyz": xyz_list(ne2.xyz),
            },
        ],
        "input_state": record["original_resname"],
        "candidate_states": candidates,
        "n_candidates": len(candidates),
    }


def original_glycan_oh_atoms(
    reference_atoms: list[Atom],
    glycan_ids: set[tuple],
):
    """Identify glycan hydroxyl O atoms from covalent heavy-atom topology.

    Older versions inferred glycan OH sites only from pre-existing O-H
    bonds. That fails for ordinary crystallographic carbohydrate models,
    which are usually hydrogen-free. Here an oxygen is considered hydroxyl
    when it has exactly one covalently bonded heavy-atom neighbor; ring and
    glycosidic ether oxygens have two heavy neighbors and are excluded.
    Existing O-H bonds, when present, are retained only as naming metadata.
    """
    reference_groups = group_residues(reference_atoms)

    glycan_heavy = [
        atom
        for atom in reference_atoms
        if (
            residue_identity(atom.residue) in glycan_ids
            and not is_hydrogen(atom)
        )
    ]

    # Distance-based covalent graph is safe here because only atoms already
    # declared to belong to the configured glycan are considered.
    covalent_cutoff = {
        ("C", "O"): 1.75,
        ("O", "C"): 1.75,
        ("C", "C"): 1.75,
        ("O", "O"): 1.60,
    }

    def elem(atom):
        e = atom.element.upper()
        if e:
            return e
        name = atom.name.lstrip("0123456789")
        return name[:1].upper()

    def heavy_neighbors(atom):
        out = []
        ea = elem(atom)
        for other in glycan_heavy:
            if other is atom:
                continue
            eb = elem(other)
            cutoff = covalent_cutoff.get((ea, eb), 1.75)
            d = distance_A(atom.xyz, other.xyz)
            if d <= cutoff:
                out.append((d, other))
        out.sort(key=lambda x: x[0])
        return out

    oh_sites = []

    for residue, atoms in reference_groups.items():
        rid = residue_identity(residue)
        if rid not in glycan_ids:
            continue

        hydrogens = [a for a in atoms if is_hydrogen(a)]
        oxygens = [
            atom for atom in atoms
            if not is_hydrogen(atom) and elem(atom) == "O"
        ]

        for oxygen in oxygens:
            neighbors = heavy_neighbors(oxygen)

            # Hydroxyl oxygen: one covalent heavy-atom neighbor.
            if len(neighbors) != 1:
                continue

            parent = neighbors[0][1]

            attached_h = [
                h for h in hydrogens
                if distance_A(oxygen.xyz, h.xyz) <= 1.25
            ]
            if len(attached_h) > 1:
                raise RuntimeError(
                    f"More than one H is attached to glycan oxygen "
                    f"{residue.label()}:{oxygen.name}."
                )

            oh_sites.append(
                {
                    "residue": residue,
                    "oxygen_name": oxygen.name,
                    "parent_origin": parent.residue,
                    "parent_atom_name": parent.name,
                    "reference_h_name": (
                        attached_h[0].name if attached_h else None
                    ),
                    "inference": (
                        "existing_OH" if attached_h
                        else "heavy_atom_connectivity"
                    ),
                }
            )

    return oh_sites


def make_glycan_oh_site(
    site_def: dict,
    final_for_origin: dict,
    final_groups: dict,
    n_orientations: int,
):
    origin = site_def["residue"]
    final_residue = final_for_origin[origin]
    atoms = final_groups[final_residue]

    donor = find_atom(
        atoms,
        site_def["oxygen_name"],
    )

    parent_origin = site_def[
        "parent_origin"
    ]
    parent_final_residue = final_for_origin[
        parent_origin
    ]
    parent_atoms = final_groups[
        parent_final_residue
    ]

    parent = find_atom(
        parent_atoms,
        site_def["parent_atom_name"],
    )

    candidates = []

    for index in range(n_orientations):
        azimuth = (
            360.0 * index / n_orientations
        )

        hxyz = rotate_polar_hydrogen(
            donor.xyz,
            parent.xyz,
            0.96,
            109.5,
            azimuth,
        )

        candidates.append(
            candidate(
                candidate_id=f"rot_{index:02d}",
                label=f"azimuth_{azimuth:.1f}",
                hydrogen_positions=[
                    hydrogen_record(
                        "HO",
                        donor.name,
                        hxyz,
                    )
                ],
                metadata={
                    "azimuth_deg": azimuth,
                    "reference_h_name": site_def[
                        "reference_h_name"
                    ],
                },
            )
        )

    return {
        "id": (
            f"glycan_oh|{origin.label()}|"
            f"{donor.name}"
        ),
        "type": "glycan_oh",
        "residue_label": origin.label(),
        "role": "glycan_OH",
        "priority": True,
        "anchors": [
            {
                "atom": donor.name,
                "xyz": xyz_list(donor.xyz),
            }
        ],
        "parent": {
            "residue": parent_origin.label(),
            "atom": parent.name,
        },
        "candidate_states": candidates,
        "n_candidates": len(candidates),
    }


def make_special_water_site(
    origin: ResidueID,
    atoms: list[Atom],
    record: dict,
    n_axis: int,
    n_azimuthal: int,
):
    oxygen = find_atom(
        atoms,
        record.get("oxygen", "O"),
    )

    water_grid = water_orientations(
        oxygen.xyz,
        n_axis_directions=n_axis,
        n_azimuthal=n_azimuthal,
    )

    candidates = []

    for index, state in enumerate(water_grid):
        candidates.append(
            candidate(
                candidate_id=f"wat_{index:03d}",
                label=(
                    f"axis_{state['axis_index']:02d}_"
                    f"az_{state['azimuth_index']:02d}"
                ),
                hydrogen_positions=[
                    hydrogen_record(
                        "H1",
                        oxygen.name,
                        state["h1"],
                    ),
                    hydrogen_record(
                        "H2",
                        oxygen.name,
                        state["h2"],
                    ),
                ],
                metadata={
                    "axis_index": state[
                        "axis_index"
                    ],
                    "azimuth_index": state[
                        "azimuth_index"
                    ],
                    "OH_A": 0.9572,
                    "HOH_deg": 104.52,
                },
            )
        )

    return {
        "id": (
            f"special_water|{origin.label()}|"
            f"{record['role']}"
        ),
        "type": "special_water",
        "residue_label": origin.label(),
        "role": record["role"],
        "subrole": record.get("subrole"),
        "priority": record["role"] != "crystallographic_water",
        "anchors": [
            {
                "atom": oxygen.name,
                "xyz": xyz_list(oxygen.xyz),
            }
        ],
        "oxygen_serial_original": record[
            "oxygen_serial"
        ],
        "candidate_states": candidates,
        "n_candidates": len(candidates),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Stage 4: enumerate unresolved proton-placement "
            "candidates and build the coupled polar-site graph."
        )
    )

    parser.add_argument(
        "--pdb",
        type=Path,
        required=True,
        help="Stage-3 fixed-H/unresolved PDB",
    )

    parser.add_argument(
        "--reference-pdb",
        type=Path,
        required=True,
        help="Original raw PDB used in Stages 0/1",
    )

    parser.add_argument(
        "--system",
        type=Path,
        required=True,
        help="Stage-1 system JSON",
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=False,
        default=None,
        help=(
            "Optional YAML config. When supplied, its sampling/scoring "
            "values override those stored in the Stage-1 JSON."
        ),
    )

    parser.add_argument(
        "--stage3-report",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Stage-4 candidate/network JSON",
    )

    parser.add_argument(
        "--graphml",
        type=Path,
        required=True,
        help="NetworkX GraphML output",
    )

    args = parser.parse_args()

    with args.system.open() as fh:
        system = json.load(fh)

    with args.stage3_report.open() as fh:
        stage3 = json.load(fh)

    external_config = {}
    if args.config is not None:
        with args.config.open() as fh:
            external_config = yaml.safe_load(fh) or {}

    if sha256_file(args.pdb) != stage3[
        "output_sha256"
    ]:
        raise RuntimeError(
            "Stage-3 output PDB SHA256 does not match "
            "the Stage-3 report."
        )

    if sha256_file(args.reference_pdb) != system[
        "system"
    ]["input_sha256"]:
        raise RuntimeError(
            "Reference PDB SHA256 does not match "
            "Stage-1 system input."
        )

    final_atoms = parse_pdb(args.pdb)
    reference_atoms = parse_pdb(
        args.reference_pdb
    )

    (
        origin_for_final,
        final_for_origin,
    ) = map_final_to_reference(
        final_atoms,
        reference_atoms,
    )

    final_groups = group_residues(
        final_atoms
    )

    protein_records = protein_record_map(
        system
    )
    glycan_records = glycan_record_map(
        system
    )
    water_records = special_water_record_map(
        system
    )

    system_sampling = system.get("sampling", {})
    config_sampling = external_config.get("sampling", {})

    sampling = {
        "polar_H_orientations": int(
            config_sampling.get(
                "polar_H_orientations",
                system_sampling.get(
                    "polar_H_orientations",
                    24,
                ),
            )
        ),
        "water_axis_directions": int(
            config_sampling.get(
                "water_axis_directions",
                system_sampling.get(
                    "water_axis_directions",
                    24,
                ),
            )
        ),
        "water_azimuthal_rotations": int(
            config_sampling.get(
                "water_azimuthal_rotations",
                system_sampling.get(
                    "water_azimuthal_rotations",
                    3,
                ),
            )
        ),
        "global_polar_stride": int(
            config_sampling.get(
                "global_polar_stride",
                3,
            )
        ),
    }

    scoring = dict(system.get("scoring", {}))
    scoring.update(external_config.get("scoring", {}))

    network_cutoff_A = float(
        scoring.get(
            "network_cutoff_A",
            scoring.get(
                "hbond_search_cutoff_A",
                3.5,
            ),
        )
    )

    sites = []

    diagnostics_cfg = (external_config or {}).get("diagnostics", {})
    priority_all_glycan = bool(
        diagnostics_cfg.get("priority_all_glycan", True)
    )

    # --------------------------------------------------------
    # Protein unresolved sites
    # --------------------------------------------------------
    for origin, record in protein_records.items():
        origin_residue = ResidueID(
            chain=origin[0],
            resseq=origin[1],
            icode=origin[2],
            resname=origin[3],
            instance=origin[4],
        )

        if origin_residue not in final_for_origin:
            raise RuntimeError(
                f"Protein residue {origin_residue.label()} "
                "not found in Stage-3 PDB."
            )

        final_residue = final_for_origin[
            origin_residue
        ]
        atoms = final_groups[
            final_residue
        ]

        if record["optimize_protonation"]:
            sites.append(
                make_histidine_site(
                    origin_residue,
                    atoms,
                    record,
                )
            )

        if record["optimize_polar_H"]:
            base = record["base_residue"]

            if base not in PROTEIN_POLAR_GEOMETRY:
                raise RuntimeError(
                    f"No polar-H geometry definition for "
                    f"{origin_residue.label()} ({base})"
                )

            sites.append(
                make_rotatable_site(
                    origin_residue,
                    atoms,
                    record,
                    sampling[
                        "polar_H_orientations"
                    ],
                )
            )

        if record["selected_state"] in CARBOXYL_GEOMETRY:
            sites.append(
                make_carboxylic_acid_site(
                    origin_residue,
                    atoms,
                    record,
                )
            )

    # --------------------------------------------------------
    # Glycan OH sites derived from original covalent O-H bonds
    # --------------------------------------------------------
    glycan_ids = set(
        glycan_records
    )

    glycan_oh_defs = original_glycan_oh_atoms(
        reference_atoms,
        glycan_ids,
    )

    for site_def in glycan_oh_defs:
        glycan_site = make_glycan_oh_site(
            site_def,
            final_for_origin,
            final_groups,
            sampling[
                "polar_H_orientations"
            ],
        )
        glycan_site["priority"] = priority_all_glycan
        sites.append(glycan_site)

    # --------------------------------------------------------
    # Special waters
    # --------------------------------------------------------
    for origin, record in water_records.items():
        origin_residue = ResidueID(
            chain=origin[0],
            resseq=origin[1],
            icode=origin[2],
            resname=origin[3],
            instance=origin[4],
        )

        if origin_residue not in final_for_origin:
            raise RuntimeError(
                f"Special water {origin_residue.label()} "
                "not found in Stage-3 PDB."
            )

        final_residue = final_for_origin[
            origin_residue
        ]

        sites.append(
            make_special_water_site(
                origin_residue,
                final_groups[final_residue],
                record,
                sampling[
                    "water_axis_directions"
                ],
                sampling[
                    "water_azimuthal_rotations"
                ],
            )
        )

    # --------------------------------------------------------
    # Count validation against Stage 3
    # --------------------------------------------------------
    site_counts = Counter(
        site["type"]
        for site in sites
    )

    removed = stage3[
        "counts"
    ]["unresolved_h_removed"]

    expected = {
        "protein_rotatable": int(
            removed.get(
                "rotatable_OH_SH",
                0,
            )
        ),
        "histidine": int(
            stage3[
                "histidine_validation"
            ][
                "expected_histidines"
            ]
        ),
        "carboxylic_acid": int(
            removed.get(
                "acidic_carboxyl_H",
                0,
            )
        ),
        "glycan_oh": int(
            removed.get(
                "glycan_OH",
                0,
            )
        ),
        "special_water": len(
            system["special_waters"]
        ),
    }

    for site_type, expected_count in expected.items():
        actual = site_counts.get(
            site_type,
            0,
        )

        if actual != expected_count:
            raise RuntimeError(
                f"Stage-4 site count mismatch for {site_type}: "
                f"expected {expected_count}, found {actual}"
            )

    ids = [site["id"] for site in sites]

    if len(ids) != len(set(ids)):
        duplicates = [
            item
            for item, count in Counter(ids).items()
            if count > 1
        ]

        raise RuntimeError(
            f"Duplicate Stage-4 site IDs: {duplicates}"
        )

    # --------------------------------------------------------
    # Build direct unresolved-site interaction graph
    # --------------------------------------------------------
    graph = build_site_graph(
        sites,
        cutoff_A=network_cutoff_A,
    )

    sites_by_id = {
        site["id"]: site
        for site in sites
    }

    components = component_summary(
        graph,
        sites_by_id,
    )

    component_for_site = {}

    for component in components:
        for site_id in component["members"]:
            component_for_site[
                site_id
            ] = component[
                "component_id"
            ]

    for site in sites:
        site["component_id"] = (
            component_for_site[
                site["id"]
            ]
        )

    # --------------------------------------------------------
    # GraphML
    # --------------------------------------------------------
    args.graphml.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    nx.write_graphml(
        graph,
        args.graphml,
    )

    # --------------------------------------------------------
    # JSON output
    # --------------------------------------------------------
    total_candidates = sum(
        site["n_candidates"]
        for site in sites
    )

    priority_components = [
        component
        for component in components
        if component["priority"]
    ]

    result = {
        "stage": 4,
        "system": system["system"],
        "input_pdb": str(args.pdb),
        "input_sha256": sha256_file(
            args.pdb
        ),
        "reference_pdb": str(
            args.reference_pdb
        ),
        "reference_sha256": sha256_file(
            args.reference_pdb
        ),
        "sampling": sampling,
        "config": str(args.config) if args.config is not None else None,
        "network": {
            "cutoff_A": network_cutoff_A,
            "n_sites": len(sites),
            "n_edges": graph.number_of_edges(),
            "n_components": len(components),
            "largest_component_size": (
                max(
                    (
                        component["size"]
                        for component in components
                    ),
                    default=0,
                )
            ),
            "n_isolated_sites": sum(
                component["size"] == 1
                for component in components
            ),
            "n_priority_components": len(
                priority_components
            ),
        },
        "site_type_counts": dict(
            sorted(site_counts.items())
        ),
        "total_candidates": total_candidates,
        "sites": sites,
        "components": components,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open("w") as fh:
        json.dump(
            result,
            fh,
            indent=2,
        )

    # --------------------------------------------------------
    # Human-readable report
    # --------------------------------------------------------
    print("PROTONATION PIPELINE — STAGE 4")
    print("=" * 39)
    print("Polar-site candidate generation")
    print("-------------------------------")
    print(f"Stage-3 PDB      : {args.pdb}")
    print(
        f"Reference PDB    : "
        f"{args.reference_pdb}"
    )
    print()
    print("Site census")
    print("-----------")

    order = (
        "protein_rotatable",
        "histidine",
        "carboxylic_acid",
        "glycan_oh",
        "special_water",
    )

    for site_type in order:
        print(
            f"{site_type:20s}: "
            f"{site_counts.get(site_type, 0)}"
        )

    print(f"{'TOTAL':20s}: {len(sites)}")
    print()
    print("Candidate census")
    print("----------------")
    print(
        f"Protein OH/SH orientations : "
        f"{site_counts['protein_rotatable']} x "
        f"{sampling['polar_H_orientations']}"
    )
    print(
        f"Histidine microstates       : "
        f"{site_counts['histidine']} x 3"
    )
    acid_candidates = sum(
        site["n_candidates"]
        for site in sites
        if site["type"] == "carboxylic_acid"
    )
    print(
        f"Carboxylic-acid candidates  : "
        f"{acid_candidates} total across "
        f"{site_counts['carboxylic_acid']} site(s)"
    )
    print(
        f"Glycan OH orientations      : "
        f"{site_counts['glycan_oh']} x "
        f"{sampling['polar_H_orientations']}"
    )
    print(
        f"Water orientations          : "
        f"{site_counts['special_water']} x "
        f"{sampling['water_axis_directions'] * sampling['water_azimuthal_rotations']}"
    )
    print(
        f"Total candidate states      : "
        f"{total_candidates}"
    )

    print()
    print("Interaction graph")
    print("-----------------")
    print(
        f"Heavy-atom cutoff : "
        f"{network_cutoff_A:.2f} A"
    )
    print(
        f"Edges             : "
        f"{graph.number_of_edges()}"
    )
    print(
        f"Components        : "
        f"{len(components)}"
    )
    print(
        f"Largest component : "
        f"{result['network']['largest_component_size']}"
    )
    print(
        f"Isolated sites    : "
        f"{result['network']['n_isolated_sites']}"
    )
    print(
        f"Priority comps.   : "
        f"{len(priority_components)}"
    )

    print()
    print("Priority components")
    print("-------------------")

    if not priority_components:
        print("None.")

    for component in priority_components:
        print(
            f"Component {component['component_id']:3d}  "
            f"size={component['size']:3d}  "
            f"edges={component['edge_count']:3d}"
        )

        for site_id in component["members"]:
            site = sites_by_id[site_id]

            marker = "*" if site["priority"] else " "

            print(
                f"  {marker} "
                f"{site['type']:18s} "
                f"{site['residue_label']:15s} "
                f"{site.get('role') or ''}"
            )

    print()
    print("Special-water placement sets")
    print("----------------------------")

    crystal_water_sites = [
        site for site in sites
        if (
            site["type"] == "special_water"
            and site["role"] == "crystallographic_water"
        )
    ]
    other_water_sites = [
        site for site in sites
        if (
            site["type"] == "special_water"
            and site["role"] != "crystallographic_water"
        )
    ]

    for site in other_water_sites:
        print(
            f"{site['residue_label']:15s} "
            f"{site['role']:24s} "
            f"{site['n_candidates']:4d} orientations "
            f"component={site['component_id']}"
        )

    if crystal_water_sites:
        counts = sorted({site["n_candidates"] for site in crystal_water_sites})
        print(
            f"Crystallographic waters: {len(crystal_water_sites)} sites; "
            f"candidate counts/site={counts}"
        )

    print()
    print("Output")
    print("------")
    print(f"JSON    : {args.output}")
    print(f"GraphML : {args.graphml}")
    print()
    print(
        "No candidate has been selected yet; "
        "Stage 4 is diagnostic only."
    )


if __name__ == "__main__":
    main()
