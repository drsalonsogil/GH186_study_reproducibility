#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from protonate.amber import (
    leaprc_for_forcefields,
    run_tleap,
    validate_leaprc_files,
)
from protonate.pdbio import (
    Atom,
    group_residues,
    is_hydrogen,
    parse_pdb,
    sha256_file,
)


WATER_NAMES = {"WAT", "HOH", "TIP3", "TIP3P", "SOL"}

ROTATABLE_PARENT = {
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
    "CYS": {"SG"},
    "CYM": {"SG"},
}

ACID_PARENT = {
    "ASH": {"OD1", "OD2"},
    "GLH": {"OE1", "OE2"},
}

HIS_PARENT = {"ND1", "NE2"}


def residue_identity(atom: Atom):
    r = atom.residue
    return (
        r.chain,
        r.resseq,
        r.icode,
        r.resname,
        r.instance,
    )


def selection_identity(record: dict):
    return (
        record.get("chain", ""),
        int(record["resseq"]),
        record.get("icode", ""),
        int(record.get("instance", 1)),
    )


def record_identity(record: dict):
    return (
        record.get("chain", ""),
        int(record["resseq"]),
        record.get("icode", ""),
        record["resname"],
        int(record.get("instance", 1)),
    )


def xyz_key(atom: Atom):
    """Stable heavy-atom key across PDB -> LEaP -> PDB.

    Do not include the PDB element field here. LEaP may omit or rewrite
    that field for monatomic ions (notably Ca2+ and Na+), while preserving
    the atom name and coordinates exactly.
    """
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


def atom_distance(a: Atom, b: Atom) -> float:
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


def replace_resname(line: str, resname: str) -> str:
    if len(resname) > 3:
        raise ValueError(
            f"PDB residue name '{resname}' is longer than 3 characters."
        )

    if len(line) < 20:
        return line

    return line[:17] + f"{resname:>3s}" + line[20:]


def parent_heavy_atom(
    hydrogen: Atom,
    residue_atoms: list[Atom],
    cutoff: float = 1.35,
):
    heavy = [
        atom for atom in residue_atoms
        if not is_hydrogen(atom)
    ]

    if not heavy:
        return None, float("inf")

    ranked = sorted(
        (
            (atom_distance(hydrogen, atom), atom)
            for atom in heavy
        ),
        key=lambda x: x[0],
    )

    distance, atom = ranked[0]

    if distance > cutoff:
        return None, distance

    return atom, distance


def ordered_residues(atoms: list[Atom]):
    seen = set()
    ordered = []

    for atom in atoms:
        rid = atom.residue

        if rid not in seen:
            seen.add(rid)
            ordered.append(rid)

    return ordered


def write_tleap_input_pdb(
    source_pdb: Path,
    output_pdb: Path,
    system: dict,
):
    atoms = parse_pdb(source_pdb)

    # IMPORTANT:
    # PDB residue numbers are reused by bulk solvent in this system.
    # Therefore protein identity MUST include the original residue name.
    # Keying only by (chain, resseq, icode, instance) would cause a later
    # WAT761, WAT900, etc. (and many other waters after residue-number
    # rollover) to be renamed as protein residues.
    protein_by_identity = {
        (
            record.get("chain", ""),
            int(record["resseq"]),
            record.get("icode", ""),
            record["original_resname"],
            int(record.get("instance", 1)),
        ): record
        for record in system["protein_states"]
    }

    unsupported = [
        record
        for record in system["protein_states"]
        if record.get("selected_state") == "ARG0"
    ]

    if unsupported:
        labels = [
            f"{r.get('chain') or '_'}:ARG{r['resseq']}"
            for r in unsupported
        ]

        raise RuntimeError(
            "Neutral ARG0 is an internal state and has no Amber "
            "template yet. Cannot build with tleap: "
            + ", ".join(labels)
        )

    target_resname = {}

    for atom in atoms:
        r = atom.residue
        ikey = (
            r.chain,
            r.resseq,
            r.icode,
            r.resname,
            r.instance,
        )

        if ikey not in protein_by_identity:
            continue

        record = protein_by_identity[ikey]

        if record["base_residue"] == "HIS":
            # Temporary neutral template only. Its imidazole N-H will
            # be removed after LEaP; no chemical preference is implied.
            name = "HID"
        else:
            name = record["selected_state"]

        if not name:
            raise RuntimeError(
                f"No build state for protein residue {skey}"
            )

        target_resname[r] = name

    output_pdb.parent.mkdir(parents=True, exist_ok=True)

    atom_index = 0

    with source_pdb.open() as src, output_pdb.open("w") as dst:
        for line in src:
            record_name = line[:6].strip()

            if record_name in {"ATOM", "HETATM"}:
                atom = atoms[atom_index]
                atom_index += 1

                replacement = target_resname.get(
                    atom.residue,
                    atom.residue.resname,
                )

                dst.write(
                    replace_resname(line, replacement)
                )
            else:
                dst.write(line)

    if atom_index != len(atoms):
        raise RuntimeError(
            "PDB rewrite synchronization failure."
        )


def validate_tleap_input_rewrite(
    source_pdb: Path,
    tleap_pdb: Path,
    system: dict,
):
    """Ensure only configured protein residue names were changed.

    This specifically guards against residue-number rollover in large
    solvated PDB files, where a bulk WAT can share the same numerical
    residue ID as a protein residue.
    """
    before = parse_pdb(source_pdb)
    after = parse_pdb(tleap_pdb)

    if len(before) != len(after):
        raise RuntimeError(
            "LEaP-input rewrite changed atom count before LEaP: "
            f"{len(before)} -> {len(after)}"
        )

    protein_ids = {
        (
            record.get("chain", ""),
            int(record["resseq"]),
            record.get("icode", ""),
            record["original_resname"],
            int(record.get("instance", 1)),
        )
        for record in system["protein_states"]
    }

    changed_nonprotein = []
    changed_atoms = 0
    changed_protein_residues = set()

    for a, b in zip(before, after):

        # Coordinates, serials and atom names must be untouched.
        if (
            a.serial != b.serial
            or a.name != b.name
            or round(a.x, 3) != round(b.x, 3)
            or round(a.y, 3) != round(b.y, 3)
            or round(a.z, 3) != round(b.z, 3)
        ):
            raise RuntimeError(
                "Stage-3 LEaP-input rewrite altered atom identity or "
                f"coordinates around serial {a.serial}."
            )

        if a.residue.resname == b.residue.resname:
            continue

        changed_atoms += 1

        original_id = (
            a.residue.chain,
            a.residue.resseq,
            a.residue.icode,
            a.residue.resname,
            a.residue.instance,
        )

        if original_id not in protein_ids:
            changed_nonprotein.append(
                {
                    "serial": a.serial,
                    "atom": a.name,
                    "before": a.residue.label(),
                    "after_resname": b.residue.resname,
                }
            )
        else:
            changed_protein_residues.add(original_id)

    if changed_nonprotein:
        raise RuntimeError(
            "BUG SAFEGUARD: non-protein residues were renamed while "
            "preparing the LEaP input. First cases: "
            f"{changed_nonprotein[:10]}"
        )

    # Bulk waters must remain WAT (or their original water name).
    water_changes = []

    for a, b in zip(before, after):
        if (
            a.residue.resname in WATER_NAMES
            and b.residue.resname != a.residue.resname
        ):
            water_changes.append(
                (
                    a.serial,
                    a.residue.label(),
                    b.residue.resname,
                )
            )

    if water_changes:
        raise RuntimeError(
            "BUG SAFEGUARD: water residue names changed before LEaP: "
            f"{water_changes[:10]}"
        )

    return {
        "changed_atoms": changed_atoms,
        "changed_protein_residues": len(changed_protein_residues),
        "nonprotein_residue_renames": 0,
        "water_residue_renames": 0,
    }


def build_origin_map(input_atoms: list[Atom]):
    heavy_map = defaultdict(list)

    for atom in input_atoms:
        if is_hydrogen(atom):
            continue

        heavy_map[xyz_key(atom)].append(atom)

    return heavy_map


def map_output_residues_to_input(
    input_atoms: list[Atom],
    output_atoms: list[Atom],
):
    input_heavy_map = build_origin_map(input_atoms)
    out_groups = group_residues(output_atoms)

    residue_origin = {}
    unmatched_heavy = []
    ambiguous_heavy = []

    for out_residue, atoms in out_groups.items():
        origins = []

        for atom in atoms:
            if is_hydrogen(atom):
                continue

            matches = input_heavy_map.get(
                xyz_key(atom),
                [],
            )

            if len(matches) == 0:
                unmatched_heavy.append(
                    (
                        out_residue.label(),
                        atom.name,
                        atom.xyz,
                    )
                )
                continue

            if len(matches) > 1:
                ambiguous_heavy.append(
                    (
                        out_residue.label(),
                        atom.name,
                        atom.xyz,
                        len(matches),
                    )
                )
                continue

            origins.append(matches[0].residue)

        if not origins:
            continue

        unique = set(origins)

        if len(unique) != 1:
            raise RuntimeError(
                f"Output residue {out_residue.label()} maps to "
                f"multiple input residues: "
                f"{[x.label() for x in unique]}"
            )

        residue_origin[out_residue] = origins[0]

    if unmatched_heavy:
        # Give coordinate-only context. This distinguishes a genuine
        # coordinate change from a harmless PDB naming/metadata rewrite.
        input_by_coord = defaultdict(list)

        for atom in input_atoms:
            if is_hydrogen(atom):
                continue
            input_by_coord[coord_key(atom)].append(atom)

        diagnostic = []

        for residue_label, atom_name, xyz in unmatched_heavy[:10]:
            ckey = (
                round(xyz[0], 3),
                round(xyz[1], 3),
                round(xyz[2], 3),
            )

            candidates = input_by_coord.get(ckey, [])

            diagnostic.append(
                {
                    "output_residue": residue_label,
                    "output_atom": atom_name,
                    "xyz": xyz,
                    "input_at_same_xyz": [
                        {
                            "residue": a.residue.label(),
                            "atom": a.name,
                            "element": a.element,
                        }
                        for a in candidates
                    ],
                }
            )

        raise RuntimeError(
            "tleap added/moved heavy atoms or changed heavy-atom names. "
            f"First unmatched cases: {diagnostic}"
        )

    if ambiguous_heavy:
        preview = ambiguous_heavy[:10]
        raise RuntimeError(
            "Heavy-atom coordinate mapping is ambiguous. "
            f"First cases: {preview}"
        )

    n_input_heavy = sum(
        not is_hydrogen(a)
        for a in input_atoms
    )
    n_output_heavy = sum(
        not is_hydrogen(a)
        for a in output_atoms
    )

    if n_input_heavy != n_output_heavy:
        raise RuntimeError(
            "Heavy-atom count changed during tleap build: "
            f"{n_input_heavy} -> {n_output_heavy}"
        )

    return residue_origin


def build_component_maps(system: dict):
    protein = {
        (
            rec.get("chain", ""),
            int(rec["resseq"]),
            rec.get("icode", ""),
            rec["original_resname"],
            int(rec.get("instance", 1)),
        ): rec
        for rec in system["protein_states"]
    }

    glycan = {
        record_identity(rec): rec
        for rec in system["glycan"]
    }

    special_water = {
        record_identity(rec): rec
        for rec in system["special_waters"]
    }

    return protein, glycan, special_water


def validate_bulk_water_orientations(
    stage2_atoms: list[Atom],
    built_atoms: list[Atom],
    residue_origin: dict,
    special_water_ids: set,
):
    stage2_groups = group_residues(stage2_atoms)
    built_groups = group_residues(built_atoms)

    expected = {}

    for residue, atoms in stage2_groups.items():
        rid = (
            residue.chain,
            residue.resseq,
            residue.icode,
            residue.resname,
            residue.instance,
        )

        if residue.resname not in WATER_NAMES:
            continue

        if rid in special_water_ids:
            continue

        hcoords = sorted(
            coord_key(atom)
            for atom in atoms
            if is_hydrogen(atom)
        )

        expected[residue] = hcoords

    seen = set()
    mismatches = []

    for out_residue, origin in residue_origin.items():
        if origin not in expected:
            continue

        seen.add(origin)

        hcoords = sorted(
            coord_key(atom)
            for atom in built_groups[out_residue]
            if is_hydrogen(atom)
        )

        if hcoords != expected[origin]:
            mismatches.append(
                {
                    "water": origin.label(),
                    "before": expected[origin],
                    "after": hcoords,
                }
            )

    missing = set(expected) - seen

    if missing:
        raise RuntimeError(
            f"{len(missing)} bulk waters were not found after tleap."
        )

    if mismatches:
        raise RuntimeError(
            "tleap changed one or more preserved bulk-water "
            f"orientations. First cases: {mismatches[:5]}"
        )

    return len(expected)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Stage 3: use Amber/tleap to reconstruct template-based "
            "hydrogens, then remove all H belonging to protonation/"
            "orientation sites that remain unresolved."
        )
    )

    parser.add_argument(
        "--pdb",
        type=Path,
        required=True,
        help="Stage-2 selectively stripped PDB",
    )

    parser.add_argument(
        "--stage2-report",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--system",
        type=Path,
        required=True,
        help="Stage-1 system JSON",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Final fixed-H/unresolved-site PDB",
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--tleap-log",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--work-prefix",
        type=Path,
        default=Path("work/GH92_stage3"),
        help="Prefix for inspectable intermediate LEaP files",
    )

    args = parser.parse_args()

    with args.system.open() as fh:
        system = json.load(fh)

    with args.stage2_report.open() as fh:
        stage2_report = json.load(fh)

    stage2_sha = sha256_file(args.pdb)

    if stage2_sha != stage2_report["output_sha256"]:
        raise RuntimeError(
            "Stage-2 PDB SHA256 does not match Stage-2 report.\n"
            f"PDB    : {stage2_sha}\n"
            f"Report : {stage2_report['output_sha256']}"
        )

    leaprcs = leaprc_for_forcefields(
        system["forcefield"]
    )

    validate_leaprc_files(*leaprcs)

    prefix = args.work_prefix

    tleap_input_pdb = Path(
        str(prefix) + "_tleap_input.pdb"
    )
    tleap_built_pdb = Path(
        str(prefix) + "_tleap_built.pdb"
    )
    leap_in = Path(
        str(prefix) + "_tleap.in"
    )

    for path in (
        tleap_input_pdb,
        tleap_built_pdb,
        leap_in,
    ):
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    write_tleap_input_pdb(
        args.pdb,
        tleap_input_pdb,
        system,
    )

    preflight = validate_tleap_input_rewrite(
        args.pdb,
        tleap_input_pdb,
        system,
    )

    print("Stage-3 preflight")
    print("-----------------")
    print(
        f"Protein residues renamed for LEaP : "
        f"{preflight['changed_protein_residues']}"
    )
    print("Non-protein residues renamed      : 0")
    print("Water residues renamed            : 0")
    print()

    # Build residue sequence numbers for optional disulfide commands.
    stage2_atoms = parse_pdb(args.pdb)
    tleap_input_atoms = parse_pdb(tleap_input_pdb)
    residues_in_order = ordered_residues(tleap_input_atoms)

    label_to_unit_index = {
        residue.label(): index
        for index, residue in enumerate(
            residues_in_order,
            start=1,
        )
    }

    bond_commands = []

    for bond in system["disulfides"]["confirmed"]:
        r1 = bond["residue1"]
        r2 = bond["residue2"]

        if r1 not in label_to_unit_index or r2 not in label_to_unit_index:
            raise RuntimeError(
                "Cannot map confirmed disulfide to LEaP residue "
                f"indices: {r1}, {r2}"
            )

        bond_commands.append(
            f"bond mol.{label_to_unit_index[r1]}.SG "
            f"mol.{label_to_unit_index[r2]}.SG"
        )

    leap_lines = [
        *(f"source {name}" for name in leaprcs),
        f'mol = loadPdb "{tleap_input_pdb.resolve()}"',
    ]

    leap_lines.extend(bond_commands)

    leap_lines.extend(
        [
            "check mol",
            f'savePdb mol "{tleap_built_pdb.resolve()}"',
            "quit",
        ]
    )

    leap_in.write_text(
        "\n".join(leap_lines) + "\n",
        encoding="utf-8",
    )

    run_tleap(
        leap_in.resolve(),
        args.tleap_log.resolve(),
    )

    if not tleap_built_pdb.exists():
        raise RuntimeError(
            f"tleap did not create {tleap_built_pdb}"
        )

    built_atoms = parse_pdb(tleap_built_pdb)

    # Map LEaP output back to the ORIGINAL Stage-2 identities,
    # not to the temporarily renamed LEaP-input identities.
    # This is essential for histidines: HIE/HIP are temporarily
    # rewritten as HID for LEaP, but must still map back to their
    # original Stage-1 records after the build.
    residue_origin = map_output_residues_to_input(
        stage2_atoms,
        built_atoms,
    )

    protein_map, glycan_map, special_water_map = (
        build_component_maps(system)
    )

    special_water_ids = set(special_water_map)

    n_bulk_preserved = validate_bulk_water_orientations(
        stage2_atoms,
        built_atoms,
        residue_origin,
        special_water_ids,
    )

    built_groups = group_residues(built_atoms)

    remove_serials = set()
    remove_reason = {}
    final_resname_for_output_residue = {}

    for out_residue, atoms in built_groups.items():
        origin = residue_origin.get(out_residue)

        if origin is None:
            continue

        origin_id = (
            origin.chain,
            origin.resseq,
            origin.icode,
            origin.resname,
            origin.instance,
        )

        if origin_id in protein_map:
            record = protein_map[origin_id]
            base = record["base_residue"]

            if base == "HIS":
                final_resname_for_output_residue[
                    out_residue
                ] = "HIS"
            elif record["selected_state"]:
                final_resname_for_output_residue[
                    out_residue
                ] = record["selected_state"]

            for atom in atoms:
                if not is_hydrogen(atom):
                    continue

                parent, d = parent_heavy_atom(
                    atom,
                    atoms,
                )

                if parent is None:
                    raise RuntimeError(
                        f"Cannot assign parent heavy atom to "
                        f"{out_residue.label()}:{atom.name} "
                        f"(nearest distance {d:.3f} A)"
                    )

                reason = None

                if (
                    base == "HIS"
                    and parent.name in HIS_PARENT
                ):
                    reason = "histidine_imidazole_NH"

                selected = record.get("selected_state")

                if (
                    base in ROTATABLE_PARENT
                    and parent.name
                    in ROTATABLE_PARENT[base]
                ):
                    reason = "rotatable_OH_SH"

                if (
                    selected in ACID_PARENT
                    and parent.name
                    in ACID_PARENT[selected]
                ):
                    reason = "acidic_carboxyl_H"

                if reason:
                    remove_serials.add(atom.serial)
                    remove_reason[atom.serial] = reason

        elif origin_id in glycan_map:

            final_resname_for_output_residue[
                out_residue
            ] = origin.resname

            for atom in atoms:
                if not is_hydrogen(atom):
                    continue

                parent, d = parent_heavy_atom(
                    atom,
                    atoms,
                )

                if parent is None:
                    raise RuntimeError(
                        f"Cannot assign glycan-H parent for "
                        f"{out_residue.label()}:{atom.name}"
                    )

                if parent.element.upper() == "O":
                    remove_serials.add(atom.serial)
                    remove_reason[
                        atom.serial
                    ] = "glycan_OH"

        elif origin_id in special_water_map:

            final_resname_for_output_residue[
                out_residue
            ] = "WAT"

            for atom in atoms:
                if is_hydrogen(atom):
                    remove_serials.add(atom.serial)
                    remove_reason[
                        atom.serial
                    ] = "special_water_H"

        else:
            # Preserve residue name produced by LEaP.
            pass

    # Write final PDB, stripping unresolved hydrogens and changing
    # temporary HID names back to neutral marker HIS.
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    atom_index = 0
    removed = Counter()

    with tleap_built_pdb.open() as src, args.output.open("w") as dst:
        for line in src:
            record_name = line[:6].strip()

            if record_name in {"ATOM", "HETATM"}:
                atom = built_atoms[atom_index]
                atom_index += 1

                if atom.serial in remove_serials:
                    removed[
                        remove_reason[atom.serial]
                    ] += 1
                    continue

                new_resname = (
                    final_resname_for_output_residue.get(
                        atom.residue
                    )
                )

                if new_resname:
                    line = replace_resname(
                        line,
                        new_resname,
                    )

                dst.write(line)
            else:
                dst.write(line)

    if atom_index != len(built_atoms):
        raise RuntimeError(
            "Final PDB write synchronization failure."
        )

    final_atoms = parse_pdb(args.output)

    # Final heavy-atom invariant.
    input_heavy = sum(
        not is_hydrogen(a)
        for a in stage2_atoms
    )
    final_heavy = sum(
        not is_hydrogen(a)
        for a in final_atoms
    )

    if input_heavy != final_heavy:
        raise RuntimeError(
            "Heavy-atom count changed during Stage 3: "
            f"{input_heavy} -> {final_heavy}"
        )

    # --------------------------------------------------------
    # Hard validation: every unresolved histidine must contain
    # zero imidazole N-H hydrogens in the final Stage-3 model.
    # --------------------------------------------------------
    final_groups = group_residues(final_atoms)

    # LEaP may renumber residues and may not preserve original chain IDs.
    # Reconstruct the final -> Stage-2 residue crosswalk from heavy-atom
    # names and coordinates before validating residue-specific chemistry.
    final_residue_origin = map_output_residues_to_input(
        stage2_atoms,
        final_atoms,
    )

    histidine_records = [
        rec for rec in system["protein_states"]
        if rec["base_residue"] == "HIS"
    ]

    histidine_selection = {
        (
            rec.get("chain", ""),
            int(rec["resseq"]),
            rec.get("icode", ""),
            rec["original_resname"],
            int(rec.get("instance", 1)),
        ): rec
        for rec in histidine_records
    }

    final_histidines_seen = 0
    residual_histidine_nh = []

    for residue, atoms in final_groups.items():
        origin = final_residue_origin.get(residue)

        if origin is None:
            continue

        origin_key = (
            origin.chain,
            origin.resseq,
            origin.icode,
            origin.resname,
            origin.instance,
        )

        if origin_key not in histidine_selection:
            continue

        if residue.resname != "HIS":
            raise RuntimeError(
                "Histidine validation failed: final unresolved "
                f"histidine mapped from {origin.label()} is named "
                f"{residue.resname}, expected HIS."
            )

        final_histidines_seen += 1

        for atom in atoms:
            if not is_hydrogen(atom):
                continue

            parent, d = parent_heavy_atom(
                atom,
                atoms,
            )

            if (
                parent is not None
                and parent.name in HIS_PARENT
            ):
                residual_histidine_nh.append(
                    {
                        "residue": residue.label(),
                        "hydrogen": atom.name,
                        "parent": parent.name,
                        "distance_A": d,
                    }
                )

    if final_histidines_seen != len(histidine_records):
        raise RuntimeError(
            "Histidine validation failed: expected "
            f"{len(histidine_records)} histidines, found "
            f"{final_histidines_seen} in final Stage-3 PDB."
        )

    if residual_histidine_nh:
        raise RuntimeError(
            "Histidine validation failed: unresolved histidines "
            "still contain imidazole N-H hydrogens. First cases: "
            f"{residual_histidine_nh[:10]}"
        )

    # The temporary HID build creates one imidazole N-H per HIS.
    # Therefore Stage 3 should remove exactly one such H per
    # unresolved histidine.
    expected_histidine_h_removed = len(histidine_records)
    actual_histidine_h_removed = removed.get(
        "histidine_imidazole_NH",
        0,
    )

    if actual_histidine_h_removed != expected_histidine_h_removed:
        raise RuntimeError(
            "Histidine H-removal count mismatch: expected "
            f"{expected_histidine_h_removed}, removed "
            f"{actual_histidine_h_removed}."
        )

    report = {
        "stage": 3,
        "input_pdb": str(args.pdb),
        "input_sha256": stage2_sha,
        "tleap_input_pdb": str(tleap_input_pdb),
        "tleap_built_pdb": str(tleap_built_pdb),
        "tleap_input": str(leap_in),
        "tleap_log": str(args.tleap_log),
        "output_pdb": str(args.output),
        "output_sha256": sha256_file(args.output),

        "forcefield": system["forcefield"],

        "preflight": preflight,

        "counts": {
            "stage2_atoms": len(parse_pdb(args.pdb)),
            "tleap_built_atoms": len(built_atoms),
            "final_atoms": len(final_atoms),

            "heavy_atoms": final_heavy,

            "tleap_built_hydrogens": sum(
                is_hydrogen(a)
                for a in built_atoms
            ),
            "final_hydrogens": sum(
                is_hydrogen(a)
                for a in final_atoms
            ),

            "unresolved_h_removed": dict(removed),
        },

        "bulk_water": {
            "count": n_bulk_preserved,
            "orientations_preserved_exactly_to_0.001A": True,
        },

        "histidine_validation": {
            "expected_histidines": len(histidine_records),
            "histidines_found_final": final_histidines_seen,
            "imidazole_NH_removed": actual_histidine_h_removed,
            "residual_imidazole_NH": 0,
        },

        "policy": {
            "histidines": (
                "temporary HID template used only to build fixed "
                "atoms; ND1/NE2 hydrogens removed; output renamed HIS"
            ),
            "rotatable_protein_OH_SH": "removed for later optimization",
            "protonated_carboxyl_H": (
                "removed for later explicit syn O-C-O-H placement"
            ),
            "glycan_OH": "removed for later optimization",
            "special_water_H": "removed for later orientation optimization",
            "bulk_water_H": "preserved",
        },
    }

    args.report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.report.open("w") as fh:
        json.dump(report, fh, indent=2)

    print("PROTONATION PIPELINE — STAGE 3")
    print("=" * 39)
    print("Amber fixed-H reconstruction")
    print("----------------------------")
    print(f"LEaP input PDB  : {tleap_input_pdb}")
    print(f"LEaP built PDB  : {tleap_built_pdb}")
    print(f"LEaP log        : {args.tleap_log}")
    print()
    print(
        f"LEaP built atoms: {len(built_atoms)}"
    )
    print(
        f"LEaP built H    : "
        f"{sum(is_hydrogen(a) for a in built_atoms)}"
    )
    print()
    print("Unresolved H removed")
    print("--------------------")

    for key in (
        "histidine_imidazole_NH",
        "rotatable_OH_SH",
        "acidic_carboxyl_H",
        "glycan_OH",
        "special_water_H",
    ):
        print(
            f"{key:25s}: "
            f"{removed.get(key, 0)}"
        )

    print()
    print("Final working model")
    print("-------------------")
    print(f"Output PDB      : {args.output}")
    print(f"Atoms           : {len(final_atoms)}")
    print(f"Heavy atoms     : {final_heavy}")
    print(
        f"Fixed/preserved H: "
        f"{sum(is_hydrogen(a) for a in final_atoms)}"
    )
    print(f"Bulk waters     : {n_bulk_preserved}")
    print("Bulk H geometry : preserved exactly (0.001 A)")
    print()
    print(
        f"Histidines      : {len(histidine_records)} unresolved, "
        "written as HIS"
    )
    print(
        "Histidine N-H   : 0 retained on ND1/NE2 "
        f"({actual_histidine_h_removed} removed)"
    )
    print("Protein OH/SH   : unresolved")
    print("ASH/GLH acid H  : unresolved orientation")
    print("Glycan OH       : unresolved")
    print("Special water H : unresolved")
    print()
    print(f"JSON report     : {args.report}")


if __name__ == "__main__":
    main()
