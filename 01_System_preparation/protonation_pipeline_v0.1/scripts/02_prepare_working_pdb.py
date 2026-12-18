#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from protonate.pdbio import (
    is_hydrogen,
    parse_pdb,
    sha256_file,
)


def rid_tuple_from_atom(atom):
    r = atom.residue
    return (
        r.chain,
        r.resseq,
        r.icode,
        r.resname,
        r.instance,
    )


def rid_tuple_from_record(record):
    return (
        record.get("chain", ""),
        int(record["resseq"]),
        record.get("icode", ""),
        record["resname"],
        int(record.get("instance", 1)),
    )


def label(rid):
    chain, resseq, icode, resname, instance = rid
    chain = chain or "_"
    suffix = icode or ""
    inst = f"#{instance}" if instance > 1 else ""
    return f"{chain}:{resname}{resseq}{suffix}{inst}"


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Stage 2: prepare a selectively H-stripped working PDB. "
            "Protein, glycan, and configured special-water hydrogens "
            "are removed; bulk-solvent hydrogens are preserved."
        )
    )

    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)

    args = parser.parse_args()

    with args.system.open() as fh:
        system = json.load(fh)

    current_sha = sha256_file(args.pdb)
    expected_sha = system["system"]["input_sha256"]

    if current_sha != expected_sha:
        raise RuntimeError(
            "Stage-1 system JSON does not match the current input PDB.\n"
            f"Current : {current_sha}\n"
            f"Stage 1 : {expected_sha}\n"
            "Rerun Stages 0/1 before continuing."
        )

    atoms = parse_pdb(args.pdb)

    protein_ids = {
        (
            rec.get("chain", ""),
            int(rec["resseq"]),
            rec.get("icode", ""),
            rec["original_resname"],
            int(rec.get("instance", 1)),
        )
        for rec in system["protein_states"]
    }

    glycan_ids = {
        rid_tuple_from_record(rec)
        for rec in system["glycan"]
    }

    special_water_ids = {
        rid_tuple_from_record(rec)
        for rec in system["special_waters"]
    }

    overlap = (
        (protein_ids & glycan_ids)
        | (protein_ids & special_water_ids)
        | (glycan_ids & special_water_ids)
    )

    if overlap:
        raise RuntimeError(
            "Component identity overlap detected: "
            + ", ".join(sorted(label(x) for x in overlap))
        )

    # Map each parsed atom to a stripping policy.
    keep_atom = []
    atom_category = []
    removed_by_category = Counter()
    kept_h_by_category = Counter()
    residue_h_counts_before = defaultdict(int)
    residue_h_counts_after = defaultdict(int)

    for atom in atoms:
        rid = rid_tuple_from_atom(atom)

        if rid in protein_ids:
            category = "protein"
            strip_h = True

        elif rid in glycan_ids:
            category = "glycan"
            strip_h = True

        elif rid in special_water_ids:
            category = "special_water"
            strip_h = True

        elif atom.residue.resname in {"WAT", "HOH", "TIP3", "TIP3P", "SOL"}:
            category = "bulk_water"
            strip_h = False

        else:
            category = "other"
            strip_h = False

        hydrogen = is_hydrogen(atom)

        if hydrogen:
            residue_h_counts_before[rid] += 1

        keep = not (hydrogen and strip_h)

        if hydrogen and not keep:
            removed_by_category[category] += 1

        if hydrogen and keep:
            kept_h_by_category[category] += 1
            residue_h_counts_after[rid] += 1

        keep_atom.append(keep)
        atom_category.append(category)

    # Write original PDB records in original order, preserving all non-atom
    # records and byte-for-byte atom lines for atoms that remain.
    args.output.parent.mkdir(parents=True, exist_ok=True)

    atom_index = 0

    with args.pdb.open() as src, args.output.open("w") as dst:
        for line in src:
            record = line[:6].strip()

            if record in {"ATOM", "HETATM"}:
                if atom_index >= len(atoms):
                    raise RuntimeError(
                        "Internal parser/write synchronization error: "
                        "more PDB atom records than parsed atoms."
                    )

                if keep_atom[atom_index]:
                    dst.write(line)

                atom_index += 1

            else:
                dst.write(line)

    if atom_index != len(atoms):
        raise RuntimeError(
            "Internal parser/write synchronization error: "
            f"wrote decisions for {atom_index} atoms but parsed {len(atoms)}."
        )

    # Reparse output and validate the central invariants.
    out_atoms = parse_pdb(args.output)

    out_h = [a for a in out_atoms if is_hydrogen(a)]
    out_heavy = [a for a in out_atoms if not is_hydrogen(a)]

    bad_stripped = []

    for atom in out_h:
        rid = rid_tuple_from_atom(atom)

        if (
            rid in protein_ids
            or rid in glycan_ids
            or rid in special_water_ids
        ):
            bad_stripped.append(
                {
                    "residue": label(rid),
                    "atom": atom.name,
                    "serial": atom.serial,
                }
            )

    if bad_stripped:
        preview = bad_stripped[:10]
        raise RuntimeError(
            "Selective stripping validation failed; H remains in "
            f"components that should be H-free: {preview}"
        )

    # Bulk-water census and H distribution.
    bulk_water_ids = {
        rid_tuple_from_atom(a)
        for a in atoms
        if (
            a.residue.resname in {"WAT", "HOH", "TIP3", "TIP3P", "SOL"}
            and rid_tuple_from_atom(a) not in special_water_ids
        )
    }

    bulk_h_distribution = Counter(
        residue_h_counts_after[rid]
        for rid in bulk_water_ids
    )

    expected_bulk = int(system["bulk_water"]["count"])

    if len(bulk_water_ids) != expected_bulk:
        raise RuntimeError(
            "Bulk-water count in Stage 2 does not match Stage 1.\n"
            f"Stage 2 identified : {len(bulk_water_ids)}\n"
            f"Stage 1 expected   : {expected_bulk}"
        )

    special_water_summary = []

    for rec in system["special_waters"]:
        rid = rid_tuple_from_record(rec)

        special_water_summary.append(
            {
                "residue": label(rid),
                "oxygen_serial": rec["oxygen_serial"],
                "role": rec["role"],
                "hydrogens_before": residue_h_counts_before[rid],
                "hydrogens_after": residue_h_counts_after[rid],
            }
        )

    report = {
        "input_pdb": str(args.pdb),
        "input_sha256": current_sha,
        "output_pdb": str(args.output),
        "output_sha256": sha256_file(args.output),

        "input_atoms": len(atoms),
        "output_atoms": len(out_atoms),

        "input_heavy_atoms": sum(
            not is_hydrogen(a) for a in atoms
        ),
        "output_heavy_atoms": len(out_heavy),

        "input_hydrogens": sum(
            is_hydrogen(a) for a in atoms
        ),
        "output_hydrogens": len(out_h),

        "removed_hydrogens": dict(removed_by_category),
        "preserved_hydrogens": dict(kept_h_by_category),

        "protein_residues": len(protein_ids),
        "glycan_residues": len(glycan_ids),
        "special_waters": special_water_summary,

        "bulk_water": {
            "count": len(bulk_water_ids),
            "hydrogen_count_distribution": {
                str(k): v
                for k, v in sorted(bulk_h_distribution.items())
            },
        },
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)

    with args.report.open("w") as fh:
        json.dump(report, fh, indent=2)

    print("PROTONATION PIPELINE — STAGE 2")
    print("=" * 39)
    print("Selective H stripping")
    print("---------------------")
    print(f"Input PDB       : {args.pdb}")
    print(f"Output PDB      : {args.output}")
    print()
    print(f"Input atoms     : {len(atoms)}")
    print(f"Output atoms    : {len(out_atoms)}")
    print(f"Heavy atoms     : {len(out_heavy)}")
    print()
    print(
        f"Input H         : "
        f"{sum(is_hydrogen(a) for a in atoms)}"
    )
    print(f"Preserved H     : {len(out_h)}")
    print(
        f"Removed H       : "
        f"{sum(removed_by_category.values())}"
    )

    print()
    print("Removed hydrogens")
    print("-----------------")
    for category in (
        "protein",
        "glycan",
        "special_water",
        "other",
    ):
        print(
            f"{category:16s}: "
            f"{removed_by_category.get(category, 0)}"
        )

    print()
    print("Preserved solvent")
    print("-----------------")
    print(f"Bulk waters     : {len(bulk_water_ids)}")
    print(
        f"Bulk-water H    : "
        f"{kept_h_by_category.get('bulk_water', 0)}"
    )
    print(
        "H/water distrib : "
        + ", ".join(
            f"{k}H={v}"
            for k, v in sorted(bulk_h_distribution.items())
        )
    )

    print()
    print("Special waters")
    print("--------------")

    crystal_water_summary = [
        water for water in special_water_summary
        if water["role"] == "crystallographic_water"
    ]
    other_special_water_summary = [
        water for water in special_water_summary
        if water["role"] != "crystallographic_water"
    ]

    for water in other_special_water_summary:
        print(
            f"{water['residue']:15s} "
            f"Oserial={water['oxygen_serial']:<7d} "
            f"H {water['hydrogens_before']} -> "
            f"{water['hydrogens_after']} "
            f"[{water['role']}]"
        )

    if crystal_water_summary:
        before = sum(x["hydrogens_before"] for x in crystal_water_summary)
        after = sum(x["hydrogens_after"] for x in crystal_water_summary)
        print(
            f"Crystallographic waters: {len(crystal_water_summary)}; "
            f"H {before} -> {after} [rebuild/optimize]"
        )

    print()
    print("Validation")
    print("----------")
    print("Protein H in output       : 0")
    print("Glycan H in output        : 0")
    print("Special-water H in output : 0")
    print(
        f"Heavy atoms preserved     : "
        f"{len(out_heavy)} / "
        f"{sum(not is_hydrogen(a) for a in atoms)}"
    )
    print()
    print(f"JSON report     : {args.report}")


if __name__ == "__main__":
    main()
