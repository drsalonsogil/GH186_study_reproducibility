#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from protonate.pdbio import (
    ResidueID,
    Atom,
    group_residues,
    is_hydrogen,
    parse_pdb,
    sha256_file,
)


STANDARD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS",
    "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL",
}

AMBER_VARIANTS = {
    "ASH", "GLH", "HID", "HIE", "HIP",
    "LYN", "CYM", "CYX",
}

PROTEIN_NAMES = STANDARD_AA | AMBER_VARIANTS

WATER_NAMES = {
    "HOH", "WAT", "TIP3", "TIP3P", "SOL",
}

METAL_ELEMENTS = {
    "LI", "NA", "K", "MG", "CA",
    "ZN", "MN", "FE", "CO", "NI",
    "CU", "CD", "HG",
}

TITRATABLE = {
    "ARG", "LYS", "LYN",
    "ASP", "ASH",
    "GLU", "GLH",
    "HIS", "HID", "HIE", "HIP",
    "CYS", "CYM", "CYX",
    "TYR",
}

ROTATABLE_POLAR_H = {
    "SER", "THR", "TYR", "CYS", "CYM",
}


def classify_residue(
    residue: ResidueID,
    atoms: list[Atom],
) -> str:

    if residue.resname in PROTEIN_NAMES:
        return "protein"

    if residue.resname in WATER_NAMES:
        return "water"

    heavy = [a for a in atoms if not is_hydrogen(a)]

    if len(heavy) == 1:
        if heavy[0].element.upper() in METAL_ELEMENTS:
            return "metal"

    n_c = sum(a.element.upper() == "C" for a in heavy)
    n_o = sum(a.element.upper() == "O" for a in heavy)

    if n_c >= 4 and n_o >= 3:
        return "carbohydrate-like"

    return "unknown"


def write_heavy_atom_pdb(
    input_path: Path,
    output_path: Path,
):
    kept = 0
    removed = 0

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with input_path.open() as source, output_path.open("w") as target:
        for line in source:
            record = line[:6].strip()

            if record not in {"ATOM", "HETATM"}:
                target.write(line)
                continue

            atom_name = line[12:16].strip()
            element = (
                line[76:78].strip().upper()
                if len(line) >= 78 else ""
            )

            if not element:
                name = atom_name
                while name and name[0].isdigit():
                    name = name[1:]
                element = name[0].upper() if name else ""

            hydrogen = (
                element in {"H", "D"}
                or atom_name.lstrip("0123456789").startswith("H")
            )

            if hydrogen:
                removed += 1
                continue

            kept += 1
            target.write(line)

    return kept, removed


def main():
    parser = argparse.ArgumentParser(
        description="Stage-0 structural audit"
    )

    parser.add_argument("pdb", type=Path)
    parser.add_argument("--write-heavy", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)

    args = parser.parse_args()

    atoms = parse_pdb(args.pdb)
    residues = group_residues(atoms)

    classification = {
        residue: classify_residue(residue, ratoms)
        for residue, ratoms in residues.items()
    }

    counts = Counter(classification.values())
    n_hydrogen = sum(is_hydrogen(atom) for atom in atoms)
    n_heavy = len(atoms) - n_hydrogen

    print("PROTONATION PIPELINE — STAGE 0")
    print("=" * 39)
    print(f"Input       : {args.pdb}")
    print(f"SHA256      : {sha256_file(args.pdb)}")
    print(f"Atoms       : {len(atoms)}")
    print(f"Heavy atoms : {n_heavy}")
    print(f"Hydrogens   : {n_hydrogen}")
    print(f"Residues    : {len(residues)}")

    print()
    print("Residue classes")
    print("----------------")

    for category in (
        "protein",
        "carbohydrate-like",
        "metal",
        "water",
        "unknown",
    ):
        print(f"{category:20s}: {counts.get(category, 0)}")

    print()
    print("NON-PROTEIN COMPONENTS")
    print("----------------------")

    # Avoid flooding stdout with all bulk waters; summarize them.
    waters = [
        r for r in residues
        if classification[r] == "water"
    ]

    for residue in sorted(
        (
            r for r in residues
            if classification[r] != "protein"
            and classification[r] != "water"
        ),
        key=lambda r: (
            r.chain, r.resseq, r.icode, r.instance, r.resname
        ),
    ):
        ratoms = residues[residue]
        heavy = sum(not is_hydrogen(a) for a in ratoms)
        hydrogen = len(ratoms) - heavy

        print(
            f"{residue.label():16s} "
            f"{classification[residue]:20s} "
            f"heavy={heavy:3d} H={hydrogen:3d}"
        )

    print(f"WATERS_TOTAL     {len(waters)}")

    print()
    print("TITRATABLE / PROTONATION-SENSITIVE")
    print("----------------------------------")

    for residue in sorted(
        residues,
        key=lambda r: (
            r.chain, r.resseq, r.icode, r.instance
        ),
    ):
        if (
            classification[residue] == "protein"
            and residue.resname in TITRATABLE
        ):
            print(residue.label())

    print()
    print("ROTATABLE POLAR-H CANDIDATES")
    print("----------------------------")

    for residue in sorted(
        residues,
        key=lambda r: (
            r.chain, r.resseq, r.icode, r.instance
        ),
    ):
        if (
            classification[residue] == "protein"
            and residue.resname in ROTATABLE_POLAR_H
        ):
            print(residue.label())

    print()
    print("HISTIDINE MICROSTATE CANDIDATES")
    print("-------------------------------")

    histidines = []

    for residue in sorted(
        residues,
        key=lambda r: (
            r.chain, r.resseq, r.icode, r.instance
        ),
    ):
        if residue.resname in {"HIS", "HID", "HIE", "HIP"}:
            histidines.append(residue)
            print(
                f"{residue.label():16s} "
                "candidates=HID,HIE,HIP"
            )

    print()
    print("EXISTING HYDROGEN STATUS")
    print("------------------------")
    print(f"The input contains {n_hydrogen} hydrogen atoms.")
    print("They will NOT be treated as protein/glycan protonation decisions.")

    if args.write_heavy:
        kept, removed = write_heavy_atom_pdb(
            args.pdb,
            args.write_heavy,
        )

        print()
        print(f"Heavy-atom PDB : {args.write_heavy}")
        print(f"Atoms retained : {kept}")
        print(f"H removed      : {removed}")

    if args.json:
        args.json.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        inventory = {
            "input": str(args.pdb),
            "sha256": sha256_file(args.pdb),
            "n_atoms": len(atoms),
            "n_heavy_atoms": n_heavy,
            "n_hydrogens": n_hydrogen,
            "n_residues": len(residues),

            "residues": [
                {
                    **asdict(residue),
                    "label": residue.label(),
                    "classification": classification[residue],
                    "n_atoms": len(residues[residue]),
                    "n_heavy_atoms": sum(
                        not is_hydrogen(a)
                        for a in residues[residue]
                    ),
                }
                for residue in sorted(
                    residues,
                    key=lambda r: (
                        r.chain,
                        r.resseq,
                        r.icode,
                        r.instance,
                        r.resname,
                    ),
                )
            ],

            "histidines": [
                {
                    "residue": residue.label(),
                    "candidate_states": ["HID", "HIE", "HIP"],
                }
                for residue in histidines
            ],
        }

        with args.json.open("w") as handle:
            json.dump(inventory, handle, indent=2)

        print(f"JSON inventory : {args.json}")


if __name__ == "__main__":
    main()
