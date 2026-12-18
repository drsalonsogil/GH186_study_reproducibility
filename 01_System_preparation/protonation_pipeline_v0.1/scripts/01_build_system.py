#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

from protonate.system import build_system


def main():

    parser = argparse.ArgumentParser(
        description="Stage 1: build and validate chemical system"
    )

    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    system = build_system(
        pdb_path=args.pdb,
        audit_json=args.audit,
        config_path=args.config,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open("w") as fh:
        json.dump(system, fh, indent=2)

    print("PROTONATION PIPELINE — STAGE 1")
    print("=" * 39)

    print(f"System          : {system['system']['name']}")
    print(f"pH              : {system['system']['pH']:.2f}")

    print()
    print("Special waters")
    print("--------------")

    crystallographic = [
        w for w in system["special_waters"]
        if w["role"] == "crystallographic_water"
    ]
    explicit_special = [
        w for w in system["special_waters"]
        if w["role"] != "crystallographic_water"
    ]

    for water in explicit_special:
        label = (
            f"{water['resname']}{water['resseq']}"
            + (
                f"#{water['instance']}"
                if water["instance"] > 1
                else ""
            )
        )

        print(
            f"{label:15s} "
            f"serial={water['oxygen_serial']:<7d} "
            f"{water['role']:24s} "
            f"{water['hydrogen_policy']}"
        )

    if crystallographic:
        print(
            f"crystallographic waters: {len(crystallographic)} "
            "[rebuild/optimize]"
        )

    print()
    print("Solvent")
    print("-------")
    print(f"Bulk waters     : {system['bulk_water']['count']}")
    print(f"Other ions      : {len(system['other_ions'])}")

    print()
    print("Disulfides")
    print("----------")

    confirmed = system["disulfides"]["confirmed"]
    possible = system["disulfides"]["possible"]

    if confirmed:
        for bond in confirmed:
            print(
                f"CONFIRMED  "
                f"{bond['residue1']} -- "
                f"{bond['residue2']}  "
                f"{bond['distance_A']:.3f} A"
            )
    else:
        print("No confirmed disulfides.")

    if possible:
        for bond in possible:
            print(
                f"POSSIBLE   "
                f"{bond['residue1']} -- "
                f"{bond['residue2']}  "
                f"{bond['distance_A']:.3f} A"
            )

    print()
    print("Explicit protonation overrides")
    print("------------------------------")

    for residue in system["protein_states"]:
        if residue["selection_source"] != "override":
            continue

        chain = residue["chain"] or "_"

        print(
            f"{chain}:"
            f"{residue['base_residue']}"
            f"{residue['resseq']} -> "
            f"{residue['selected_state']} "
            f"[{residue['role']}]"
            + (
                f" protonated_O={residue['protonated_oxygen']}"
                if residue.get("protonated_oxygen")
                else ""
            )
        )

    histidines = [
        residue
        for residue in system["protein_states"]
        if residue["optimize_protonation"]
    ]

    polar = [
        residue
        for residue in system["protein_states"]
        if residue["optimize_polar_H"]
    ]

    amides = [
        residue
        for residue in system["protein_states"]
        if residue["amide_flip_candidate"]
    ]

    print()
    print("Search space")
    print("------------")
    print(f"Histidine microstates : {len(histidines)}")
    print(f"Rotatable OH/SH       : {len(polar)}")
    print(f"ASN/GLN flip sites    : {len(amides)}")
    print(f"Special water sites   : {len(system['special_waters'])}")

    print()
    print("Histidines")
    print("-----------")

    for residue in histidines:
        chain = residue["chain"] or "_"
        states = "/".join(residue["candidate_states"])

        print(
            f"{chain}:HIS{residue['resseq']:<5d} "
            f"{states:11s} "
            f"(input: {residue['original_resname']})"
        )

    print()
    print(f"System JSON      : {args.output}")


if __name__ == "__main__":
    main()
