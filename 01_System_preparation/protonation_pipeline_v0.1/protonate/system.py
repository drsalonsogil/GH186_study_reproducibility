from __future__ import annotations

from pathlib import Path
import json

import yaml

from protonate.chemistry import (
    STATES,
    canonical_residue,
)
from protonate.pdbio import (
    Atom,
    ResidueID,
    distance,
    find_atom,
    find_atom_by_serial,
    group_residues,
    parse_pdb,
    resolve_residue,
    sha256_file,
)


DISULFIDE_CONFIRMED_MAX = 2.25
DISULFIDE_POSSIBLE_MAX = 2.70

WATER_NAMES = {"HOH", "WAT", "TIP3", "TIP3P", "SOL"}


def selection_key(
    chain: str,
    resseq: int,
    icode: str = "",
    instance: int = 1,
):
    """Key used for user selections/overrides, independent of residue name."""
    return (
        chain or "",
        int(resseq),
        icode or "",
        int(instance),
    )


def identity_key(
    chain: str,
    resseq: int,
    icode: str,
    resname: str,
    instance: int = 1,
):
    """Exact residue-instance identity, including residue name."""
    return (
        chain or "",
        int(resseq),
        icode or "",
        resname,
        int(instance),
    )


def detect_disulfides(
    residues: dict[ResidueID, list[Atom]],
):
    cysteines = []

    for residue, atoms in residues.items():
        if canonical_residue(residue.resname) != "CYS":
            continue

        sg = [atom for atom in atoms if atom.name == "SG"]
        if len(sg) == 1:
            cysteines.append((residue, sg[0]))

    confirmed = []
    possible = []

    for i in range(len(cysteines)):
        r1, sg1 = cysteines[i]

        for j in range(i + 1, len(cysteines)):
            r2, sg2 = cysteines[j]

            d = distance(sg1, sg2)
            item = {
                "residue1": r1.label(),
                "residue2": r2.label(),
                "distance_A": d,
            }

            if d <= DISULFIDE_CONFIRMED_MAX:
                confirmed.append(item)
            elif d <= DISULFIDE_POSSIBLE_MAX:
                possible.append(item)

    return confirmed, possible


def _special_water_from_spec(
    atoms,
    residues,
    spec,
    role,
    subrole,
):
    oxygen_serial = spec.get("oxygen_serial")

    if oxygen_serial is not None:
        oxygen = find_atom_by_serial(
            atoms,
            int(oxygen_serial),
        )
        residue = oxygen.residue

        expected_name = spec.get("oxygen", "O")
        if oxygen.name != expected_name:
            raise ValueError(
                f"Configured water atom serial {oxygen_serial} "
                f"is {oxygen.name}, not {expected_name}."
            )

        expected_resname = spec.get("resname")
        if expected_resname and oxygen.residue.resname != expected_resname:
            raise ValueError(
                f"Atom serial {oxygen_serial} belongs to "
                f"{oxygen.residue.label()}, not "
                f"{expected_resname}{spec.get('resseq', '?')}."
            )

        if "resseq" in spec and oxygen.residue.resseq != int(spec["resseq"]):
            raise ValueError(
                f"Atom serial {oxygen_serial} belongs to "
                f"{oxygen.residue.label()}, not residue "
                f"{spec['resseq']}."
            )

    else:
        residue = resolve_residue(residues, spec)
        oxygen = find_atom(
            residues[residue],
            spec.get("oxygen", "O"),
        )

    return {
        "residue": residue,
        "oxygen": oxygen,
        "role": role,
        "subrole": subrole,
        "metal_ligand": bool(spec.get("metal_ligand", False)),
        "hydrogen_policy": (
            "rebuild_optimize"
            if spec.get("optimize_orientation", True)
            else "preserve"
        ),
    }


def build_system(
    pdb_path: Path,
    audit_json: Path,
    config_path: Path,
):

    atoms = parse_pdb(pdb_path)
    residues = group_residues(atoms)

    with audit_json.open() as fh:
        audit = json.load(fh)

    with config_path.open() as fh:
        config = yaml.safe_load(fh)

    current_sha = sha256_file(pdb_path)
    audited_sha = audit["sha256"]

    if current_sha != audited_sha:
        raise RuntimeError(
            "Stage-0 SHA256 does not match current input PDB.\n"
            f"Current : {current_sha}\n"
            f"Audit   : {audited_sha}\n"
            "Rerun Stage 0 before continuing."
        )

    components = config.get("components", {})

    # ---------------- Glycan ----------------
    glycan = components.get("glycan", {})
    glycan_residues = []

    cap_spec = glycan.get("cap")
    if cap_spec:
        glycan_residues.append(
            {
                "residue": resolve_residue(residues, cap_spec),
                "role": "glycan_cap",
            }
        )

    for spec in glycan.get("residues", []):
        glycan_residues.append(
            {
                "residue": resolve_residue(residues, spec),
                "role": "carbohydrate",
            }
        )

    # ---------------- Catalytic metal ----------------
    metal_spec = components.get("catalytic_metal")
    catalytic_metal = None

    if metal_spec:
        metal_residue = resolve_residue(
            residues,
            metal_spec,
        )

        metal_atom_name = metal_spec.get(
            "atom",
            metal_spec.get("element", "CA"),
        )

        metal_atom = find_atom(
            residues[metal_residue],
            metal_atom_name,
        )

        catalytic_metal = {
            "residue": metal_residue,
            "atom": metal_atom,
            "element": metal_spec.get(
                "element",
                metal_atom.element,
            ),
            "formal_charge": metal_spec.get(
                "formal_charge",
                metal_spec.get("charge"),
            ),
        }

    # ---------------- Special waters ----------------
    waters_config = components.get("waters", {})
    special_waters = []

    for spec in waters_config.get("catalytic", []):
        special_waters.append(
            _special_water_from_spec(
                atoms,
                residues,
                spec,
                role="catalytic_water",
                subrole=spec.get("role", "nucleophile"),
            )
        )

    for spec in waters_config.get(
        "structural_metal_ligands",
        [],
    ):
        special_waters.append(
            _special_water_from_spec(
                atoms,
                residues,
                spec,
                role="structural_metal_water",
                subrole=None,
            )
        )

    # Crystal structures frequently contain water oxygens with no H atoms.
    # When requested, automatically promote every otherwise-unassigned
    # crystallographic water to an orientable variable-water site. This is
    # deliberately separate from the default pre-solvated-box policy, where
    # bulk-water H orientations are preserved exactly.
    cryst_cfg = waters_config.get("crystallographic", {}) or {}
    cryst_mode = str(cryst_cfg.get("selection", "none")).lower()

    if cryst_mode in {"all", "all_unassigned"}:
        already = {item["residue"] for item in special_waters}
        allowed_names = set(cryst_cfg.get("resnames", WATER_NAMES))

        for residue, ratoms in residues.items():
            if residue in already:
                continue
            if residue.resname not in allowed_names:
                continue

            oxygen_atoms = [
                atom for atom in ratoms
                if atom.name in {"O", "OW"}
            ]
            if len(oxygen_atoms) != 1:
                raise ValueError(
                    f"Crystallographic water {residue.label()} has "
                    f"{len(oxygen_atoms)} candidate oxygen atoms; expected 1."
                )

            special_waters.append(
                {
                    "residue": residue,
                    "oxygen": oxygen_atoms[0],
                    "role": "crystallographic_water",
                    "subrole": None,
                    "metal_ligand": False,
                    "hydrogen_policy": (
                        "rebuild_optimize"
                        if cryst_cfg.get("optimize_orientation", True)
                        else "rebuild_fixed"
                    ),
                }
            )

    special_water_ids = {
        identity_key(
            item["residue"].chain,
            item["residue"].resseq,
            item["residue"].icode,
            item["residue"].resname,
            item["residue"].instance,
        )
        for item in special_waters
    }

    # ---------------- Stage-0 classification ----------------
    classification = {}

    for item in audit["residues"]:
        key = identity_key(
            item["chain"],
            item["resseq"],
            item["icode"],
            item["resname"],
            item.get("instance", 1),
        )
        classification[key] = item["classification"]

    all_waters = []

    for residue in residues:
        key = identity_key(
            residue.chain,
            residue.resseq,
            residue.icode,
            residue.resname,
            residue.instance,
        )

        if classification.get(key) == "water":
            all_waters.append(residue)

    bulk_waters = [
        residue
        for residue in all_waters
        if identity_key(
            residue.chain,
            residue.resseq,
            residue.icode,
            residue.resname,
            residue.instance,
        ) not in special_water_ids
    ]

    # ---------------- Disulfides ----------------
    confirmed_ss, possible_ss = detect_disulfides(residues)

    disulfide_residues = set()
    for bond in confirmed_ss:
        disulfide_residues.add(bond["residue1"])
        disulfide_residues.add(bond["residue2"])

    # ---------------- Overrides ----------------
    protonation = config.get("protonation", {})
    defaults = protonation.get("defaults", {})
    histidine_states = protonation.get(
        "histidine_states",
        ["HID", "HIE", "HIP"],
    )

    overrides = {}

    for override in protonation.get("overrides", []):
        key = selection_key(
            override.get("chain", ""),
            override["resseq"],
            override.get("icode", ""),
            override.get("instance", 1),
        )

        if key in overrides:
            raise ValueError(
                f"Duplicate protonation override: {key}"
            )

        overrides[key] = override

    # ---------------- Protein states ----------------
    protein_states = []

    for item in audit["residues"]:

        if item["classification"] != "protein":
            continue

        original = item["resname"]
        base = canonical_residue(original)

        key = selection_key(
            item["chain"],
            item["resseq"],
            item["icode"],
            item.get("instance", 1),
        )

        label = (
            f"{item['chain'] or '_'}:"
            f"{original}{item['resseq']}"
            f"{item['icode'] or ''}"
        )
        if item.get("instance", 1) > 1:
            label += f"#{item['instance']}"

        state = {
            "chain": item["chain"],
            "resseq": item["resseq"],
            "icode": item["icode"],
            "instance": item.get("instance", 1),
            "original_resname": original,
            "base_residue": base,
            "selected_state": base,
            "candidate_states": [],
            "optimize_protonation": False,
            "optimize_polar_H": False,
            "amide_flip_candidate": False,
            "locked": False,
            "role": None,
            "protonated_oxygen": None,
            "selection_source": "standard_template",
        }

        if label in disulfide_residues:
            state.update(
                {
                    "selected_state": "CYX",
                    "candidate_states": ["CYX"],
                    "locked": True,
                    "role": "disulfide",
                    "selection_source": "geometry_disulfide",
                }
            )

        elif key in overrides:
            override = overrides[key]
            selected = override["state"]

            if selected not in STATES:
                raise ValueError(
                    f"Unknown state '{selected}' for residue {label}"
                )

            chemical_state = STATES[selected]

            if chemical_state.base_residue != base:
                raise ValueError(
                    f"Override {selected} is incompatible with "
                    f"{label} (base residue {base})."
                )

            state.update(
                {
                    "selected_state": selected,
                    "candidate_states": [selected],
                    "optimize_protonation": False,
                    "locked": bool(
                        override.get("locked", True)
                    ),
                    "role": override.get("role"),
                    "protonated_oxygen": override.get(
                        "protonated_oxygen"
                    ),
                    "selection_source": "override",
                }
            )

        elif base == "HIS":
            state.update(
                {
                    "selected_state": None,
                    "candidate_states": list(histidine_states),
                    "optimize_protonation": True,
                    "selection_source": "environmental_search",
                }
            )

        elif base in {"ASP", "GLU", "LYS", "ARG"}:
            selected = defaults.get(base)

            if selected is None:
                raise ValueError(
                    f"No default protonation state specified for {base}."
                )

            if selected not in STATES:
                raise ValueError(
                    f"Unknown default state '{selected}' for {base}."
                )

            state.update(
                {
                    "selected_state": selected,
                    "candidate_states": [selected],
                    "selection_source": "pH_default",
                }
            )

        elif base in {"SER", "THR", "TYR", "CYS"}:
            state.update(
                {
                    "selected_state": base,
                    "candidate_states": [base],
                    "optimize_polar_H": True,
                    "selection_source": "neutral_default",
                }
            )

        if base in {"ASN", "GLN"}:
            state["amide_flip_candidate"] = True

        if state["selected_state"] in {"ASH", "GLH"}:
            state["polar_H_constraint"] = (
                "carboxylic_O-C-O-H_syn_0deg"
            )

            locked_o = state.get("protonated_oxygen")
            if locked_o is not None:
                allowed = (
                    {"OD1", "OD2"}
                    if state["selected_state"] == "ASH"
                    else {"OE1", "OE2"}
                )
                if locked_o not in allowed:
                    raise ValueError(
                        f"Invalid protonated_oxygen '{locked_o}' for "
                        f"{label} in state {state['selected_state']}; "
                        f"allowed: {sorted(allowed)}"
                    )

        protein_states.append(state)

    # ---------------- Other metal-like ions ----------------
    catalytic_metal_id = None

    if catalytic_metal:
        r = catalytic_metal["residue"]
        catalytic_metal_id = identity_key(
            r.chain,
            r.resseq,
            r.icode,
            r.resname,
            r.instance,
        )

    other_metal_like = []

    for item in audit["residues"]:

        if item["classification"] != "metal":
            continue

        key = identity_key(
            item["chain"],
            item["resseq"],
            item["icode"],
            item["resname"],
            item.get("instance", 1),
        )

        if key == catalytic_metal_id:
            continue

        other_metal_like.append(
            {
                "chain": item["chain"],
                "resseq": item["resseq"],
                "icode": item["icode"],
                "instance": item.get("instance", 1),
                "resname": item["resname"],
                "role": "bulk_or_other_ion",
                "participate_in_protonation_search": False,
            }
        )

    result = {
        "system": {
            "name": config["system"]["name"],
            "pH": float(config["system"]["pH"]),
            "temperature_K": float(
                config["system"].get("temperature_K", 300.0)
            ),
            "input_pdb": str(pdb_path),
            "input_sha256": current_sha,
        },

        "forcefield": config.get("forcefield", {}),

        "sampling": config.get("sampling", {}),

        "scoring": config.get("scoring", {}),

        "optimization": config.get("optimization", {}),

        "glycan": [
            {
                "chain": x["residue"].chain,
                "resseq": x["residue"].resseq,
                "icode": x["residue"].icode,
                "instance": x["residue"].instance,
                "resname": x["residue"].resname,
                "role": x["role"],
            }
            for x in glycan_residues
        ],

        "catalytic_metal": (
            {
                "chain": catalytic_metal["residue"].chain,
                "resseq": catalytic_metal["residue"].resseq,
                "instance": catalytic_metal["residue"].instance,
                "resname": catalytic_metal["residue"].resname,
                "atom": catalytic_metal["atom"].name,
                "serial": catalytic_metal["atom"].serial,
                "element": catalytic_metal["element"],
                "formal_charge": catalytic_metal["formal_charge"],
            }
            if catalytic_metal
            else None
        ),

        "special_waters": [
            {
                "chain": x["residue"].chain,
                "resseq": x["residue"].resseq,
                "instance": x["residue"].instance,
                "resname": x["residue"].resname,
                "oxygen": x["oxygen"].name,
                "oxygen_serial": x["oxygen"].serial,
                "role": x["role"],
                "subrole": x["subrole"],
                "metal_ligand": x["metal_ligand"],
                "hydrogen_policy": x["hydrogen_policy"],
            }
            for x in special_waters
        ],

        "bulk_water": {
            "count": len(bulk_waters),
            "hydrogen_policy": "preserve",
            "participate_in_orientation_search": False,
        },

        "other_ions": other_metal_like,

        "disulfides": {
            "confirmed": confirmed_ss,
            "possible": possible_ss,
        },

        "protein_states": protein_states,
    }

    return result
