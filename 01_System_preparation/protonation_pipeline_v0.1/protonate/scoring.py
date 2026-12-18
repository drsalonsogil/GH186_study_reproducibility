from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from protonate.geometry import angle_deg, distance_A
from protonate.pdbio import Atom, group_residues, is_hydrogen


WATER_NAMES = {"WAT", "HOH", "TIP3", "TIP3P", "SOL"}


@dataclass(frozen=True)
class ScoreWeights:
    hbond_reward: float = 2.5
    clash_weight: float = 20.0
    buried_unsatisfied_weight: float = 0.6
    electrostatic_scale: float = 4.0
    shared_partner_competition: float = 1.0
    catalytic_base_hbond_reward: float = 2.0
    catalytic_acid_hbond_reward: float = 2.0
    hbond_HA_ideal_A: float = 1.85
    hbond_HA_sigma_A: float = 0.45
    hbond_HA_max_A: float = 2.80
    hbond_angle_min_deg: float = 90.0
    burial_radius_A: float = 5.0
    burial_neighbors_threshold: int = 18
    electrostatic_cutoff_A: float = 8.0


def weights_from_config(config: dict) -> ScoreWeights:
    block = config.get("scoring", {})

    return ScoreWeights(
        hbond_reward=float(block.get("hbond_reward", 2.5)),
        clash_weight=float(block.get("clash_weight", 20.0)),
        buried_unsatisfied_weight=float(
            block.get("buried_unsatisfied_weight", 0.6)
        ),
        electrostatic_scale=float(
            block.get("electrostatic_scale", 4.0)
        ),
        shared_partner_competition=float(
            block.get("shared_partner_competition", 1.0)
        ),
        catalytic_base_hbond_reward=float(
            block.get("catalytic_base_hbond_reward", 2.0)
        ),
        catalytic_acid_hbond_reward=float(
            block.get("catalytic_acid_hbond_reward", 2.0)
        ),
        hbond_HA_ideal_A=float(
            block.get("hbond_HA_ideal_A", 1.85)
        ),
        hbond_HA_sigma_A=float(
            block.get("hbond_HA_sigma_A", 0.45)
        ),
        hbond_HA_max_A=float(
            block.get("hbond_HA_max_A", 2.80)
        ),
        hbond_angle_min_deg=float(
            block.get("hbond_angle_min_deg", 90.0)
        ),
        burial_radius_A=float(
            block.get("burial_radius_A", 5.0)
        ),
        burial_neighbors_threshold=int(
            block.get("burial_neighbors_threshold", 18)
        ),
        electrostatic_cutoff_A=float(
            block.get("electrostatic_cutoff_A", 8.0)
        ),
    )


def _element_from_name(name: str) -> str:
    stripped = name.strip().lstrip("0123456789")
    if not stripped:
        return ""
    return stripped[0].upper()


def _xyz(x):
    return np.asarray(x, dtype=float)


def hbond_geometry(
    donor_xyz,
    hydrogen_xyz,
    acceptor_xyz,
    weights: ScoreWeights,
) -> dict:
    r_ha = distance_A(hydrogen_xyz, acceptor_xyz)
    theta = angle_deg(donor_xyz, hydrogen_xyz, acceptor_xyz)

    if r_ha > weights.hbond_HA_max_A:
        distance_score = 0.0
    else:
        z = (
            (r_ha - weights.hbond_HA_ideal_A)
            / weights.hbond_HA_sigma_A
        )
        distance_score = math.exp(-0.5 * z * z)

    if theta <= weights.hbond_angle_min_deg:
        angle_score = 0.0
    else:
        x = (
            (theta - weights.hbond_angle_min_deg)
            / (180.0 - weights.hbond_angle_min_deg)
        )
        angle_score = max(0.0, min(1.0, x)) ** 2

    score = distance_score * angle_score

    return {
        "H_A_A": float(r_ha),
        "D_H_A_deg": float(theta),
        "distance_score": float(distance_score),
        "angle_score": float(angle_score),
        "geometry_score": float(score),
        "geometry_score_pct": float(100.0 * score),
    }


def _clash_penalty(distance: float, element: str) -> float:
    # Conservative hard-overlap detector. Ordinary H-bond distances
    # are deliberately outside these limits.
    cutoff = 1.05 if element.upper() == "H" else 1.25

    if distance >= cutoff:
        return 0.0

    x = (cutoff - distance) / cutoff
    return x * x


def _candidate_anchor_map(site: dict) -> dict[str, np.ndarray]:
    return {
        anchor["atom"]: _xyz(anchor["xyz"])
        for anchor in site["anchors"]
    }


def candidate_capabilities(site: dict, candidate: dict) -> dict:
    anchors = _candidate_anchor_map(site)
    site_type = site["type"]

    donors = []
    acceptors = []
    charge = 0.0

    for hydrogen in candidate["hydrogens"]:
        parent = hydrogen["parent_atom"]
        if parent not in anchors:
            # Cross-residue glycan parent atoms are never the proton donor;
            # the H parent itself is always the site anchor.
            continue

        factor = 0.65 if parent.startswith("S") else 1.0

        donors.append(
            {
                "D": anchors[parent],
                "H": _xyz(hydrogen["xyz"]),
                "donor_atom": parent,
                "hydrogen_name": hydrogen["name"],
                "factor": factor,
            }
        )

    if site_type == "protein_rotatable":
        atom = site["anchors"][0]["atom"]
        acceptors.append(
            {
                "A": anchors[atom],
                "acceptor_atom": atom,
                "factor": 0.65 if atom.startswith("S") else 0.9,
            }
        )

    elif site_type == "glycan_oh":
        atom = site["anchors"][0]["atom"]
        acceptors.append(
            {
                "A": anchors[atom],
                "acceptor_atom": atom,
                "factor": 0.9,
            }
        )

    elif site_type == "special_water":
        atom = site["anchors"][0]["atom"]
        acceptors.append(
            {
                "A": anchors[atom],
                "acceptor_atom": atom,
                "factor": 1.0,
            }
        )

    elif site_type == "histidine":
        state = candidate["id"]

        if state == "HID":
            acceptors.append(
                {
                    "A": anchors["NE2"],
                    "acceptor_atom": "NE2",
                    "factor": 0.95,
                }
            )
        elif state == "HIE":
            acceptors.append(
                {
                    "A": anchors["ND1"],
                    "acceptor_atom": "ND1",
                    "factor": 0.95,
                }
            )
        elif state == "HIP":
            charge = 1.0
        else:
            raise ValueError(f"Unknown histidine state {state}")

    elif site_type == "carboxylic_acid":
        protonated = candidate["metadata"]["protonated_oxygen"]

        for atom, xyz in anchors.items():
            if atom != protonated:
                acceptors.append(
                    {
                        "A": xyz,
                        "acceptor_atom": atom,
                        "factor": 1.0,
                    }
                )

    else:
        raise ValueError(f"Unsupported site type: {site_type}")

    if anchors:
        center = np.mean(
            np.stack(list(anchors.values()), axis=0),
            axis=0,
        )
    else:
        center = np.zeros(3)

    return {
        "donors": donors,
        "acceptors": acceptors,
        "charge": charge,
        "charge_center": center,
    }


def _residue_label(atom: Atom) -> str:
    return atom.residue.label()


def _acceptor_spec(atom: Atom) -> tuple[bool, float, bool, str]:
    """Return (is_acceptor, factor, bridge_allowed, kind)."""
    res = atom.residue.resname
    name = atom.name
    elem = atom.element.upper() or _element_from_name(name)

    if res in WATER_NAMES and name == "O":
        return True, 1.0, False, "bulk_water_O"

    if name in {"O", "OXT"}:
        return True, 1.0, True, "backbone_or_generic_O"

    if res in {"ASP", "ASH"} and name in {"OD1", "OD2"}:
        factor = 1.1 if res == "ASP" else 0.9
        return True, factor, True, "carboxyl_O"

    if res in {"GLU", "GLH"} and name in {"OE1", "OE2"}:
        factor = 1.1 if res == "GLU" else 0.9
        return True, factor, True, "carboxyl_O"

    if res == "ASN" and name == "OD1":
        return True, 1.0, True, "amide_O"

    if res == "GLN" and name == "OE1":
        return True, 1.0, True, "amide_O"

    if res in {"HIS", "HID", "HIE"} and name in {"ND1", "NE2"}:
        return True, 0.95, True, "imidazole_N"

    if res == "MET" and name == "SD":
        return True, 0.5, True, "thioether_S"

    # GLYCAM/generic carbohydrate oxygens.
    if elem == "O" and res not in {
        "SER", "THR", "TYR", "CYS", "CYM", "CYX"
    }:
        return True, 0.9, True, "generic_O"

    return False, 0.0, False, ""


def _infer_parent_heavy(
    hydrogen: Atom,
    atoms: list[Atom],
) -> Atom | None:
    heavy = [a for a in atoms if not is_hydrogen(a)]
    if not heavy:
        return None

    ranked = sorted(
        (
            (distance_A(hydrogen.xyz, atom.xyz), atom)
            for atom in heavy
        ),
        key=lambda x: x[0],
    )

    distance, atom = ranked[0]
    element = atom.element.upper() or _element_from_name(atom.name)
    cutoff = 1.55 if element == "S" else 1.30

    if distance > cutoff:
        return None

    return atom


def classify_fixed_environment(
    atoms: list[Atom],
    unresolved_anchor_keys: set[tuple],
) -> dict:
    groups = group_residues(atoms)

    acceptors = []
    donors = []
    charged_sites = []
    clash_atoms = []
    bridge_atoms = {}

    for atom in atoms:
        key = (
            atom.name,
            round(atom.x, 3),
            round(atom.y, 3),
            round(atom.z, 3),
        )

        if is_hydrogen(atom):
            clash_atoms.append(
                {
                    "id": f"atom:{atom.serial}",
                    "xyz": _xyz(atom.xyz),
                    "element": "H",
                    "label": f"{atom.residue.label()}:{atom.name}",
                }
            )
            continue

        if key in unresolved_anchor_keys:
            # Dynamic heavy atoms are handled by candidate/pair scoring,
            # never as fixed-environment clash or H-bond partners.
            continue

        clash_atoms.append(
            {
                "id": f"atom:{atom.serial}",
                "xyz": _xyz(atom.xyz),
                "element": atom.element.upper()
                or _element_from_name(atom.name),
                "label": f"{atom.residue.label()}:{atom.name}",
            }
        )

        is_acc, factor, bridge_allowed, kind = _acceptor_spec(atom)

        if is_acc:
            partner_id = f"A:{atom.serial}"
            entry = {
                "id": partner_id,
                "xyz": _xyz(atom.xyz),
                "factor": factor,
                "label": f"{atom.residue.label()}:{atom.name}",
                "kind": kind,
                "bridge_allowed": bridge_allowed,
                "capacity": 1,
            }
            acceptors.append(entry)

            if bridge_allowed:
                bridge_atoms[partner_id] = entry

    # Fixed donor hydrogens. The hydrogen itself is the capacity-limited
    # interaction partner, while the donor-heavy coordinate defines angle.
    for residue, ratoms in groups.items():
        if residue.resname in {"HIS"}:
            # Unresolved histidines contain no imidazole N-H by Stage 3.
            pass

        for atom in ratoms:
            if not is_hydrogen(atom):
                continue

            parent = _infer_parent_heavy(atom, ratoms)

            if parent is None:
                continue

            parent_element = (
                parent.element.upper()
                or _element_from_name(parent.name)
            )

            if parent_element not in {"N", "O", "S"}:
                continue

            parent_key = (
                parent.name,
                round(parent.x, 3),
                round(parent.y, 3),
                round(parent.z, 3),
            )

            if parent_key in unresolved_anchor_keys:
                continue

            partner_id = f"D:{atom.serial}"
            entry = {
                "id": partner_id,
                "D": _xyz(parent.xyz),
                "H": _xyz(atom.xyz),
                "factor": 0.7 if parent_element == "S" else 1.0,
                "label": (
                    f"{residue.label()}:{parent.name}-{atom.name}"
                ),
                "kind": (
                    "bulk_water_donor"
                    if residue.resname in WATER_NAMES
                    else "fixed_donor"
                ),
                "bridge_allowed": residue.resname not in WATER_NAMES,
                "capacity": 1,
            }
            donors.append(entry)

            if entry["bridge_allowed"]:
                bridge_atoms[partner_id] = {
                    "id": partner_id,
                    "xyz": _xyz(parent.xyz),
                    "label": entry["label"],
                    "kind": entry["kind"],
                    "bridge_allowed": True,
                    "capacity": 1,
                }

    # Formal-charge centers for a restrained, screened electrostatic prior.
    for residue, ratoms in groups.items():
        by_name = {a.name: a for a in ratoms if not is_hydrogen(a)}
        res = residue.resname

        if res == "ASP" and {"OD1", "OD2"} <= set(by_name):
            center = 0.5 * (
                _xyz(by_name["OD1"].xyz) + _xyz(by_name["OD2"].xyz)
            )
            charged_sites.append(
                {"xyz": center, "q": -1.0, "label": residue.label()}
            )

        elif res == "GLU" and {"OE1", "OE2"} <= set(by_name):
            center = 0.5 * (
                _xyz(by_name["OE1"].xyz) + _xyz(by_name["OE2"].xyz)
            )
            charged_sites.append(
                {"xyz": center, "q": -1.0, "label": residue.label()}
            )

        elif res == "LYS" and "NZ" in by_name:
            charged_sites.append(
                {
                    "xyz": _xyz(by_name["NZ"].xyz),
                    "q": 1.0,
                    "label": residue.label(),
                }
            )

        elif res == "ARG" and "CZ" in by_name:
            charged_sites.append(
                {
                    "xyz": _xyz(by_name["CZ"].xyz),
                    "q": 1.0,
                    "label": residue.label(),
                }
            )

        elif res == "CA" and "CA" in by_name:
            charged_sites.append(
                {
                    "xyz": _xyz(by_name["CA"].xyz),
                    "q": 2.0,
                    "label": residue.label(),
                }
            )

        elif res == "Na+":
            heavy = list(by_name.values())
            if len(heavy) == 1:
                charged_sites.append(
                    {
                        "xyz": _xyz(heavy[0].xyz),
                        "q": 1.0,
                        "label": residue.label(),
                    }
                )

    return {
        "acceptors": acceptors,
        "donors": donors,
        "charged_sites": charged_sites,
        "clash_atoms": clash_atoms,
        "bridge_atoms": list(bridge_atoms.values()),
    }


def pH_prior_energy(
    site: dict,
    candidate: dict,
    system: dict,
    temperature_K: float,
) -> float:
    if site["type"] != "histidine":
        return 0.0

    if candidate["id"] != "HIP":
        return 0.0

    pH = float(system.get("pH", 7.0))
    pka = float(
        system.get("reference_pKa", {}).get("HIS", 6.0)
    )

    # RT ln(10) (pH - pKa), kcal/mol, for the protonated state
    # relative to neutral at the specified solution pH.
    R_kcal = 0.00198720425864083
    return R_kcal * temperature_K * math.log(10.0) * (pH - pka)


def burial_neighbor_count(
    site: dict,
    heavy_atoms: list[dict],
    radius_A: float,
) -> int:
    anchors = [_xyz(a["xyz"]) for a in site["anchors"]]
    count = 0

    for atom in heavy_atoms:
        xyz = atom["xyz"]
        if any(distance_A(anchor, xyz) <= radius_A for anchor in anchors):
            count += 1

    return count


def score_unary_candidate(
    site: dict,
    candidate: dict,
    environment: dict,
    weights: ScoreWeights,
    system_chemistry: dict,
    temperature_K: float,
    catalytic_adjustment: dict | None = None,
) -> dict:
    caps = candidate_capabilities(site, candidate)

    hbond_contacts = []
    hbond_sum = 0.0

    # Each donor H takes its best fixed acceptor.
    for donor in caps["donors"]:
        best = None

        for acceptor in environment["acceptors"]:
            geom = hbond_geometry(
                donor["D"], donor["H"], acceptor["xyz"], weights
            )
            score = (
                geom["geometry_score"]
                * donor["factor"]
                * acceptor["factor"]
            )

            if best is None or score > best[0]:
                best = (score, acceptor, geom)

        if best is not None and best[0] > 0.0:
            score, acceptor, geom = best
            hbond_sum += score
            hbond_contacts.append(
                {
                    "direction": "site_donor_to_fixed_acceptor",
                    "partner_id": acceptor["id"],
                    "partner": acceptor["label"],
                    "score": float(score),
                    **geom,
                }
            )

    # Each candidate acceptor takes its best fixed donor H.
    for acceptor in caps["acceptors"]:
        best = None

        for donor in environment["donors"]:
            geom = hbond_geometry(
                donor["D"], donor["H"], acceptor["A"], weights
            )
            score = (
                geom["geometry_score"]
                * donor["factor"]
                * acceptor["factor"]
            )

            if best is None or score > best[0]:
                best = (score, donor, geom)

        if best is not None and best[0] > 0.0:
            score, donor, geom = best
            hbond_sum += score
            hbond_contacts.append(
                {
                    "direction": "fixed_donor_to_site_acceptor",
                    "partner_id": donor["id"],
                    "partner": donor["label"],
                    "score": float(score),
                    **geom,
                }
            )

    hbond_energy = -weights.hbond_reward * hbond_sum

    # Candidate-H clashes with the fixed model.
    clash_raw = 0.0
    worst_clashes = []

    for donor in caps["donors"]:
        h = donor["H"]

        for atom in environment["clash_atoms"]:
            d = distance_A(h, atom["xyz"])
            penalty = _clash_penalty(d, atom["element"])

            if penalty <= 0.0:
                continue

            clash_raw += penalty
            worst_clashes.append(
                {
                    "partner": atom["label"],
                    "distance_A": float(d),
                    "raw_penalty": float(penalty),
                }
            )

    worst_clashes.sort(key=lambda x: -x["raw_penalty"])
    clash_energy = weights.clash_weight * clash_raw

    ph_energy = pH_prior_energy(
        site,
        candidate,
        system_chemistry,
        temperature_K,
    )

    electrostatic = 0.0

    if abs(caps["charge"]) > 1.0e-8:
        for fixed in environment["charged_sites"]:
            r = distance_A(caps["charge_center"], fixed["xyz"])
            if r < 0.5 or r > weights.electrostatic_cutoff_A:
                continue

            electrostatic += (
                weights.electrostatic_scale
                * caps["charge"]
                * fixed["q"]
                / r
            )

    # Approximate buried-unsatisfied baseline. Pairwise H-bonds later can
    # compensate energetically; this term is intentionally modest.
    heavy_environment = [
        atom
        for atom in environment["clash_atoms"]
        if atom["element"] != "H"
    ]

    neighbors = burial_neighbor_count(
        site,
        heavy_environment,
        weights.burial_radius_A,
    )

    # Exposed terminal polar groups are allowed to point toward solvent.
    # Do not penalize a missing explicit H-bond unless the site is genuinely
    # buried. This is important for termini of carbohydrate H-bond chains
    # and other solvent-facing OH/SH groups.
    is_buried = neighbors >= weights.burial_neighbors_threshold
    burial_fraction = 1.0 if is_buried else 0.0

    n_polar_features = len(caps["donors"]) + len(caps["acceptors"])
    fixed_satisfaction = min(1.0, hbond_sum)
    unsatisfied_energy = (
        weights.buried_unsatisfied_weight
        * burial_fraction
        * max(0.0, n_polar_features - fixed_satisfaction)
    )

    catalytic_energy = 0.0
    catalytic_details = []

    if catalytic_adjustment:
        catalytic_energy = float(catalytic_adjustment.get("energy", 0.0))
        catalytic_details = list(catalytic_adjustment.get("details", []))

    total = (
        hbond_energy
        + clash_energy
        + ph_energy
        + electrostatic
        + unsatisfied_energy
        + catalytic_energy
    )

    return {
        "candidate_id": candidate["id"],
        "energy": float(total),
        "terms": {
            "hbond": float(hbond_energy),
            "clash": float(clash_energy),
            "pH_prior": float(ph_energy),
            "electrostatic": float(electrostatic),
            "buried_unsatisfied": float(unsatisfied_energy),
            "catalytic": float(catalytic_energy),
            "torsion": 0.0,
        },
        "hbond_score_sum": float(hbond_sum),
        "burial_neighbor_count": int(neighbors),
        "is_buried": bool(is_buried),
        "fixed_contacts": hbond_contacts,
        "worst_clashes": worst_clashes[:10],
        "catalytic_details": catalytic_details,
        "capabilities": caps,
    }


def score_candidate_pair(
    site_a: dict,
    cand_a: dict,
    score_a: dict,
    site_b: dict,
    cand_b: dict,
    score_b: dict,
    weights: ScoreWeights,
) -> dict:
    caps_a = score_a["capabilities"]
    caps_b = score_b["capabilities"]

    hbond_sum = 0.0
    interactions = []

    def directional(donors, acceptors, direction):
        nonlocal hbond_sum

        for donor in donors:
            best = None

            for acceptor in acceptors:
                geom = hbond_geometry(
                    donor["D"], donor["H"], acceptor["A"], weights
                )
                score = (
                    geom["geometry_score"]
                    * donor["factor"]
                    * acceptor["factor"]
                )

                if best is None or score > best[0]:
                    best = (score, acceptor, geom)

            if best is not None and best[0] > 0.0:
                score, acceptor, geom = best
                hbond_sum += score
                interactions.append(
                    {
                        "direction": direction,
                        "score": float(score),
                        **geom,
                    }
                )

    directional(
        caps_a["donors"],
        caps_b["acceptors"],
        "A_donor_to_B_acceptor",
    )
    directional(
        caps_b["donors"],
        caps_a["acceptors"],
        "B_donor_to_A_acceptor",
    )

    hbond_energy = -weights.hbond_reward * hbond_sum

    # Cross-site H/heavy and H/H hard-overlap penalties.
    clash_raw = 0.0

    anchors_a = [(_xyz(x["xyz"]), x["atom"]) for x in site_a["anchors"]]
    anchors_b = [(_xyz(x["xyz"]), x["atom"]) for x in site_b["anchors"]]

    for donor in caps_a["donors"]:
        for xyz, atom_name in anchors_b:
            clash_raw += _clash_penalty(
                distance_A(donor["H"], xyz),
                _element_from_name(atom_name),
            )

    for donor in caps_b["donors"]:
        for xyz, atom_name in anchors_a:
            clash_raw += _clash_penalty(
                distance_A(donor["H"], xyz),
                _element_from_name(atom_name),
            )

    for donor_a in caps_a["donors"]:
        for donor_b in caps_b["donors"]:
            clash_raw += _clash_penalty(
                distance_A(donor_a["H"], donor_b["H"]),
                "H",
            )

    clash_energy = weights.clash_weight * clash_raw

    electrostatic = 0.0
    if abs(caps_a["charge"] * caps_b["charge"]) > 1.0e-8:
        r = distance_A(caps_a["charge_center"], caps_b["charge_center"])
        if r >= 0.5:
            electrostatic = (
                weights.electrostatic_scale
                * caps_a["charge"]
                * caps_b["charge"]
                / r
            )

    # Competition for the same fixed donor/acceptor partner creates a real
    # coupling even when two unresolved sites do not contact directly.
    contacts_a = {
        c["partner_id"]: c["score"]
        for c in score_a["fixed_contacts"]
        if c["score"] > 0.20
    }
    contacts_b = {
        c["partner_id"]: c["score"]
        for c in score_b["fixed_contacts"]
        if c["score"] > 0.20
    }

    common = set(contacts_a) & set(contacts_b)
    competition = sum(
        min(contacts_a[p], contacts_b[p])
        for p in common
    )
    competition_energy = weights.shared_partner_competition * competition

    total = hbond_energy + clash_energy + electrostatic + competition_energy

    return {
        "energy": float(total),
        "terms": {
            "hbond": float(hbond_energy),
            "clash": float(clash_energy),
            "electrostatic": float(electrostatic),
            "shared_partner_competition": float(competition_energy),
        },
        "hbond_score_sum": float(hbond_sum),
        "interactions": interactions,
        "shared_fixed_partners": sorted(common),
    }
