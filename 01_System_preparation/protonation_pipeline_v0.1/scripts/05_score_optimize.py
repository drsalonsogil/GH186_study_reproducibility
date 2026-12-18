#!/usr/bin/env python3

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import yaml

from protonate.geometry import angle_deg, distance_A, xyz_list
from protonate.optimize import optimize_component
from protonate.repair import (
    build_repair_pair_list,
    precompute_clash_tables,
    repair_assignment,
    settings_from_config,
)
from protonate.pdbio import (
    Atom,
    ResidueID,
    find_atom_by_serial,
    group_residues,
    is_hydrogen,
    parse_pdb,
    resolve_residue,
    sha256_file,
)
from protonate.scoring import (
    classify_fixed_environment,
    hbond_geometry,
    score_candidate_pair,
    score_unary_candidate,
    weights_from_config,
)


def atom_key(atom: Atom):
    return (
        atom.name,
        round(atom.x, 3),
        round(atom.y, 3),
        round(atom.z, 3),
    )


def map_final_to_reference(final_atoms, reference_atoms):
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

            matches = reference_by_key.get(atom_key(atom), [])

            if len(matches) == 0:
                unmatched.append(
                    {
                        "residue": final_residue.label(),
                        "atom": atom.name,
                        "xyz": xyz_list(atom.xyz, 3),
                    }
                )
                continue

            if len(matches) > 1:
                ambiguous.append(
                    {
                        "residue": final_residue.label(),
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
                f"Final residue {final_residue.label()} maps to multiple "
                f"reference residues: {[x.label() for x in unique]}"
            )

        origin = next(iter(unique))
        origin_for_final[final_residue] = origin

        if origin in final_for_origin:
            raise RuntimeError(
                f"Reference residue {origin.label()} maps to multiple "
                "Stage-3 residues."
            )

        final_for_origin[origin] = final_residue

    if unmatched:
        raise RuntimeError(
            "Stage-5 heavy-atom mapping found unmatched atoms. "
            f"First cases: {unmatched[:10]}"
        )

    if ambiguous:
        raise RuntimeError(
            "Stage-5 heavy-atom mapping is ambiguous. "
            f"First cases: {ambiguous[:10]}"
        )

    return origin_for_final, final_for_origin


def site_anchor_keys(sites: list[dict]) -> set[tuple]:
    result = set()

    for site in sites:
        for anchor in site["anchors"]:
            xyz = anchor["xyz"]
            result.add(
                (
                    anchor["atom"],
                    round(float(xyz[0]), 3),
                    round(float(xyz[1]), 3),
                    round(float(xyz[2]), 3),
                )
            )

    return result


def min_anchor_distance(site_a: dict, site_b: dict) -> float:
    best = float("inf")

    for a in site_a["anchors"]:
        for b in site_b["anchors"]:
            best = min(best, distance_A(a["xyz"], b["xyz"]))

    return best


def min_site_point_distance(site: dict, point) -> float:
    return min(
        distance_A(anchor["xyz"], point)
        for anchor in site["anchors"]
    )


def local_environment(site: dict, environment: dict) -> dict:
    # Tight local subsets make candidate scoring scale with local chemistry,
    # not with all ~18k solvent molecules.
    acceptors = [
        item
        for item in environment["acceptors"]
        if min_site_point_distance(site, item["xyz"]) <= 4.2
    ]

    donors = [
        item
        for item in environment["donors"]
        if min_site_point_distance(site, item["D"]) <= 4.2
    ]

    charged = [
        item
        for item in environment["charged_sites"]
        if min_site_point_distance(site, item["xyz"]) <= 8.0
    ]

    clashes = [
        item
        for item in environment["clash_atoms"]
        if min_site_point_distance(site, item["xyz"]) <= 5.2
    ]

    return {
        "acceptors": acceptors,
        "donors": donors,
        "charged_sites": charged,
        "clash_atoms": clashes,
        "bridge_atoms": environment["bridge_atoms"],
    }


def build_environment_aware_graph(
    sites: list[dict],
    environment: dict,
    direct_cutoff_A: float,
    shared_environment_cutoff_A: float,
    active_site_coupling_cutoff_A: float,
) -> nx.Graph:
    graph = nx.Graph()
    by_id = {site["id"]: site for site in sites}

    for site in sites:
        graph.add_node(
            site["id"],
            site_type=site["type"],
            residue=site["residue_label"],
            role=site.get("role") or "",
            n_candidates=int(site["n_candidates"]),
            priority=int(bool(site.get("priority", False))),
        )

    def add_reason(a: str, b: str, reason: str, **attrs):
        if graph.has_edge(a, b):
            reasons = set(graph[a][b].get("reasons", "").split(","))
            reasons.discard("")
            reasons.add(reason)
            graph[a][b]["reasons"] = ",".join(sorted(reasons))
            for key, value in attrs.items():
                if key not in graph[a][b]:
                    graph[a][b][key] = value
        else:
            graph.add_edge(a, b, reasons=reason, **attrs)

    # Direct unresolved-site coupling.
    for i in range(len(sites)):
        for j in range(i + 1, len(sites)):
            a = sites[i]
            b = sites[j]
            d = min_anchor_distance(a, b)

            if d <= direct_cutoff_A:
                add_reason(
                    a["id"],
                    b["id"],
                    "direct",
                    direct_distance_A=float(d),
                )

    # Shared fixed polar environment. Bulk waters are deliberately absent
    # from bridge_atoms, preventing solvent percolation across the box.
    for bridge in environment["bridge_atoms"]:
        nearby = [
            site["id"]
            for site in sites
            if min_site_point_distance(site, bridge["xyz"])
            <= shared_environment_cutoff_A
        ]

        for a, b in itertools.combinations(sorted(nearby), 2):
            add_reason(
                a,
                b,
                "shared_fixed_polar",
                shared_partner=bridge["label"],
            )

    # Keep chemically designated active-site sites in one local optimization
    # context when they are spatially close enough, even if a fixed atom lies
    # between them.
    priority = [site for site in sites if site.get("priority", False)]

    for a, b in itertools.combinations(priority, 2):
        d = min_anchor_distance(a, b)

        if d <= active_site_coupling_cutoff_A:
            add_reason(
                a["id"],
                b["id"],
                "active_site_context",
                active_site_distance_A=float(d),
            )

    return graph


def _find_reference_atom(residues, spec: dict, atom_name: str) -> Atom:
    residue = resolve_residue(residues, spec)
    matches = [a for a in residues[residue] if a.name == atom_name]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {residue.label()}:{atom_name}; "
            f"found {len(matches)}"
        )

    return matches[0]



def _site_anchor_xyz(site: dict, atom_name: str):
    matches = [
        anchor["xyz"]
        for anchor in site.get("anchors", [])
        if anchor.get("atom") == atom_name
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one anchor {site['id']}:{atom_name}; "
            f"found {len(matches)}"
        )

    return matches[0]


def _forced_hbond_best_geometry(
    site: dict,
    candidate: dict,
    donor_atom: str,
    acceptor_xyz,
):
    donor_xyz = _site_anchor_xyz(site, donor_atom)
    donor_acceptor_A = distance_A(donor_xyz, acceptor_xyz)
    best = None

    for hydrogen in candidate.get("hydrogens", []):
        if hydrogen.get("parent_atom") != donor_atom:
            continue

        h_xyz = hydrogen["xyz"]
        h_a = distance_A(h_xyz, acceptor_xyz)
        angle = angle_deg(donor_xyz, h_xyz, acceptor_xyz)
        record = {
            "hydrogen": hydrogen.get("name"),
            "D_A_A": float(donor_acceptor_A),
            "H_A_A": float(h_a),
            "D_H_A_deg": float(angle),
        }

        # Prefer the most linear H bond, then the shortest H...A distance.
        rank = (float(angle), -float(h_a))
        if best is None or rank > best[0]:
            best = (rank, record)

    if best is None:
        raise RuntimeError(
            f"Candidate {candidate.get('id')} of {site['id']} has no "
            f"hydrogen attached to donor atom {donor_atom}."
        )

    return best[1]


def _forced_hbond_passes(geometry: dict, constraint: dict) -> bool:
    return (
        geometry["D_A_A"] <= constraint["max_DA_A"]
        and geometry["H_A_A"] <= constraint["max_HA_A"]
        and geometry["D_H_A_deg"] >= constraint["min_DHA_deg"]
    )


def resolve_forced_hbond_constraints(
    config: dict,
    sites: list[dict],
    reference_atoms: list[Atom],
) -> list[dict]:
    raw = config.get("constraints", {}).get("forced_hbonds", []) or []
    if not raw:
        return []

    reference_groups = group_residues(reference_atoms)
    resolved = []

    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                "Each constraints.forced_hbonds entry must be a mapping."
            )

        cid = str(item.get("id") or f"forced_hbond_{index}")
        donor_spec = dict(item.get("donor") or {})
        acceptor_spec = dict(item.get("acceptor") or {})

        donor_atom = donor_spec.pop("atom", None)
        acceptor_atom = acceptor_spec.pop("atom", None)
        if not donor_atom or not acceptor_atom:
            raise ValueError(
                f"{cid}: donor.atom and acceptor.atom are required."
            )

        donor_ref = _find_reference_atom(
            reference_groups,
            donor_spec,
            donor_atom,
        )
        acceptor_ref = _find_reference_atom(
            reference_groups,
            acceptor_spec,
            acceptor_atom,
        )

        donor_label = donor_ref.residue.label()
        acceptor_label = acceptor_ref.residue.label()

        donor_matches = []
        for site in sites:
            if site.get("residue_label") != donor_label:
                continue
            parent_atoms = {
                h.get("parent_atom")
                for candidate in site.get("candidate_states", [])
                for h in candidate.get("hydrogens", [])
            }
            if donor_atom in parent_atoms:
                donor_matches.append(site)

        if len(donor_matches) != 1:
            raise RuntimeError(
                f"{cid}: expected one unresolved donor site for "
                f"{donor_label}:{donor_atom}; found {len(donor_matches)}."
            )

        donor_site = donor_matches[0]

        acceptor_site_matches = [
            site
            for site in sites
            if site.get("residue_label") == acceptor_label
            and any(
                anchor.get("atom") == acceptor_atom
                for anchor in site.get("anchors", [])
            )
        ]
        if len(acceptor_site_matches) > 1:
            raise RuntimeError(
                f"{cid}: acceptor {acceptor_label}:{acceptor_atom} maps "
                "to multiple unresolved sites."
            )
        acceptor_site_id = (
            acceptor_site_matches[0]["id"]
            if acceptor_site_matches
            else None
        )

        constraint = {
            "id": cid,
            "donor_site_id": donor_site["id"],
            "donor_residue": donor_label,
            "donor_atom": donor_atom,
            "acceptor_site_id": acceptor_site_id,
            "acceptor_residue": acceptor_label,
            "acceptor_atom": acceptor_atom,
            "acceptor_xyz": xyz_list(acceptor_ref.xyz),
            "max_DA_A": float(item.get("max_DA_A", 3.5)),
            "max_HA_A": float(item.get("max_HA_A", 2.5)),
            "min_DHA_deg": float(item.get("min_DHA_deg", 135.0)),
            "role": str(item.get("role") or "forced_hbond"),
        }

        if constraint["max_DA_A"] <= 0 or constraint["max_HA_A"] <= 0:
            raise ValueError(f"{cid}: distance cutoffs must be positive.")
        if not (0.0 <= constraint["min_DHA_deg"] <= 180.0):
            raise ValueError(f"{cid}: min_DHA_deg must be within 0..180.")

        # Heavy-atom geometry can never be fixed by proton rotation alone.
        donor_xyz = _site_anchor_xyz(donor_site, donor_atom)
        da = distance_A(donor_xyz, acceptor_ref.xyz)
        if da > constraint["max_DA_A"]:
            raise RuntimeError(
                f"{cid}: donor/acceptor heavy atoms are {da:.3f} A apart, "
                f"beyond max_DA_A={constraint['max_DA_A']:.3f}; proton "
                "orientation alone cannot satisfy this constraint."
            )

        resolved.append(constraint)

    # A donor site may carry more than one forced H-bond only if a candidate
    # can satisfy their intersection. The filtering stage below checks that.
    return resolved


def add_forced_hbond_edges(graph: nx.Graph, constraints: list[dict]):
    for constraint in constraints:
        a = constraint["donor_site_id"]
        b = constraint.get("acceptor_site_id")
        if not b or a == b:
            continue

        if graph.has_edge(a, b):
            reasons = set(graph[a][b].get("reasons", "").split(","))
            reasons.discard("")
            reasons.add("forced_hbond")
            graph[a][b]["reasons"] = ",".join(sorted(reasons))
            ids = set(
                graph[a][b].get("forced_hbond_ids", "").split(",")
            )
            ids.discard("")
            ids.add(constraint["id"])
            graph[a][b]["forced_hbond_ids"] = ",".join(sorted(ids))
        else:
            graph.add_edge(
                a,
                b,
                reasons="forced_hbond",
                forced_hbond_ids=constraint["id"],
            )


def apply_forced_hbond_candidate_filters(
    constraints: list[dict],
    site_by_id: dict[str, dict],
    all_candidate_ids: dict[str, list[str]],
    candidate_ids: dict[str, list[str]],
) -> list[dict]:
    by_donor = defaultdict(list)
    for constraint in constraints:
        by_donor[constraint["donor_site_id"]].append(constraint)

    reports = []

    for site_id, donor_constraints in by_donor.items():
        site = site_by_id[site_id]
        lookup = candidate_lookup(site)
        original = list(all_candidate_ids[site_id])
        allowed = []
        geometries = {}

        for candidate_id in original:
            candidate = lookup[candidate_id]
            per_constraint = {}
            passes_all = True

            for constraint in donor_constraints:
                geom = _forced_hbond_best_geometry(
                    site,
                    candidate,
                    constraint["donor_atom"],
                    constraint["acceptor_xyz"],
                )
                per_constraint[constraint["id"]] = geom
                if not _forced_hbond_passes(geom, constraint):
                    passes_all = False

            if passes_all:
                allowed.append(candidate_id)
                geometries[candidate_id] = per_constraint

        if not allowed:
            details = "; ".join(
                f"{c['id']} {c['donor_residue']}:{c['donor_atom']} -> "
                f"{c['acceptor_residue']}:{c['acceptor_atom']} "
                f"(H...A<={c['max_HA_A']:.2f} A, "
                f"angle>={c['min_DHA_deg']:.1f} deg)"
                for c in donor_constraints
            )
            raise RuntimeError(
                f"No candidate for {site_id} satisfies forced H-bond "
                f"constraint(s): {details}"
            )

        allowed_set = set(allowed)
        all_candidate_ids[site_id] = allowed

        coarse_allowed = [
            cid for cid in candidate_ids[site_id]
            if cid in allowed_set
        ]
        # A hard catalytic constraint outranks the coarse global stride. If
        # the coarse subset contains none of the legal states, search all
        # legal states rather than silently dropping the constraint.
        candidate_ids[site_id] = coarse_allowed or list(allowed)

        reports.append(
            {
                "donor_site_id": site_id,
                "n_candidates_before": len(original),
                "n_candidates_allowed": len(allowed),
                "allowed_candidate_ids": allowed,
                "allowed_geometries": geometries,
            }
        )

    return reports


def selected_forced_hbond_report(
    constraints: list[dict],
    site_by_id: dict[str, dict],
    assignment: dict[str, str],
) -> list[dict]:
    result = []

    for constraint in constraints:
        site = site_by_id[constraint["donor_site_id"]]
        candidate_id = assignment[site["id"]]
        candidate = candidate_lookup(site)[candidate_id]
        geom = _forced_hbond_best_geometry(
            site,
            candidate,
            constraint["donor_atom"],
            constraint["acceptor_xyz"],
        )
        passed = _forced_hbond_passes(geom, constraint)
        result.append(
            {
                **constraint,
                "acceptor_xyz": [float(x) for x in constraint["acceptor_xyz"]],
                "candidate_id": candidate_id,
                "satisfied": bool(passed),
                **geom,
            }
        )

    return result


def catalytic_context(
    config: dict,
    system: dict,
    reference_atoms: list[Atom],
) -> dict:
    reference_groups = group_residues(reference_atoms)
    components = config.get("components", {})
    glycan = components.get("glycan", {})
    reaction = glycan.get("reaction_center", {})

    minus = reaction.get("minus1_residue")
    plus = reaction.get("plus1_residue")

    context = {
        "available": False,
    }

    if not minus or not plus:
        return context

    c1 = _find_reference_atom(
        reference_groups,
        minus,
        minus.get("anomeric_atom", "C1"),
    )
    glyco_o = _find_reference_atom(
        reference_groups,
        plus,
        plus["glycosidic_oxygen"],
    )

    metal_spec = components.get("catalytic_metal")
    ca = None

    if metal_spec:
        ca = _find_reference_atom(
            reference_groups,
            metal_spec,
            metal_spec.get("atom", "CA"),
        )

    catalytic_water_record = next(
        (
            w
            for w in system["special_waters"]
            if w["role"] == "catalytic_water"
        ),
        None,
    )

    wat_o = None
    if catalytic_water_record:
        wat_o = find_atom_by_serial(
            reference_atoms,
            int(catalytic_water_record["oxygen_serial"]),
        )

    base_record = next(
        (
            rec
            for rec in system["protein_states"]
            if (rec.get("role") or "").startswith("catalytic_base")
        ),
        None,
    )

    base_oxygens = []
    if base_record:
        spec = {
            "chain": base_record.get("chain", ""),
            "resseq": base_record["resseq"],
            "icode": base_record.get("icode", ""),
            "resname": base_record["original_resname"],
            "instance": base_record.get("instance", 1),
        }
        residue = resolve_residue(reference_groups, spec)
        base_oxygens = [
            atom
            for atom in reference_groups[residue]
            if atom.name in {"OD1", "OD2", "OE1", "OE2"}
        ]

    geometry = {}
    geometry_ok = True

    if wat_o is not None and ca is not None:
        geometry["Ca_Ow_A"] = distance_A(ca.xyz, wat_o.xyz)
        geometry_ok &= 2.0 <= geometry["Ca_Ow_A"] <= 2.9

    if wat_o is not None:
        geometry["Ow_C1_A"] = distance_A(wat_o.xyz, c1.xyz)
        geometry["Ow_C1_Oglyco_deg"] = angle_deg(
            wat_o.xyz,
            c1.xyz,
            glyco_o.xyz,
        )
        geometry_ok &= 2.7 <= geometry["Ow_C1_A"] <= 4.0
        geometry_ok &= geometry["Ow_C1_Oglyco_deg"] >= 140.0

    return {
        "available": True,
        "C1": np.asarray(c1.xyz, dtype=float),
        "glycosidic_O": np.asarray(glyco_o.xyz, dtype=float),
        "Ca": np.asarray(ca.xyz, dtype=float) if ca else None,
        "catalytic_water_O": (
            np.asarray(wat_o.xyz, dtype=float) if wat_o else None
        ),
        "base_oxygens": [np.asarray(a.xyz, dtype=float) for a in base_oxygens],
        "base_labels": [f"{a.residue.label()}:{a.name}" for a in base_oxygens],
        "geometry": geometry,
        "geometry_ok": bool(geometry_ok),
    }


def catalytic_adjustment(
    site: dict,
    candidate: dict,
    context: dict,
    weights,
) -> dict:
    if not context.get("available"):
        return {"energy": 0.0, "details": []}

    details = []
    energy = 0.0

    if site.get("role") == "catalytic_water" and context["base_oxygens"]:
        oxygen = np.asarray(site["anchors"][0]["xyz"], dtype=float)
        best = None

        for hydrogen in candidate["hydrogens"]:
            h = np.asarray(hydrogen["xyz"], dtype=float)

            for label, acceptor in zip(
                context["base_labels"],
                context["base_oxygens"],
            ):
                geom = hbond_geometry(oxygen, h, acceptor, weights)
                score = geom["geometry_score"]

                if best is None or score > best[0]:
                    best = (score, hydrogen["name"], label, geom)

        if best is not None:
            score, hname, label, geom = best
            contribution = -weights.catalytic_base_hbond_reward * score
            energy += contribution
            details.append(
                {
                    "term": "catalytic_water_to_base",
                    "hydrogen": hname,
                    "acceptor": label,
                    "energy": float(contribution),
                    **geom,
                }
            )

    if site.get("role") == "catalytic_acid":
        glyco_o = context["glycosidic_O"]

        best = None
        for hydrogen in candidate["hydrogens"]:
            parent_name = hydrogen["parent_atom"]
            donor = next(
                np.asarray(a["xyz"], dtype=float)
                for a in site["anchors"]
                if a["atom"] == parent_name
            )
            h = np.asarray(hydrogen["xyz"], dtype=float)
            geom = hbond_geometry(donor, h, glyco_o, weights)
            score = geom["geometry_score"]

            if best is None or score > best[0]:
                best = (score, hydrogen["name"], geom)

        if best is not None:
            score, hname, geom = best
            contribution = -weights.catalytic_acid_hbond_reward * score
            energy += contribution
            details.append(
                {
                    "term": "catalytic_acid_to_glycosidic_O",
                    "hydrogen": hname,
                    "energy": float(contribution),
                    **geom,
                }
            )

    return {"energy": float(energy), "details": details}


def _edge_key(a: str, b: str):
    return (a, b) if a < b else (b, a)


def candidate_lookup(site: dict) -> dict[str, dict]:
    return {c["id"]: c for c in site["candidate_states"]}


def sanitize_unary(score: dict) -> dict:
    return {
        key: value
        for key, value in score.items()
        if key != "capabilities"
    }


def selected_model_breakdown(
    assignment: dict[str, str],
    unary,
    pairwise,
):
    terms = Counter()
    fixed_contacts = []
    pair_contacts = []
    total = 0.0

    for site_id, candidate_id in assignment.items():
        score = unary[site_id][candidate_id]
        total += score["energy"]

        for term, value in score["terms"].items():
            terms[term] += value

        for contact in score["fixed_contacts"]:
            if contact["geometry_score"] >= 0.10:
                fixed_contacts.append(
                    {
                        "site": site_id,
                        "candidate": candidate_id,
                        **contact,
                    }
                )

    for (a, b), matrix in pairwise.items():
        if a not in assignment or b not in assignment:
            continue

        pair = matrix[(assignment[a], assignment[b])]
        total += pair["energy"]

        for term, value in pair["terms"].items():
            terms[f"pair_{term}"] += value

        for interaction in pair["interactions"]:
            if interaction["geometry_score"] >= 0.10:
                pair_contacts.append(
                    {
                        "site_a": a,
                        "site_b": b,
                        "candidate_a": assignment[a],
                        "candidate_b": assignment[b],
                        **interaction,
                    }
                )

    fixed_contacts.sort(key=lambda x: -x["geometry_score"])
    pair_contacts.sort(key=lambda x: -x["geometry_score"])

    return {
        "energy": float(total),
        "terms": {k: float(v) for k, v in sorted(terms.items())},
        "top_fixed_contacts": fixed_contacts[:100],
        "top_pair_contacts": pair_contacts[:100],
    }



def glycan_oh_h_name(oxygen_name: str) -> str:
    """Return a deterministic GLYCAM-style hydroxyl H atom name."""
    if not isinstance(oxygen_name, str) or not oxygen_name:
        raise ValueError(
            f"Cannot derive glycan hydroxyl H name from {oxygen_name!r}"
        )

    if oxygen_name.startswith("O"):
        name = "H" + oxygen_name
        if len(name) <= 4:
            return name

    return "HO"


def _format_atom_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise RuntimeError(
            f"Cannot write PDB atom with invalid atom name: {name!r}"
        )

    name = name.strip()

    if len(name) >= 4:
        return name[:4]

    return f"{name:>4s}"


def _format_pdb_atom(
    serial: int,
    atom_name: str,
    resname: str,
    chain: str,
    resseq: int,
    icode: str,
    xyz,
    element: str = "H",
    record: str = "ATOM",
    occupancy: float = 1.0,
    bfactor: float = 0.0,
):
    x, y, z = [float(v) for v in xyz]
    return (
        f"{record:<6s}{serial:5d} {_format_atom_name(atom_name)} "
        f"{resname:>3s} {chain[:1]:1s}{resseq:4d}{icode[:1]:1s}   "
        f"{x:8.3f}{y:8.3f}{z:8.3f}"
        f"{occupancy:6.2f}{bfactor:6.2f}          {element:>2s}\n"
    )


def selected_h_name(site: dict, candidate: dict, hydrogen: dict) -> str:
    if site["type"] == "protein_rotatable":
        parent = hydrogen["parent_atom"]
        return {
            "OG": "HG",
            "OG1": "HG1",
            "OH": "HH",
            "SG": "HG",
        }.get(parent, hydrogen["name"])

    if site["type"] == "glycan_oh":
        reference_name = candidate.get(
            "metadata", {}
        ).get("reference_h_name")

        if reference_name:
            return reference_name

        # v0.6.2-v0.6.4 Stage-4 JSON can contain
        # reference_h_name=null when the crystal glycan had no H.
        # Derive a unique GLYCAM-style name from the parent oxygen.
        return glycan_oh_h_name(
            hydrogen.get("parent_atom")
        )

    if site["type"] == "carboxylic_acid":
        parent = hydrogen["parent_atom"]
        return {
            "OE1": "HE1",
            "OE2": "HE2",
            "OD1": "HD1",
            "OD2": "HD2",
        }.get(parent, hydrogen["name"])

    return hydrogen["name"]


def map_sites_to_final_residues(sites, final_atoms):
    index = defaultdict(list)

    for atom in final_atoms:
        if is_hydrogen(atom):
            continue
        index[atom_key(atom)].append(atom.residue)

    result = {}

    for site in sites:
        anchor = site["anchors"][0]
        key = (
            anchor["atom"],
            round(float(anchor["xyz"][0]), 3),
            round(float(anchor["xyz"][1]), 3),
            round(float(anchor["xyz"][2]), 3),
        )
        matches = index.get(key, [])

        if len(matches) != 1:
            raise RuntimeError(
                f"Cannot map Stage-5 site {site['id']} to one final residue; "
                f"matches={len(matches)}"
            )

        result[site["id"]] = matches[0]

    return result


def write_best_pdb(
    input_pdb: Path,
    output_pdb: Path,
    sites: list[dict],
    best_assignment: dict[str, str],
):
    atoms = parse_pdb(input_pdb)
    site_by_id = {s["id"]: s for s in sites}
    site_to_residue = map_sites_to_final_residues(sites, atoms)

    additions = defaultdict(list)
    resname_override = {}

    for site_id, candidate_id in best_assignment.items():
        site = site_by_id[site_id]
        candidate = candidate_lookup(site)[candidate_id]
        residue = site_to_residue[site_id]

        if site["type"] == "histidine":
            resname_override[residue] = candidate_id

        for hydrogen in candidate["hydrogens"]:
            additions[residue].append(
                {
                    "name": selected_h_name(site, candidate, hydrogen),
                    "xyz": hydrogen["xyz"],
                    "site_id": site_id,
                }
            )

    # Validate generated names before touching the output file.
    existing_names = defaultdict(set)

    for atom in atoms:
        existing_names[atom.residue].add(atom.name)

    for residue, new_atoms in additions.items():
        generated = [item["name"] for item in new_atoms]

        invalid = [
            name
            for name in generated
            if not isinstance(name, str) or not name.strip()
        ]

        if invalid:
            raise RuntimeError(
                f"Invalid generated H atom names for "
                f"{residue.label()}: {invalid}"
            )

        duplicates = sorted(
            name
            for name, count in Counter(generated).items()
            if count > 1
        )

        if duplicates:
            raise RuntimeError(
                f"Duplicate generated H atom names for "
                f"{residue.label()}: {duplicates}"
            )

        collisions = sorted(
            set(generated) & existing_names[residue]
        )

        if collisions:
            raise RuntimeError(
                f"Generated H atom names collide with existing "
                f"atoms in {residue.label()}: {collisions}"
            )

    last_atom_index = {}
    for idx, atom in enumerate(atoms):
        last_atom_index[atom.residue] = idx

    output_pdb.parent.mkdir(parents=True, exist_ok=True)

    serial = 0
    atom_index = 0

    with input_pdb.open() as src, output_pdb.open("w") as dst:
        for line in src:
            record = line[:6].strip()

            if record not in {"ATOM", "HETATM"}:
                if record == "END":
                    continue
                dst.write(line)
                continue

            atom = atoms[atom_index]
            current_index = atom_index
            atom_index += 1
            serial += 1

            resname = resname_override.get(atom.residue, atom.residue.resname)
            occupancy = atom.occupancy if atom.occupancy is not None else 1.0
            bfactor = atom.bfactor if atom.bfactor is not None else 0.0
            element = atom.element or atom.name[:1]

            dst.write(
                _format_pdb_atom(
                    serial=serial,
                    atom_name=atom.name,
                    resname=resname,
                    chain=atom.residue.chain,
                    resseq=atom.residue.resseq,
                    icode=atom.residue.icode,
                    xyz=atom.xyz,
                    element=element,
                    record=atom.record,
                    occupancy=occupancy,
                    bfactor=bfactor,
                )
            )

            if last_atom_index[atom.residue] == current_index:
                for new_h in additions.get(atom.residue, []):
                    serial += 1
                    dst.write(
                        _format_pdb_atom(
                            serial=serial,
                            atom_name=new_h["name"],
                            resname=resname,
                            chain=atom.residue.chain,
                            resseq=atom.residue.resseq,
                            icode=atom.residue.icode,
                            xyz=new_h["xyz"],
                            element="H",
                            record=atom.record,
                            occupancy=1.0,
                            bfactor=0.0,
                        )
                    )

        dst.write("END\n")

    return {
        "atoms_before": len(atoms),
        "hydrogens_added": sum(len(x) for x in additions.values()),
        "atoms_after": len(parse_pdb(output_pdb)),
    }



def selected_catalytic_acid_geometry(
    sites: list[dict],
    best_assignment: dict[str, str],
    catalytic: dict,
    weights,
):
    if not catalytic.get("available"):
        return None

    glyco_o = catalytic["glycosidic_O"]

    for site in sites:
        if site.get("role") != "catalytic_acid":
            continue

        candidate_id = best_assignment[site["id"]]
        candidate = candidate_lookup(site)[candidate_id]

        if not candidate["hydrogens"]:
            return None

        hydrogen = candidate["hydrogens"][0]
        parent_name = hydrogen["parent_atom"]

        donor = next(
            anchor["xyz"]
            for anchor in site["anchors"]
            if anchor["atom"] == parent_name
        )

        geom = hbond_geometry(
            donor,
            hydrogen["xyz"],
            glyco_o,
            weights,
        )

        return {
            "site_id": site["id"],
            "residue_label": site["residue_label"],
            "candidate_id": candidate_id,
            "protonated_oxygen": parent_name,
            "O_C_O_H_dihedral_deg": candidate.get(
                "metadata", {}
            ).get("measured_O_C_O_H_dihedral_deg"),
            **geom,
        }

    return None


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Stage 5: environment-aware scoring and deterministic "
            "optimization of unresolved proton-placement networks."
        )
    )

    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--reference-pdb", type=Path, required=True)
    parser.add_argument("--sites", type=Path, required=True)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--best-pdb", type=Path, required=True)
    parser.add_argument("--graphml", type=Path, required=True)

    args = parser.parse_args()

    with args.sites.open() as fh:
        stage4 = json.load(fh)

    with args.system.open() as fh:
        system = json.load(fh)

    with args.config.open() as fh:
        config = yaml.safe_load(fh)

    if sha256_file(args.pdb) != stage4["input_sha256"]:
        raise RuntimeError(
            "Stage-5 PDB does not match the Stage-4 candidate JSON."
        )

    if sha256_file(args.reference_pdb) != stage4["reference_sha256"]:
        raise RuntimeError(
            "Stage-5 reference PDB does not match Stage 4."
        )

    sites = stage4["sites"]
    site_by_id = {site["id"]: site for site in sites}

    final_atoms = parse_pdb(args.pdb)
    reference_atoms = parse_pdb(args.reference_pdb)
    map_final_to_reference(final_atoms, reference_atoms)

    unresolved_keys = site_anchor_keys(sites)
    environment = classify_fixed_environment(final_atoms, unresolved_keys)

    weights = weights_from_config(config)

    scoring_config = config.get("scoring", {})
    optimization_config = config.get("optimization", {})

    direct_cutoff = float(scoring_config.get("candidate_pair_cutoff_A", 4.2))
    shared_cutoff = float(
        scoring_config.get("shared_environment_cutoff_A", 3.5)
    )
    active_cutoff = float(
        scoring_config.get("active_site_coupling_cutoff_A", 6.0)
    )

    forced_hbonds = resolve_forced_hbond_constraints(
        config,
        sites,
        reference_atoms,
    )

    forced_priority_ids = set()
    for constraint in forced_hbonds:
        forced_priority_ids.add(constraint["donor_site_id"])
        if constraint.get("acceptor_site_id"):
            forced_priority_ids.add(constraint["acceptor_site_id"])

    for site in sites:
        if site["id"] in forced_priority_ids:
            site["priority"] = True

    graph = build_environment_aware_graph(
        sites,
        environment,
        direct_cutoff_A=direct_cutoff,
        shared_environment_cutoff_A=shared_cutoff,
        active_site_coupling_cutoff_A=active_cutoff,
    )
    add_forced_hbond_edges(graph, forced_hbonds)

    catalytic = catalytic_context(
        config,
        system,
        reference_atoms,
    )

    # Chemical pH context. Old Stage-1 JSON files do not contain pKa values,
    # so read them directly from the YAML.
    chemistry_context = {
        "pH": float(system["system"]["pH"]),
        "reference_pKa": config.get("protonation", {}).get(
            "reference_pKa", {}
        ),
    }
    temperature_K = float(system["system"].get("temperature_K", 300.0))

    unary = {}
    all_candidate_ids = {}
    candidate_ids = {}
    local_environments = {}

    polar_stride = int(
        config.get("sampling", {}).get("global_polar_stride", 1)
    )
    if polar_stride < 1:
        raise ValueError("sampling.global_polar_stride must be >= 1")

    print("PROTONATION PIPELINE — STAGE 5")
    print("=" * 39)
    print("Environment-aware scoring")
    print("-------------------------")
    print(f"Sites                 : {len(sites)}")
    print(f"Fixed acceptors       : {len(environment['acceptors'])}")
    print(f"Fixed donor H         : {len(environment['donors'])}")
    print(f"Formal charge centers : {len(environment['charged_sites'])}")
    print()

    for site in sites:
        local_env = local_environment(site, environment)
        local_environments[site["id"]] = local_env
        unary[site["id"]] = {}
        all_candidate_ids[site["id"]] = []
        candidate_ids[site["id"]] = []

        for candidate_index, candidate in enumerate(site["candidate_states"]):
            cat = catalytic_adjustment(
                site,
                candidate,
                catalytic,
                weights,
            )

            score = score_unary_candidate(
                site,
                candidate,
                local_env,
                weights,
                chemistry_context,
                temperature_K,
                catalytic_adjustment=cat,
            )

            unary[site["id"]][candidate["id"]] = score
            all_candidate_ids[site["id"]].append(candidate["id"])

            if site["type"] in {"protein_rotatable", "glycan_oh"}:
                if candidate_index % polar_stride == 0:
                    candidate_ids[site["id"]].append(candidate["id"])
            else:
                candidate_ids[site["id"]].append(candidate["id"])

        if not candidate_ids[site["id"]]:
            raise RuntimeError(
                f"No global-search candidates retained for {site['id']}."
            )

    forced_filter_report = apply_forced_hbond_candidate_filters(
        forced_hbonds,
        site_by_id,
        all_candidate_ids,
        candidate_ids,
    )

    # Pairwise candidate matrices on environment-aware graph edges.
    # Matrices include the complete fine-grid candidate library so the
    # post-search clash repair can activate intermediate OH/SH dihedrals.
    pairwise = {}

    for a, b in graph.edges():
        key = _edge_key(a, b)
        a, b = key
        matrix = {}

        lookup_a = candidate_lookup(site_by_id[a])
        lookup_b = candidate_lookup(site_by_id[b])

        for ca in all_candidate_ids[a]:
            for cb in all_candidate_ids[b]:
                matrix[(ca, cb)] = score_candidate_pair(
                    site_by_id[a],
                    lookup_a[ca],
                    unary[a][ca],
                    site_by_id[b],
                    lookup_b[cb],
                    unary[b][cb],
                    weights,
                )

        pairwise[key] = matrix

    # Components of the new environment-aware graph.
    components = list(nx.connected_components(graph))
    components.sort(key=lambda x: (-len(x), sorted(x)[0]))

    adjacency = {
        node: set(graph.neighbors(node))
        for node in graph.nodes()
    }

    exact_max_states = int(
        optimization_config.get("exact_max_states", 200000)
    )
    exact_max_sites = int(
        optimization_config.get("exact_max_sites", 6)
    )
    beam_width = int(
        optimization_config.get("beam_width", 400)
    )
    top_k = int(optimization_config.get("top_k", 10))

    component_results = []
    best_assignment = {}
    best_energy_sum = 0.0

    for component_index, members in enumerate(components, start=1):
        site_ids = sorted(members)

        result = optimize_component(
            site_ids,
            candidate_ids,
            unary,
            pairwise,
            adjacency,
            exact_max_states=exact_max_states,
            exact_max_sites=exact_max_sites,
            beam_width=beam_width,
            top_k=top_k,
        )

        best = result["solutions"][0]
        best_assignment.update(best["assignment"])
        best_energy_sum += best["energy"]

        component_results.append(
            {
                "component_id": component_index,
                "site_ids": site_ids,
                **result,
            }
        )

    if len(best_assignment) != len(sites):
        raise RuntimeError(
            f"Optimizer assigned {len(best_assignment)} of {len(sites)} sites."
        )

    # --------------------------------------------------------
    # Hard-clash repair
    # --------------------------------------------------------
    repair_settings = settings_from_config(config)
    repair_pairs = build_repair_pair_list(
        sites,
        min_anchor_distance,
        repair_settings,
    )

    unary_clash, pair_clash = precompute_clash_tables(
        sites,
        all_candidate_ids,
        candidate_lookup,
        local_environments,
        repair_pairs,
        repair_settings,
    )

    repair_result = repair_assignment(
        best_assignment,
        sites,
        all_candidate_ids,
        unary,
        pairwise,
        adjacency,
        unary_clash,
        pair_clash,
        repair_pairs,
        repair_settings,
        coarse_candidate_ids=candidate_ids,
    )

    pre_repair_assignment = dict(best_assignment)
    best_assignment = repair_result["assignment"]

    breakdown_before_repair = selected_model_breakdown(
        pre_repair_assignment,
        unary,
        pairwise,
    )

    breakdown = selected_model_breakdown(
        best_assignment,
        unary,
        pairwise,
    )

    catalytic_acid_geometry = selected_catalytic_acid_geometry(
        sites,
        best_assignment,
        catalytic,
        weights,
    )

    selected_forced_hbonds = selected_forced_hbond_report(
        forced_hbonds,
        site_by_id,
        best_assignment,
    )
    failed_forced = [
        item for item in selected_forced_hbonds
        if not item["satisfied"]
    ]
    if failed_forced:
        raise RuntimeError(
            "Final clash-repaired assignment violates forced H-bond "
            f"constraints: {[x['id'] for x in failed_forced]}"
        )

    # Sanity applies to the pre-repair optimizer result. The hard-clash
    # repair is allowed to sacrifice heuristic energy to enforce geometry.
    if abs(breakdown_before_repair["energy"] - best_energy_sum) > 1.0e-6:
        raise RuntimeError(
            "Global/component energy mismatch before clash repair: "
            f"{breakdown_before_repair['energy']} vs {best_energy_sum}"
        )

    pdb_stats = write_best_pdb(
        args.pdb,
        args.best_pdb,
        sites,
        best_assignment,
    )

    args.graphml.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, args.graphml)

    method_counts = Counter(r["method"] for r in component_results)
    largest = max((len(c) for c in components), default=0)
    isolated = sum(len(c) == 1 for c in components)

    selected_sites = []
    for site in sites:
        candidate_id = best_assignment[site["id"]]
        score = unary[site["id"]][candidate_id]
        selected_sites.append(
            {
                "site_id": site["id"],
                "site_type": site["type"],
                "residue_label": site["residue_label"],
                "role": site.get("role"),
                "candidate_id": candidate_id,
                "unary_score": sanitize_unary(score),
            }
        )

    result = {
        "stage": 5,
        "input_pdb": str(args.pdb),
        "input_sha256": sha256_file(args.pdb),
        "reference_pdb": str(args.reference_pdb),
        "stage4_sites": str(args.sites),
        "config": str(args.config),
        "best_pdb": str(args.best_pdb),
        "best_pdb_sha256": sha256_file(args.best_pdb),
        "score_interpretation": (
            "Lower is better. Values are heuristic kcal/mol-like scores, "
            "not calibrated free energies."
        ),
        "weights": weights.__dict__,
        "graph": {
            "n_nodes": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "n_components": len(components),
            "largest_component_size": largest,
            "n_isolated_sites": isolated,
            "direct_cutoff_A": direct_cutoff,
            "shared_environment_cutoff_A": shared_cutoff,
            "active_site_coupling_cutoff_A": active_cutoff,
        },
        "environment": {
            "fixed_acceptors": len(environment["acceptors"]),
            "fixed_donor_H": len(environment["donors"]),
            "formal_charge_centers": len(environment["charged_sites"]),
            "bridge_atoms_nonwater": len(environment["bridge_atoms"]),
        },
        "clash_repair": {
            "settings": repair_settings.__dict__,
            "initial": repair_result["initial"],
            "final": repair_result["final"],
            "converged": repair_result["converged"],
            "changed_sites": repair_result["changed_sites"],
            "iterations": repair_result["iterations"],
            "energy_before_repair": breakdown_before_repair["energy"],
            "energy_after_repair": breakdown["energy"],
        },
        "catalytic_context": {
            "available": catalytic.get("available", False),
            "geometry_ok": catalytic.get("geometry_ok"),
            "geometry": catalytic.get("geometry", {}),
            "base_labels": catalytic.get("base_labels", []),
            "selected_catalytic_acid_geometry": catalytic_acid_geometry,
        },
        "forced_hbonds": {
            "n_constraints": len(forced_hbonds),
            "candidate_filters": forced_filter_report,
            "selected": selected_forced_hbonds,
        },
        "optimization": {
            "exact_max_states": exact_max_states,
            "exact_max_sites": exact_max_sites,
            "beam_width": beam_width,
            "top_k": top_k,
            "method_counts": dict(method_counts),
        },
        "best_model": {
            "energy": breakdown["energy"],
            "terms": breakdown["terms"],
            "assignment": best_assignment,
            "selected_sites": selected_sites,
            "top_fixed_contacts": breakdown["top_fixed_contacts"],
            "top_pair_contacts": breakdown["top_pair_contacts"],
            "pdb_stats": pdb_stats,
        },
        "components": component_results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as fh:
        json.dump(result, fh, indent=2)

    print("Environment-aware graph")
    print("-----------------------")
    print(f"Edges              : {graph.number_of_edges()}")
    print(f"Components         : {len(components)}")
    print(f"Largest component  : {largest}")
    print(f"Isolated sites     : {isolated}")
    print()
    print("Optimization")
    print("------------")
    print(f"Exact components   : {method_counts.get('exact', 0)}")
    print(f"Beam components    : {method_counts.get('beam', 0)}")
    print(f"Beam width         : {beam_width}")
    print(f"Global polar stride: {polar_stride}")
    print(
        f"Heuristic E before repair: "
        f"{breakdown_before_repair['energy']:.4f}"
    )
    print(
        f"Heuristic E after repair : "
        f"{breakdown['energy']:.4f}"
    )
    print()

    print("Iterative hard-clash repair")
    print("---------------------------")
    print(
        f"Initial hard clashes : "
        f"{repair_result['initial']['count']}"
    )
    print(
        f"Initial severity     : "
        f"{repair_result['initial']['severity']:.6f}"
    )
    print(
        f"Initial soft overlaps: "
        f"{repair_result['initial']['soft_count']}  "
        f"severity={repair_result['initial']['soft_severity']:.6f}"
    )
    print(
        f"Final hard clashes   : "
        f"{repair_result['final']['count']}"
    )
    print(
        f"Final severity       : "
        f"{repair_result['final']['severity']:.6f}"
    )
    print(
        f"Final soft overlaps  : "
        f"{repair_result['final']['soft_count']}  "
        f"severity={repair_result['final']['soft_severity']:.6f}"
    )
    print(
        f"Iterations           : "
        f"{len(repair_result['iterations'])}"
    )
    print(
        f"Sites changed        : "
        f"{len(repair_result['changed_sites'])}"
    )
    methods = repair_result.get("method_counts", {})
    print(
        "Repair methods       : "
        + (
            ", ".join(
                f"{name}={count}"
                for name, count in sorted(methods.items())
            )
            if methods
            else "none"
        )
    )
    print(
        f"Converged clash-free : "
        f"{'YES' if repair_result['converged'] else 'NO'}"
    )
    print()

    if catalytic.get("available"):
        print("GH92 catalytic geometry")
        print("-----------------------")
        for key, value in catalytic.get("geometry", {}).items():
            suffix = " deg" if key.endswith("deg") else " A"
            print(f"{key:20s}: {value:8.3f}{suffix}")
        print(f"Geometry guard     : {'PASS' if catalytic['geometry_ok'] else 'FAIL'}")
        print()

        if catalytic_acid_geometry is not None:
            print("Selected catalytic-acid donor geometry")
            print("--------------------------------------")
            print(
                f"State              : "
                f"{catalytic_acid_geometry['candidate_id']}"
            )
            print(
                f"Protonated oxygen  : "
                f"{catalytic_acid_geometry['protonated_oxygen']}"
            )
            dih = catalytic_acid_geometry.get(
                "O_C_O_H_dihedral_deg"
            )
            if dih is not None:
                print(
                    f"O-C-O-H dihedral   : {dih:8.3f} deg"
                )
            print(
                f"H...Oglyco          : "
                f"{catalytic_acid_geometry['H_A_A']:8.3f} A"
            )
            print(
                f"O-H...Oglyco angle  : "
                f"{catalytic_acid_geometry['D_H_A_deg']:8.3f} deg"
            )
            print(
                f"H-bond geometry     : "
                f"{catalytic_acid_geometry['geometry_score_pct']:8.2f} %"
            )
            print()

    if forced_hbonds:
        print("Forced catalytic H-bonds")
        print("--------------------------")
        for item in selected_forced_hbonds:
            print(
                f"{item['id']}: "
                f"{item['donor_residue']}:{item['donor_atom']} -> "
                f"{item['acceptor_residue']}:{item['acceptor_atom']}  "
                f"state={item['candidate_id']}  "
                f"H...A={item['H_A_A']:.3f} A  "
                f"D-H...A={item['D_H_A_deg']:.1f} deg  "
                f"{'PASS' if item['satisfied'] else 'FAIL'}"
            )
        print()

    print("Selected catalytic/priority sites")
    print("---------------------------------")
    for site in sites:
        if not site.get("priority", False):
            continue
        cid = best_assignment[site["id"]]
        energy = unary[site["id"]][cid]["energy"]
        anchor_names = ",".join(a["atom"] for a in site["anchors"])
        print(
            f"{site['residue_label']:15s} "
            f"{anchor_names:10s} "
            f"{site['type']:18s} -> {cid:16s} "
            f"unary={energy:8.3f}"
        )

    print()
    print("Best model")
    print("----------")
    print(f"PDB     : {args.best_pdb}")
    print(f"JSON    : {args.output}")
    print(f"GraphML : {args.graphml}")
    print(
        f"H added : {pdb_stats['hydrogens_added']}  "
        f"atoms {pdb_stats['atoms_before']} -> {pdb_stats['atoms_after']}"
    )
    print()
    print(
        "NOTE: Stage-5 energies are heuristic ranking scores, not "
        "physical free energies."
    )


if __name__ == "__main__":
    main()
