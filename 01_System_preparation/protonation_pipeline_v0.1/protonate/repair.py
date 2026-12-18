from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass

from protonate.geometry import angle_deg, distance_A
from protonate.scoring import candidate_capabilities


@dataclass(frozen=True)
class RepairSettings:
    enabled: bool = True

    # Hard-overlap thresholds. These trigger mandatory repair.
    hh_cutoff_A: float = 1.40
    h_on_A_cutoff_A: float = 1.35
    h_on_C_cutoff_A: float = 1.55
    h_on_S_cutoff_A: float = 1.45
    h_on_metal_cutoff_A: float = 1.70

    # Soft-overlap shells are tie-breakers, not mandatory clashes.
    hh_soft_cutoff_A: float = 1.65
    h_on_A_soft_cutoff_A: float = 1.55
    h_on_C_soft_cutoff_A: float = 1.75
    h_on_S_soft_cutoff_A: float = 1.65
    h_on_metal_soft_cutoff_A: float = 1.90

    # Very short O/N contacts can be genuine H-bonds rather than clashes.
    # Only exempt them if the donor-H-acceptor geometry is plausible.
    hbond_exempt_min_HA_A: float = 1.30
    hbond_exempt_angle_deg: float = 120.0

    pair_search_cutoff_A: float = 4.5
    max_iterations: int = 20
    exact_max_states: int = 300000
    exact_max_sites: int = 5
    beam_width: int = 1200
    neighbor_shells: int = 1
    max_local_sites: int = 8
    energy_tolerance: float = 1.0e-9

    # Hierarchical repair: current state + best alternative, then
    # current + two best alternatives, before fine-grid fallback.
    coarse_first: bool = True
    coarse_top_k: int = 3
    coarse_max_states: int = 5000


def settings_from_config(config: dict) -> RepairSettings:
    block = config.get("clash_repair", {})

    return RepairSettings(
        enabled=bool(block.get("enabled", True)),
        hh_cutoff_A=float(block.get("hh_cutoff_A", 1.40)),
        h_on_A_cutoff_A=float(block.get("h_on_A_cutoff_A", 1.35)),
        h_on_C_cutoff_A=float(block.get("h_on_C_cutoff_A", 1.55)),
        h_on_S_cutoff_A=float(block.get("h_on_S_cutoff_A", 1.45)),
        h_on_metal_cutoff_A=float(block.get("h_on_metal_cutoff_A", 1.70)),
        hh_soft_cutoff_A=float(block.get("hh_soft_cutoff_A", 1.65)),
        h_on_A_soft_cutoff_A=float(
            block.get("h_on_A_soft_cutoff_A", 1.55)
        ),
        h_on_C_soft_cutoff_A=float(
            block.get("h_on_C_soft_cutoff_A", 1.75)
        ),
        h_on_S_soft_cutoff_A=float(
            block.get("h_on_S_soft_cutoff_A", 1.65)
        ),
        h_on_metal_soft_cutoff_A=float(
            block.get("h_on_metal_soft_cutoff_A", 1.90)
        ),
        hbond_exempt_min_HA_A=float(
            block.get("hbond_exempt_min_HA_A", 1.30)
        ),
        hbond_exempt_angle_deg=float(
            block.get("hbond_exempt_angle_deg", 120.0)
        ),
        pair_search_cutoff_A=float(
            block.get("pair_search_cutoff_A", 4.5)
        ),
        max_iterations=int(block.get("max_iterations", 20)),
        exact_max_states=int(block.get("exact_max_states", 300000)),
        exact_max_sites=int(block.get("exact_max_sites", 5)),
        beam_width=int(block.get("beam_width", 1200)),
        neighbor_shells=int(block.get("neighbor_shells", 1)),
        max_local_sites=int(block.get("max_local_sites", 8)),
        energy_tolerance=float(block.get("energy_tolerance", 1.0e-9)),
        coarse_first=bool(block.get("coarse_first", True)),
        coarse_top_k=int(block.get("coarse_top_k", 3)),
        coarse_max_states=int(block.get("coarse_max_states", 5000)),
    )


def _element_from_name(name: str) -> str:
    stripped = name.strip().lstrip("0123456789")
    if not stripped:
        return ""
    upper = stripped.upper()
    if upper.startswith("NA"):
        return "NA"
    if upper.startswith("CA"):
        return "CA"
    if upper.startswith("MG"):
        return "MG"
    if upper.startswith("ZN"):
        return "ZN"
    return upper[0]


def _cutoffs_for_element(
    element: str,
    settings: RepairSettings,
) -> tuple[float, float]:
    e = element.upper()

    if e == "H":
        return settings.hh_cutoff_A, settings.hh_soft_cutoff_A
    if e in {"O", "N"}:
        return (
            settings.h_on_A_cutoff_A,
            settings.h_on_A_soft_cutoff_A,
        )
    if e in {"S", "P"}:
        return (
            settings.h_on_S_cutoff_A,
            settings.h_on_S_soft_cutoff_A,
        )
    if e in {"CA", "NA", "MG", "ZN", "FE", "MN", "CU"}:
        return (
            settings.h_on_metal_cutoff_A,
            settings.h_on_metal_soft_cutoff_A,
        )
    return (
        settings.h_on_C_cutoff_A,
        settings.h_on_C_soft_cutoff_A,
    )


def _event_severity(distance: float, cutoff: float) -> float:
    if distance >= cutoff:
        return 0.0
    x = (cutoff - distance) / cutoff
    return x * x


def _candidate_donor_map(site: dict, candidate: dict) -> dict[str, object]:
    caps = candidate_capabilities(site, candidate)
    return {
        donor["hydrogen_name"]: donor["D"]
        for donor in caps["donors"]
    }


def _candidate_acceptor_names(site: dict, candidate: dict) -> set[str]:
    caps = candidate_capabilities(site, candidate)
    return {
        acceptor["acceptor_atom"]
        for acceptor in caps["acceptors"]
    }


def _fixed_acceptor_atom_ids(local_environment: dict) -> set[str]:
    result = set()

    for acceptor in local_environment.get("acceptors", []):
        aid = str(acceptor.get("id", ""))

        if aid.startswith("A:"):
            result.add(f"atom:{aid.split(':', 1)[1]}")

    return result


def _valid_hbond_contact(
    donor_xyz,
    hydrogen_xyz,
    acceptor_xyz,
    distance: float,
    settings: RepairSettings,
) -> bool:
    if distance < settings.hbond_exempt_min_HA_A:
        return False

    angle = angle_deg(
        donor_xyz,
        hydrogen_xyz,
        acceptor_xyz,
    )

    return angle >= settings.hbond_exempt_angle_deg


def _overlap_event(
    *,
    signature: str,
    kind: str,
    site_ids: list[str],
    hydrogen: str,
    partner: str,
    distance: float,
    hard_cutoff: float,
    soft_cutoff: float,
) -> dict | None:
    if distance >= soft_cutoff:
        return None

    if distance < hard_cutoff:
        level = "hard"
        severity = _event_severity(distance, hard_cutoff)
    else:
        level = "soft"
        width = max(soft_cutoff - hard_cutoff, 1.0e-12)
        x = (soft_cutoff - distance) / width
        severity = x * x

    return {
        "signature": signature,
        "kind": kind,
        "level": level,
        "site_ids": site_ids,
        "hydrogen": hydrogen,
        "partner": partner,
        "distance_A": float(distance),
        "cutoff_A": float(hard_cutoff),
        "soft_cutoff_A": float(soft_cutoff),
        "severity": float(severity),
    }


def candidate_fixed_clashes(
    site: dict,
    candidate: dict,
    local_environment: dict,
    settings: RepairSettings,
) -> dict:
    events = []
    donor_map = _candidate_donor_map(site, candidate)
    fixed_acceptors = _fixed_acceptor_atom_ids(local_environment)

    for hydrogen in candidate.get("hydrogens", []):
        hxyz = hydrogen["xyz"]

        for atom in local_environment["clash_atoms"]:
            element = atom["element"].upper() or _element_from_name(
                atom["label"].rsplit(":", 1)[-1]
            )
            hard_cutoff, soft_cutoff = _cutoffs_for_element(
                element,
                settings,
            )
            d = distance_A(hxyz, atom["xyz"])

            if d >= soft_cutoff:
                continue

            # A short contact to a genuine O/N acceptor is not a clash
            # when the candidate hydrogen points toward it with plausible
            # donor-H-acceptor geometry.
            if (
                element in {"O", "N"}
                and atom["id"] in fixed_acceptors
                and hydrogen["name"] in donor_map
                and _valid_hbond_contact(
                    donor_map[hydrogen["name"]],
                    hxyz,
                    atom["xyz"],
                    d,
                    settings,
                )
            ):
                continue

            event = _overlap_event(
                signature=(
                    f"fixed|{site['id']}|"
                    f"{hydrogen['name']}|{atom['id']}"
                ),
                kind="H-fixed",
                site_ids=[site["id"]],
                hydrogen=hydrogen["name"],
                partner=atom["label"],
                distance=d,
                hard_cutoff=hard_cutoff,
                soft_cutoff=soft_cutoff,
            )

            if event is not None:
                events.append(event)

    return _summarize(events)


def candidate_pair_clashes(
    site_a: dict,
    cand_a: dict,
    site_b: dict,
    cand_b: dict,
    settings: RepairSettings,
) -> dict:
    events = []

    hydrogens_a = cand_a.get("hydrogens", [])
    hydrogens_b = cand_b.get("hydrogens", [])

    anchors_a = site_a["anchors"]
    anchors_b = site_b["anchors"]

    donors_a = _candidate_donor_map(site_a, cand_a)
    donors_b = _candidate_donor_map(site_b, cand_b)
    acceptors_a = _candidate_acceptor_names(site_a, cand_a)
    acceptors_b = _candidate_acceptor_names(site_b, cand_b)

    for ha in hydrogens_a:
        for anchor in anchors_b:
            element = _element_from_name(anchor["atom"])
            hard_cutoff, soft_cutoff = _cutoffs_for_element(
                element,
                settings,
            )
            d = distance_A(ha["xyz"], anchor["xyz"])

            if d >= soft_cutoff:
                continue

            if (
                element in {"O", "N"}
                and anchor["atom"] in acceptors_b
                and ha["name"] in donors_a
                and _valid_hbond_contact(
                    donors_a[ha["name"]],
                    ha["xyz"],
                    anchor["xyz"],
                    d,
                    settings,
                )
            ):
                continue

            event = _overlap_event(
                signature=(
                    f"pair|{site_a['id']}|{site_b['id']}|"
                    f"{ha['name']}|{anchor['atom']}"
                ),
                kind="H-heavy",
                site_ids=[site_a["id"], site_b["id"]],
                hydrogen=f"{site_a['id']}:{ha['name']}",
                partner=f"{site_b['id']}:{anchor['atom']}",
                distance=d,
                hard_cutoff=hard_cutoff,
                soft_cutoff=soft_cutoff,
            )

            if event is not None:
                events.append(event)

    for hb in hydrogens_b:
        for anchor in anchors_a:
            element = _element_from_name(anchor["atom"])
            hard_cutoff, soft_cutoff = _cutoffs_for_element(
                element,
                settings,
            )
            d = distance_A(hb["xyz"], anchor["xyz"])

            if d >= soft_cutoff:
                continue

            if (
                element in {"O", "N"}
                and anchor["atom"] in acceptors_a
                and hb["name"] in donors_b
                and _valid_hbond_contact(
                    donors_b[hb["name"]],
                    hb["xyz"],
                    anchor["xyz"],
                    d,
                    settings,
                )
            ):
                continue

            event = _overlap_event(
                signature=(
                    f"pair|{site_b['id']}|{site_a['id']}|"
                    f"{hb['name']}|{anchor['atom']}"
                ),
                kind="H-heavy",
                site_ids=[site_a["id"], site_b["id"]],
                hydrogen=f"{site_b['id']}:{hb['name']}",
                partner=f"{site_a['id']}:{anchor['atom']}",
                distance=d,
                hard_cutoff=hard_cutoff,
                soft_cutoff=soft_cutoff,
            )

            if event is not None:
                events.append(event)

    for ha in hydrogens_a:
        for hb in hydrogens_b:
            d = distance_A(ha["xyz"], hb["xyz"])
            hard_cutoff = settings.hh_cutoff_A
            soft_cutoff = settings.hh_soft_cutoff_A

            event = _overlap_event(
                signature=(
                    f"pairHH|{min(site_a['id'], site_b['id'])}|"
                    f"{max(site_a['id'], site_b['id'])}|"
                    f"{ha['name']}|{hb['name']}"
                ),
                kind="H-H",
                site_ids=[site_a["id"], site_b["id"]],
                hydrogen=f"{site_a['id']}:{ha['name']}",
                partner=f"{site_b['id']}:{hb['name']}",
                distance=d,
                hard_cutoff=hard_cutoff,
                soft_cutoff=soft_cutoff,
            )

            if event is not None:
                events.append(event)

    return _summarize(events)


def _summarize(events: list[dict]) -> dict:
    hard = [e for e in events if e.get("level", "hard") == "hard"]
    soft = [e for e in events if e.get("level") == "soft"]

    sorted_events = sorted(
        events,
        key=lambda e: (
            0 if e.get("level", "hard") == "hard" else 1,
            -e["severity"],
            e["signature"],
        ),
    )

    return {
        "count": len(hard),
        "severity": float(sum(e["severity"] for e in hard)),
        "soft_count": len(soft),
        "soft_severity": float(sum(e["severity"] for e in soft)),
        "events": sorted_events,
        "hard_signatures": sorted(e["signature"] for e in hard),
        "soft_signatures": sorted(e["signature"] for e in soft),
    }


def build_repair_pair_list(
    sites: list[dict],
    min_anchor_distance_fn,
    settings: RepairSettings,
) -> list[tuple[str, str]]:
    pairs = []

    for i in range(len(sites)):
        for j in range(i + 1, len(sites)):
            if (
                min_anchor_distance_fn(sites[i], sites[j])
                <= settings.pair_search_cutoff_A
            ):
                a = sites[i]["id"]
                b = sites[j]["id"]
                pairs.append((a, b) if a < b else (b, a))

    return sorted(set(pairs))


def precompute_clash_tables(
    sites: list[dict],
    all_candidate_ids: dict[str, list[str]],
    candidate_lookup_fn,
    local_environments: dict[str, dict],
    repair_pairs: list[tuple[str, str]],
    settings: RepairSettings,
) -> tuple[dict, dict]:
    site_by_id = {s["id"]: s for s in sites}

    unary = {}
    for site in sites:
        sid = site["id"]
        lookup = candidate_lookup_fn(site)
        unary[sid] = {}

        for cid in all_candidate_ids[sid]:
            unary[sid][cid] = candidate_fixed_clashes(
                site,
                lookup[cid],
                local_environments[sid],
                settings,
            )

    pairwise = {}

    for a, b in repair_pairs:
        sa = site_by_id[a]
        sb = site_by_id[b]
        la = candidate_lookup_fn(sa)
        lb = candidate_lookup_fn(sb)

        matrix = {}

        for ca in all_candidate_ids[a]:
            for cb in all_candidate_ids[b]:
                matrix[(ca, cb)] = candidate_pair_clashes(
                    sa,
                    la[ca],
                    sb,
                    lb[cb],
                    settings,
                )

        pairwise[(a, b)] = matrix

    return unary, pairwise


def assignment_clash_report(
    assignment: dict[str, str],
    unary_clash: dict,
    pair_clash: dict,
) -> dict:
    events = []

    for sid, cid in assignment.items():
        events.extend(unary_clash[sid][cid]["events"])

    for (a, b), matrix in pair_clash.items():
        if a not in assignment or b not in assignment:
            continue
        events.extend(matrix[(assignment[a], assignment[b])]["events"])

    summary = _summarize(events)
    summary["signatures"] = list(summary["hard_signatures"])
    return summary


def _energy_for_local_assignment(
    local_assignment: dict[str, str],
    full_assignment: dict[str, str],
    local_sites: set[str],
    unary_energy: dict,
    pair_energy: dict,
) -> float:
    energy = 0.0

    for sid in local_sites:
        cid = local_assignment[sid]
        energy += unary_energy[sid][cid]["energy"]

    for (a, b), matrix in pair_energy.items():
        a_local = a in local_sites
        b_local = b in local_sites

        if not a_local and not b_local:
            continue

        ca = (
            local_assignment[a]
            if a_local
            else full_assignment[a]
        )
        cb = (
            local_assignment[b]
            if b_local
            else full_assignment[b]
        )

        energy += matrix[(ca, cb)]["energy"]

    return float(energy)


def _clashes_for_local_assignment(
    local_assignment: dict[str, str],
    full_assignment: dict[str, str],
    local_sites: set[str],
    unary_clash: dict,
    pair_clash: dict,
) -> dict:
    events = []

    for sid in local_sites:
        events.extend(
            unary_clash[sid][local_assignment[sid]]["events"]
        )

    for (a, b), matrix in pair_clash.items():
        a_local = a in local_sites
        b_local = b in local_sites

        if not a_local and not b_local:
            continue

        ca = (
            local_assignment[a]
            if a_local
            else full_assignment[a]
        )
        cb = (
            local_assignment[b]
            if b_local
            else full_assignment[b]
        )

        events.extend(matrix[(ca, cb)]["events"])

    summary = _summarize(events)
    summary["signatures"] = list(summary["hard_signatures"])
    return summary


def _candidate_objective(
    local_assignment: dict[str, str],
    full_assignment: dict[str, str],
    local_sites: set[str],
    unary_clash: dict,
    pair_clash: dict,
    unary_energy: dict,
    pair_energy: dict,
):
    clashes = _clashes_for_local_assignment(
        local_assignment,
        full_assignment,
        local_sites,
        unary_clash,
        pair_clash,
    )
    energy = _energy_for_local_assignment(
        local_assignment,
        full_assignment,
        local_sites,
        unary_energy,
        pair_energy,
    )

    return (
        int(clashes["count"]),
        float(clashes["severity"]),
        float(clashes["soft_severity"]),
        float(energy),
        clashes,
    )


def _product_count(site_ids, candidate_ids):
    product = 1
    for sid in site_ids:
        product *= len(candidate_ids[sid])
    return product


def _exact_local_search(
    site_ids,
    candidate_ids,
    full_assignment,
    unary_clash,
    pair_clash,
    unary_energy,
    pair_energy,
    method: str = "exact",
):
    local_sites = set(site_ids)
    best = None
    lists = [candidate_ids[sid] for sid in site_ids]

    for choices in itertools.product(*lists):
        assignment = dict(zip(site_ids, choices))
        objective = _candidate_objective(
            assignment,
            full_assignment,
            local_sites,
            unary_clash,
            pair_clash,
            unary_energy,
            pair_energy,
        )

        key = (
            objective[0],
            objective[1],
            objective[2],
            objective[3],
            choices,
        )

        if best is None or key < best[0]:
            best = (
                key,
                assignment,
                objective[4],
                objective[3],
            )

    return {
        "method": method,
        "assignment": best[1],
        "clashes": best[2],
        "local_energy": best[3],
        "state_space": _product_count(site_ids, candidate_ids),
    }


def _beam_local_search(
    site_ids,
    candidate_ids,
    full_assignment,
    unary_clash,
    pair_clash,
    unary_energy,
    pair_energy,
    repair_pair_neighbors,
    beam_width,
    method: str = "fine_beam",
):
    site_set = set(site_ids)

    order = sorted(
        site_ids,
        key=lambda sid: (
            -len(repair_pair_neighbors.get(sid, set()) & site_set),
            len(candidate_ids[sid]),
            sid,
        ),
    )

    beam = [(0, 0.0, 0.0, 0.0, {}, tuple())]

    for sid in order:
        expanded = []

        for (
            partial_count,
            partial_severity,
            partial_soft,
            partial_energy,
            partial,
            signature,
        ) in beam:
            for cid in candidate_ids[sid]:
                new_partial = dict(partial)
                new_partial[sid] = cid

                count = partial_count + unary_clash[sid][cid]["count"]
                severity = (
                    partial_severity
                    + unary_clash[sid][cid]["severity"]
                )
                soft = (
                    partial_soft
                    + unary_clash[sid][cid].get("soft_severity", 0.0)
                )
                energy = (
                    partial_energy
                    + unary_energy[sid][cid]["energy"]
                )

                for (a, b), matrix in pair_clash.items():
                    if sid not in {a, b}:
                        continue

                    other = b if sid == a else a

                    if other in new_partial:
                        ca = new_partial[a]
                        cb = new_partial[b]
                    elif other not in site_set:
                        ca = (
                            cid if a == sid else full_assignment[a]
                        )
                        cb = (
                            cid if b == sid else full_assignment[b]
                        )
                    else:
                        continue

                    metric = matrix[(ca, cb)]
                    count += metric["count"]
                    severity += metric["severity"]
                    soft += metric.get("soft_severity", 0.0)

                for (a, b), matrix in pair_energy.items():
                    if sid not in {a, b}:
                        continue

                    other = b if sid == a else a

                    if other in new_partial:
                        ca = new_partial[a]
                        cb = new_partial[b]
                    elif other not in site_set:
                        ca = (
                            cid if a == sid else full_assignment[a]
                        )
                        cb = (
                            cid if b == sid else full_assignment[b]
                        )
                    else:
                        continue

                    energy += matrix[(ca, cb)]["energy"]

                expanded.append(
                    (
                        int(count),
                        float(severity),
                        float(soft),
                        float(energy),
                        new_partial,
                        signature + (cid,),
                    )
                )

        expanded.sort(
            key=lambda x: (
                x[0],
                x[1],
                x[2],
                x[3],
                x[5],
            )
        )
        beam = expanded[:beam_width]

    ranked = []

    for _, _, _, _, assignment, signature in beam:
        obj = _candidate_objective(
            assignment,
            full_assignment,
            site_set,
            unary_clash,
            pair_clash,
            unary_energy,
            pair_energy,
        )
        ranked.append(
            (
                obj[0],
                obj[1],
                obj[2],
                obj[3],
                signature,
                assignment,
                obj[4],
            )
        )

    ranked.sort(
        key=lambda x: (
            x[0],
            x[1],
            x[2],
            x[3],
            x[4],
        )
    )
    best = ranked[0]

    return {
        "method": method,
        "assignment": best[5],
        "clashes": best[6],
        "local_energy": best[3],
        "state_space": _product_count(site_ids, candidate_ids),
    }


def _single_site_energy_rank(
    sid: str,
    current: dict[str, str],
    candidates: list[str],
    unary_energy: dict,
    pair_energy: dict,
) -> list[str]:
    """Rank alternatives with all other sites frozen at the current state."""
    ranked = []

    for cid in candidates:
        local = {sid: cid}
        energy = _energy_for_local_assignment(
            local,
            current,
            {sid},
            unary_energy,
            pair_energy,
        )
        ranked.append((float(energy), cid))

    ranked.sort(key=lambda x: (x[0], x[1]))
    return [cid for _, cid in ranked]


def _coarse_subset(
    core: set[str],
    current: dict[str, str],
    coarse_candidate_ids: dict[str, list[str]],
    unary_energy: dict,
    pair_energy: dict,
    n_states: int,
) -> dict[str, list[str]]:
    """Current state A1 plus the best n_states-1 coarse alternatives."""
    result = {}

    for sid in sorted(core):
        current_id = current[sid]
        coarse = list(coarse_candidate_ids[sid])

        alternatives = [
            cid
            for cid in _single_site_energy_rank(
                sid,
                current,
                coarse,
                unary_energy,
                pair_energy,
            )
            if cid != current_id
        ]

        keep = [current_id] + alternatives[: max(0, n_states - 1)]
        result[sid] = list(dict.fromkeys(keep))

    return result


def _proposal_is_acceptable(
    current_obj,
    proposal: dict,
    require_count_reduction: bool = False,
) -> tuple[bool, set[str]]:
    old_signatures = set(current_obj[4]["hard_signatures"])
    new_signatures = set(
        proposal["clashes"]["hard_signatures"]
    )
    genuinely_new = new_signatures - old_signatures

    old_key = (
        current_obj[0],
        current_obj[1],
    )
    new_key = (
        proposal["clashes"]["count"],
        proposal["clashes"]["severity"],
    )

    if require_count_reduction:
        clash_improved = new_key[0] < old_key[0]
    else:
        clash_improved = (
            new_key[0] < old_key[0]
            or (
                new_key[0] == old_key[0]
                and new_key[1] < old_key[1] - 1.0e-12
            )
        )

    zero_clash = new_key[0] == 0
    no_new_clash = not genuinely_new or zero_clash

    return clash_improved and no_new_clash, genuinely_new


def _clash_components(report: dict) -> list[set[str]]:
    adjacency = defaultdict(set)
    nodes = set()

    for event in report["events"]:
        if event.get("level", "hard") != "hard":
            continue

        ids = event["site_ids"]
        nodes.update(ids)

        if len(ids) == 2:
            a, b = ids
            adjacency[a].add(b)
            adjacency[b].add(a)

    components = []
    unseen = set(nodes)

    while unseen:
        start = min(unseen)
        stack = [start]
        comp = set()
        unseen.remove(start)

        while stack:
            node = stack.pop()
            comp.add(node)

            for neighbor in sorted(adjacency.get(node, set())):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)

        components.append(comp)

    components.sort(key=lambda c: (-len(c), sorted(c)[0]))
    return components


def _expand_component(
    core: set[str],
    optimization_adjacency: dict[str, set[str]],
    repair_neighbors: dict[str, set[str]],
    settings: RepairSettings,
) -> list[str]:
    selected = set(core)
    frontier = set(core)

    for _ in range(settings.neighbor_shells):
        candidates = set()

        for sid in frontier:
            candidates.update(
                optimization_adjacency.get(sid, set())
            )
            candidates.update(
                repair_neighbors.get(sid, set())
            )

        candidates -= selected

        ranked = sorted(
            candidates,
            key=lambda sid: (
                -len(
                    optimization_adjacency.get(sid, set())
                    | repair_neighbors.get(sid, set())
                ),
                sid,
            ),
        )

        room = max(0, settings.max_local_sites - len(selected))
        chosen = set(ranked[:room])
        selected.update(chosen)
        frontier = chosen

        if not frontier or len(selected) >= settings.max_local_sites:
            break

    return sorted(selected)


def repair_assignment(
    assignment: dict[str, str],
    sites: list[dict],
    all_candidate_ids: dict[str, list[str]],
    unary_energy: dict,
    pair_energy: dict,
    optimization_adjacency: dict[str, set[str]],
    unary_clash: dict,
    pair_clash: dict,
    repair_pairs: list[tuple[str, str]],
    settings: RepairSettings,
    coarse_candidate_ids: dict[str, list[str]] | None = None,
) -> dict:
    """Repair hard clashes with a cheap-to-expensive search cascade.

    The hierarchy is:
      1. current + best coarse alternative per clashing site (rank-2);
      2. current + two best coarse alternatives (top-3);
      3. the v0.6.0 fine-grid local search, with neighbor expansion.

    Every proposal is evaluated against the frozen surrounding assignment.
    A proposal is accepted only when hard-clash count/severity improves and
    it does not introduce a genuinely new hard clash.
    """
    if coarse_candidate_ids is None:
        coarse_candidate_ids = all_candidate_ids

    if not settings.enabled:
        report = assignment_clash_report(
            assignment,
            unary_clash,
            pair_clash,
        )
        return {
            "assignment": dict(assignment),
            "initial": report,
            "final": report,
            "iterations": [],
            "converged": report["count"] == 0,
            "changed_sites": [],
            "method_counts": {},
        }

    current = dict(assignment)

    repair_neighbors = defaultdict(set)
    for a, b in repair_pairs:
        repair_neighbors[a].add(b)
        repair_neighbors[b].add(a)

    initial = assignment_clash_report(
        current,
        unary_clash,
        pair_clash,
    )
    history = []
    changed_sites = set()
    method_counts = defaultdict(int)

    def apply_proposal(
        proposal: dict,
        local_sites: list[str],
        core: set[str],
        before_obj,
        attempted_methods: list[str],
    ) -> dict:
        previous = {
            sid: current[sid]
            for sid in local_sites
        }

        for sid, cid in proposal["assignment"].items():
            if current[sid] != cid:
                changed_sites.add(sid)
            current[sid] = cid

        method_counts[proposal["method"]] += 1

        return {
            "core_sites": sorted(core),
            "local_sites": local_sites,
            "method": proposal["method"],
            "attempted_methods": attempted_methods,
            "state_space": proposal["state_space"],
            "before": {
                "count": before_obj[0],
                "severity": before_obj[1],
                "soft_severity": before_obj[2],
                "local_energy": before_obj[3],
            },
            "after": {
                "count": proposal["clashes"]["count"],
                "severity": proposal["clashes"]["severity"],
                "soft_severity": proposal["clashes"]["soft_severity"],
                "local_energy": proposal["local_energy"],
            },
            "changed": {
                sid: {
                    "from": previous[sid],
                    "to": current[sid],
                }
                for sid in local_sites
                if previous[sid] != current[sid]
            },
        }

    for iteration in range(1, settings.max_iterations + 1):
        before_global = assignment_clash_report(
            current,
            unary_clash,
            pair_clash,
        )

        if before_global["count"] == 0:
            break

        components = _clash_components(before_global)
        accepted_this_round = 0
        round_changes = []

        for core in components:
            current_report = assignment_clash_report(
                current,
                unary_clash,
                pair_clash,
            )

            active_sites = {
                sid
                for event in current_report["events"]
                if event.get("level", "hard") == "hard"
                for sid in event["site_ids"]
            }

            core = set(core) & active_sites
            if not core:
                continue

            attempted_methods = []
            accepted = False

            # --------------------------------------------------
            # Level 1: A1/B2, A2/B1, A2/B2 generalised to the
            # current state + best coarse alternate for every
            # site in the hard-clash component.
            # --------------------------------------------------
            if settings.coarse_first:
                coarse2 = _coarse_subset(
                    core,
                    current,
                    coarse_candidate_ids,
                    unary_energy,
                    pair_energy,
                    n_states=2,
                )

                product2 = _product_count(
                    sorted(core),
                    coarse2,
                )

                if product2 > 1 and product2 <= settings.coarse_max_states:
                    attempted_methods.append("coarse_rank2")

                    core_ids = sorted(core)
                    current_core = {
                        sid: current[sid]
                        for sid in core_ids
                    }
                    current_obj = _candidate_objective(
                        current_core,
                        current,
                        set(core_ids),
                        unary_clash,
                        pair_clash,
                        unary_energy,
                        pair_energy,
                    )

                    proposal = _exact_local_search(
                        core_ids,
                        coarse2,
                        current,
                        unary_clash,
                        pair_clash,
                        unary_energy,
                        pair_energy,
                        method="coarse_rank2",
                    )

                    ok, _ = _proposal_is_acceptable(
                        current_obj,
                        proposal,
                        require_count_reduction=True,
                    )

                    if ok:
                        round_changes.append(
                            apply_proposal(
                                proposal,
                                core_ids,
                                core,
                                current_obj,
                                attempted_methods,
                            )
                        )
                        accepted_this_round += 1
                        accepted = True

                # ----------------------------------------------
                # Level 2: current + two best coarse alternatives
                # (top-3 x top-3 for a two-site clash).
                # ----------------------------------------------
                if (
                    not accepted
                    and settings.coarse_top_k >= 3
                ):
                    coarse3 = _coarse_subset(
                        core,
                        current,
                        coarse_candidate_ids,
                        unary_energy,
                        pair_energy,
                        n_states=settings.coarse_top_k,
                    )

                    product3 = _product_count(
                        sorted(core),
                        coarse3,
                    )

                    if (
                        product3 > 1
                        and product3 <= settings.coarse_max_states
                    ):
                        attempted_methods.append("coarse_top3")

                        core_ids = sorted(core)
                        current_core = {
                            sid: current[sid]
                            for sid in core_ids
                        }
                        current_obj = _candidate_objective(
                            current_core,
                            current,
                            set(core_ids),
                            unary_clash,
                            pair_clash,
                            unary_energy,
                            pair_energy,
                        )

                        proposal = _exact_local_search(
                            core_ids,
                            coarse3,
                            current,
                            unary_clash,
                            pair_clash,
                            unary_energy,
                            pair_energy,
                            method="coarse_top3",
                        )

                        ok, _ = _proposal_is_acceptable(
                            current_obj,
                            proposal,
                            require_count_reduction=True,
                        )

                        if ok:
                            round_changes.append(
                                apply_proposal(
                                    proposal,
                                    core_ids,
                                    core,
                                    current_obj,
                                    attempted_methods,
                                )
                            )
                            accepted_this_round += 1
                            accepted = True

            if accepted:
                continue

            # --------------------------------------------------
            # Level 3: v0.6.0 fine-grid fallback. Only now do we
            # expand to neighboring coupled sites.
            # --------------------------------------------------
            local_sites = _expand_component(
                core,
                optimization_adjacency,
                repair_neighbors,
                settings,
            )

            candidate_subset = {
                sid: all_candidate_ids[sid]
                for sid in local_sites
            }

            product = _product_count(
                local_sites,
                candidate_subset,
            )

            current_local_assignment = {
                sid: current[sid]
                for sid in local_sites
            }
            current_obj = _candidate_objective(
                current_local_assignment,
                current,
                set(local_sites),
                unary_clash,
                pair_clash,
                unary_energy,
                pair_energy,
            )

            if (
                len(local_sites) <= settings.exact_max_sites
                and product <= settings.exact_max_states
            ):
                attempted_methods.append("fine_exact")
                proposal = _exact_local_search(
                    local_sites,
                    candidate_subset,
                    current,
                    unary_clash,
                    pair_clash,
                    unary_energy,
                    pair_energy,
                    method="fine_exact",
                )
            else:
                attempted_methods.append("fine_beam")
                proposal = _beam_local_search(
                    local_sites,
                    candidate_subset,
                    current,
                    unary_clash,
                    pair_clash,
                    unary_energy,
                    pair_energy,
                    repair_neighbors,
                    settings.beam_width,
                    method="fine_beam",
                )

            ok, _ = _proposal_is_acceptable(
                current_obj,
                proposal,
            )

            if ok:
                round_changes.append(
                    apply_proposal(
                        proposal,
                        local_sites,
                        core,
                        current_obj,
                        attempted_methods,
                    )
                )
                accepted_this_round += 1

        after_global = assignment_clash_report(
            current,
            unary_clash,
            pair_clash,
        )

        history.append(
            {
                "iteration": iteration,
                "before_count": before_global["count"],
                "before_severity": before_global["severity"],
                "before_soft_count": before_global["soft_count"],
                "before_soft_severity": before_global["soft_severity"],
                "after_count": after_global["count"],
                "after_severity": after_global["severity"],
                "after_soft_count": after_global["soft_count"],
                "after_soft_severity": after_global["soft_severity"],
                "accepted_repairs": accepted_this_round,
                "repairs": round_changes,
            }
        )

        if after_global["count"] == 0:
            break

        if accepted_this_round == 0:
            break

        if (
            after_global["count"] > before_global["count"]
            or (
                after_global["count"] == before_global["count"]
                and after_global["severity"]
                >= before_global["severity"] - 1.0e-12
            )
        ):
            raise RuntimeError(
                "Clash repair violated monotonic improvement."
            )

    final = assignment_clash_report(
        current,
        unary_clash,
        pair_clash,
    )

    return {
        "assignment": current,
        "initial": initial,
        "final": final,
        "iterations": history,
        "converged": final["count"] == 0,
        "changed_sites": sorted(changed_sites),
        "method_counts": dict(sorted(method_counts.items())),
    }

