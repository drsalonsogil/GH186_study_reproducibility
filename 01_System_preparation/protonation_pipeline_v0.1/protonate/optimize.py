from __future__ import annotations

import itertools
import math


def _edge_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def assignment_energy(
    assignment: dict[str, str],
    unary: dict[str, dict[str, dict]],
    pairwise: dict[tuple[str, str], dict[tuple[str, str], dict]],
) -> float:
    energy = 0.0

    for site_id, candidate_id in assignment.items():
        energy += unary[site_id][candidate_id]["energy"]

    for (a, b), matrix in pairwise.items():
        if a not in assignment or b not in assignment:
            continue

        energy += matrix[
            (assignment[a], assignment[b])
        ]["energy"]

    return float(energy)


def _component_product(
    site_ids: list[str],
    candidate_ids: dict[str, list[str]],
) -> int:
    product = 1
    for site_id in site_ids:
        product *= len(candidate_ids[site_id])
    return product


def exact_optimize_component(
    site_ids: list[str],
    candidate_ids: dict[str, list[str]],
    unary: dict[str, dict[str, dict]],
    pairwise: dict[tuple[str, str], dict[tuple[str, str], dict]],
    top_k: int = 10,
) -> list[dict]:
    ranked = []

    candidate_lists = [candidate_ids[s] for s in site_ids]

    for choices in itertools.product(*candidate_lists):
        assignment = dict(zip(site_ids, choices))
        energy = assignment_energy(assignment, unary, pairwise)
        ranked.append((energy, tuple(choices), assignment))

    ranked.sort(key=lambda x: (x[0], x[1]))

    return [
        {
            "energy": float(energy),
            "assignment": assignment,
        }
        for energy, _, assignment in ranked[:top_k]
    ]


def beam_optimize_component(
    site_ids: list[str],
    candidate_ids: dict[str, list[str]],
    unary: dict[str, dict[str, dict]],
    pairwise: dict[tuple[str, str], dict[tuple[str, str], dict]],
    adjacency: dict[str, set[str]],
    beam_width: int = 400,
    top_k: int = 10,
) -> list[dict]:
    # Most-coupled first; deterministic tie breaks.
    order = sorted(
        site_ids,
        key=lambda s: (
            -len(adjacency.get(s, set()) & set(site_ids)),
            len(candidate_ids[s]),
            s,
        ),
    )

    beam = [(0.0, {}, tuple())]

    for site_id in order:
        expanded = []

        for partial_energy, assignment, signature in beam:
            for candidate_id in candidate_ids[site_id]:
                energy = partial_energy + unary[site_id][candidate_id]["energy"]

                for other_site, other_candidate in assignment.items():
                    key = _edge_key(site_id, other_site)
                    if key not in pairwise:
                        continue

                    a, b = key
                    pair_key = (
                        candidate_id,
                        other_candidate,
                    ) if site_id == a else (
                        other_candidate,
                        candidate_id,
                    )

                    energy += pairwise[key][pair_key]["energy"]

                new_assignment = dict(assignment)
                new_assignment[site_id] = candidate_id
                new_signature = signature + (candidate_id,)

                expanded.append(
                    (float(energy), new_assignment, new_signature)
                )

        expanded.sort(key=lambda x: (x[0], x[2]))
        beam = expanded[:beam_width]

    return [
        {
            "energy": float(energy),
            "assignment": assignment,
        }
        for energy, assignment, _ in beam[:top_k]
    ]


def optimize_component(
    site_ids: list[str],
    candidate_ids: dict[str, list[str]],
    unary: dict[str, dict[str, dict]],
    pairwise: dict[tuple[str, str], dict[tuple[str, str], dict]],
    adjacency: dict[str, set[str]],
    exact_max_states: int = 200000,
    exact_max_sites: int = 6,
    beam_width: int = 400,
    top_k: int = 10,
) -> dict:
    product = _component_product(site_ids, candidate_ids)

    if len(site_ids) <= exact_max_sites and product <= exact_max_states:
        method = "exact"
        solutions = exact_optimize_component(
            site_ids,
            candidate_ids,
            unary,
            pairwise,
            top_k=top_k,
        )
    else:
        method = "beam"
        solutions = beam_optimize_component(
            site_ids,
            candidate_ids,
            unary,
            pairwise,
            adjacency,
            beam_width=beam_width,
            top_k=top_k,
        )

    if solutions:
        e0 = solutions[0]["energy"]
        for solution in solutions:
            solution["delta_energy"] = float(solution["energy"] - e0)

    return {
        "method": method,
        "n_sites": len(site_ids),
        "state_space": int(product),
        "solutions": solutions,
    }
