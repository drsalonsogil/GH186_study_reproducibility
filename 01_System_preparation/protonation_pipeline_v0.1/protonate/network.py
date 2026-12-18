from __future__ import annotations

import networkx as nx

from protonate.geometry import distance_A


def build_site_graph(
    sites: list[dict],
    cutoff_A: float,
) -> nx.Graph:
    """Connect unresolved sites whose anchor heavy atoms approach."""
    graph = nx.Graph()

    for site in sites:
        graph.add_node(
            site["id"],
            site_type=site["type"],
            residue=site["residue_label"],
            role=site.get("role") or "",
            n_candidates=int(site["n_candidates"]),
            priority=int(bool(site.get("priority", False))),
        )

    for i in range(len(sites)):
        a = sites[i]

        for j in range(i + 1, len(sites)):
            b = sites[j]

            best = None

            for aa in a["anchors"]:
                for bb in b["anchors"]:
                    d = distance_A(
                        aa["xyz"],
                        bb["xyz"],
                    )

                    if best is None or d < best[0]:
                        best = (
                            d,
                            aa["atom"],
                            bb["atom"],
                        )

            if best is None:
                continue

            d, atom_a, atom_b = best

            if d <= cutoff_A:
                graph.add_edge(
                    a["id"],
                    b["id"],
                    distance_A=float(d),
                    atom_a=atom_a,
                    atom_b=atom_b,
                )

    return graph


def component_summary(
    graph: nx.Graph,
    sites_by_id: dict[str, dict],
) -> list[dict]:
    components = []

    raw = list(nx.connected_components(graph))
    raw.sort(
        key=lambda c: (
            -len(c),
            sorted(c)[0],
        )
    )

    for index, members in enumerate(raw, start=1):
        member_ids = sorted(members)
        sub = graph.subgraph(members)

        type_counts = {}

        for site_id in member_ids:
            site_type = sites_by_id[site_id]["type"]
            type_counts[site_type] = (
                type_counts.get(site_type, 0) + 1
            )

        priority = any(
            sites_by_id[site_id].get("priority", False)
            for site_id in member_ids
        )

        components.append(
            {
                "component_id": index,
                "size": len(member_ids),
                "edge_count": sub.number_of_edges(),
                "priority": priority,
                "site_type_counts": type_counts,
                "members": member_ids,
            }
        )

    return components
