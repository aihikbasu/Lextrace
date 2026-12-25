"""Temporal Legal Knowledge Graph — Amendment-Aware GraphRAG.

Unlike static legal citation graphs, every relationship carries an optional
valid-time interval [effective_from, effective_to]. Point-in-time queries
('as of 2005-12-31') traverse ONLY law and citations valid on that date,
preventing anachronistic references to later amendments or overruled holdings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import networkx as nx

from lextrace.config import PUBLIC_SCOPE


@dataclass(frozen=True)
class TemporalEdge:
    source: str
    target: str
    relation: str
    supporting_text: str
    effective_from: str | None = None  # ISO YYYY-MM-DD (inclusive)
    effective_to: str | None = None    # ISO YYYY-MM-DD (inclusive; None = still active)
    source_doc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_edge_valid_as_of(edge_data: dict[str, Any], as_of_date: str | None) -> tuple[bool, str]:
    """Check whether a temporal edge is active on ISO date as_of_date (None = no date limit)."""
    if as_of_date is None:
        return True, "no_date_filter"
    eff_from = edge_data.get("effective_from")
    eff_to = edge_data.get("effective_to")
    if eff_from is not None and as_of_date < eff_from:
        return False, f"not_yet_effective (effective_from={eff_from} > as_of={as_of_date})"
    if eff_to is not None and as_of_date > eff_to:
        return False, f"superseded_or_expired (effective_to={eff_to} < as_of={as_of_date})"
    return True, "valid_in_window"


class TemporalLegalGraph:
    """Amendment-aware, tenant-scoped multi-directed legal citation graph."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()

    def add_entity(
        self,
        node_id: str,
        *,
        node_type: str,
        title: str,
        tenant_id: str = PUBLIC_SCOPE,
        decision_date: str | None = None,
    ) -> None:
        self.graph.add_node(
            node_id,
            node_type=node_type,
            title=title,
            tenant_id=tenant_id,
            decision_date=decision_date,
        )

    def add_temporal_edge(self, edge: TemporalEdge) -> None:
        self.graph.add_edge(
            edge.source,
            edge.target,
            relation=edge.relation,
            supporting_text=edge.supporting_text,
            effective_from=edge.effective_from,
            effective_to=edge.effective_to,
            source_doc=edge.source_doc or edge.source,
        )

    def _node_allowed(self, node_id: str, active_tenant: str | None) -> bool:
        if not active_tenant:
            return True
        owner = self.graph.nodes[node_id].get("tenant_id", PUBLIC_SCOPE)
        return owner in (PUBLIC_SCOPE, "shared_public", "shared", active_tenant)

    def find_valid_paths(
        self,
        start_node: str,
        *,
        as_of_date: str | None = None,
        active_tenant: str | None = None,
        max_hops: int = 2,
    ) -> dict[str, Any]:
        """Traverse up to max_hops following ONLY edges valid on as_of_date & permitted for tenant."""
        if start_node not in self.graph or not self._node_allowed(start_node, active_tenant):
            return {"valid_paths": [], "excluded_edges": []}

        valid_paths: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []

        # BFS collecting full provenance trails
        queue: list[tuple[list[str], list[dict[str, Any]]]] = [([start_node], [])]
        while queue:
            nodes_so_far, edges_so_far = queue.pop(0)
            if len(edges_so_far) >= max_hops:
                continue
            curr = nodes_so_far[-1]
            for _, nxt, edata in self.graph.out_edges(curr, data=True):
                if nxt in nodes_so_far:
                    continue
                if not self._node_allowed(nxt, active_tenant):
                    excluded.append(
                        {
                            "source": curr,
                            "target": nxt,
                            "relation": edata.get("relation"),
                            "reason": "tenant_isolation_blocked",
                        }
                    )
                    continue
                ok, reason = is_edge_valid_as_of(edata, as_of_date)
                if not ok:
                    excluded.append(
                        {
                            "source": curr,
                            "target": nxt,
                            "relation": edata.get("relation"),
                            "reason": reason,
                        }
                    )
                    continue
                new_nodes = nodes_so_far + [nxt]
                new_edges = edges_so_far + [
                    {
                        "source": curr,
                        "target": nxt,
                        "relation": edata.get("relation"),
                        "effective_from": edata.get("effective_from"),
                        "effective_to": edata.get("effective_to"),
                        "supporting_text": edata.get("supporting_text"),
                    }
                ]
                valid_paths.append({"path": new_nodes, "edges": new_edges})
                queue.append((new_nodes, new_edges))

        return {"valid_paths": valid_paths, "excluded_edges": excluded}
