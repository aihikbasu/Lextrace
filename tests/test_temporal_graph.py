"""Unit tests for Temporal Legal Knowledge Graph (amendment- & tenant-aware)."""
from lextrace.retrieval import TemporalEdge, TemporalLegalGraph, is_edge_valid_as_of


def test_edge_valid_window_logic():
    edge = {"effective_from": "1996-08-22", "effective_to": "2015-10-22"}
    assert is_edge_valid_as_of(edge, "2005-12-31")[0] is True
    assert is_edge_valid_as_of(edge, "1990-01-01")[0] is False
    assert is_edge_valid_as_of(edge, "2020-01-01")[0] is False
    assert is_edge_valid_as_of(edge, None)[0] is True


def test_temporal_graph_prevents_anachronistic_amendment_and_leaks():
    g = TemporalLegalGraph()
    g.add_entity("case-2004", node_type="judgment", title="Sample Judgment (2004)", decision_date="2004-05-01")
    g.add_entity("sec-11-orig", node_type="law_section", title="Arbitration Act Sec 11 (1996)")
    g.add_entity("sec-11-2015", node_type="law_section", title="Arbitration Act Sec 11 (2015 Amendment)")
    g.add_entity("private-alpha", node_type="note", title="Alpha Private Note", tenant_id="alpha")

    g.add_temporal_edge(
        TemporalEdge(
            source="case-2004",
            target="sec-11-orig",
            relation="mentions_section",
            supporting_text="Considered Section 11 as enacted in 1996.",
            effective_from="1996-08-22",
            effective_to="2015-10-22",
        )
    )
    g.add_temporal_edge(
        TemporalEdge(
            source="sec-11-orig",
            target="sec-11-2015",
            relation="amended_by",
            supporting_text="Substituted by the 2015 Amendment Act.",
            effective_from="2015-10-23",
            effective_to=None,
        )
    )
    g.add_temporal_edge(
        TemporalEdge(
            source="case-2004",
            target="private-alpha",
            relation="referenced_in",
            supporting_text="Private Alpha memo.",
        )
    )

    # As of 2005-12-31, tenant beta sees ONLY sec-11-orig (NOT 2015 amendment, NOT alpha note!)
    res_2005 = g.find_valid_paths("case-2004", as_of_date="2005-12-31", active_tenant="beta", max_hops=2)
    targets_2005 = {p["path"][-1] for p in res_2005["valid_paths"]}
    assert targets_2005 == {"sec-11-orig"}
    excluded_targets = {e["target"] for e in res_2005["excluded_edges"]}
    assert "sec-11-2015" in excluded_targets
    assert "private-alpha" in excluded_targets

    # As of 2020-01-01, sec-11-orig's 1996 window expired
    res_2020 = g.find_valid_paths("case-2004", as_of_date="2020-01-01", active_tenant="beta", max_hops=2)
    assert res_2020["valid_paths"] == []
