"""Structural comparison helpers for immutable discovery graph snapshots."""

from __future__ import annotations

from typing import Any


def _edges(snapshot: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    graph = snapshot.get("graph")
    if not isinstance(graph, dict):
        return {}
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for edge in graph.get("edges", []):
        source, target = edge["source"], edge["target"]
        pair = tuple(sorted((source, target)))
        if source == pair[0]:
            marks = (edge["source_endpoint"], edge["target_endpoint"])
        else:
            marks = (edge["target_endpoint"], edge["source_endpoint"])
        result[pair] = {
            "variables": list(pair), "endpoint_marks": list(marks),
            "notation": edge.get("notation"), "source": source, "target": target,
            "edge_state": _edge_state(marks),
        }
    return result


def _edge_state(marks: tuple[str, str]) -> str:
    return {
        ("TAIL", "ARROW"): "DIRECTED",
        ("ARROW", "TAIL"): "DIRECTED",
        ("TAIL", "TAIL"): "UNDIRECTED",
        ("CIRCLE", "CIRCLE"): "CIRCLE_UNRESOLVED",
        ("ARROW", "ARROW"): "BIDIRECTED",
    }.get(marks, "PARTIALLY_ORIENTED")


def _compatibility_reasons(earlier: dict[str, Any], later: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    for field, label in (
        ("dataset_fingerprint", "Dataset fingerprints differ."),
        ("specification_identifier", "Dataset specification identifiers differ."),
        ("specification_version", "Dataset specification versions differ."),
        ("method", "Discovery methods differ; PAG and CPDAG outputs are not combined."),
    ):
        if earlier.get(field) != later.get(field):
            reasons.append(label)
    earlier_variables = tuple(sorted(earlier.get("selected_variables", [])))
    later_variables = tuple(sorted(later.get("selected_variables", [])))
    if earlier_variables != later_variables:
        reasons.append("Selected variable sets differ.")
    if earlier.get("window_start_row", 0) >= later.get("window_start_row", 0):
        reasons.append("The selected earlier snapshot must start before the later snapshot.")
    earlier_config = earlier.get("discovery_configuration") or {}
    later_config = later.get("discovery_configuration") or {}
    for key in ("algorithm", "ci_test", "alpha", "max_samples", "seed", "subsampling_strategy", "background_constraints_enabled"):
        if earlier_config.get(key) != later_config.get(key):
            reasons.append(f"Discovery configuration differs for {key}.")
    if earlier.get("status") != "SUCCESS" or later.get("status") != "SUCCESS":
        reasons.append("Both snapshots must have a successful discovery graph.")
    if not isinstance(earlier.get("graph"), dict) or not isinstance(later.get("graph"), dict):
        reasons.append("A graph is missing from one or both snapshots.")
    return reasons


def compare_graph_snapshots(earlier: dict[str, Any], later: dict[str, Any]) -> dict[str, Any]:
    """Compare complete endpoint states only when the two snapshots are compatible."""
    reasons = _compatibility_reasons(earlier, later)
    earlier_variables = set(earlier.get("graph", {}).get("variables", [])) if isinstance(earlier.get("graph"), dict) else set()
    later_variables = set(later.get("graph", {}).get("variables", [])) if isinstance(later.get("graph"), dict) else set()
    shared = sorted(earlier_variables & later_variables)
    result: dict[str, Any] = {
        "status": "NOT_COMPARABLE" if reasons else "COMPARABLE",
        "comparable": not reasons,
        "reasons": reasons,
        "earlier_snapshot_id": earlier.get("snapshot_id"),
        "later_snapshot_id": later.get("snapshot_id"),
        "shared_variables": shared,
        "shared_variable_count": len(shared),
        "variables_only_in_earlier": sorted(earlier_variables - later_variables),
        "variables_only_in_later": sorted(later_variables - earlier_variables),
        "edge_set_jaccard": None,
        "edge_changes": [],
        "edge_change_counts": {"persistent": 0, "appeared": 0, "disappeared": 0, "orientation_changed": 0},
        "background_knowledge_provenance": {
            "earlier_constraints_enabled": (earlier.get("discovery_configuration") or {}).get("background_constraints_enabled"),
            "later_constraints_enabled": (later.get("discovery_configuration") or {}).get("background_constraints_enabled"),
            "interpretation": "Rule-oriented marks are tracked as configuration provenance and are not observationally discovered orientations.",
        },
    }
    if reasons:
        return result
    previous, current = _edges(earlier), _edges(later)
    left, right = set(previous), set(current)
    union = left | right
    result["edge_set_jaccard"] = len(left & right) / len(union) if union else 1.0
    changes: list[dict[str, Any]] = []
    counts = result["edge_change_counts"]
    for pair in sorted(union):
        before, after = previous.get(pair), current.get(pair)
        if before is None:
            category = "APPEARED"
        elif after is None:
            category = "DISAPPEARED"
        elif before["endpoint_marks"] == after["endpoint_marks"]:
            category = "PERSISTENT"
        else:
            category = "ORIENTATION_CHANGED"
        counts[category.lower()] += 1
        changes.append({"variables": list(pair), "category": category, "earlier": before, "later": after,
                        "interpretation": "Discovered graph representation changed; this does not establish that a causal relationship emerged or changed." if category == "ORIENTATION_CHANGED" else None})
    result["edge_changes"] = changes
    return result
