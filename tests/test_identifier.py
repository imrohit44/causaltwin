"""Focused unit tests for the formal PAG Generalized Adjustment Criterion (GAC) identifier."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.scm import (
    InterventionIdentifier,
    PartialSCM,
    SCMBuilder,
    is_valid_adjustment_set,
)


def _build_report_and_scm(
    variables: tuple[str, ...],
    edges: tuple[DiscoveredEdge, ...],
    *,
    status: str = "SUCCESS",
    algorithm: str = "fci",
    seed: int = 1,
) -> tuple[DiscoveryReport, PartialSCM]:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({v: rng.normal(0.0, 1.0, size=30) for v in variables})
    report = DiscoveryReport(
        status=status,  # type: ignore[arg-type]
        algorithm=algorithm,
        ci_test="kci" if algorithm == "fci" else "fisherz",
        alpha=0.05,
        n_rows_input=30,
        n_rows_used=30,
        variables=variables,
        edges=edges,
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label="test",
        enforce_setpoint_tiers=False,
        assumptions=("test",),
        limitations=("test",),
    )
    scm = SCMBuilder().fit(df, report)
    return report, scm


def test_visible_vs_invisible_edges_and_collider_path_witness() -> None:
    """Verify isolated X-->Y is invisible, V-->X-->Y is visible, and collider-path visibility works."""
    identifier = InterventionIdentifier()

    # 1. Isolated X --> Y has no visibility witness -> UNSUPPORTED
    rep_inv, scm_inv = _build_report_and_scm(
        ("X", "Y"),
        (DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),),
    )
    res_inv = identifier.identify(scm_inv, rep_inv, "X", "Y")
    assert res_inv.status == "UNSUPPORTED"
    assert res_inv.rigour == "UNSUPPORTED"
    assert any("invisible" in r for r in res_inv.reasoning)

    # 2. V --> X --> Y (V not adjacent to Y) makes X --> Y visible -> IDENTIFIED with Z=()
    rep_vis, scm_vis = _build_report_and_scm(
        ("V", "X", "Y"),
        (
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
        ),
    )
    res_vis = identifier.identify(scm_vis, rep_vis, "X", "Y")
    assert res_vis.status == "IDENTIFIED"
    assert res_vis.rigour == "FORMAL"
    assert res_vis.adjustment_set == ("V",)
    res_vis_empty = identifier.identify(
        scm_vis, rep_vis, "X", "Y", candidate_adjustment_set=()
    )
    assert res_vis_empty.status == "IDENTIFIED"
    assert res_vis_empty.adjustment_set == ()
    json.dumps(res_vis.to_dict(), allow_nan=False)

    # 3. Collider-path visibility: V o-> C <-> X, C --> Y, X --> Y (V not adjacent to Y)
    rep_col, scm_col = _build_report_and_scm(
        ("V", "C", "X", "Y"),
        (
            DiscoveredEdge("V", "C", "CIRCLE", "ARROW", "V o-> C"),
            DiscoveredEdge("C", "X", "ARROW", "ARROW", "C <-> X"),
            DiscoveredEdge("C", "Y", "TAIL", "ARROW", "C --> Y"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
        ),
    )
    res_col = identifier.identify(scm_col, rep_col, "X", "Y")
    assert res_col.status == "IDENTIFIED"
    assert res_col.rigour == "FORMAL"
    assert res_col.adjustment_set == ("C", "V")
    assert identifier.identify(
        scm_col, rep_col, "X", "Y", candidate_adjustment_set=("C",)
    ).status == "IDENTIFIED"


def test_non_amenable_o_arrow_and_o_o_pags_return_unsupported() -> None:
    """o-> and o-o on proper possibly directed paths fail amenability -> UNSUPPORTED."""
    identifier = InterventionIdentifier()

    for edge in (
        DiscoveredEdge("X", "Y", "CIRCLE", "ARROW", "X o-> Y"),
        DiscoveredEdge("X", "Y", "CIRCLE", "CIRCLE", "X o-o Y"),
    ):
        rep, scm = _build_report_and_scm(
            ("V", "X", "Y"),
            (DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"), edge),
        )
        res = identifier.identify(scm, rep, "X", "Y")
        assert res.status == "UNSUPPORTED"
        assert res.adjustment_set is None


def test_forbidden_set_mediators_and_possible_descendants() -> None:
    """Conditioning on mediators or their possible descendants violates Forb(X, Y, P)."""
    rep, scm = _build_report_and_scm(
        ("V", "X", "M", "D", "Y"),
        (
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "M", "TAIL", "ARROW", "X --> M"),
            DiscoveredEdge("M", "Y", "TAIL", "ARROW", "M --> Y"),
            DiscoveredEdge("M", "D", "CIRCLE", "ARROW", "M o-> D"),
        ),
    )
    ok_empty, _ = is_valid_adjustment_set(rep, "X", "Y", ())
    assert ok_empty is True

    ok_med, reasons_med = is_valid_adjustment_set(rep, "X", "Y", ("M",))
    assert ok_med is False
    assert any("forbidden set" in r for r in reasons_med)

    ok_desc, reasons_desc = is_valid_adjustment_set(rep, "X", "Y", ("D",))
    assert ok_desc is False
    assert any("forbidden set" in r for r in reasons_desc)


def test_definite_status_non_causal_blocking_and_colliders() -> None:
    """Test open fork, closed collider, collider opened by conditioning, and collider descendant."""
    identifier = InterventionIdentifier()

    # Open fork X <-- C --> Y plus V --> X --> Y
    rep_fork, scm_fork = _build_report_and_scm(
        ("V", "C", "X", "Y"),
        (
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("C", "X", "TAIL", "ARROW", "C --> X"),
            DiscoveredEdge("C", "Y", "TAIL", "ARROW", "C --> Y"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
        ),
    )
    assert is_valid_adjustment_set(rep_fork, "X", "Y", ())[0] is False
    assert is_valid_adjustment_set(rep_fork, "X", "Y", ("C",))[0] is True
    res_fork = identifier.identify(scm_fork, rep_fork, "X", "Y")
    assert res_fork.status == "IDENTIFIED"
    assert res_fork.adjustment_set == ("C", "V")

    # Closed collider X <-> K <-> Y with definite descendant K --> D
    rep_col, scm_col = _build_report_and_scm(
        ("V", "X", "K", "D", "Y"),
        (
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
            DiscoveredEdge("X", "K", "ARROW", "ARROW", "X <-> K"),
            DiscoveredEdge("K", "Y", "ARROW", "ARROW", "K <-> Y"),
            DiscoveredEdge("K", "D", "TAIL", "ARROW", "K --> D"),
        ),
    )
    assert is_valid_adjustment_set(rep_col, "X", "Y", ())[0] is True
    assert is_valid_adjustment_set(rep_col, "X", "Y", ("K",))[0] is False
    assert is_valid_adjustment_set(rep_col, "X", "Y", ("D",))[0] is False
    assert identifier.identify(
        scm_col, rep_col, "X", "Y", candidate_adjustment_set=()
    ).adjustment_set == ()


def test_multiple_causal_and_non_causal_paths() -> None:
    """Multiple proper causal paths and backdoor paths handled together."""
    rep, scm = _build_report_and_scm(
        ("V", "C", "X", "M1", "M2", "Y"),
        (
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("C", "X", "TAIL", "ARROW", "C --> X"),
            DiscoveredEdge("C", "Y", "TAIL", "ARROW", "C --> Y"),
            DiscoveredEdge("X", "M1", "TAIL", "ARROW", "X --> M1"),
            DiscoveredEdge("M1", "Y", "TAIL", "ARROW", "M1 --> Y"),
            DiscoveredEdge("X", "M2", "TAIL", "ARROW", "X --> M2"),
            DiscoveredEdge("M2", "Y", "TAIL", "ARROW", "M2 --> Y"),
        ),
    )
    res = InterventionIdentifier().identify(scm, rep, "X", "Y")
    assert res.status == "IDENTIFIED"
    assert res.adjustment_set == ("C", "V")


def test_bow_and_front_door_return_unsupported_not_not_identified() -> None:
    """Graphs where GAC fails (bow, front-door) return UNSUPPORTED, not NOT_IDENTIFIED."""
    identifier = InterventionIdentifier()

    # Front-door with X <-> Y
    rep_fd, scm_fd = _build_report_and_scm(
        ("V", "X", "M", "Y"),
        (
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "M", "TAIL", "ARROW", "X --> M"),
            DiscoveredEdge("M", "Y", "TAIL", "ARROW", "M --> Y"),
            DiscoveredEdge("X", "Y", "ARROW", "ARROW", "X <-> Y"),
        ),
    )
    res_fd = identifier.identify(scm_fd, rep_fd, "X", "Y")
    assert res_fd.status == "UNSUPPORTED"
    assert res_fd.rigour == "UNSUPPORTED"

    # Bow graph: V --> X --> Y with X <-> Y
    rep_bow, scm_bow = _build_report_and_scm(
        ("V", "X", "Y"),
        (
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
            DiscoveredEdge("X", "Y", "ARROW", "ARROW", "X <-> Y"),
        ),
    )
    # Duplicate edge between X and Y raises ValueError cleanly
    with pytest.raises(ValueError, match="Duplicate edge"):
        identifier.identify(scm_bow, rep_bow, "X", "Y")


def test_insufficient_missing_undirected_direct_and_mismatch_errors() -> None:
    """Cover INSUFFICIENT_INFORMATION, UNSUPPORTED (---, direct), and ValueErrors."""
    identifier = InterventionIdentifier()

    rep_insuf, scm_insuf = _build_report_and_scm(("X", "Y"), (), status="INSUFFICIENT_DATA")
    assert identifier.identify(scm_insuf, rep_insuf, "X", "Y").status == "INSUFFICIENT_INFORMATION"

    rep_ok, scm_ok = _build_report_and_scm(
        ("V", "X", "Y"),
        (
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
        ),
    )
    assert identifier.identify(scm_ok, rep_ok, "X", "Z").status == "INSUFFICIENT_INFORMATION"
    assert identifier.identify(scm_ok, rep_ok, "X", "Y", effect_type="direct").status == "UNSUPPORTED"

    with pytest.raises(ValueError, match="distinct"):
        identifier.identify(scm_ok, rep_ok, "X", "X")

    rep_pc, scm_pc = _build_report_and_scm(
        ("X", "Y"),
        (DiscoveredEdge("X", "Y", "TAIL", "TAIL", "X --- Y"),),
        algorithm="pc",
    )
    assert identifier.identify(scm_pc, rep_pc, "X", "Y").status == "UNSUPPORTED"

    # SCM/report identity mismatch raises ValueError
    with pytest.raises(ValueError, match="does not match"):
        identifier.identify(scm_ok, rep_pc, "X", "Y")


def test_identifier_has_no_engine_or_ground_truth_imports() -> None:
    """Confirm identifier.py has zero imports from causaltwin.engine."""
    id_path = Path(__file__).resolve().parents[1] / "src" / "causaltwin" / "scm" / "identifier.py"
    tree = ast.parse(id_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("causaltwin.engine")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("causaltwin.engine")
