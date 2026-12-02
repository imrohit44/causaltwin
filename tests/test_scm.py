"""Unit tests for the deeply immutable CausalTwin PartialSCM representation."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causaltwin._windows import (
    RowWindowBoundaryEvidence,
    assess_row_window_boundaries,
)
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.scm import (
    DataProvenance,
    ObservationalSummary,
    PartialSCM,
    SCMBuilder,
    VariableModel,
    compute_dataset_fingerprint,
)
from causaltwin.scm.consistency import (
    validate_discovery_scm_consistency,
    validate_partial_scm_integrity,
)
from causaltwin.scm.models import _freeze_value


def _make_telemetry(n_rows: int = 50, seed: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x_root": rng.normal(0.0, 1.0, size=n_rows),
            "x_mid": rng.normal(5.0, 2.0, size=n_rows),
            "x_conf_a": rng.normal(1.0, 0.5, size=n_rows),
            "x_conf_b": rng.normal(2.0, 0.5, size=n_rows),
            "x_ambig": rng.normal(3.0, 1.0, size=n_rows),
            "x_iso": rng.normal(4.0, 1.0, size=n_rows),
        },
        index=pd.Index(np.arange(n_rows, dtype=np.int64), name="timestamp"),
    )


def _make_discovery_report(
    variables: tuple[str, ...],
    edges: tuple[DiscoveredEdge, ...],
    status: str = "SUCCESS",
    reason: str | None = None,
    n_rows: int = 50,
) -> DiscoveryReport:
    return DiscoveryReport(
        status=status,  # type: ignore[arg-type]
        algorithm="fci",
        ci_test="kci",
        alpha=0.05,
        n_rows_input=n_rows,
        n_rows_used=n_rows,
        variables=variables,
        edges=edges,
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label="pre_shift",
        enforce_setpoint_tiers=False,
        assumptions=("Caller supplied a homogeneous single-regime observation window.",),
        limitations=("Finite-sample conditional independence tests are subject to Type I/II errors.",),
        reason=reason,
    )


def test_pag_translation_all_endpoints_and_directions() -> None:
    """Verify -->, o->, <->, o-o classification, directionality, and empty mechanism_parents."""
    df = _make_telemetry()
    vars_tuple = tuple(df.columns)
    edges = (
        DiscoveredEdge("x_root", "x_mid", "TAIL", "ARROW", "x_root --> x_mid"),
        DiscoveredEdge("x_mid", "x_ambig", "CIRCLE", "ARROW", "x_mid o-> x_ambig"),
        DiscoveredEdge("x_conf_a", "x_conf_b", "ARROW", "ARROW", "x_conf_a <-> x_conf_b"),
        DiscoveredEdge("x_ambig", "x_conf_b", "CIRCLE", "CIRCLE", "x_ambig o-o x_conf_b"),
    )
    report = _make_discovery_report(vars_tuple, edges)
    scm = SCMBuilder().fit(df, report)

    assert isinstance(scm, PartialSCM)
    assert scm.status == "ANCESTRAL_ONLY"
    assert scm.variables == report.variables
    assert tuple(scm.variable_models) == report.variables
    assert scm.discovery_metadata.graph_edges is not None
    assert tuple(
        (
            edge.source,
            edge.target,
            edge.source_endpoint,
            edge.target_endpoint,
            edge.notation,
        )
        for edge in scm.discovery_metadata.graph_edges
    ) == tuple(
        (
            edge.source,
            edge.target,
            edge.source_endpoint,
            edge.target_endpoint,
            edge.notation,
        )
        for edge in report.edges
    )
    assert scm.discovery_metadata.boundary_evidence == report.boundary_evidence
    assert scm.discovery_metadata.boundary_evidence.assessment_available is False
    assert scm.discovery_metadata.boundary_evidence.crosses_known_boundary is None
    validate_discovery_scm_consistency(report, scm)

    # Definite ancestry direction preserved; mechanism_parents remains empty
    vm_mid = scm.variable_models["x_mid"]
    assert vm_mid.ancestral_spec.definite_ancestors == ("x_root",)
    assert vm_mid.mechanism_parents == ()
    assert vm_mid.mechanism_status == "ANCESTRAL_ONLY"

    vm_root = scm.variable_models["x_root"]
    assert vm_root.ancestral_spec.definite_ancestors == ()

    # o-> classified as possible_ancestors_or_confounded on target only
    vm_ambig = scm.variable_models["x_ambig"]
    assert vm_ambig.ancestral_spec.possible_ancestors_or_confounded == ("x_mid",)
    assert vm_ambig.ancestral_spec.ambiguous_neighbors == ("x_conf_b",)
    assert vm_ambig.mechanism_status == "AMBIGUOUS"

    # <-> classified as confirmed_confounded_with on both endpoints
    assert scm.variable_models["x_conf_a"].ancestral_spec.confirmed_confounded_with == ("x_conf_b",)
    assert scm.variable_models["x_conf_b"].ancestral_spec.confirmed_confounded_with == ("x_conf_a",)
    assert scm.variable_models["x_conf_a"].mechanism_status == "CONFOUNDED"

    # Isolated node is NOT automatically labeled an exogenous root
    vm_iso = scm.variable_models["x_iso"]
    assert vm_iso.provenance == "discovered"
    assert vm_iso.mechanism_status == "ANCESTRAL_ONLY"

    for vm in scm.variable_models.values():
        assert vm.mechanism_parents == ()
        assert vm.observational_summary is not None
        assert vm.observational_summary.causal_claim is False


def test_assumed_exogenous_roots_and_insufficient_data() -> None:
    """Verify domain_assumed roots and INSUFFICIENT_DATA handling."""
    df = _make_telemetry()
    vars_tuple = tuple(df.columns)
    edges = (DiscoveredEdge("x_root", "x_mid", "TAIL", "ARROW", "x_root --> x_mid"),)

    scm_assumed = SCMBuilder().fit(
        df,
        _make_discovery_report(vars_tuple, edges),
        assumed_exogenous_roots=("x_root",),
    )
    assert scm_assumed.status == "PARTIAL_ASSUMED"
    assert scm_assumed.variable_models["x_root"].mechanism_status == "ASSUMED_EXOGENOUS_ROOT"
    assert scm_assumed.variable_models["x_root"].provenance == "domain_assumed"
    assert any("does not establish intervention identifiability" in a for a in scm_assumed.assumptions)

    scm_insuf = SCMBuilder().fit(
        df,
        _make_discovery_report(vars_tuple, (), status="INSUFFICIENT_DATA", reason="too few failures"),
    )
    assert scm_insuf.status == "INSUFFICIENT_DATA"
    assert all(vm.mechanism_status == "INSUFFICIENT_DATA" for vm in scm_insuf.variable_models.values())
    json.dumps(scm_insuf.to_dict(), allow_nan=False)


def test_missing_and_non_finite_observational_values() -> None:
    """Missing and non-finite values are safely summarized without NaN/inf in JSON."""
    df = _make_telemetry(n_rows=20)
    df.loc[0, "x_root"] = np.nan
    df.loc[1, "x_root"] = np.inf
    df["x_mid"] = np.nan  # all missing

    report = _make_discovery_report(tuple(df.columns), (), n_rows=len(df))
    scm = SCMBuilder().fit(df, report)

    s_root = scm.variable_models["x_root"].observational_summary
    assert s_root is not None
    assert s_root.n_total == 20
    assert s_root.n_finite == 18
    assert s_root.n_missing_or_non_finite == 2
    assert s_root.causal_claim is False

    s_mid = scm.variable_models["x_mid"].observational_summary
    assert s_mid is not None
    assert s_mid.n_finite == 0
    assert s_mid.mean is None
    assert s_mid.std is None

    payload = scm.to_dict()
    json.dumps(payload, allow_nan=False)


def test_deep_immutability_and_fresh_to_dict() -> None:
    """Nested mappings cannot be mutated, external DF edits don't leak, and to_dict() is fresh."""
    df = _make_telemetry()
    report = _make_discovery_report(tuple(df.columns), ())
    scm = SCMBuilder().fit(df, report)

    # Mutating original DataFrame after fit does not change PartialSCM
    orig_mean = scm.variable_models["x_root"].observational_summary.mean  # type: ignore[union-attr]
    df["x_root"] = 9999.0
    assert scm.variable_models["x_root"].observational_summary.mean == orig_mean  # type: ignore[union-attr]

    # Direct mutation of nested structures fails
    with pytest.raises(TypeError):
        scm.variable_models["x_root"] = VariableModel("x_root", "ANCESTRAL_ONLY", scm.variable_models["x_root"].ancestral_spec)  # type: ignore[index]
    with pytest.raises(TypeError):
        scm.data_provenance.dtypes["x_root"] = "int64"  # type: ignore[index]
    with pytest.raises(TypeError):
        scm.variable_models["x_root"].observational_summary.top_correlations["x_mid"] = 0.0  # type: ignore[index, union-attr]
    with pytest.raises(ValueError):
        ObservationalSummary(10, 10, 0, 0.0, 1.0, -1.0, 1.0, {}, causal_claim=True)  # type: ignore[arg-type]

    # Mutating to_dict() output does not affect SCM
    d1 = scm.to_dict()
    d1["variable_models"]["x_root"]["mechanism_status"] = "TAMPERED"
    d1["assumptions"].append("TAMPERED")
    d2 = scm.to_dict()
    assert d2["variable_models"]["x_root"]["mechanism_status"] == "ANCESTRAL_ONLY"
    assert "TAMPERED" not in d2["assumptions"]


def test_deterministic_fingerprints_and_model_ids() -> None:
    """Identical data/versions yield identical IDs; different data with same row count differ."""
    df_a = _make_telemetry(n_rows=40, seed=1)
    df_b = _make_telemetry(n_rows=40, seed=2)

    fp_a1 = compute_dataset_fingerprint(df_a)
    fp_a2 = compute_dataset_fingerprint(df_a.copy(deep=True))
    fp_b = compute_dataset_fingerprint(df_b)

    assert fp_a1 == fp_a2
    assert fp_a1 != fp_b

    report = _make_discovery_report(tuple(df_a.columns), (), n_rows=len(df_a))
    scm_a1 = SCMBuilder().fit(df_a, report, dataset_version="v1")
    scm_a2 = SCMBuilder().fit(df_a, report, dataset_version="v1")
    scm_a_v2 = SCMBuilder().fit(df_a, report, dataset_version="v2")
    scm_b = SCMBuilder().fit(df_b, report, dataset_version="v1")

    assert scm_a1.model_id == scm_a2.model_id
    assert scm_a1.model_id != scm_a_v2.model_id
    assert scm_a1.model_id != scm_b.model_id


def test_scm_uses_selected_window_but_preserves_full_source_provenance() -> None:
    df = _make_telemetry(n_rows=50, seed=22)
    original = df.copy(deep=True)
    window_start, window_end = 10, 30
    selected = df.iloc[window_start:window_end]
    report = replace(
        _make_discovery_report(tuple(df.columns), (), n_rows=len(df)),
        n_rows_used=len(selected),
        n_rows_window=len(selected),
        window_start_row=window_start,
        window_end_row=window_end,
    )

    scm = SCMBuilder().fit(df, report)

    assert scm.data_provenance.n_rows == len(df)
    assert scm.data_provenance.dataset_fingerprint == compute_dataset_fingerprint(df)
    assert scm.discovery_metadata.n_rows_input == len(df)
    assert scm.discovery_metadata.n_rows_window == len(selected)
    assert scm.discovery_metadata.window_start_row == window_start
    assert scm.discovery_metadata.window_end_row == window_end
    summary = scm.variable_models["x_root"].observational_summary
    assert summary is not None
    assert summary.n_total == len(selected)
    assert summary.mean == pytest.approx(float(selected["x_root"].mean()))
    pd.testing.assert_frame_equal(df, original)


def test_scm_preserves_available_boundary_evidence_and_rejects_source_mismatch() -> None:
    df = _make_telemetry(n_rows=50, seed=25)
    evidence = assess_row_window_boundaries(50, 0, 50, (25,))
    report = replace(
        _make_discovery_report(tuple(df.columns), (), n_rows=len(df)),
        boundary_evidence=evidence,
        source_dataset_fingerprint=compute_dataset_fingerprint(df),
    )

    scm = SCMBuilder().fit(df, report)

    assert scm.discovery_metadata.boundary_evidence == evidence
    assert scm.discovery_metadata.source_dataset_fingerprint == compute_dataset_fingerprint(df)
    assert scm.discovery_metadata.discovery_report_fingerprint is not None
    serialized_metadata = scm.to_dict()["discovery_metadata"]
    assert serialized_metadata["boundary_evidence"] == evidence.to_dict()
    assert serialized_metadata["graph_edges"] == []

    with pytest.raises(ValueError, match="source dataset fingerprint"):
        SCMBuilder().fit(_make_telemetry(n_rows=50, seed=26), report)


def test_consistency_rejects_duplicate_variables_and_graph_conversion_changes() -> None:
    df = _make_telemetry(n_rows=50, seed=27)
    variables = tuple(df.columns)
    report = _make_discovery_report(
        variables,
        (
            DiscoveredEdge("x_root", "x_mid", "CIRCLE", "ARROW", "x_root o-> x_mid"),
            DiscoveredEdge("x_ambig", "x_conf_a", "CIRCLE", "CIRCLE", "x_ambig o-o x_conf_a"),
        ),
        n_rows=len(df),
    )
    scm = SCMBuilder().fit(df, report)

    with pytest.raises(ValueError, match="duplicate variables"):
        SCMBuilder().fit(df, replace(report, variables=(*variables, variables[0])))
    with pytest.raises(ValueError, match="missing from source data"):
        SCMBuilder().fit(df.drop(columns=["x_iso"]), report)
    with pytest.raises(ValueError, match="missing from source data"):
        SCMBuilder().fit(
            df,
            replace(report, variables=(*variables, "unexpected_variable")),
        )

    reordered_scm = replace(scm, variables=tuple(reversed(scm.variables)))
    with pytest.raises(ValueError, match="variable_models keys"):
        validate_partial_scm_integrity(reordered_scm)
    duplicate_scm = replace(scm, variables=(*scm.variables, scm.variables[0]))
    with pytest.raises(ValueError, match="duplicate variables"):
        validate_partial_scm_integrity(duplicate_scm)

    graph_edges = scm.discovery_metadata.graph_edges
    assert graph_edges is not None
    changed_snapshot = replace(
        scm.discovery_metadata,
        graph_edges=graph_edges[:-1],
    )
    with pytest.raises(ValueError, match="graph snapshot"):
        validate_partial_scm_integrity(
            replace(scm, discovery_metadata=changed_snapshot)
        )
    with pytest.raises(ValueError, match="graph edges/endpoints"):
        validate_discovery_scm_consistency(
            replace(report, edges=report.edges[:-1]),
            scm,
        )

    selected_report = replace(
        report,
        n_rows_used=20,
        n_rows_window=20,
        window_start_row=10,
        window_end_row=30,
    )
    with pytest.raises(ValueError, match="window"):
        validate_discovery_scm_consistency(selected_report, scm)


def test_legacy_full_report_and_model_remain_valid_when_unambiguous() -> None:
    df = _make_telemetry(n_rows=50, seed=28)
    report = _make_discovery_report(
        tuple(df.columns),
        (DiscoveredEdge("x_root", "x_mid", "TAIL", "ARROW", "x_root --> x_mid"),),
        n_rows=len(df),
    )
    scm = SCMBuilder().fit(df, report)
    legacy_metadata = replace(
        scm.discovery_metadata,
        n_rows_window=None,
        window_start_row=None,
        window_end_row=None,
        source_dataset_fingerprint=None,
        discovery_report_fingerprint=None,
        graph_edges=None,
        boundary_evidence=RowWindowBoundaryEvidence(),
    )
    legacy_scm = replace(scm, discovery_metadata=legacy_metadata)

    validate_discovery_scm_consistency(report, legacy_scm)


def test_scm_model_ids_distinguish_windows_of_the_same_source() -> None:
    df = _make_telemetry(n_rows=50, seed=23)
    base_report = _make_discovery_report(tuple(df.columns), (), n_rows=len(df))
    first_report = replace(
        base_report,
        n_rows_used=20,
        n_rows_window=20,
        window_start_row=0,
        window_end_row=20,
    )
    second_report = replace(
        base_report,
        n_rows_used=20,
        n_rows_window=20,
        window_start_row=20,
        window_end_row=40,
    )

    first_scm = SCMBuilder().fit(df, first_report)
    second_scm = SCMBuilder().fit(df, second_report)

    assert (
        first_scm.data_provenance.dataset_fingerprint
        == second_scm.data_provenance.dataset_fingerprint
        == compute_dataset_fingerprint(df)
    )
    assert first_scm.model_id != second_scm.model_id


def test_scm_builder_accepts_only_unambiguous_legacy_full_reports() -> None:
    df = _make_telemetry(n_rows=50, seed=24)
    legacy_report = _make_discovery_report(tuple(df.columns), (), n_rows=len(df))

    legacy_scm = SCMBuilder().fit(df, legacy_report)
    assert legacy_scm.discovery_metadata.n_rows_window == len(df)
    assert legacy_scm.discovery_metadata.window_start_row == 0
    assert legacy_scm.discovery_metadata.window_end_row == len(df)

    with pytest.raises(ValueError, match="n_rows_input"):
        SCMBuilder().fit(
            df,
            replace(legacy_report, n_rows_input=len(df) - 1),
        )
    with pytest.raises(ValueError, match="n_rows_input"):
        SCMBuilder().fit(df.iloc[10:30], legacy_report)
    with pytest.raises(ValueError, match="metadata must include"):
        SCMBuilder().fit(
            df,
            replace(legacy_report, n_rows_window=20),
        )
    with pytest.raises(ValueError, match="n_rows_window"):
        SCMBuilder().fit(
            df,
            replace(
                legacy_report,
                n_rows_used=20,
                n_rows_window=19,
                window_start_row=10,
                window_end_row=30,
            ),
        )
    timestamp_df = df.copy(deep=True)
    timestamp_df.index = pd.date_range("2026-01-01", periods=len(df), freq="min")
    timestamp_report = replace(
        legacy_report,
        n_rows_used=20,
        n_rows_window=20,
        window_start_row=10,
        window_end_row=30,
        window_timestamp_start="2026-01-01T00:00:00",
        window_timestamp_end="2026-01-01T00:19:00",
    )
    with pytest.raises(ValueError, match="timestamp metadata"):
        SCMBuilder().fit(timestamp_df, timestamp_report)


def test_scm_module_has_no_engine_mcp_or_llm_imports() -> None:
    """Verify causaltwin.scm never imports simulator engine, ground truth, MCP, or LLM libraries."""
    scm_dir = Path(__file__).resolve().parents[1] / "src" / "causaltwin" / "scm"
    forbidden_prefixes = ("causaltwin.engine", "mcp", "openai", "anthropic", "google.genai")

    for py_file in scm_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"Forbidden import {alias.name} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"Forbidden import {node.module} in {py_file.name}"
                )


def test_undirected_edge_prevents_assumed_root_and_rejects_unknown_roots() -> None:
    """PC --- edges prevent ASSUMED_EXOGENOUS_ROOT; unknown roots raise ValueError; --o raises ValueError."""
    df = _make_telemetry()
    vars_tuple = tuple(df.columns)

    undir_report = _make_discovery_report(
        vars_tuple,
        (DiscoveredEdge("x_root", "x_mid", "TAIL", "TAIL", "x_root --- x_mid"),),
    )
    scm = SCMBuilder().fit(df, undir_report, assumed_exogenous_roots=("x_root",))
    assert scm.variable_models["x_root"].ancestral_spec.undirected_neighbors == ("x_mid",)
    assert scm.variable_models["x_root"].mechanism_status == "AMBIGUOUS"
    assert scm.status == "ANCESTRAL_ONLY"

    with pytest.raises(ValueError, match="unknown variables"):
        SCMBuilder().fit(df, undir_report, assumed_exogenous_roots=("nonexistent_var",))

    bad_edge_report = _make_discovery_report(
        vars_tuple,
        (DiscoveredEdge("x_root", "x_mid", "TAIL", "CIRCLE", "x_root --o x_mid"),),
    )
    with pytest.raises(ValueError, match="Unsupported edge endpoint combination"):
        SCMBuilder().fit(df, bad_edge_report)


def test_freeze_value_handles_numpy_arrays_and_rejects_mutable_objects() -> None:
    """NumPy arrays are recursively frozen to tuples; arbitrary mutable objects raise TypeError."""
    arr = np.array([1.0, 2.5])
    frozen = _freeze_value({"vec": arr})
    arr[0] = 999.0
    assert frozen["vec"] == (1.0, 2.5)
    assert json.dumps(dict(frozen), allow_nan=False) == '{"vec": [1.0, 2.5]}'

    class CustomMutable:
        def __init__(self) -> None:
            self.x = 1

    with pytest.raises(TypeError, match="Unsupported mutable"):
        _freeze_value({"obj": CustomMutable()})

    with pytest.raises(TypeError, match="Unsupported mutable"):
        DataProvenance(
            n_rows=5,
            columns=("a",),
            dtypes={"a": CustomMutable()},  # type: ignore[dict-item]
            dataset_fingerprint="abc",
        )


def test_observational_summary_small_constant_and_low_overlap_edge_cases() -> None:
    """1-row data, constant columns, and <3 overlapping finite pairs remain JSON-safe."""
    # 1-row DataFrame
    df_one = _make_telemetry(n_rows=1, seed=42)
    scm_one = SCMBuilder().fit(
        df_one,
        _make_discovery_report(tuple(df_one.columns), (), n_rows=len(df_one)),
    )
    s_one = scm_one.variable_models["x_root"].observational_summary
    assert s_one is not None
    assert s_one.n_finite == 1
    assert s_one.std == 0.0
    assert dict(s_one.top_correlations) == {}
    json.dumps(scm_one.to_dict(), allow_nan=False)

    # Constant column and <3 overlapping finite pairs
    df_low = _make_telemetry(n_rows=10, seed=43)
    df_low["x_root"] = 7.0  # constant
    df_low.loc[2:, "x_conf_a"] = np.nan  # only rows 0, 1 finite -> <3 overlap with x_conf_b
    scm_low = SCMBuilder().fit(
        df_low,
        _make_discovery_report(tuple(df_low.columns), (), n_rows=len(df_low)),
    )
    assert scm_low.variable_models["x_root"].observational_summary.std == 0.0  # type: ignore[union-attr]
    assert dict(scm_low.variable_models["x_root"].observational_summary.top_correlations) == {}  # type: ignore[union-attr]
    assert dict(scm_low.variable_models["x_conf_a"].observational_summary.top_correlations) == {}  # type: ignore[union-attr]
    json.dumps(scm_low.to_dict(), allow_nan=False)
