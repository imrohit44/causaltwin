"""Unit tests for the CausalTwin in-memory SessionRegistry."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causaltwin._windows import assess_row_window_boundaries
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.mcp import SessionRegistry
from causaltwin.scm.builder import compute_dataset_fingerprint
from causaltwin.scm import InterventionIdentifier, SCMBuilder


def _make_sample_df(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 60
    v = rng.normal(0.0, 1.0, size=n)
    x = 0.5 * v + rng.normal(0.0, 1.0, size=n)
    y = 1.0 + 1.5 * x + rng.normal(0.0, 0.3, size=n)
    idx = pd.Index(np.arange(100, 100 + n, dtype=np.int64), name="timestamp")
    # Include nullable Int64 and float32 to verify exact dtype preservation
    flag = pd.Series(rng.integers(0, 2, size=n), index=idx, dtype="Int64")
    return pd.DataFrame(
        {"V": v.astype(np.float32), "X": x, "Y": y, "flag": flag},
        index=idx,
    )


def _make_report(df: pd.DataFrame, *, regime_label: str = "r1") -> DiscoveryReport:
    return DiscoveryReport(
        status="SUCCESS",
        algorithm="fci",
        ci_test="kci",
        alpha=0.05,
        n_rows_input=len(df),
        n_rows_used=len(df),
        variables=tuple(df.columns),
        edges=(
            DiscoveredEdge("V", "X", "CIRCLE", "ARROW", "V o-> X"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
        ),
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label=regime_label,
        enforce_setpoint_tiers=False,
        assumptions=("test",),
        limitations=("test",),
    )


def test_register_retrieve_round_trips_and_dataframe_exact_preservation() -> None:
    """Register and retrieve all artifacts while preserving DataFrame structure and values."""
    reg = SessionRegistry()
    df = _make_sample_df()
    report = _make_report(df)
    scm = SCMBuilder().fit(df, report)
    ident = InterventionIdentifier().identify(scm, report, "X", "Y")

    ds_id = reg.register_dataset(df)
    rep_id = reg.register_report(report, dataset_id=ds_id)
    mod_id = reg.register_scm(scm, dataset_id=ds_id, report_id=rep_id)
    id_id = reg.register_identification(ident, model_id=mod_id, report_id=rep_id)

    got_df = reg.get_dataset(ds_id)
    assert got_df is not df
    assert list(got_df.columns) == ["V", "X", "Y", "flag"]
    assert got_df.dtypes.to_dict() == df.dtypes.to_dict()
    assert not isinstance(got_df.index, pd.RangeIndex)
    pd.testing.assert_frame_equal(got_df, df)

    got_report = reg.get_report(rep_id, dataset_id=ds_id)
    assert type(got_report) is type(report)
    assert got_report == report
    assert got_report is not report
    assert got_report.boundary_evidence == report.boundary_evidence
    assert got_report.boundary_evidence.assessment_available is False
    assert reg.get_scm(mod_id, dataset_id=ds_id, report_id=rep_id) is scm
    assert scm.discovery_metadata.boundary_evidence == report.boundary_evidence
    got_ident = reg.get_identification(
        id_id, model_id=mod_id, report_id=rep_id, dataset_id=ds_id
    )
    assert type(got_ident) is type(ident)
    assert got_ident == ident
    assert got_ident is not ident

    handles = reg.list_handles()
    assert handles == {
        "dataset_ids": (ds_id,),
        "report_ids": (rep_id,),
        "model_ids": (mod_id,),
        "identification_ids": (id_id,),
    }


def test_registered_report_preserves_window_metadata_and_dataset_fingerprint() -> None:
    reg = SessionRegistry()
    df = _make_sample_df()
    report = replace(
        _make_report(df),
        n_rows_used=20,
        n_rows_window=20,
        window_start_row=10,
        window_end_row=30,
        window_timestamp_start="2026-01-01T00:10:00",
        window_timestamp_end="2026-01-01T00:29:00",
    )
    dataset_fingerprint = compute_dataset_fingerprint(df)

    dataset_id = reg.register_dataset(df)
    report_id = reg.register_report(report, dataset_id=dataset_id)
    registered_report = reg.get_report(report_id, dataset_id=dataset_id)

    assert registered_report == report
    assert registered_report.n_rows_input == len(df)
    assert registered_report.n_rows_window == 20
    assert registered_report.window_start_row == 10
    assert registered_report.window_end_row == 30
    assert reg._datasets[dataset_id].fingerprint == dataset_fingerprint


def test_register_scm_rejects_report_with_a_different_window() -> None:
    reg = SessionRegistry()
    df = _make_sample_df()
    base_report = _make_report(df)
    first_report = replace(
        base_report,
        n_rows_used=30,
        n_rows_window=30,
        window_start_row=0,
        window_end_row=30,
    )
    second_report = replace(
        base_report,
        n_rows_used=30,
        n_rows_window=30,
        window_start_row=30,
        window_end_row=60,
    )
    scm = SCMBuilder().fit(df, first_report)
    dataset_id = reg.register_dataset(df)
    first_report_id = reg.register_report(first_report, dataset_id=dataset_id)
    second_report_id = reg.register_report(second_report, dataset_id=dataset_id)

    with pytest.raises(ValueError, match="window"):
        reg.register_scm(
            scm, dataset_id=dataset_id, report_id=second_report_id
        )

    assert reg.register_scm(
        scm, dataset_id=dataset_id, report_id=first_report_id
    ) == scm.model_id


def test_registry_rejects_graph_and_report_lineage_mismatches() -> None:
    reg = SessionRegistry()
    df = _make_sample_df()
    report = _make_report(df)
    graph_mismatch = replace(
        report,
        edges=(
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "Y", "CIRCLE", "ARROW", "X o-> Y"),
        ),
    )
    metadata_mismatch = replace(
        report,
        limitations=("Different report limitation.",),
    )
    scm = SCMBuilder().fit(df, report)

    dataset_id = reg.register_dataset(df)
    report_id = reg.register_report(report, dataset_id=dataset_id)
    graph_report_id = reg.register_report(graph_mismatch, dataset_id=dataset_id)
    metadata_report_id = reg.register_report(
        metadata_mismatch, dataset_id=dataset_id
    )

    with pytest.raises(ValueError, match="graph edges/endpoints"):
        reg.register_scm(
            scm, dataset_id=dataset_id, report_id=graph_report_id
        )
    with pytest.raises(ValueError, match="report fingerprint"):
        reg.register_scm(
            scm, dataset_id=dataset_id, report_id=metadata_report_id
        )
    assert reg.register_scm(
        scm, dataset_id=dataset_id, report_id=report_id
    ) == scm.model_id

    mismatched_source_report = replace(
        report, source_dataset_fingerprint="not-the-registered-fingerprint"
    )
    with pytest.raises(ValueError, match="source dataset fingerprint"):
        reg.register_report(
            mismatched_source_report, dataset_id=dataset_id
        )


def test_registry_and_scm_preserve_available_boundary_evidence() -> None:
    reg = SessionRegistry()
    df = _make_sample_df()
    base_report = _make_report(df)
    evidence = assess_row_window_boundaries(
        len(df), 0, len(df), (len(df) // 2,)
    )
    report = replace(base_report, boundary_evidence=evidence)
    scm = SCMBuilder().fit(df, report)

    dataset_id = reg.register_dataset(df)
    report_id = reg.register_report(report, dataset_id=dataset_id)
    model_id = reg.register_scm(
        scm, dataset_id=dataset_id, report_id=report_id
    )

    assert reg.get_report(report_id).boundary_evidence == evidence
    assert reg.get_scm(model_id).discovery_metadata.boundary_evidence == evidence


def test_dataset_snapshot_isolated_from_original_and_retrieved_copies() -> None:
    """External DataFrame mutation cannot alter stored contents or lineage."""
    reg = SessionRegistry()
    original = _make_sample_df()
    expected = original.copy(deep=True)
    report = _make_report(expected)
    scm = SCMBuilder().fit(expected, report)

    ds_id = reg.register_dataset(original)
    original.loc[original.index[0], "X"] += 100
    original["internal_stress"] = 1.0

    first_copy = reg.get_dataset(ds_id)
    pd.testing.assert_frame_equal(first_copy, expected)
    first_copy.loc[first_copy.index[0], "X"] -= 200
    first_copy["failure_probability"] = 1.0

    second_copy = reg.get_dataset(ds_id)
    pd.testing.assert_frame_equal(second_copy, expected)
    assert reg._datasets[ds_id].fingerprint == compute_dataset_fingerprint(expected)

    rep_id = reg.register_report(report, dataset_id=ds_id)
    model_id = reg.register_scm(scm, dataset_id=ds_id, report_id=rep_id)
    assert reg.get_scm(model_id, dataset_id=ds_id, report_id=rep_id) is scm


def test_scm_model_id_is_intrinsic_and_cannot_be_aliased_or_reused() -> None:
    """Custom IDs must match the SCM, and intrinsic IDs are unique across lineages."""
    reg = SessionRegistry()
    df_a = _make_sample_df(seed=1)
    report_a = _make_report(df_a, regime_label="a")
    scm_a = SCMBuilder().fit(df_a, report_a)
    ds_a = reg.register_dataset(df_a)
    rep_a = reg.register_report(report_a, dataset_id=ds_a)

    with pytest.raises(ValueError, match="must match"):
        reg.register_scm(
            scm_a,
            dataset_id=ds_a,
            report_id=rep_a,
            model_id="custom_alias",
        )

    model_id = reg.register_scm(
        scm_a,
        dataset_id=ds_a,
        report_id=rep_a,
        model_id=scm_a.model_id,
    )
    assert model_id == scm_a.model_id

    df_b = _make_sample_df(seed=2)
    report_b = _make_report(df_b, regime_label="b")
    scm_b = replace(SCMBuilder().fit(df_b, report_b), model_id=scm_a.model_id)
    ds_b = reg.register_dataset(df_b)
    rep_b = reg.register_report(report_b, dataset_id=ds_b)
    with pytest.raises(ValueError, match="Duplicate model_id"):
        reg.register_scm(
            scm_b,
            dataset_id=ds_b,
            report_id=rep_b,
            model_id=scm_b.model_id,
        )


def test_mutable_nested_report_and_identification_values_are_isolated() -> None:
    """Mutable values in nominally frozen artifacts cannot mutate registry state."""
    reg = SessionRegistry()
    df = _make_sample_df()
    base_report = _make_report(df)
    report_edges = list(base_report.edges)
    report_assumptions = ["original assumption"]
    report = replace(
        base_report,
        edges=report_edges,
        assumptions=report_assumptions,
    )
    scm = SCMBuilder().fit(df, report)
    ident = InterventionIdentifier().identify(scm, report, "X", "Y")
    ident_assumptions = ["original identification assumption"]
    ident_reasoning = ["original reasoning"]
    ident = replace(
        ident,
        assumptions=ident_assumptions,
        reasoning=ident_reasoning,
    )

    ds_id = reg.register_dataset(df)
    rep_id = reg.register_report(report, dataset_id=ds_id)
    model_id = reg.register_scm(scm, dataset_id=ds_id, report_id=rep_id)
    identification_id = reg.register_identification(
        ident, model_id=model_id, report_id=rep_id
    )

    report_edges.clear()
    report_assumptions.append("external change")
    ident_assumptions.append("external change")
    ident_reasoning.append("external change")

    stored_report = reg.get_report(rep_id)
    stored_ident = reg.get_identification(identification_id)
    assert stored_report.edges == list(base_report.edges)
    assert stored_report.assumptions == ["original assumption"]
    assert stored_ident.assumptions == ["original identification assumption"]
    assert stored_ident.reasoning == ["original reasoning"]

    stored_report.edges.clear()
    stored_report.assumptions.append("retrieval change")
    stored_ident.assumptions.append("retrieval change")
    stored_ident.reasoning.append("retrieval change")
    assert reg.get_report(rep_id).edges == list(base_report.edges)
    assert reg.get_report(rep_id).assumptions == ["original assumption"]
    assert reg.get_identification(identification_id).assumptions == [
        "original identification assumption"
    ]
    assert reg.get_identification(identification_id).reasoning == [
        "original reasoning"
    ]


def test_unknown_invalid_duplicate_handles_and_type_validation() -> None:
    """Reject unknown, empty/whitespace, duplicate handles, and incorrect artifact types."""
    reg = SessionRegistry()
    df = _make_sample_df()
    report = _make_report(df)
    scm = SCMBuilder().fit(df, report)
    ident = InterventionIdentifier().identify(scm, report, "X", "Y")

    # Unknown handles
    with pytest.raises(KeyError):
        reg.get_dataset("ds_missing")
    with pytest.raises(KeyError):
        reg.get_report("rep_missing")
    with pytest.raises(KeyError):
        reg.get_scm("scm_missing")
    with pytest.raises(KeyError):
        reg.get_identification("id_missing")

    # Invalid/empty handles
    for bad in ("", "   ", "bad id", 123):
        with pytest.raises(ValueError):
            reg.register_dataset(df, dataset_id=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            reg.get_dataset(bad)  # type: ignore[arg-type]

    # Wrong artifact types
    with pytest.raises(TypeError):
        reg.register_dataset({"X": [1, 2]})  # type: ignore[arg-type]
    ds_id = reg.register_dataset(df, dataset_id="ds_custom")
    with pytest.raises(ValueError, match="Duplicate"):
        reg.register_dataset(df, dataset_id="ds_custom")

    with pytest.raises(TypeError):
        reg.register_report(df, dataset_id=ds_id)  # type: ignore[arg-type]
    rep_id = reg.register_report(report, dataset_id=ds_id, report_id="rep_custom")
    with pytest.raises(ValueError, match="Duplicate"):
        reg.register_report(report, dataset_id=ds_id, report_id="rep_custom")

    with pytest.raises(TypeError):
        reg.register_scm(report, dataset_id=ds_id, report_id=rep_id)  # type: ignore[arg-type]
    mod_id = reg.register_scm(scm, dataset_id=ds_id, report_id=rep_id)
    with pytest.raises(ValueError, match="Duplicate"):
        reg.register_scm(scm, dataset_id=ds_id, report_id=rep_id)

    with pytest.raises(TypeError):
        reg.register_identification(scm, model_id=mod_id, report_id=rep_id)  # type: ignore[arg-type]
    id_id = reg.register_identification(
        ident, model_id=mod_id, report_id=rep_id, identification_id="id_custom"
    )
    with pytest.raises(ValueError, match="Duplicate"):
        reg.register_identification(
            ident, model_id=mod_id, report_id=rep_id, identification_id="id_custom"
        )
    got_ident = reg.get_identification(id_id)
    assert type(got_ident) is type(ident)
    assert got_ident == ident
    assert got_ident is not ident


def test_relationship_mismatch_rejection() -> None:
    """Reject registration and retrieval when lineage between dataset, report, SCM, and identification mismatches."""
    reg = SessionRegistry()
    df_a = _make_sample_df(seed=1)
    df_b = _make_sample_df(seed=2)
    rep_a = _make_report(df_a, regime_label="a")
    rep_b = _make_report(df_b, regime_label="b")
    scm_a = SCMBuilder().fit(df_a, rep_a)
    scm_b = SCMBuilder().fit(df_b, rep_b)
    id_a = InterventionIdentifier().identify(scm_a, rep_a, "X", "Y")

    ds_a = reg.register_dataset(df_a)
    ds_b = reg.register_dataset(df_b)
    rep_a_id = reg.register_report(rep_a, dataset_id=ds_a)
    rep_b_id = reg.register_report(rep_b, dataset_id=ds_b)

    # Report referencing missing columns or wrong row count
    bad_rep = _make_report(df_a.iloc[:30])
    with pytest.raises(ValueError, match="n_rows_input"):
        reg.register_report(bad_rep, dataset_id=ds_a)

    # SCM registered against wrong dataset or wrong report
    with pytest.raises(ValueError, match="linked to dataset_id"):
        reg.register_scm(scm_a, dataset_id=ds_b, report_id=rep_a_id)
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        reg.register_scm(scm_a, dataset_id=ds_b, report_id=rep_b_id)
    scm_a_other_rep = SCMBuilder().fit(df_a, _make_report(df_a, regime_label="other"))
    with pytest.raises(ValueError, match="metadata/variables"):
        reg.register_scm(scm_a_other_rep, dataset_id=ds_a, report_id=rep_a_id)

    mod_a = reg.register_scm(scm_a, dataset_id=ds_a, report_id=rep_a_id)
    mod_b = reg.register_scm(scm_b, dataset_id=ds_b, report_id=rep_b_id)

    # Identification registered against mismatched report or SCM
    with pytest.raises(ValueError, match="linked to report_id"):
        reg.register_identification(id_a, model_id=mod_a, report_id=rep_b_id)
    with pytest.raises(ValueError, match="does not match"):
        reg.register_identification(id_a, model_id=mod_b, report_id=rep_b_id)

    id_a_handle = reg.register_identification(id_a, model_id=mod_a, report_id=rep_a_id)

    # Retrieval-time lineage mismatch checks
    with pytest.raises(ValueError, match="belongs to dataset_id"):
        reg.get_report(rep_a_id, dataset_id=ds_b)
    with pytest.raises(ValueError, match="belongs to dataset_id"):
        reg.get_scm(mod_a, dataset_id=ds_b)
    with pytest.raises(ValueError, match="belongs to report_id"):
        reg.get_scm(mod_a, report_id=rep_b_id)
    with pytest.raises(ValueError, match="belongs to model_id"):
        reg.get_identification(id_a_handle, model_id=mod_b)
    with pytest.raises(ValueError, match="belongs to report_id"):
        reg.get_identification(id_a_handle, report_id=rep_b_id)
    with pytest.raises(ValueError, match="belongs to dataset_id"):
        reg.get_identification(id_a_handle, dataset_id=ds_b)


def test_multiple_independent_registries_and_no_ground_truth_exposure() -> None:
    """Registries are isolated instances and reject hidden ground-truth columns or engine/mcp imports."""
    reg1 = SessionRegistry()
    reg2 = SessionRegistry()
    df = _make_sample_df()
    ds_1 = reg1.register_dataset(df)

    assert reg2.list_handles()["dataset_ids"] == ()
    with pytest.raises(KeyError):
        reg2.get_dataset(ds_1)

    for hidden_col in ("internal_stress", "failure_probability", "coolant_coefficient", "regime", "timestep"):
        df_bad = df.copy()
        df_bad[hidden_col] = 0.0
        with pytest.raises(ValueError, match="Forbidden simulator/ground-truth"):
            reg1.register_dataset(df_bad)

    session_path = Path(__file__).resolve().parents[1] / "src" / "causaltwin" / "mcp" / "session.py"
    tree = ast.parse(session_path.read_text(encoding="utf-8"))
    forbidden = ("causaltwin.engine", "causaltwin.evaluation", "mcp")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden)
