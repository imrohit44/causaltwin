"""Unit tests for the CausalTwin in-memory SessionRegistry."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.mcp import SessionRegistry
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
    """Register and retrieve all four artifact types while preserving exact DataFrame identity."""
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
    assert got_df is df
    assert list(got_df.columns) == ["V", "X", "Y", "flag"]
    assert got_df.dtypes.to_dict() == df.dtypes.to_dict()
    assert not isinstance(got_df.index, pd.RangeIndex)
    pd.testing.assert_frame_equal(got_df, df)

    assert reg.get_report(rep_id, dataset_id=ds_id) is report
    assert reg.get_scm(mod_id, dataset_id=ds_id, report_id=rep_id) is scm
    assert (
        reg.get_identification(
            id_id, model_id=mod_id, report_id=rep_id, dataset_id=ds_id
        )
        is ident
    )

    handles = reg.list_handles()
    assert handles == {
        "dataset_ids": (ds_id,),
        "report_ids": (rep_id,),
        "model_ids": (mod_id,),
        "identification_ids": (id_id,),
    }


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
    assert reg.get_identification(id_id) is ident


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
