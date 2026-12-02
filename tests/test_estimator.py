"""Comprehensive unit tests for CausalEffectEstimator (g-computation)."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import causaltwin.scm.estimator as estimator_module
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.scm import (
    CausalEffectEstimator,
    EffectEstimatorConfig,
    InterventionIdentifier,
    PartialSCM,
    SCMBuilder,
    compute_dataset_fingerprint,
)


def _build_pipeline_inputs(
    df: pd.DataFrame,
    edges: tuple[DiscoveredEdge, ...],
    *,
    status: str = "SUCCESS",
    window: tuple[int, int] | None = None,
) -> tuple[DiscoveryReport, PartialSCM]:
    report = DiscoveryReport(
        status=status,  # type: ignore[arg-type]
        algorithm="fci",
        ci_test="kci",
        alpha=0.05,
        n_rows_input=len(df),
        n_rows_used=len(df),
        variables=tuple(df.columns),
        edges=edges,
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label="test_regime",
        enforce_setpoint_tiers=False,
        assumptions=("test",),
        limitations=("test",),
    )
    if window is not None:
        start, end = window
        report = replace(
            report,
            n_rows_used=end - start,
            n_rows_window=end - start,
            window_start_row=start,
            window_end_row=end,
        )
    scm = SCMBuilder().fit(df, report)
    return report, scm


def _make_confounded_continuous_df(
    n_rows: int = 300, seed: int = 10, *, use_range_index: bool = False
) -> tuple[pd.DataFrame, tuple[DiscoveredEdge, ...]]:
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 1.0, size=n_rows)
    c = rng.normal(0.0, 1.0, size=n_rows)
    x = 0.35 * v + 0.40 * c + rng.normal(0.0, 1.0, size=n_rows)
    # True causal effect of X on Y is 2.0 per unit of X
    y = 1.0 + 2.0 * x - 1.5 * c + rng.normal(0.0, 0.4, size=n_rows)
    idx = (
        pd.RangeIndex(n_rows)
        if use_range_index
        else pd.Index(np.arange(n_rows, dtype=np.int64), name="timestamp")
    )
    df = pd.DataFrame({"V": v, "C": c, "X": x, "Y": y}, index=idx)
    edges = (
        DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
        DiscoveredEdge("C", "X", "TAIL", "ARROW", "C --> X"),
        DiscoveredEdge("C", "Y", "TAIL", "ARROW", "C --> Y"),
        DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
    )
    return df, edges


def test_identification_gate_and_abstention_statuses() -> None:
    """Abstain on UNSUPPORTED, INSUFFICIENT_INFORMATION, direct effect, and unconfirmed regime."""
    df, edges = _make_confounded_continuous_df()
    report, scm = _build_pipeline_inputs(df, edges)
    identifier = InterventionIdentifier()
    estimator = CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=20))

    # 1. Unconfirmed single_regime -> UNSUPPORTED
    id_ok = identifier.identify(scm, report, "X", "Y")
    res_unconf = estimator.estimate(
        df, id_ok, scm, target_value=0.5, single_regime_confirmed=False
    )
    assert res_unconf.status == "UNSUPPORTED"
    assert res_unconf.estimated_effect is None
    json.dumps(res_unconf.to_dict(), allow_nan=False)

    # 2. Direct effect -> UNSUPPORTED
    id_direct = identifier.identify(scm, report, "X", "Y", effect_type="direct")
    res_direct = estimator.estimate(
        df, id_direct, scm, target_value=0.5, single_regime_confirmed=True
    )
    assert res_direct.status == "UNSUPPORTED"
    assert res_direct.estimated_effect is None

    # 3. Non-amenable PAG -> UNSUPPORTED
    rep_non, scm_non = _build_pipeline_inputs(
        df, (DiscoveredEdge("X", "Y", "CIRCLE", "ARROW", "X o-> Y"),)
    )
    id_non = identifier.identify(scm_non, rep_non, "X", "Y")
    res_non = estimator.estimate(
        df, id_non, scm_non, target_value=0.5, single_regime_confirmed=True
    )
    assert res_non.status == "UNSUPPORTED"

    # 4. INSUFFICIENT_DATA -> INSUFFICIENT_DATA
    rep_insuf, scm_insuf = _build_pipeline_inputs(df, (), status="INSUFFICIENT_DATA")
    id_insuf = identifier.identify(scm_insuf, rep_insuf, "X", "Y")
    res_insuf = estimator.estimate(
        df, id_insuf, scm_insuf, target_value=0.5, single_regime_confirmed=True
    )
    assert res_insuf.status == "INSUFFICIENT_DATA"
    assert res_insuf.estimated_effect is None
    json.dumps(res_insuf.to_dict(), allow_nan=False)


def test_disconnected_learned_pag_abstains_before_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disconnected learned PAG remains formally identified but cannot enter regression."""
    df, _ = _make_confounded_continuous_df()
    report, scm = _build_pipeline_inputs(
        df,
        (
            DiscoveredEdge("V", "X", "CIRCLE", "CIRCLE", "V o-o X"),
            DiscoveredEdge("C", "X", "CIRCLE", "CIRCLE", "C o-o X"),
        ),
    )
    identification = InterventionIdentifier().identify(scm, report, "X", "Y")

    assert identification.status == "IDENTIFIED"
    assert identification.rigour == "FORMAL"
    assert identification.possibly_directed_path_exists is False
    assert identification.adjustment_set == ("C", "V")

    def fail_if_regression_runs(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Regression must not run for a disconnected learned PAG.")

    monkeypatch.setattr(
        estimator_module, "_fit_ols_g_computation", fail_if_regression_runs
    )
    monkeypatch.setattr(
        estimator_module.np.linalg, "lstsq", fail_if_regression_runs
    )
    estimate = CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=0)).estimate(
        df,
        identification,
        scm,
        target_value=0.5,
        single_regime_confirmed=True,
    )

    assert estimate.status == "UNSUPPORTED"
    assert estimate.estimator_name == "none"
    assert estimate.estimated_target_mean is None
    assert estimate.estimated_baseline_mean is None
    assert estimate.estimated_effect is None
    assert estimate.ci_lower is None
    assert estimate.ci_upper is None
    assert any("no possibly directed path" in r for r in estimate.reasoning)
    assert any("not proof of a true zero effect" in r for r in estimate.reasoning)


def test_identity_fingerprint_hidden_columns_and_invalid_data() -> None:
    """Reject mismatched model_id/fingerprint, hidden columns, invalid binary, and NaNs."""
    df, edges = _make_confounded_continuous_df()
    report, scm = _build_pipeline_inputs(df, edges)
    id_ok = InterventionIdentifier().identify(scm, report, "X", "Y")
    estimator = CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=10))

    # Hidden column rejected
    df_hid = df.copy()
    df_hid["internal_stress"] = 1.0
    with pytest.raises(ValueError, match="Forbidden hidden"):
        estimator.estimate(df_hid, id_ok, scm, target_value=0.5, single_regime_confirmed=True)

    # Fingerprint mismatch rejected
    df_mut = df.copy()
    df_mut.loc[0, "Y"] = 999.0
    with pytest.raises(ValueError, match="fingerprint"):
        estimator.estimate(df_mut, id_ok, scm, target_value=0.5, single_regime_confirmed=True)

    # Model ID mismatch rejected
    df_other, _ = _make_confounded_continuous_df(seed=99)
    _, scm_other = _build_pipeline_inputs(df_other, edges)
    with pytest.raises(ValueError, match="model_id"):
        estimator.estimate(df_other, id_ok, scm_other, target_value=0.5, single_regime_confirmed=True)

    # NaN in data -> INSUFFICIENT_DATA
    df_nan = df.copy()
    df_nan.loc[5, "Y"] = np.nan
    rep_nan, scm_nan = _build_pipeline_inputs(df_nan, edges)
    id_nan = InterventionIdentifier().identify(scm_nan, rep_nan, "X", "Y")
    res_nan = estimator.estimate(
        df_nan, id_nan, scm_nan, target_value=0.5, single_regime_confirmed=True
    )
    assert res_nan.status == "INSUFFICIENT_DATA"

    # Invalid binary failure value (2) -> ValueError
    df_bin = df.rename(columns={"Y": "failure"}).copy()
    df_bin["failure"] = 0
    df_bin.loc[0, "failure"] = 2
    edges_f = (
        DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
        DiscoveredEdge("C", "X", "TAIL", "ARROW", "C --> X"),
        DiscoveredEdge("C", "failure", "TAIL", "ARROW", "C --> failure"),
        DiscoveredEdge("X", "failure", "TAIL", "ARROW", "X --> failure"),
    )
    rep_b, scm_b = _build_pipeline_inputs(df_bin, edges_f)
    id_b = InterventionIdentifier().identify(scm_b, rep_b, "X", "failure")
    with pytest.raises(ValueError, match="outside"):
        estimator.estimate(df_bin, id_b, scm_b, target_value=0.5, single_regime_confirmed=True)


def test_estimator_uses_the_scm_selected_window_and_rejects_invalid_metadata() -> None:
    df, edges = _make_confounded_continuous_df(n_rows=300, seed=111)
    window_start, window_end = 50, 250
    selected = df.iloc[window_start:window_end]
    report, scm = _build_pipeline_inputs(
        df, edges, window=(window_start, window_end)
    )
    identification = InterventionIdentifier().identify(scm, report, "X", "Y")
    estimator = CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=0))

    estimate = estimator.estimate(
        df,
        identification,
        scm,
        target_value=float(selected["X"].mean()),
        single_regime_confirmed=True,
        discovery_report=report,
    )

    assert estimate.status == "ESTIMATED"
    assert estimate.n_rows_used == len(selected)
    assert estimate.baseline_value == pytest.approx(float(selected["X"].mean()))
    assert estimate.baseline_value != pytest.approx(float(df["X"].mean()))
    assert scm.data_provenance.n_rows == len(df)
    assert scm.data_provenance.dataset_fingerprint == compute_dataset_fingerprint(df)

    inconsistent_metadata = replace(
        scm.discovery_metadata,
        n_rows_window=len(selected) - 1,
    )
    inconsistent_scm = replace(
        scm, discovery_metadata=inconsistent_metadata
    )
    with pytest.raises(ValueError, match="n_rows_window"):
        estimator.estimate(
            df,
            identification,
            inconsistent_scm,
            target_value=float(selected["X"].mean()),
            single_regime_confirmed=True,
        )


def test_estimator_rejects_report_mismatch_before_regression_or_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df, edges = _make_confounded_continuous_df(n_rows=120, seed=112)
    report, scm = _build_pipeline_inputs(df, edges)
    identification = InterventionIdentifier().identify(scm, report, "X", "Y")
    mismatched_report = replace(
        report,
        limitations=("A different discovery report.",),
    )

    def fail_if_estimation_runs(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Numerical estimation must not run after lineage failure.")

    monkeypatch.setattr(
        estimator_module, "_fit_ols_g_computation", fail_if_estimation_runs
    )
    monkeypatch.setattr(
        estimator_module, "_fit_logistic_irls_g_computation",
        fail_if_estimation_runs,
    )
    monkeypatch.setattr(
        estimator_module.np.random, "default_rng", fail_if_estimation_runs
    )

    with pytest.raises(ValueError, match="report fingerprint"):
        CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=10)).estimate(
            df,
            identification,
            scm,
            target_value=0.5,
            single_regime_confirmed=True,
            discovery_report=mismatched_report,
        )


def test_continuous_ols_and_binary_logistic_g_computation_recovery() -> None:
    """Recover true causal contrasts for both continuous OLS and binary logistic outcomes."""
    df, edges = _make_confounded_continuous_df(n_rows=400, seed=7)
    report, scm = _build_pipeline_inputs(df, edges)
    id_ok = InterventionIdentifier().identify(scm, report, "X", "Y")
    assert id_ok.possibly_directed_path_exists is True

    estimator = CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=60, block_size=20))
    res = estimator.estimate(
        df,
        id_ok,
        scm,
        target_value=1.0,
        baseline_value=0.0,
        single_regime_confirmed=True,
        temporal_continuity_confirmed=True,
    )
    assert res.status == "ESTIMATED"
    assert res.n_rows_used == len(df)
    assert res.estimator_name == "ols_g_computation"
    assert res.outcome_type == "continuous"
    assert res.bootstrap_method == "moving_block_bootstrap"
    assert res.estimated_effect == pytest.approx(2.0, abs=0.2)
    assert res.ci_lower is not None and res.ci_upper is not None
    assert res.ci_lower <= res.estimated_effect <= res.ci_upper
    json.dumps(res.to_dict(), allow_nan=False)

    # Binary logistic g-computation
    rng = np.random.default_rng(12)
    n = 500
    v = rng.normal(0.0, 1.0, size=n)
    c = rng.normal(0.0, 1.0, size=n)
    x = 0.35 * v + 0.35 * c + rng.normal(0.0, 1.0, size=n)
    logits = -0.5 + 1.4 * x - 0.8 * c
    probs = 1.0 / (1.0 + np.exp(-logits))
    failure = rng.binomial(1, probs, size=n).astype(np.int64)
    df_bin = pd.DataFrame(
        {"V": v, "C": c, "X": x, "failure": failure},
        index=pd.Index(np.arange(n, dtype=np.int64), name="timestamp"),
    )
    edges_f = (
        DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
        DiscoveredEdge("C", "X", "TAIL", "ARROW", "C --> X"),
        DiscoveredEdge("C", "failure", "TAIL", "ARROW", "C --> failure"),
        DiscoveredEdge("X", "failure", "TAIL", "ARROW", "X --> failure"),
    )
    rep_f, scm_f = _build_pipeline_inputs(df_bin, edges_f)
    id_f = InterventionIdentifier().identify(scm_f, rep_f, "X", "failure")
    res_f = estimator.estimate(
        df_bin,
        id_f,
        scm_f,
        target_value=1.0,
        baseline_value=-1.0,
        single_regime_confirmed=True,
        temporal_continuity_confirmed=True,
    )
    assert res_f.status == "ESTIMATED"
    assert res_f.estimator_name == "logistic_g_computation"
    assert res_f.outcome_type == "binary"
    assert 0.25 < res_f.estimated_effect < 0.75
    json.dumps(res_f.to_dict(), allow_nan=False)


def test_marginal_and_conditional_support_checks() -> None:
    """Reject out-of-range marginal values and high conditional extrapolation for target or baseline."""
    rng = np.random.default_rng(21)
    n = 300
    v = rng.normal(0.0, 1.0, size=n)
    c = rng.normal(0.0, 1.0, size=n)
    # X is tightly determined by C + V (small noise 0.05) -> marginal range is wide, conditional support is narrow
    x = 2.0 * c + 0.1 * v + rng.normal(0.0, 0.05, size=n)
    y = 1.0 * x + 0.5 * c + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"V": v, "C": c, "X": x, "Y": y})
    edges = (
        DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
        DiscoveredEdge("C", "X", "TAIL", "ARROW", "C --> X"),
        DiscoveredEdge("C", "Y", "TAIL", "ARROW", "C --> Y"),
        DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
    )
    rep, scm = _build_pipeline_inputs(df, edges)
    id_ok = InterventionIdentifier().identify(scm, rep, "X", "Y")
    estimator = CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=0))

    # Marginal out-of-support
    res_marg = estimator.estimate(
        df, id_ok, scm, target_value=float(df["X"].max() + 1.0), single_regime_confirmed=True
    )
    assert res_marg.status == "UNSUPPORTED"

    # Target inside marginal range (0.5), baseline inside marginal range (0.0), but conditional support violated
    res_cond_t = estimator.estimate(
        df, id_ok, scm, target_value=1.5, baseline_value=0.0, single_regime_confirmed=True
    )
    assert res_cond_t.status == "UNSUPPORTED"
    assert res_cond_t.diagnostics["target_extrapolation_fraction"] > 0.25
    assert res_cond_t.diagnostics["baseline_extrapolation_fraction"] > 0.25


def test_constant_rank_deficient_condition_number_and_rare_separation() -> None:
    """Reject constant X, rank-deficient Z, high condition number, rare events, and separation."""
    df, edges = _make_confounded_continuous_df(n_rows=120, seed=33)

    # Constant treatment
    df_cx = df.copy()
    df_cx["X"] = 1.0
    rep_cx, scm_cx = _build_pipeline_inputs(df_cx, edges)
    id_cx = InterventionIdentifier().identify(scm_cx, rep_cx, "X", "Y")
    assert (
        CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=0))
        .estimate(df_cx, id_cx, scm_cx, target_value=1.0, single_regime_confirmed=True)
        .status
        == "INSUFFICIENT_DATA"
    )

    # Exact collinearity between C and V -> rank-deficient
    df_rank = df.copy()
    df_rank["V"] = df_rank["C"] * 2.0
    rep_rk, scm_rk = _build_pipeline_inputs(df_rank, edges)
    id_rk = InterventionIdentifier().identify(scm_rk, rep_rk, "X", "Y")
    assert (
        CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=0))
        .estimate(df_rank, id_rk, scm_rk, target_value=0.5, single_regime_confirmed=True)
        .status
        == "INSUFFICIENT_DATA"
    )

    # High standardized condition number exceeding max_condition_number
    df_ill = df.copy()
    df_ill["V"] = df_ill["C"] * 2.0 + np.random.default_rng(1).normal(0.0, 1e-4, size=len(df))
    rep_ill, scm_ill = _build_pipeline_inputs(df_ill, edges)
    id_ill = InterventionIdentifier().identify(scm_ill, rep_ill, "X", "Y")
    res_ill = CausalEffectEstimator(
        EffectEstimatorConfig(n_bootstrap=0, max_condition_number=100.0)
    ).estimate(df_ill, id_ill, scm_ill, target_value=0.5, single_regime_confirmed=True)
    assert res_ill.status == "INSUFFICIENT_DATA"

    # Rare binary outcome (< 10*(len(Z)+2) = 40) -> INSUFFICIENT_DATA
    df_rare = df.rename(columns={"Y": "failure"}).copy()
    df_rare["failure"] = 0
    df_rare.loc[:4, "failure"] = 1
    edges_f = (
        DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
        DiscoveredEdge("C", "X", "TAIL", "ARROW", "C --> X"),
        DiscoveredEdge("C", "failure", "TAIL", "ARROW", "C --> failure"),
        DiscoveredEdge("X", "failure", "TAIL", "ARROW", "X --> failure"),
    )
    rep_r, scm_r = _build_pipeline_inputs(df_rare, edges_f)
    id_r = InterventionIdentifier().identify(scm_r, rep_r, "X", "failure")
    assert (
        CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=0))
        .estimate(df_rare, id_r, scm_r, target_value=0.5, single_regime_confirmed=True)
        .status
        == "INSUFFICIENT_DATA"
    )

    # IRLS non-convergence / separation when max_iter is tiny or max_coef_norm is strict
    rng = np.random.default_rng(44)
    n = 200
    v = rng.normal(0.0, 1.0, size=n)
    c = rng.normal(0.0, 1.0, size=n)
    x = 0.8 * v + 0.5 * c + rng.normal(0.0, 0.5, size=n)
    # Perfect separation on X > 0
    failure = (x > 0.0).astype(np.int64)
    df_sep = pd.DataFrame({"V": v, "C": c, "X": x, "failure": failure})
    rep_s, scm_s = _build_pipeline_inputs(df_sep, edges_f)
    id_s = InterventionIdentifier().identify(scm_s, rep_s, "X", "failure")
    res_sep = CausalEffectEstimator(
        EffectEstimatorConfig(n_bootstrap=0, l2_reg=0.0, max_coef_norm=5.0)
    ).estimate(df_sep, id_s, scm_s, target_value=0.5, single_regime_confirmed=True)
    assert res_sep.status == "INSUFFICIENT_DATA"


def test_bootstrap_continuity_fallback_and_convergence_threshold() -> None:
    """Verify RangeIndex/non-contiguous fallback and null CI when bootstrap success < threshold."""
    # RangeIndex even with temporal_continuity_confirmed=True falls back to uncalibrated row bootstrap
    df_rng, edges = _make_confounded_continuous_df(n_rows=200, seed=50, use_range_index=True)
    rep_rng, scm_rng = _build_pipeline_inputs(df_rng, edges)
    id_rng = InterventionIdentifier().identify(scm_rng, rep_rng, "X", "Y")
    res_row = CausalEffectEstimator(
        EffectEstimatorConfig(n_bootstrap=30, block_size=20)
    ).estimate(
        df_rng,
        id_rng,
        scm_rng,
        target_value=0.5,
        single_regime_confirmed=True,
        temporal_continuity_confirmed=True,
    )
    assert res_row.bootstrap_method == "iid_bootstrap_uncalibrated_under_temporal_dependence"
    assert res_row.ci_lower is not None

    # Disabling row fallback omits CI when index is RangeIndex
    res_no_ci = CausalEffectEstimator(
        EffectEstimatorConfig(n_bootstrap=30, block_size=20, allow_row_bootstrap_fallback=False)
    ).estimate(
        df_rng,
        id_rng,
        scm_rng,
        target_value=0.5,
        single_regime_confirmed=True,
        temporal_continuity_confirmed=True,
    )
    assert res_no_ci.bootstrap_method == "none"
    assert res_no_ci.ci_lower is None and res_no_ci.ci_upper is None

    # Bootstrap failure threshold: force replicates to fail via tight max_coef_norm on binary fit
    # where point estimate succeeds (barely under max_coef_norm) or min_bootstrap_success_rate=1.0
    # with block_size=20 on 100 rows where some blocks have few positives
    rng = np.random.default_rng(60)
    n = 120
    v = rng.normal(0.0, 1.0, size=n)
    x = 0.8 * v + rng.normal(0.0, 0.5, size=n)
    failure = np.zeros(n, dtype=np.int64)
    # Put 30 positives clustered in first 40 rows so many blocks of size 20 have 0 positives
    failure[:30] = 1
    df_clus = pd.DataFrame(
        {"V": v, "X": x, "failure": failure},
        index=pd.Index(np.arange(n, dtype=np.int64), name="timestamp"),
    )
    edges_b = (
        DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
        DiscoveredEdge("X", "failure", "TAIL", "ARROW", "X --> failure"),
    )
    rep_c, scm_c = _build_pipeline_inputs(df_clus, edges_b)
    id_c = InterventionIdentifier().identify(scm_c, rep_c, "X", "failure")
    res_fail_ci = CausalEffectEstimator(
        EffectEstimatorConfig(
            n_bootstrap=40,
            block_size=20,
            min_bootstrap_success_rate=0.95,
            seed=1,
        )
    ).estimate(
        df_clus,
        id_c,
        scm_c,
        target_value=0.5,
        single_regime_confirmed=True,
        temporal_continuity_confirmed=True,
    )
    assert res_fail_ci.status == "ESTIMATED"
    assert res_fail_ci.bootstrap_success_count < res_fail_ci.bootstrap_requested_count
    assert res_fail_ci.ci_lower is None and res_fail_ci.ci_upper is None
    json.dumps(res_fail_ci.to_dict(), allow_nan=False)


def test_estimator_has_no_engine_or_evaluation_imports() -> None:
    """Confirm estimator.py has zero imports from causaltwin.engine or causaltwin.evaluation."""
    est_path = Path(__file__).resolve().parents[1] / "src" / "causaltwin" / "scm" / "estimator.py"
    tree = ast.parse(est_path.read_text(encoding="utf-8"))
    forbidden = ("causaltwin.engine", "causaltwin.evaluation")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden)


def test_non_finite_condition_number_returns_insufficient_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-finite standardized condition numbers must abstain cleanly without crashing."""
    df, edges = _make_confounded_continuous_df(n_rows=100, seed=77)
    rep, scm = _build_pipeline_inputs(df, edges)
    id_ok = InterventionIdentifier().identify(scm, rep, "X", "Y")
    monkeypatch.setattr(np.linalg, "cond", lambda _mat: np.inf)

    res = CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=0)).estimate(
        df, id_ok, scm, target_value=0.5, single_regime_confirmed=True
    )
    assert res.status == "INSUFFICIENT_DATA"
    assert res.estimated_effect is None
    assert res.diagnostics["standardized_condition_number"] is None
    json.dumps(res.to_dict(), allow_nan=False)


def test_logistic_irls_scale_invariance() -> None:
    """Equivalent binary data on vastly different scales yields consistent effects."""
    rng = np.random.default_rng(101)
    n = 400
    v = rng.normal(0.0, 1.0, size=n)
    c = rng.normal(0.0, 1.0, size=n)
    x = 0.35 * v + 0.35 * c + rng.normal(0.0, 1.0, size=n)
    logits = -0.3 + 1.2 * x - 0.7 * c
    probs = 1.0 / (1.0 + np.exp(-logits))
    failure = rng.binomial(1, probs, size=n).astype(np.int64)

    edges_f = (
        DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
        DiscoveredEdge("C", "X", "TAIL", "ARROW", "C --> X"),
        DiscoveredEdge("C", "failure", "TAIL", "ARROW", "C --> failure"),
        DiscoveredEdge("X", "failure", "TAIL", "ARROW", "X --> failure"),
    )
    df_raw = pd.DataFrame({"V": v, "C": c, "X": x, "failure": failure})
    rep_raw, scm_raw = _build_pipeline_inputs(df_raw, edges_f)
    id_raw = InterventionIdentifier().identify(scm_raw, rep_raw, "X", "failure")

    # Rescale predictors by 1e-4 (would exceed unstandardized max_coef_norm=25) and 1e4
    df_scaled = pd.DataFrame(
        {
            "V": v * 1e-3,
            "C": c * 1e4 - 1000.0,
            "X": x * 1e-4 + 50.0,
            "failure": failure,
        }
    )
    rep_sc, scm_sc = _build_pipeline_inputs(df_scaled, edges_f)
    id_sc = InterventionIdentifier().identify(scm_sc, rep_sc, "X", "failure")

    est = CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=0))
    res_raw = est.estimate(
        df_raw,
        id_raw,
        scm_raw,
        target_value=1.0,
        baseline_value=-1.0,
        single_regime_confirmed=True,
    )
    res_sc = est.estimate(
        df_scaled,
        id_sc,
        scm_sc,
        target_value=1.0 * 1e-4 + 50.0,
        baseline_value=-1.0 * 1e-4 + 50.0,
        single_regime_confirmed=True,
    )
    assert res_raw.status == "ESTIMATED"
    assert res_sc.status == "ESTIMATED"
    assert res_sc.estimated_target_mean == pytest.approx(res_raw.estimated_target_mean, abs=1e-6)
    assert res_sc.estimated_baseline_mean == pytest.approx(res_raw.estimated_baseline_mean, abs=1e-6)
    assert res_sc.estimated_effect == pytest.approx(res_raw.estimated_effect, abs=1e-6)


def test_empty_adjustment_set_default_baseline_gapped_index_and_constant_z() -> None:
    """Cover empty adjustment set, default baseline mean, gapped integer index, and constant Z."""
    rng = np.random.default_rng(202)
    n = 150
    v = rng.normal(0.0, 1.0, size=n)
    x = 2.0 + 0.5 * v + rng.normal(0.0, 1.0, size=n)
    y = 0.5 + 1.5 * x + rng.normal(0.0, 0.2, size=n)
    df_unconf = pd.DataFrame({"V": v, "X": x, "Y": y})
    edges_unconf = (
        DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
        DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
    )
    rep_u, scm_u = _build_pipeline_inputs(df_unconf, edges_unconf)
    id_u = InterventionIdentifier().identify(
        scm_u, rep_u, "X", "Y", candidate_adjustment_set=()
    )
    assert id_u.status == "IDENTIFIED"
    assert id_u.adjustment_set == ()

    est = CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=20, block_size=20))
    res_u = est.estimate(
        df_unconf,
        id_u,
        scm_u,
        target_value=3.0,
        baseline_value=None,
        single_regime_confirmed=True,
    )
    assert res_u.status == "ESTIMATED"
    assert res_u.adjustment_set == ()
    assert res_u.baseline_value == pytest.approx(float(df_unconf["X"].mean()), abs=1e-12)
    assert res_u.estimated_effect == pytest.approx(
        res_u.estimated_target_mean - res_u.estimated_baseline_mean, abs=1e-12
    )
    assert res_u.estimated_effect == pytest.approx(
        1.5 * (3.0 - float(df_unconf["X"].mean())), abs=0.15
    )

    # Marginal support gate still applies when adjustment_set == ()
    res_u_oob = est.estimate(
        df_unconf,
        id_u,
        scm_u,
        target_value=float(df_unconf["X"].max() + 1.0),
        single_regime_confirmed=True,
    )
    assert res_u_oob.status == "UNSUPPORTED"
    assert res_u_oob.estimated_effect is None

    # Gapped integer index with temporal_continuity_confirmed=True must not use moving-block bootstrap
    df_gap, edges_gap = _make_confounded_continuous_df(n_rows=150, seed=55)
    gapped_idx = np.arange(150, dtype=np.int64)
    gapped_idx[25:] += 2
    df_gap.index = pd.Index(gapped_idx, name="timestamp")
    rep_g, scm_g = _build_pipeline_inputs(df_gap, edges_gap)
    id_g = InterventionIdentifier().identify(scm_g, rep_g, "X", "Y")
    res_g = est.estimate(
        df_gap,
        id_g,
        scm_g,
        target_value=0.5,
        single_regime_confirmed=True,
        temporal_continuity_confirmed=True,
    )
    assert res_g.status == "ESTIMATED"
    assert res_g.bootstrap_method == "iid_bootstrap_uncalibrated_under_temporal_dependence"

    # Constant adjustment variable C -> INSUFFICIENT_DATA
    df_cz, edges_cz = _make_confounded_continuous_df(n_rows=100, seed=66)
    df_cz["C"] = 3.5
    rep_cz, scm_cz = _build_pipeline_inputs(df_cz, edges_cz)
    id_cz = InterventionIdentifier().identify(scm_cz, rep_cz, "X", "Y")
    res_cz = est.estimate(df_cz, id_cz, scm_cz, target_value=0.5, single_regime_confirmed=True)
    assert res_cz.status == "INSUFFICIENT_DATA"
    assert res_cz.estimated_effect is None
    assert res_cz.ci_lower is None and res_cz.ci_upper is None
