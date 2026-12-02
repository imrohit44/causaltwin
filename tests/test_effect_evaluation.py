"""Fast deterministic unit tests for offline causal-effect evaluation."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causaltwin.discovery import DISCOVERY_COLUMNS, DiscoveryConfig
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.engine import FactorySimulator, load_simulator_config
from causaltwin.evaluation import (
    InterventionEvalSpec,
    evaluate_single_intervention,
    run_effect_evaluation,
    write_effect_evaluation_json,
)
from causaltwin.scm import (
    CausalEffectEstimator,
    EffectEstimatorConfig,
    InterventionIdentifier,
    SCMBuilder,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "simulator.yaml"


def _make_discovery_report(
    df: pd.DataFrame,
    edges: tuple[DiscoveredEdge, ...],
    *,
    regime_label: str = "pre_shift",
) -> DiscoveryReport:
    return DiscoveryReport(
        status="SUCCESS",
        algorithm="fci",
        ci_test="kci",
        alpha=0.05,
        n_rows_input=len(df),
        n_rows_used=len(df),
        variables=DISCOVERY_COLUMNS,
        edges=edges,
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label=regime_label,
        enforce_setpoint_tiers=False,
        assumptions=("test",),
        limitations=("test",),
    )


def test_successful_estimate_and_estimator_abstention_vs_oracle() -> None:
    """Compare a successful estimate and an out-of-support abstention against the oracle."""
    base_cfg = load_simulator_config(CONFIG_PATH)
    cfg = replace(base_cfg, n_observations=500, regime_shift_timestep=500)
    obs_df = FactorySimulator(cfg, seed=11).run()

    edges_load = (
        DiscoveredEdge("machine_load_setpoint", "machine_load", "TAIL", "ARROW", "machine_load_setpoint --> machine_load"),
        DiscoveredEdge("machine_load", "temperature", "TAIL", "ARROW", "machine_load --> temperature"),
        # Independent visibility witness for machine_load_setpoint --> machine_load
        DiscoveredEdge("coolant_flow", "machine_load_setpoint", "CIRCLE", "ARROW", "coolant_flow o-> machine_load_setpoint"),
    )
    report_load = _make_discovery_report(obs_df, edges_load, regime_label="pre_shift")
    scm_load = SCMBuilder().fit(obs_df, report_load)
    identifier = InterventionIdentifier()
    estimator = CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=30, block_size=20))

    # 1. Successful estimate: machine_load_setpoint = 0.25 -> temperature
    from causaltwin.evaluation.effect_evaluation import _compute_paired_oracle_contrast_df

    obs_load_mean = float(obs_df["machine_load_setpoint"].mean())
    ora_load_df = _compute_paired_oracle_contrast_df(
        cfg,
        regime_label="pre_shift",
        treatment="machine_load_setpoint",
        target_value=0.25,
        baseline_value=obs_load_mean,
        n_samples=500,
        n_repeats=5,
        base_seed=99,
    )
    res_ok = evaluate_single_intervention(
        obs_df,
        regime_label="pre_shift",
        discovery_report=report_load,
        scm=scm_load,
        spec=InterventionEvalSpec("machine_load_setpoint", 0.25, "temperature"),
        oracle_obs_df=ora_load_df,
        identifier=identifier,
        estimator=estimator,
    )
    assert res_ok["pipeline_outcome"] == "ESTIMATED"
    assert res_ok["identification_status"] == "IDENTIFIED"
    assert res_ok["estimation_status"] == "ESTIMATED"
    assert res_ok["estimated_effect"] is not None
    assert res_ok["absolute_estimation_error"] == pytest.approx(
        abs(res_ok["estimated_effect"] - res_ok["oracle_effect"]), abs=1e-12
    )
    assert res_ok["ci_lower"] is not None and res_ok["ci_upper"] is not None
    assert isinstance(res_ok["ci_contains_oracle"], bool)
    assert res_ok["sample_count"] == 500
    assert res_ok["bootstrap_method"] == "moving_block_bootstrap"
    assert res_ok["estimand_alignment"] == "ALIGNED_DO_CONTRAST"

    # 2. Estimator abstention: coolant_setpoint = 38.0 is above observed [10, 35]
    edges_cool = (
        DiscoveredEdge("coolant_setpoint", "coolant_flow", "TAIL", "ARROW", "coolant_setpoint --> coolant_flow"),
        DiscoveredEdge("coolant_flow", "temperature", "TAIL", "ARROW", "coolant_flow --> temperature"),
        DiscoveredEdge("machine_load_setpoint", "coolant_setpoint", "CIRCLE", "ARROW", "machine_load_setpoint o-> coolant_setpoint"),
    )
    report_cool = _make_discovery_report(obs_df, edges_cool, regime_label="pre_shift")
    scm_cool = SCMBuilder().fit(obs_df, report_cool)
    ora_cool_df = _compute_paired_oracle_contrast_df(
        cfg,
        regime_label="pre_shift",
        treatment="coolant_setpoint",
        target_value=38.0,
        baseline_value=float(obs_df["coolant_setpoint"].mean()),
        n_samples=500,
        n_repeats=3,
        base_seed=199,
    )
    res_est_abs = evaluate_single_intervention(
        obs_df,
        regime_label="pre_shift",
        discovery_report=report_cool,
        scm=scm_cool,
        spec=InterventionEvalSpec("coolant_setpoint", 38.0, "temperature"),
        oracle_obs_df=ora_cool_df,
        identifier=identifier,
        estimator=estimator,
    )
    assert res_est_abs["pipeline_outcome"] == "ESTIMATOR_ABSTENTION"
    assert res_est_abs["identification_status"] == "IDENTIFIED"
    assert res_est_abs["estimation_status"] == "UNSUPPORTED"
    assert res_est_abs["estimated_effect"] is None
    assert res_est_abs["absolute_estimation_error"] is None
    assert res_est_abs["ci_contains_oracle"] is None
    assert len(res_est_abs["abstention_reason"]) > 0


def test_identification_abstention_is_preserved() -> None:
    """Non-amenable PAG must record IDENTIFICATION_ABSTENTION with no numeric effect."""
    base_cfg = load_simulator_config(CONFIG_PATH)
    cfg = replace(base_cfg, n_observations=120, regime_shift_timestep=120)
    obs_df = FactorySimulator(cfg, seed=21).run()

    # Invisible/ambiguous edge: machine_load_setpoint o-> machine_load
    edges = (
        DiscoveredEdge("machine_load_setpoint", "machine_load", "CIRCLE", "ARROW", "machine_load_setpoint o-> machine_load"),
        DiscoveredEdge("machine_load", "temperature", "TAIL", "ARROW", "machine_load --> temperature"),
    )
    report = _make_discovery_report(obs_df, edges)
    scm = SCMBuilder().fit(obs_df, report)
    ora_df, _ = FactorySimulator(cfg, seed=77).compare_interventions(
        {"machine_load_setpoint": 0.25}, n_repeats=2, n_samples=120, base_seed=77
    )

    res = evaluate_single_intervention(
        obs_df,
        regime_label="pre_shift",
        discovery_report=report,
        scm=scm,
        spec=InterventionEvalSpec("machine_load_setpoint", 0.25, "temperature"),
        oracle_obs_df=ora_df,
        identifier=InterventionIdentifier(),
        estimator=CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=0)),
    )
    assert res["pipeline_outcome"] == "IDENTIFICATION_ABSTENTION"
    assert res["identification_status"] == "UNSUPPORTED"
    assert res["estimated_effect"] is None
    assert res["ci_lower"] is None and res["ci_upper"] is None
    assert len(res["abstention_reason"]) > 0


def test_regime_separation_oracle_isolation_and_atomic_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pre/post regime isolation, zero oracle leakage, and atomic strict JSON."""
    base_cfg = load_simulator_config(CONFIG_PATH)
    cfg = replace(base_cfg, n_observations=240, regime_shift_timestep=120)

    seen_discovery_frames: list[pd.DataFrame] = []
    from causaltwin.discovery import CausalDiscoveryEngine

    orig_discover = CausalDiscoveryEngine.discover

    def _spy_discover(self: CausalDiscoveryEngine, data: pd.DataFrame, **kwargs: object) -> DiscoveryReport:
        seen_discovery_frames.append(data)
        assert "internal_stress" not in data.columns
        assert "delta_temperature_mean" not in data.columns
        return orig_discover(self, data, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(CausalDiscoveryEngine, "discover", _spy_discover)

    payload = run_effect_evaluation(
        cfg,
        specs=(
            InterventionEvalSpec("machine_load_setpoint", 0.25, "temperature"),
            InterventionEvalSpec("coolant_setpoint", 38.0, "failure"),
        ),
        discovery_config=DiscoveryConfig(algorithm="fci", ci_test="kci", max_samples=40, seed=5),
        estimator_config=EffectEstimatorConfig(n_bootstrap=10, block_size=20),
        regimes=("pre_shift", "post_shift"),
        oracle_repeats=2,
        obs_seed=15,
        oracle_base_seed=500,
    )

    # Pre/post windows were strictly separated (120 rows each, never combined 240)
    assert len(seen_discovery_frames) == 2
    assert [len(df) for df in seen_discovery_frames] == [120, 120]
    assert list(seen_discovery_frames[0].index) == list(range(0, 120))
    assert list(seen_discovery_frames[1].index) == list(range(120, 240))
    assert payload["regime_summaries"]["pre_shift"]["n_rows"] == 120
    assert payload["regime_summaries"]["post_shift"]["n_rows"] == 120
    assert payload["summary_counts"]["total_evaluations"] == 4

    out_file = tmp_path / "effect_eval.json"
    written = write_effect_evaluation_json(payload, out_file)
    assert written == out_file
    assert out_file.exists()
    # No leftover temporary files
    assert list(tmp_path.iterdir()) == [out_file]
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["summary_counts"]["total_evaluations"] == 4


def test_empty_and_unsupported_evaluation_inputs() -> None:
    """Reject empty specs, unknown regimes, invalid shift bounds, and unknown outcomes."""
    base_cfg = load_simulator_config(CONFIG_PATH)
    cfg = replace(base_cfg, n_observations=100, regime_shift_timestep=50)

    with pytest.raises(ValueError, match="Unsupported outcome"):
        InterventionEvalSpec("machine_load_setpoint", 0.25, "pressure")

    with pytest.raises(ValueError, match="specs must be non-empty"):
        run_effect_evaluation(cfg, specs=())

    with pytest.raises(ValueError, match="Unknown regime"):
        run_effect_evaluation(cfg, regimes=("unknown_regime",))  # type: ignore[arg-type]

    bad_cfg = replace(base_cfg, n_observations=50, regime_shift_timestep=50)
    with pytest.raises(ValueError, match="exceed regime_shift_timestep"):
        run_effect_evaluation(bad_cfg)


def test_binary_failure_estimated_aligned_and_mismatch_masking() -> None:
    """Aligned binary failure populates error/CI coverage; non-aligned masks them."""
    from causaltwin.evaluation.effect_evaluation import _compute_paired_oracle_contrast_df

    base_cfg = load_simulator_config(CONFIG_PATH)
    cfg = replace(base_cfg, n_observations=600, regime_shift_timestep=600)
    obs_df = FactorySimulator(cfg, seed=11).run()

    edges = (
        DiscoveredEdge("machine_load_setpoint", "machine_load", "TAIL", "ARROW", "machine_load_setpoint --> machine_load"),
        DiscoveredEdge("machine_load", "failure", "TAIL", "ARROW", "machine_load --> failure"),
        DiscoveredEdge("coolant_flow", "machine_load_setpoint", "CIRCLE", "ARROW", "coolant_flow o-> machine_load_setpoint"),
    )
    report = _make_discovery_report(obs_df, edges, regime_label="pre_shift")
    scm = SCMBuilder().fit(obs_df, report)
    ora_df = _compute_paired_oracle_contrast_df(
        cfg,
        regime_label="pre_shift",
        treatment="machine_load_setpoint",
        target_value=0.25,
        baseline_value=float(obs_df["machine_load_setpoint"].mean()),
        n_samples=600,
        n_repeats=3,
        base_seed=99,
    )

    res_aligned = evaluate_single_intervention(
        obs_df,
        regime_label="pre_shift",
        discovery_report=report,
        scm=scm,
        spec=InterventionEvalSpec("machine_load_setpoint", 0.25, "failure"),
        oracle_obs_df=ora_df,
        identifier=InterventionIdentifier(),
        estimator=CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=20, block_size=20)),
        estimand_alignment="ALIGNED_DO_CONTRAST",
    )
    assert res_aligned["pipeline_outcome"] == "ESTIMATED"
    assert res_aligned["estimand_alignment"] == "ALIGNED_DO_CONTRAST"
    assert res_aligned["estimated_effect"] is not None
    assert res_aligned["oracle_effect"] is not None
    assert res_aligned["absolute_estimation_error"] == pytest.approx(
        abs(res_aligned["estimated_effect"] - res_aligned["oracle_effect"]), abs=1e-12
    )
    assert isinstance(res_aligned["ci_contains_oracle"], bool)
    assert res_aligned["failure_event_count"] == int((obs_df["failure"] == 1).sum())
    json.dumps(res_aligned, allow_nan=False)

    res_mismatch = evaluate_single_intervention(
        obs_df,
        regime_label="pre_shift",
        discovery_report=report,
        scm=scm,
        spec=InterventionEvalSpec("machine_load_setpoint", 0.25, "failure"),
        oracle_obs_df=ora_df,
        identifier=InterventionIdentifier(),
        estimator=CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=20, block_size=20)),
        estimand_alignment="NONLINEAR_BASELINE_MISMATCH",
    )
    assert res_mismatch["pipeline_outcome"] == "ESTIMATED"
    assert res_mismatch["estimand_alignment"] == "NONLINEAR_BASELINE_MISMATCH"
    assert res_mismatch["estimated_effect"] is not None
    assert res_mismatch["oracle_effect"] is not None
    assert res_mismatch["absolute_estimation_error"] is None
    assert res_mismatch["ci_contains_oracle"] is None
    json.dumps(res_mismatch, allow_nan=False)


def test_single_regime_oracle_config_uses_correct_coolant_coefficient() -> None:
    """Verify pre_shift uses initial (0.85) and post_shift uses degraded (0.45) coefficient."""
    from causaltwin.evaluation.effect_evaluation import _single_regime_oracle_config

    base_cfg = load_simulator_config(CONFIG_PATH)
    pre_cfg = _single_regime_oracle_config(base_cfg, "pre_shift", 150)
    post_cfg = _single_regime_oracle_config(base_cfg, "post_shift", 150)

    pre_sim = FactorySimulator(pre_cfg, seed=7)
    pre_sim.run()
    pre_coeff = pre_sim.get_ground_truth().get_latent_state()["coolant_coefficient"].to_numpy()
    assert np.allclose(pre_coeff, base_cfg.coolant_coefficients.initial)

    post_sim = FactorySimulator(post_cfg, seed=7)
    post_sim.run()
    post_coeff = post_sim.get_ground_truth().get_latent_state()["coolant_coefficient"].to_numpy()
    assert np.allclose(post_coeff, base_cfg.coolant_coefficients.degraded)


def test_atomic_json_rejects_non_finite_without_clobbering(tmp_path: Path) -> None:
    """NaN/Inf payloads raise ValueError, preserve existing file, and leave no temp files."""
    out_file = tmp_path / "eval.json"
    out_file.write_text('{"sentinel": true}', encoding="utf-8")

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            write_effect_evaluation_json({"bad": bad_val}, out_file)

    assert json.loads(out_file.read_text(encoding="utf-8")) == {"sentinel": True}
    assert list(tmp_path.iterdir()) == [out_file]


def test_paired_oracle_contrast_semantics_seeds_and_regime_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify paired target-vs-mean-treatment oracle contrasts, paired seeds, and regime seed separation."""
    from causaltwin.evaluation.effect_evaluation import _compute_paired_oracle_contrast_df

    base_cfg = load_simulator_config(CONFIG_PATH)
    cfg = replace(base_cfg, n_observations=120, regime_shift_timestep=60)

    recorded_calls: list[tuple[dict[str, float], int | None, int | None]] = []
    orig_intervene = FactorySimulator.intervene

    def _spy_intervene(
        self: FactorySimulator,
        interventions: dict[str, float],
        n_samples: int | None = None,
        seed: int | None = None,
    ) -> pd.DataFrame:
        recorded_calls.append((dict(interventions), n_samples, seed))
        return orig_intervene(self, interventions, n_samples=n_samples, seed=seed)

    monkeypatch.setattr(FactorySimulator, "intervene", _spy_intervene)

    # Direct verification of paired target vs baseline do()-contrast for temperature and failure
    ora_df = _compute_paired_oracle_contrast_df(
        cfg,
        regime_label="pre_shift",
        treatment="machine_load_setpoint",
        target_value=0.25,
        baseline_value=0.60,
        n_samples=60,
        n_repeats=3,
        base_seed=700,
    )
    assert len(ora_df) == 3
    assert len(recorded_calls) == 6
    for idx in range(3):
        tgt_call = recorded_calls[2 * idx]
        base_call = recorded_calls[2 * idx + 1]
        assert tgt_call == ({"machine_load_setpoint": 0.25}, 60, 700 + idx)
        assert base_call == ({"machine_load_setpoint": 0.60}, 60, 700 + idx)

    # Recompute repeat 0 manually to verify exact delta_temperature_mean and delta_failure_rate
    t0 = FactorySimulator(replace(cfg, n_observations=60, regime_shift_timestep=60), seed=700).run(
        n_samples=60, interventions={"machine_load_setpoint": 0.25}, seed=700
    )
    b0 = FactorySimulator(replace(cfg, n_observations=60, regime_shift_timestep=60), seed=700).run(
        n_samples=60, interventions={"machine_load_setpoint": 0.60}, seed=700
    )
    assert ora_df.loc[0, "delta_temperature_mean"] == pytest.approx(
        float(t0["temperature"].mean() - b0["temperature"].mean()), abs=1e-12
    )
    assert ora_df.loc[0, "delta_failure_rate"] == pytest.approx(
        float(t0["failure"].mean() - b0["failure"].mean()), abs=1e-12
    )

    # Determinism: same inputs/seeds yield identical oracle DataFrame
    ora_df_2 = _compute_paired_oracle_contrast_df(
        cfg,
        regime_label="pre_shift",
        treatment="machine_load_setpoint",
        target_value=0.25,
        baseline_value=0.60,
        n_samples=60,
        n_repeats=3,
        base_seed=700,
    )
    pd.testing.assert_frame_equal(ora_df, ora_df_2)

    # Regime seed separation inside run_effect_evaluation
    recorded_calls.clear()
    payload = run_effect_evaluation(
        cfg,
        specs=(InterventionEvalSpec("machine_load_setpoint", 0.25, "temperature"),),
        discovery_config=DiscoveryConfig(algorithm="fci", ci_test="kci", max_samples=40, seed=5),
        estimator_config=EffectEstimatorConfig(n_bootstrap=0),
        regimes=("pre_shift", "post_shift"),
        oracle_repeats=2,
        obs_seed=15,
        oracle_base_seed=500,
    )
    # 2 regimes * 2 repeats * 2 (target + baseline) = 8 intervene calls
    assert len(recorded_calls) == 8
    pre_seeds = {c[2] for c in recorded_calls[:4]}
    post_seeds = {c[2] for c in recorded_calls[4:]}
    assert pre_seeds == {500, 501}
    assert post_seeds == {1500, 1501}
    assert pre_seeds.isdisjoint(post_seeds)
    json.dumps(payload, allow_nan=False)


def test_regime_summary_reports_distribution_and_relationship_change_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify regime_summaries reports distribution and relationship change counts without altering status."""
    from causaltwin.monitoring import (
        DistributionShiftFinding,
        RegimeMonitor,
        RegimeReport,
    )

    base_cfg = load_simulator_config(CONFIG_PATH)
    cfg = replace(base_cfg, n_observations=120, regime_shift_timestep=60)

    def _mock_assess(self: RegimeMonitor, reference: pd.DataFrame, current: pd.DataFrame) -> RegimeReport:
        return RegimeReport(
            status="CHANGE_DETECTED",
            n_reference_rows=len(reference),
            n_current_rows=len(current),
            monitored_columns=("coolant_setpoint", "coolant_flow"),
            skipped_columns=(),
            distribution_changes=(
                DistributionShiftFinding(
                    variable="coolant_setpoint",
                    shift_types=("distribution_shape",),
                    severity="MEDIUM",
                    effect_size=1.5,
                    evidence={"ks_statistic": 0.225},
                ),
                DistributionShiftFinding(
                    variable="coolant_flow",
                    shift_types=("distribution_shape",),
                    severity="MEDIUM",
                    effect_size=1.4,
                    evidence={"ks_statistic": 0.21},
                ),
            ),
            relationship_changes=(),
            affected_variables=("coolant_flow", "coolant_setpoint"),
        )

    monkeypatch.setattr(RegimeMonitor, "assess", _mock_assess)

    payload = run_effect_evaluation(
        cfg,
        specs=(InterventionEvalSpec("machine_load_setpoint", 0.25, "temperature"),),
        discovery_config=DiscoveryConfig(algorithm="fci", ci_test="kci", max_samples=40, seed=5),
        estimator_config=EffectEstimatorConfig(n_bootstrap=0),
        regimes=("pre_shift",),
        oracle_repeats=1,
        obs_seed=42,
        oracle_base_seed=500,
    )
    summary = payload["regime_summaries"]["pre_shift"]
    assert summary["within_window_regime_status"] == "CHANGE_DETECTED"
    assert summary["within_window_distribution_changes_count"] == 2
    assert summary["within_window_relationship_changes_count"] == 0
    json.dumps(payload, allow_nan=False)


def test_conditional_cooling_slope_diagnostic_reports_observational_intervals() -> None:
    from causaltwin.evaluation.effect_evaluation import (
        _compare_conditional_cooling_slopes,
    )

    config = load_simulator_config(CONFIG_PATH)
    observations = FactorySimulator(config, seed=42).run()
    report = _compare_conditional_cooling_slopes(
        observations.iloc[:5_000],
        observations.iloc[5_000:],
        block_length=100,
        n_bootstrap=100,
        seed=17,
    )

    assert report["status"] == "ESTIMATED"
    assert report["diagnostic"] == "conditional_observational_association"
    assert "do not establish causality" in report["interpretation"]
    assert report["block_length"] == 100
    assert report["replicate_count"] == 100
    assert report["successful_replicate_count"] >= 80
    assert report["pre_shift"]["coolant_flow_coefficient"] == pytest.approx(
        -0.8506, abs=0.005
    )
    assert report["post_shift"]["coolant_flow_coefficient"] == pytest.approx(
        -0.4500, abs=0.005
    )
    assert report["coefficient_difference"] == pytest.approx(0.4005, abs=0.01)
    for interval in (
        report["pre_shift"]["confidence_interval"],
        report["post_shift"]["confidence_interval"],
        report["coefficient_difference_interval"],
    ):
        assert interval is not None
        assert len(interval) == 2
        assert np.isfinite(interval).all()
        assert interval[0] <= interval[1]
    assert report["coefficient_difference_interval"][0] > 0.0


def test_cooling_slope_diagnostic_handles_nonfinite_and_insufficient_data() -> None:
    from causaltwin.evaluation.effect_evaluation import (
        _compare_conditional_cooling_slopes,
    )

    rng = np.random.default_rng(21)

    def _window(n_rows: int) -> pd.DataFrame:
        machine_load = rng.normal(0.6, 0.1, size=n_rows)
        coolant_flow = rng.normal(20.0, 3.0, size=n_rows)
        temperature = (
            45.0
            + 65.0 * machine_load
            - 0.85 * coolant_flow
            + rng.normal(0.0, 0.75, size=n_rows)
        )
        return pd.DataFrame(
            {
                "machine_load": machine_load,
                "coolant_flow": coolant_flow,
                "temperature": temperature,
            }
        )

    pre_shift = _window(120)
    post_shift = _window(120)
    pre_shift.loc[:9, "temperature"] = np.nan
    post_shift.loc[10:19, "coolant_flow"] = np.inf

    report = _compare_conditional_cooling_slopes(
        pre_shift,
        post_shift,
        block_length=10,
        n_bootstrap=20,
        seed=11,
    )
    assert report["status"] == "ESTIMATED"
    assert report["pre_shift"]["n_valid"] == 110
    assert report["post_shift"]["n_valid"] == 110

    insufficient = _compare_conditional_cooling_slopes(
        pre_shift.iloc[:20],
        post_shift.iloc[:20],
        block_length=10,
        n_bootstrap=20,
        min_observations=30,
    )
    assert insufficient["status"] == "INSUFFICIENT_DATA"
    assert insufficient["pre_shift"]["confidence_interval"] is None
    assert insufficient["coefficient_difference_interval"] is None


def test_cooling_slope_diagnostic_handles_unstable_designs_and_configs() -> None:
    from causaltwin.evaluation.effect_evaluation import (
        _compare_conditional_cooling_slopes,
    )

    n_rows = 100
    unstable = pd.DataFrame(
        {
            "machine_load": np.linspace(0.2, 0.8, n_rows),
            "coolant_flow": np.full(n_rows, 20.0),
            "temperature": np.linspace(50.0, 80.0, n_rows),
        }
    )
    report = _compare_conditional_cooling_slopes(
        unstable,
        unstable,
        block_length=10,
        n_bootstrap=20,
    )
    assert report["status"] == "UNSTABLE_REGRESSION"
    assert report["pre_shift"]["coolant_flow_coefficient"] is None
    assert report["coefficient_difference_interval"] is None

    load = np.full(n_rows, 0.5)
    coolant = np.full(n_rows, 20.0)
    load[90:] = np.linspace(0.2, 0.8, 10)
    coolant[90:] = np.linspace(10.0, 30.0, 10) + 2.0 * np.sin(np.arange(10))
    sparse_pre = pd.DataFrame(
        {
            "machine_load": load,
            "coolant_flow": coolant,
            "temperature": 45.0 + 65.0 * load - 0.85 * coolant,
        }
    )
    sparse_post = pd.DataFrame(
        {
            "machine_load": load,
            "coolant_flow": coolant,
            "temperature": 45.0 + 65.0 * load - 0.45 * coolant,
        }
    )
    unstable_bootstrap = _compare_conditional_cooling_slopes(
        sparse_pre,
        sparse_post,
        block_length=10,
        n_bootstrap=20,
        min_bootstrap_success_rate=1.0,
        seed=17,
    )
    assert unstable_bootstrap["status"] == "UNSTABLE_BOOTSTRAP"
    assert unstable_bootstrap["successful_replicate_count"] < 20
    assert unstable_bootstrap["coefficient_difference_interval"] is None

    for invalid_config in (
        {"block_length": 0},
        {"n_bootstrap": 10},
        {"confidence_level": 1.0},
        {"min_bootstrap_success_rate": 0.0},
    ):
        with pytest.raises(ValueError):
            _compare_conditional_cooling_slopes(
                unstable,
                unstable,
                **invalid_config,
            )
