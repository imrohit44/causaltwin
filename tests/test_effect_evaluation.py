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
    ora_sim = FactorySimulator(cfg, seed=99)
    ora_load_df, _ = ora_sim.compare_interventions(
        {"machine_load_setpoint": 0.25}, n_repeats=5, n_samples=500, base_seed=99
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
    assert res_ok["estimand_alignment"] == "APPROXIMATE_LINEAR_CONTRAST"

    # 2. Estimator abstention: coolant_setpoint = 38.0 is above observed [10, 35]
    edges_cool = (
        DiscoveredEdge("coolant_setpoint", "coolant_flow", "TAIL", "ARROW", "coolant_setpoint --> coolant_flow"),
        DiscoveredEdge("coolant_flow", "temperature", "TAIL", "ARROW", "coolant_flow --> temperature"),
        DiscoveredEdge("machine_load_setpoint", "coolant_setpoint", "CIRCLE", "ARROW", "machine_load_setpoint o-> coolant_setpoint"),
    )
    report_cool = _make_discovery_report(obs_df, edges_cool, regime_label="pre_shift")
    scm_cool = SCMBuilder().fit(obs_df, report_cool)
    ora_cool_df, _ = ora_sim.compare_interventions(
        {"coolant_setpoint": 38.0}, n_repeats=3, n_samples=500, base_seed=199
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


def test_binary_failure_estimated_masks_incomparable_error_and_ci() -> None:
    """ESTIMATED binary failure retains independent effects but nulls error and CI coverage."""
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
    ora_df, _ = FactorySimulator(cfg, seed=99).compare_interventions(
        {"machine_load_setpoint": 0.25}, n_repeats=3, n_samples=600, base_seed=99
    )

    res = evaluate_single_intervention(
        obs_df,
        regime_label="pre_shift",
        discovery_report=report,
        scm=scm,
        spec=InterventionEvalSpec("machine_load_setpoint", 0.25, "failure"),
        oracle_obs_df=ora_df,
        identifier=InterventionIdentifier(),
        estimator=CausalEffectEstimator(EffectEstimatorConfig(n_bootstrap=20, block_size=20)),
    )
    assert res["pipeline_outcome"] == "ESTIMATED"
    assert res["estimand_alignment"] == "NONLINEAR_BASELINE_MISMATCH"
    assert res["estimated_effect"] is not None
    assert res["oracle_effect"] is not None
    assert res["absolute_estimation_error"] is None
    assert res["ci_contains_oracle"] is None
    assert res["failure_event_count"] == int((obs_df["failure"] == 1).sum())
    json.dumps(res, allow_nan=False)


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
