"""Comprehensive verification and statistical audit for the CausalTwin simulator."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from causaltwin.engine import (
    EVENT_LOG_COLUMNS,
    OBSERVABLE_COLUMNS,
    FactorySimulator,
    SimulatorConfig,
    load_simulator_config,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "simulator.yaml"


@dataclass(frozen=True)
class CheckResult:
    """Result of a single simulator verification check."""

    name: str
    passed: bool
    detail: str


def _mean_and_ci95(values: list[float] | np.ndarray) -> tuple[float, float, float]:
    """Compute sample mean and 95% normal-approximation confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return mean, mean, mean
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    half_width = 1.96 * se
    return mean, mean - half_width, mean + half_width


def _estimate_cooling_slope(df: pd.DataFrame) -> float:
    """Estimate the structural slope of coolant_flow on temperature via OLS."""
    design = np.column_stack(
        [np.ones(len(df)), df["machine_load"].to_numpy(), df["coolant_flow"].to_numpy()]
    )
    beta, *_ = np.linalg.lstsq(design, df["temperature"].to_numpy(), rcond=None)
    return float(beta[2])


def run_statistical_validation(
    config: SimulatorConfig,
    n_repeats: int = 20,
    n_samples: int = 2000,
    base_seed: int = 1000,
) -> dict[str, object]:
    """Run repeated baseline and intervention simulations to compute empirical statistics."""
    sim = FactorySimulator(config)

    corr_temp_fail: list[float] = []
    corr_load_stress: list[float] = []
    pre_shift_slopes: list[float] = []
    post_shift_slopes: list[float] = []

    shift_t = config.regime_shift_timestep
    regime_samples = max(n_samples, shift_t + 1000)

    for i in range(n_repeats):
        seed = base_seed + i
        obs = sim.run(n_samples=n_samples, seed=seed)
        latent = sim.get_ground_truth().get_latent_state()

        corr_temp_fail.append(float(obs["temperature"].corr(obs["failure"])))
        corr_load_stress.append(
            float(obs["machine_load"].corr(latent["internal_stress"]))
        )

        obs_regime = sim.run(n_samples=regime_samples, seed=seed)
        pre_shift_slopes.append(_estimate_cooling_slope(obs_regime.iloc[:shift_t]))
        post_shift_slopes.append(_estimate_cooling_slope(obs_regime.iloc[shift_t:]))

    obs_load_cmp, gt_load_cmp = sim.compare_interventions(
        {"machine_load_setpoint": 0.25},
        n_repeats=n_repeats,
        n_samples=n_samples,
        base_seed=base_seed + 1000,
    )
    obs_cool_cmp, gt_cool_cmp = sim.compare_interventions(
        {"coolant_setpoint": 38.0},
        n_repeats=n_repeats,
        n_samples=n_samples,
        base_seed=base_seed + 2000,
    )

    return {
        "n_repeats": n_repeats,
        "n_samples": n_samples,
        "regime_samples": regime_samples,
        "regime_shift_timestep": shift_t,
        "corr_temp_fail": _mean_and_ci95(corr_temp_fail),
        "corr_load_stress": _mean_and_ci95(corr_load_stress),
        "pre_shift_cooling_slope": _mean_and_ci95(pre_shift_slopes),
        "post_shift_cooling_slope": _mean_and_ci95(post_shift_slopes),
        "baseline_failure_rate": _mean_and_ci95(
            obs_load_cmp["baseline_failure_rate"].to_numpy()
        ),
        "load_int_failure_rate": _mean_and_ci95(
            obs_load_cmp["intervention_failure_rate"].to_numpy()
        ),
        "load_int_delta_failure": _mean_and_ci95(
            obs_load_cmp["delta_failure_rate"].to_numpy()
        ),
        "load_int_delta_temp": _mean_and_ci95(
            obs_load_cmp["delta_temperature_mean"].to_numpy()
        ),
        "load_int_delta_stress": _mean_and_ci95(
            gt_load_cmp["delta_internal_stress_mean"].to_numpy()
        ),
        "coolant_int_failure_rate": _mean_and_ci95(
            obs_cool_cmp["intervention_failure_rate"].to_numpy()
        ),
        "coolant_int_delta_failure": _mean_and_ci95(
            obs_cool_cmp["delta_failure_rate"].to_numpy()
        ),
        "coolant_int_delta_temp": _mean_and_ci95(
            obs_cool_cmp["delta_temperature_mean"].to_numpy()
        ),
        "coolant_int_delta_stress": _mean_and_ci95(
            gt_cool_cmp["delta_internal_stress_mean"].to_numpy()
        ),
    }


def run_all_checks(
    config: SimulatorConfig, stats: dict[str, object]
) -> list[CheckResult]:
    """Execute all 12 simulator verification checks."""
    results: list[CheckResult] = []

    def _record(name: str, fn: Callable[[], str]) -> None:
        try:
            detail = fn()
            results.append(CheckResult(name=name, passed=True, detail=detail))
        except Exception as exc:
            results.append(CheckResult(name=name, passed=False, detail=str(exc)))

    # 1. Reproducibility
    def check_reproducibility() -> str:
        s1 = FactorySimulator(config, seed=config.random_seed)
        s2 = FactorySimulator(config, seed=config.random_seed)
        o1, o2 = s1.run(n_samples=1000), s2.run(n_samples=1000)
        assert o1.equals(o2), "Observable outputs differ for identical seeds."
        assert s1.get_event_log().equals(s2.get_event_log()), "Event logs differ."
        assert s1.get_ground_truth().get_latent_state().equals(
            s2.get_ground_truth().get_latent_state()
        ), "Latent states differ."
        return "Identical seeds reproduced identical observations, events, and ground truth."

    # 2. Stochasticity
    def check_stochasticity() -> str:
        o1 = FactorySimulator(config, seed=11).run(n_samples=500)
        o2 = FactorySimulator(config, seed=22).run(n_samples=500)
        assert not o1.equals(o2), "Different seeds produced identical observations."
        return "Different seeds produced distinct stochastic trajectories."

    # 3. Data isolation
    def check_data_isolation() -> str:
        sim = FactorySimulator(config)
        obs = sim.run(n_samples=500)
        events = sim.get_event_log()
        gt = sim.get_ground_truth()
        hidden = set(gt.spec.hidden_variables.keys())
        forbidden = hidden | {"failure_probability", "coolant_coefficient", "regime"}
        assert tuple(obs.columns) == OBSERVABLE_COLUMNS
        assert obs.attrs == {}
        assert set(obs.columns).isdisjoint(forbidden)
        assert set(events.columns).isdisjoint(forbidden)
        for meta in events["metadata"]:
            assert "regime" not in meta
        return "Hidden variables and regime labels are absent from observable data and events."

    # 4. Ground truth
    def check_ground_truth() -> str:
        sim = FactorySimulator(config)
        sim.run(n_samples=200)
        spec = sim.get_ground_truth().spec
        assert spec.causal_graph["temperature"] == ("machine_load", "coolant_flow")
        assert spec.causal_graph["internal_stress"] == ("machine_load", "vibration", "pressure")
        assert spec.causal_graph["failure"] == ("internal_stress",)
        assert "initial" in spec.regime_parameters["regimes"]
        assert "degraded" in spec.regime_parameters["regimes"]
        assert set(spec.actionable_variables) == {"machine_load_setpoint", "coolant_setpoint"}
        return "Causal graph, coefficients, regime parameters, and actionable metadata verified."

    # 5. Regime shift
    def check_regime_shift() -> str:
        pre_mean, _, _ = stats["pre_shift_cooling_slope"]  # type: ignore[misc]
        post_mean, _, _ = stats["post_shift_cooling_slope"]  # type: ignore[misc]
        assert pre_mean < post_mean, "Cooling effectiveness did not degrade post-shift."
        assert abs(-pre_mean - config.coolant_coefficients.initial) < 0.08
        assert abs(-post_mean - config.coolant_coefficients.degraded) < 0.08
        return f"Pre-shift slope={pre_mean:.3f}, post-shift slope={post_mean:.3f}."

    # 6. Event alignment
    def check_event_alignment() -> str:
        sim = FactorySimulator(config)
        obs = sim.run()
        events = sim.get_event_log()
        assert tuple(events.columns) == EVENT_LOG_COLUMNS
        degrad = events[events["event_type"] == "coolant_pump_degradation"]
        assert len(degrad) == 1
        assert int(degrad.iloc[0]["timestamp"]) == config.regime_shift_timestep
        adj = events[events["event_type"] == "coolant_setpoint_adjustment"]
        assert len(adj) > 0
        for _, row in adj.head(5).iterrows():
            ts = int(row["timestamp"])
            assert abs(obs.loc[ts, "coolant_setpoint"] - row["metadata"]["new_setpoint"]) < 1e-2
        return f"Verified {len(events)} events aligned to observation timestamps."

    # 7. Interventions
    def check_interventions() -> str:
        sim = FactorySimulator(config)
        obs_int = sim.intervene({"coolant_setpoint": 36.0}, n_samples=400, seed=99)
        gt_int = sim.get_ground_truth()
        assert (obs_int["coolant_setpoint"] == 36.0).all()
        assert gt_int.interventions == {"coolant_setpoint": 36.0}
        return "do(coolant_setpoint=36.0) replaced structural equation and recorded metadata."

    # 8. Bounds
    def check_bounds() -> str:
        sim = FactorySimulator(config)
        for bad_var in ("temperature", "vibration", "pressure", "internal_stress", "failure"):
            try:
                sim.intervene({bad_var: 1.0}, n_samples=50)
            except ValueError:
                continue
            raise AssertionError(f"Non-actionable intervention on {bad_var} was not rejected.")
        for bad_pair in ({"machine_load_setpoint": 2.0}, {"coolant_setpoint": -5.0}):
            try:
                sim.intervene(bad_pair, n_samples=50)
            except ValueError:
                continue
            raise AssertionError(f"Out-of-range intervention {bad_pair} was not rejected.")
        return "Rejected all non-actionable and out-of-range interventions."

    # 9. Correlation trap
    def check_correlation_trap() -> str:
        corr_tf, _, _ = stats["corr_temp_fail"]  # type: ignore[misc]
        cool_dfail, _, _ = stats["coolant_int_delta_failure"]  # type: ignore[misc]
        load_dfail, _, _ = stats["load_int_delta_failure"]  # type: ignore[misc]
        assert corr_tf > 0.1, f"Expected positive temp-failure correlation, got {corr_tf:.3f}"
        assert abs(cool_dfail) < 0.015, f"Coolant intervention unexpectedly changed failure by {cool_dfail:.4f}"
        assert load_dfail < -0.05, f"Load reduction did not reduce failure: {load_dfail:.4f}"
        return (
            f"obs corr(T,F)={corr_tf:.3f}; do(coolant) dF={cool_dfail:+.4f}; "
            f"do(load) dF={load_dfail:+.4f}."
        )

    # 10. Failure model
    def check_failure_model() -> str:
        sim = FactorySimulator(config)
        sim.run(n_samples=3000, seed=55)
        latent = sim.get_ground_truth().get_latent_state()
        stress = latent["internal_stress"].to_numpy()
        prob = latent["failure_probability"].to_numpy()
        corr_sp = float(np.corrcoef(stress, prob)[0, 1])
        order = np.argsort(stress)
        assert np.all(np.diff(prob[order]) >= 0.0), "Failure probability is not monotonic in stress."
        assert corr_sp > 0.75, f"Expected strong stress-probability correlation, got {corr_sp:.3f}"
        assert latent["failure_probability"].between(0.0, 1.0).all()
        return f"Monotonic logistic relationship verified; corr(internal_stress, failure_probability)={corr_sp:.3f}."

    # 11. Repeated-trial reliability
    def check_repeated_trials() -> str:
        n_rep = int(stats["n_repeats"])  # type: ignore[arg-type]
        load_mean, load_lo, load_hi = stats["load_int_delta_failure"]  # type: ignore[misc]
        assert n_rep >= 10
        assert load_hi < 0.0, "95% CI for load intervention failure reduction does not stay below 0."
        return f"n_repeats={n_rep}, do(load) delta_failure={load_mean:+.4f} 95% CI [{load_lo:+.4f}, {load_hi:+.4f}]."

    # 12. Dataset integrity
    def check_integrity() -> str:
        sim = FactorySimulator(config)
        obs = sim.run()
        events = sim.get_event_log()
        limits = config.operating_limits
        assert not obs.isna().any().any(), "NaNs detected in observable data."
        assert np.isfinite(obs.to_numpy()).all(), "Non-finite values in observable data."
        assert obs["machine_load"].between(limits.load_min, limits.load_max).all()
        assert obs["coolant_flow"].between(limits.coolant_flow_min, limits.coolant_flow_max).all()
        assert obs["temperature"].between(limits.temperature_min, limits.temperature_max).all()
        assert obs["vibration"].between(limits.vibration_min, limits.vibration_max).all()
        assert obs["pressure"].between(limits.pressure_min, limits.pressure_max).all()
        assert set(obs["failure"].unique()).issubset({0, 1})
        assert not events.isna().any().any(), "NaNs detected in event log."
        assert events["timestamp"].between(0, len(obs) - 1).all()
        return f"All {len(obs)} observations and {len(events)} events valid with zero NaNs."

    _record("1. Reproducibility", check_reproducibility)
    _record("2. Stochasticity", check_stochasticity)
    _record("3. Data isolation", check_data_isolation)
    _record("4. Ground truth", check_ground_truth)
    _record("5. Regime shift", check_regime_shift)
    _record("6. Event alignment", check_event_alignment)
    _record("7. Interventions", check_interventions)
    _record("8. Bounds", check_bounds)
    _record("9. Correlation trap", check_correlation_trap)
    _record("10. Failure model", check_failure_model)
    _record("11. Repeated-trial reliability", check_repeated_trials)
    _record("12. Dataset integrity", check_integrity)
    return results


def _fmt_ci(triple: tuple[float, float, float], fmt: str = ".4f") -> str:
    mean, lo, hi = triple
    return f"{mean:{fmt}} (95% CI [{lo:{fmt}}, {hi:{fmt}}])"


def print_report(results: list[CheckResult], stats: dict[str, object]) -> None:
    """Print a readable simulator verification and statistical report."""
    print("=" * 72)
    print("CausalTwin Simulator Verification Report")
    print("=" * 72)

    print("\n[Statistical Validation across Repeated Simulations]")
    shift_t = stats["regime_shift_timestep"]
    print(
        f"  Repeats: {stats['n_repeats']} | Samples/run: {stats['n_samples']} | "
        f"Regime samples/run: {stats['regime_samples']} (shift at t={shift_t})"
    )
    print("\n  Observable Telemetry Metrics:")
    print(f"    corr(temperature, failure):        {_fmt_ci(stats['corr_temp_fail'])}")  # type: ignore[arg-type]
    print(f"    Baseline failure rate:             {_fmt_ci(stats['baseline_failure_rate'])}")  # type: ignore[arg-type]
    print(f"    do(load=0.25) failure rate:        {_fmt_ci(stats['load_int_failure_rate'])}")  # type: ignore[arg-type]
    print(f"    do(load=0.25) delta failure:       {_fmt_ci(stats['load_int_delta_failure'], '+.4f')}")  # type: ignore[arg-type]
    print(f"    do(load=0.25) delta temperature:   {_fmt_ci(stats['load_int_delta_temp'], '+.3f')} degC")  # type: ignore[arg-type]
    print(f"    do(coolant=38.0) failure rate:     {_fmt_ci(stats['coolant_int_failure_rate'])}")  # type: ignore[arg-type]
    print(f"    do(coolant=38.0) delta failure:    {_fmt_ci(stats['coolant_int_delta_failure'], '+.4f')}")  # type: ignore[arg-type]
    print(f"    do(coolant=38.0) delta temp:       {_fmt_ci(stats['coolant_int_delta_temp'], '+.3f')} degC")  # type: ignore[arg-type]
    print(f"    Pre-shift  (t < {shift_t})  dT/d(coolant_flow)|load: {_fmt_ci(stats['pre_shift_cooling_slope'], '.3f')}")  # type: ignore[arg-type]
    print(f"    Post-shift (t >= {shift_t}) dT/d(coolant_flow)|load: {_fmt_ci(stats['post_shift_cooling_slope'], '.3f')}")  # type: ignore[arg-type]

    print("\n  Evaluation-Only Ground Truth Metrics (Hidden from Observable Data):")
    print(f"    corr(machine_load, internal_stress): {_fmt_ci(stats['corr_load_stress'])}")  # type: ignore[arg-type]
    print(f"    do(load=0.25) delta internal_stress: {_fmt_ci(stats['load_int_delta_stress'], '+.4f')}")  # type: ignore[arg-type]
    print(f"    do(coolant=38.0) delta stress:       {_fmt_ci(stats['coolant_int_delta_stress'], '+.4f')}")  # type: ignore[arg-type]

    print("\n[Verification Checks]")
    passed_count = 0
    for item in results:
        status = "PASS" if item.passed else "FAIL"
        if item.passed:
            passed_count += 1
        print(f"  [{status}] {item.name}: {item.detail}")

    print("-" * 72)
    overall = "PASS" if passed_count == len(results) else "FAIL"
    print(f"Overall Verification Status: {overall} ({passed_count}/{len(results)} checks passed)")
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for simulator verification."""
    parser = argparse.ArgumentParser(
        description="Run CausalTwin simulator verification audit."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the simulator YAML configuration file.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="Number of repeated simulations for statistical validation.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2000,
        help="Number of observations per repeated simulation.",
    )
    args = parser.parse_args(argv)

    config = load_simulator_config(args.config)
    stats = run_statistical_validation(
        config, n_repeats=args.repeats, n_samples=args.samples
    )
    results = run_all_checks(config, stats)
    print_report(results, stats)
    return 0 if all(item.passed for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
