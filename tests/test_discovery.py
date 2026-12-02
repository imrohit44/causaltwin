"""Deterministic unit and integration tests for CausalTwin causal discovery."""

from __future__ import annotations

import json
from pathlib import Path
import time
import tomllib

from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GraphNode import GraphNode
import numpy as np
import pandas as pd
import pytest

from causaltwin.discovery import (
    CONTINUOUS_DISCOVERY_COLUMNS,
    DISCOVERY_COLUMNS,
    CausalDiscoveryEngine,
    DiscoveryConfig,
    map_causal_learn_edge,
)

EXPECTED_DISCOVERY_EXPORTS = [
    "CONTINUOUS_DISCOVERY_COLUMNS",
    "DISCOVERY_COLUMNS",
    "CausalDiscoveryEngine",
    "DiscoveredEdge",
    "DiscoveryConfig",
    "DiscoveryReport",
    "EndpointMark",
    "format_edge_notation",
    "map_causal_learn_edge",
]


def _make_synthetic_telemetry(
    n_rows: int = 250,
    seed: int = 123,
    failure_rate_bias: float = 0.0,
) -> pd.DataFrame:
    """Create deterministic synthetic observable telemetry without FactorySimulator."""
    rng = np.random.default_rng(seed)
    load_sp = np.clip(rng.normal(0.60, 0.20, size=n_rows), 0.10, 1.00)
    load = np.clip(load_sp + rng.normal(0.0, 0.03, size=n_rows), 0.10, 1.00)
    coolant_sp = rng.uniform(10.0, 35.0, size=n_rows)
    coolant = np.clip(coolant_sp + rng.normal(0.0, 0.25, size=n_rows), 5.0, 40.0)
    temp = np.clip(
        45.0 + 65.0 * load - 0.85 * coolant + rng.normal(0.0, 0.75, size=n_rows),
        20.0,
        115.0,
    )
    vib = np.clip(0.60 + 5.50 * load + rng.normal(0.0, 0.12, size=n_rows), 0.1, 8.5)
    press = np.clip(35.0 + 110.0 * load + rng.normal(0.0, 0.50, size=n_rows), 10.0, 180.0)

    latent_stress = 2.5 * load + 0.55 * vib + (press / 100.0) + rng.normal(0.0, 0.25, size=n_rows)
    logits = -2.2 + 1.6 * (latent_stress - 4.8) + failure_rate_bias
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    failure = rng.binomial(1, probs, size=n_rows).astype(np.int64)

    return pd.DataFrame(
        {
            "machine_load_setpoint": load_sp,
            "machine_load": load,
            "coolant_setpoint": coolant_sp,
            "coolant_flow": coolant,
            "temperature": temp,
            "vibration": vib,
            "pressure": press,
            "failure": failure,
        },
        index=pd.Index(np.arange(n_rows, dtype=np.int64), name="timestamp"),
    )


def _install_pc_spy(
    monkeypatch: pytest.MonkeyPatch, matrices: list[np.ndarray]
) -> None:
    """Replace PC with a deterministic backend that records its input matrix."""
    import causaltwin.discovery.engine as engine_module

    class _Graph:
        @staticmethod
        def get_graph_edges() -> list[object]:
            return []

    class _PCResult:
        G = _Graph()

    def _fake_pc(matrix: np.ndarray, **kwargs: object) -> _PCResult:
        matrices.append(matrix.copy())
        return _PCResult()

    monkeypatch.setattr(engine_module, "pc", _fake_pc)


def test_package_exports_and_all_are_preserved() -> None:
    """Package-level config/model imports remain eager and public exports stay stable."""
    import causaltwin.discovery as discovery_package
    from causaltwin.discovery import (
        DiscoveredEdge as PackageDiscoveredEdge,
        DiscoveryConfig as PackageDiscoveryConfig,
        DiscoveryReport as PackageDiscoveryReport,
        EndpointMark as PackageEndpointMark,
        format_edge_notation as package_format_edge_notation,
    )
    from causaltwin.discovery.config import DiscoveryConfig as ConfigClass
    from causaltwin.discovery.models import (
        DiscoveredEdge as EdgeClass,
        DiscoveryReport as ReportClass,
        EndpointMark as EndpointType,
        format_edge_notation as format_edge,
    )

    assert PackageDiscoveryConfig is ConfigClass
    assert PackageDiscoveredEdge is EdgeClass
    assert PackageDiscoveryReport is ReportClass
    assert PackageEndpointMark is EndpointType
    assert package_format_edge_notation is format_edge
    assert discovery_package.__all__ == EXPECTED_DISCOVERY_EXPORTS

    with pytest.raises(AttributeError):
        getattr(discovery_package, "unknown_discovery_export")


def test_engine_backed_package_exports_resolve_to_engine_objects() -> None:
    """Lazy engine exports retain the same objects as their defining module."""
    from causaltwin.discovery import engine as engine_module

    assert CausalDiscoveryEngine is engine_module.CausalDiscoveryEngine
    assert CONTINUOUS_DISCOVERY_COLUMNS is engine_module.CONTINUOUS_DISCOVERY_COLUMNS
    assert DISCOVERY_COLUMNS is engine_module.DISCOVERY_COLUMNS
    assert map_causal_learn_edge is engine_module.map_causal_learn_edge


def test_config_defaults_and_validation() -> None:
    """Verify DiscoveryConfig defaults and strict validation."""
    cfg = DiscoveryConfig()
    assert cfg.algorithm == "fci"
    assert cfg.ci_test == "kci"
    assert cfg.alpha == 0.05
    assert cfg.max_samples == 400
    assert cfg.seed == 42
    assert cfg.enforce_setpoint_tiers is False
    assert cfg.min_failure_events == 15
    assert cfg.subsampling_strategy == "uniform_random"

    assert DiscoveryConfig(max_samples=500).max_samples == 500
    assert DiscoveryConfig(max_samples=1000).max_samples == 1000

    with pytest.raises(ValueError):
        DiscoveryConfig(algorithm="fci", ci_test="fisherz")
    with pytest.raises(ValueError):
        DiscoveryConfig(algorithm="pc", ci_test="kci")

    with pytest.raises(ValueError):
        DiscoveryConfig(algorithm="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DiscoveryConfig(ci_test="chisq")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DiscoveryConfig(subsampling_strategy="stride")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DiscoveryConfig(alpha=float("nan"))
    with pytest.raises(ValueError):
        DiscoveryConfig(alpha=1.0)
    with pytest.raises(ValueError):
        DiscoveryConfig(max_samples=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DiscoveryConfig(max_samples=5)
    with pytest.raises(ValueError):
        DiscoveryConfig(seed=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DiscoveryConfig(min_failure_events=0)
    with pytest.raises(ValueError):
        DiscoveryConfig(enforce_setpoint_tiers="yes")  # type: ignore[arg-type]


def test_input_validation_rejects_bad_schema_and_values() -> None:
    """Reject missing/unexpected columns, non-numeric, NaN/inf, and invalid failure values."""
    engine = CausalDiscoveryEngine()

    with pytest.raises(ValueError):
        engine.discover(_make_synthetic_telemetry(60).drop(columns=["temperature"]))

    df_extra = _make_synthetic_telemetry(60)
    df_extra["internal_stress"] = 1.0
    with pytest.raises(ValueError):
        engine.discover(df_extra)

    df_str = _make_synthetic_telemetry(60)
    df_str["pressure"] = df_str["pressure"].astype(str)
    with pytest.raises(ValueError):
        engine.discover(df_str)

    df_nan = _make_synthetic_telemetry(60)
    df_nan.loc[5, "temperature"] = np.nan
    with pytest.raises(ValueError):
        engine.discover(df_nan)

    df_inf = _make_synthetic_telemetry(60)
    df_inf.loc[8, "vibration"] = np.inf
    with pytest.raises(ValueError):
        engine.discover(df_inf)

    df_bad_fail = _make_synthetic_telemetry(60)
    df_bad_fail.loc[2, "failure"] = 2
    with pytest.raises(ValueError):
        engine.discover(df_bad_fail)


def test_insufficient_failure_events_returns_insufficient_data() -> None:
    """Insufficient positive or negative failure counts return INSUFFICIENT_DATA cleanly."""
    df_no_fail = _make_synthetic_telemetry(100)
    df_no_fail["failure"] = 0

    engine = CausalDiscoveryEngine(DiscoveryConfig(min_failure_events=15))
    report = engine.discover(df_no_fail, regime_label="low_load")

    assert report.status == "INSUFFICIENT_DATA"
    assert report.edges == ()
    assert report.regime_label == "low_load"
    assert report.reason is not None and "Insufficient failure class balance" in report.reason
    json.dumps(report.to_dict(), allow_nan=False)

    df_all_fail = _make_synthetic_telemetry(100)
    df_all_fail["failure"] = 1
    report_all = engine.discover(df_all_fail)
    assert report_all.status == "INSUFFICIENT_DATA"


def test_deterministic_subsampling_and_immutability() -> None:
    """Subsampling is deterministic for identical seeds, preserves indices, and does not mutate input."""
    df = _make_synthetic_telemetry(n_rows=150, seed=55)
    df_snap = df.copy(deep=True)

    engine_a = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=80, seed=99)
    )
    engine_b = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=80, seed=99)
    )

    rep_a = engine_a.discover(df, regime_label="pre_shift")
    rep_b = engine_b.discover(df, regime_label="pre_shift")

    assert rep_a == rep_b
    assert rep_a.n_rows_input == 150
    assert rep_a.n_rows_window == 150
    assert rep_a.window_start_row == 0
    assert rep_a.window_end_row == 150
    assert rep_a.n_rows_used == 80
    assert rep_a.subsampled is True
    assert rep_a.sampling_strategy == "uniform_random"
    assert any("coolant-setpoint plateau" in lim for lim in rep_a.limitations)
    pd.testing.assert_frame_equal(df, df_snap)


def test_discovery_uses_full_data_by_default_and_reports_window_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from causaltwin._fingerprints import compute_dataset_fingerprint

    df = _make_synthetic_telemetry(n_rows=60)
    original = df.copy(deep=True)
    matrices: list[np.ndarray] = []
    _install_pc_spy(monkeypatch, matrices)
    engine = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=100)
    )

    report = engine.discover(df)

    expected = df.loc[:, list(CONTINUOUS_DISCOVERY_COLUMNS)].to_numpy(
        dtype=np.float64
    )
    np.testing.assert_array_equal(matrices[0], expected)
    assert report.status == "SUCCESS"
    assert report.n_rows_input == len(df)
    assert report.n_rows_window == len(df)
    assert report.window_start_row == 0
    assert report.window_end_row == len(df)
    assert report.source_dataset_fingerprint == compute_dataset_fingerprint(df)
    assert "window_timestamp_start" not in report.to_dict()
    assert "window_timestamp_end" not in report.to_dict()
    pd.testing.assert_frame_equal(df, original)


def test_discovery_serializes_supplied_and_unavailable_boundary_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _make_synthetic_telemetry(n_rows=60)
    matrices: list[np.ndarray] = []
    _install_pc_spy(monkeypatch, matrices)
    engine = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=100)
    )

    unavailable_report = engine.discover(df, start_row=5, end_row=35)
    supplied_report = engine.discover(
        df,
        start_row=5,
        end_row=35,
        known_boundary_positions=(5, 15, 35),
    )

    assert unavailable_report.boundary_evidence.assessment_available is False
    assert unavailable_report.boundary_evidence.crosses_known_boundary is None
    assert unavailable_report.to_dict()["boundary_evidence"] == {
        "assessment_available": False,
        "crosses_known_boundary": None,
        "boundary_positions": [],
        "explanation": unavailable_report.boundary_evidence.explanation,
    }
    assert supplied_report.boundary_evidence.assessment_available is True
    assert supplied_report.boundary_evidence.crosses_known_boundary is True
    assert supplied_report.boundary_evidence.boundary_positions == (15,)
    assert "causal mechanism change" in supplied_report.to_dict()[
        "boundary_evidence"
    ]["explanation"]
    json.dumps(supplied_report.to_dict(), allow_nan=False)


def test_discovery_does_not_read_simulator_ground_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from causaltwin.engine.simulator import FactorySimulator

    def _unexpected_ground_truth_access(self) -> object:
        raise AssertionError("discovery must not access simulator ground truth")

    monkeypatch.setattr(FactorySimulator, "get_ground_truth", _unexpected_ground_truth_access)
    matrices: list[np.ndarray] = []
    _install_pc_spy(monkeypatch, matrices)
    engine = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=100)
    )

    report = engine.discover(
        _make_synthetic_telemetry(n_rows=60),
        known_boundary_positions=(30,),
    )

    assert report.boundary_evidence.crosses_known_boundary is True
    assert report.boundary_evidence.boundary_positions == (30,)


def test_discovery_uses_explicit_window_and_reports_selected_timestamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _make_synthetic_telemetry(n_rows=60)
    df.index = pd.date_range("2026-01-01", periods=len(df), freq="min", tz="UTC")
    original = df.copy(deep=True)
    matrices: list[np.ndarray] = []
    selected_frames: list[pd.DataFrame] = []
    _install_pc_spy(monkeypatch, matrices)
    engine = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=100)
    )
    original_subsample = engine._subsample

    def _record_subsample(data: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
        selected_frames.append(data.copy(deep=True))
        return original_subsample(data)

    monkeypatch.setattr(engine, "_subsample", _record_subsample)

    report = engine.discover(df, start_row=5, end_row=35)

    expected_window = df.iloc[5:35]
    np.testing.assert_array_equal(
        matrices[0],
        expected_window.loc[:, list(CONTINUOUS_DISCOVERY_COLUMNS)].to_numpy(
            dtype=np.float64
        ),
    )
    pd.testing.assert_frame_equal(selected_frames[0], expected_window)
    assert report.n_rows_input == len(df)
    assert report.n_rows_window == 30
    assert report.window_start_row == 5
    assert report.window_end_row == 35
    assert report.window_timestamp_start == df.index[5].isoformat()
    assert report.window_timestamp_end == df.index[34].isoformat()
    assert report.to_dict()["window_timestamp_start"] == df.index[5].isoformat()
    assert report.to_dict()["window_timestamp_end"] == df.index[34].isoformat()
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize(
    ("start_row", "end_row", "expected_start", "expected_end"),
    (
        (20, None, 20, 60),
        (None, 40, 0, 40),
    ),
)
def test_discovery_normalizes_partial_window_bounds(
    monkeypatch: pytest.MonkeyPatch,
    start_row: int | None,
    end_row: int | None,
    expected_start: int,
    expected_end: int,
) -> None:
    df = _make_synthetic_telemetry(n_rows=60)
    matrices: list[np.ndarray] = []
    _install_pc_spy(monkeypatch, matrices)
    engine = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=100)
    )

    report = engine.discover(df, start_row=start_row, end_row=end_row)

    expected_window = df.iloc[expected_start:expected_end]
    np.testing.assert_array_equal(
        matrices[0],
        expected_window.loc[:, list(CONTINUOUS_DISCOVERY_COLUMNS)].to_numpy(
            dtype=np.float64
        ),
    )
    assert report.n_rows_window == expected_end - expected_start
    assert report.window_start_row == expected_start
    assert report.window_end_row == expected_end


@pytest.mark.parametrize(
    ("start_row", "end_row", "message"),
    (
        (-1, None, "start_row must be non-negative"),
        (10, 10, "row window must be non-empty"),
        (61, None, "start_row must not exceed row_count"),
        (None, 61, "end_row must not exceed row_count"),
        (True, None, "start_row must be an integer"),
    ),
)
def test_discovery_rejects_invalid_windows(
    start_row: int | None,
    end_row: int | None,
    message: str,
) -> None:
    df = _make_synthetic_telemetry(n_rows=60)
    engine = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=100)
    )

    with pytest.raises(ValueError, match=message):
        engine.discover(df, start_row=start_row, end_row=end_row)


def test_window_validation_and_quality_checks_apply_to_selected_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _make_synthetic_telemetry(n_rows=60)
    df.loc[0, "temperature"] = np.nan
    matrices: list[np.ndarray] = []
    _install_pc_spy(monkeypatch, matrices)
    engine = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=100)
    )

    report = engine.discover(df, start_row=20, end_row=50)

    assert report.status == "SUCCESS"
    assert report.n_rows_window == 30
    assert len(matrices) == 1


def test_pc_comparison_uses_continuous_variables_only() -> None:
    """PC + Fisher-Z uses only the 7 continuous variables and documents the exclusion."""
    df = _make_synthetic_telemetry(n_rows=200, seed=77)
    engine = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=200)
    )
    report = engine.discover(df, regime_label="baseline")

    assert report.status == "SUCCESS"
    assert report.variables == CONTINUOUS_DISCOVERY_COLUMNS
    assert "failure" not in report.variables
    assert any("binary 'failure' was excluded" in lim for lim in report.limitations)
    json.dumps(report.to_dict(), allow_nan=False)


def test_pag_endpoint_mapping_all_combinations() -> None:
    """Verify Endpoint mapping across directed, partially directed, undirected, and bidirected edges."""
    a, b = GraphNode("A"), GraphNode("B")

    e_dir = map_causal_learn_edge(Edge(a, b, Endpoint.TAIL, Endpoint.ARROW))
    assert (e_dir.source, e_dir.target, e_dir.source_endpoint, e_dir.target_endpoint) == (
        "A",
        "B",
        "TAIL",
        "ARROW",
    )
    assert e_dir.notation == "A --> B"

    e_rev = map_causal_learn_edge(Edge(a, b, Endpoint.ARROW, Endpoint.TAIL))
    assert (e_rev.source, e_rev.target, e_rev.source_endpoint, e_rev.target_endpoint) == (
        "B",
        "A",
        "TAIL",
        "ARROW",
    )
    assert e_rev.notation == "B --> A"

    e_part = map_causal_learn_edge(Edge(a, b, Endpoint.CIRCLE, Endpoint.ARROW))
    assert (e_part.source_endpoint, e_part.target_endpoint, e_part.notation) == (
        "CIRCLE",
        "ARROW",
        "A o-> B",
    )

    e_circ = map_causal_learn_edge(Edge(a, b, Endpoint.CIRCLE, Endpoint.CIRCLE))
    assert (e_circ.source_endpoint, e_circ.target_endpoint, e_circ.notation) == (
        "CIRCLE",
        "CIRCLE",
        "A o-o B",
    )

    e_bidir = map_causal_learn_edge(Edge(a, b, Endpoint.ARROW, Endpoint.ARROW))
    assert (e_bidir.source_endpoint, e_bidir.target_endpoint, e_bidir.notation) == (
        "ARROW",
        "ARROW",
        "A <-> B",
    )

    e_undir = map_causal_learn_edge(Edge(a, b, Endpoint.TAIL, Endpoint.TAIL))
    assert (e_undir.source_endpoint, e_undir.target_endpoint, e_undir.notation) == (
        "TAIL",
        "TAIL",
        "A --- B",
    )


def test_fci_kci_integration_and_optional_background_knowledge() -> None:
    """Exercise actual causal-learn FCI + KCI on all 8 variables and verify strict JSON output."""
    df = _make_synthetic_telemetry(n_rows=180, seed=2026)

    engine = CausalDiscoveryEngine(
        DiscoveryConfig(
            algorithm="fci",
            ci_test="kci",
            alpha=0.05,
            max_samples=180,
            seed=42,
            enforce_setpoint_tiers=False,
            min_failure_events=15,
        )
    )
    t0 = time.perf_counter()
    report = engine.discover(df, regime_label="pre_shift")
    elapsed = time.perf_counter() - t0

    assert elapsed < 30.0
    assert report.status == "SUCCESS"
    assert report.variables == DISCOVERY_COLUMNS
    assert len(report.variables) == 8
    assert report.enforce_setpoint_tiers is False
    assert len(report.edges) > 0
    assert any("default numeric kernel" in lim for lim in report.limitations)
    json.dumps(report.to_dict(), allow_nan=False)

    # Optional setpoint tier background knowledge produces a valid report
    engine_bk = CausalDiscoveryEngine(
        DiscoveryConfig(
            algorithm="fci",
            ci_test="kci",
            max_samples=180,
            enforce_setpoint_tiers=True,
            min_failure_events=15,
        )
    )
    report_bk = engine_bk.discover(df, regime_label="pre_shift")
    assert report_bk.status == "SUCCESS"
    assert report_bk.enforce_setpoint_tiers is True
    for edge in report_bk.edges:
        if edge.target in {"machine_load_setpoint", "coolant_setpoint"}:
            assert edge.target_endpoint != "ARROW"
    json.dumps(report_bk.to_dict(), allow_nan=False)


def test_discovery_propagates_backend_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceptions raised by the underlying discovery backend are not swallowed."""
    import causaltwin.discovery.engine as engine_mod

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("backend failure")

    monkeypatch.setattr(engine_mod, "fci", _boom)
    df = _make_synthetic_telemetry(n_rows=180, seed=2026)
    engine = CausalDiscoveryEngine(
        DiscoveryConfig(
            algorithm="fci",
            ci_test="kci",
            max_samples=180,
            enforce_setpoint_tiers=True,
            min_failure_events=1,
        )
    )
    with pytest.raises(RuntimeError, match="backend failure"):
        engine.discover(df)


def test_dependency_pin_and_operating_limit_independence() -> None:
    """Verify causal-learn pin in pyproject.toml and that out-of-limit finite data succeeds."""
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    pyproject_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    deps = pyproject_data["project"]["dependencies"]
    assert "causal-learn>=0.1.4.8,<0.2" in deps

    df = _make_synthetic_telemetry(n_rows=100, seed=314)
    # Push values outside simulator operating limits while keeping them finite
    df.loc[0, "temperature"] = 140.0
    df.loc[1, "machine_load"] = 1.5
    df.loc[2, "pressure"] = 250.0

    engine = CausalDiscoveryEngine(
        DiscoveryConfig(algorithm="pc", ci_test="fisherz", max_samples=100)
    )
    report = engine.discover(df, regime_label="extended_range")
    assert report.status == "SUCCESS"
    assert report.variables == CONTINUOUS_DISCOVERY_COLUMNS

    # NaN and infinity are still rejected
    df_nan = df.copy()
    df_nan.loc[3, "temperature"] = np.nan
    with pytest.raises(ValueError):
        engine.discover(df_nan)

    df_inf = df.copy()
    df_inf.loc[4, "pressure"] = float("inf")
    with pytest.raises(ValueError):
        engine.discover(df_inf)
