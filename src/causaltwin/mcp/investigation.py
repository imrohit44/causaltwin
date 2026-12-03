"""MCP-layer orchestration for a structured failure investigation."""

from __future__ import annotations

import json
import math
import uuid
from typing import TYPE_CHECKING, Any, Literal

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin._windows import assess_row_window_boundaries, normalize_row_window
from causaltwin.discovery.config import DiscoveryConfig
from causaltwin.discovery.engine import CausalDiscoveryEngine
from causaltwin.monitoring.data_quality import TelemetryQualityMonitor
from causaltwin.monitoring.regime_monitor import RegimeMonitor
from causaltwin.scm.builder import SCMBuilder
from causaltwin.scm.estimator import CausalEffectEstimator
from causaltwin.scm.identifier import InterventionIdentifier

if TYPE_CHECKING:
    from causaltwin.mcp.session import SessionRegistry

_STAGES = (
    "telemetry",
    "data_quality",
    "regime_assessment",
    "discovery_window",
    "discovery",
    "scm_construction",
    "intervention_identification",
    "effect_estimation",
)


def _stage(status: str, reason: str | None = None) -> dict[str, str]:
    result = {"status": status}
    if reason is not None:
        result["reason"] = reason
    return result


def _json_safe_index_label(value: Any) -> Any:
    """Convert data-quality example index labels to strict JSON-compatible values."""
    if isinstance(value, tuple):
        return [_json_safe_index_label(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)

    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return isoformat()
    item = getattr(value, "item", None)
    if callable(item):
        scalar = item()
        if scalar is not value:
            return _json_safe_index_label(scalar)
    return str(value)


def _json_safe_intervention_value(value: Any) -> Any:
    """Keep requested simulator values serializable, including invalid non-finite inputs."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        numeric_value = float(value)
        return numeric_value if math.isfinite(numeric_value) else repr(numeric_value)
    return str(value)


def investigate_failure(
    registry: SessionRegistry,
    *,
    dataset_id: str | None,
    treatment: str,
    outcome: str,
    start_row: int | None = None,
    end_row: int | None = None,
    known_boundary_positions: list[int] | None = None,
    regime_reference_start: int | None = None,
    regime_reference_end: int | None = None,
    regime_current_start: int | None = None,
    regime_current_end: int | None = None,
    algorithm: Literal["fci", "pc"] | None = None,
    ci_test: Literal["kci", "fisherz"] | None = None,
    alpha: float | None = None,
    max_samples: int | None = None,
    seed: int | None = None,
    target_value: float | None = None,
    baseline_value: float | None = None,
    single_regime_confirmed: bool = False,
    temporal_continuity_confirmed: bool = False,
    simulator_interventions: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run existing CausalTwin stages and return their evidence without inference."""
    investigation_id = uuid.uuid4().hex
    result: dict[str, Any] = {
        "investigation_id": investigation_id,
        "dataset": {
            "dataset_id": dataset_id,
            "row_count": None,
            "dataset_fingerprint": None,
        },
        "data_quality": None,
        "regime_assessment": {
            "observational": {
                "status": "UNAVAILABLE",
                "reason": "Regime assessment has not been run.",
            },
            "known_boundary_evidence": None,
        },
        "discovery": {
            "report_id": None,
            "model_id": None,
            "report": None,
            "window": None,
        },
        "interventions": {"candidates": []},
        "effect_estimates": [],
        "intervention_simulation": {
            "status": "NOT_REQUESTED",
            "requested_interventions": [],
            "experiments": [],
            "seed": None,
            "n_observations": None,
            "simulation_only": True,
            "disclaimer": (
                "Simulator-measured outcomes are exploratory only; they are not "
                "causal estimates, real-world predictions, or equipment commands."
            ),
            "limitations": [],
            "skipped_reason": "No simulator interventions were requested.",
        },
        "limitations": [],
    }
    stage_status: dict[str, dict[str, str]] = {}
    limitations: list[str] = []
    selected_dataset_id = (
        registry.current_dataset_id if dataset_id is None else dataset_id
    )
    simulation_stage_processed = False

    def mark(name: str, status: str, reason: str | None = None) -> None:
        stage_status[name] = _stage(status, reason)

    def skip_after(name: str, reason: str) -> None:
        start = _STAGES.index(name) + 1
        for stage_name in _STAGES[start:]:
            if stage_name not in stage_status:
                mark(stage_name, "SKIPPED", reason)

    def run_intervention_simulation() -> None:
        nonlocal simulation_stage_processed
        if simulation_stage_processed:
            return
        simulation_stage_processed = True

        section = result["intervention_simulation"]
        if simulator_interventions is None:
            mark(
                "intervention_simulation",
                "NOT_REQUESTED",
                "No simulator interventions were requested.",
            )
            return
        if not isinstance(simulator_interventions, dict):
            reason = "simulator_interventions must be a mapping of control names to numeric values."
            section.update(
                {
                    "status": "FAILED",
                    "skipped_reason": reason,
                    "limitations": [reason],
                }
            )
            limitations.append(reason)
            mark("intervention_simulation", "FAILED", reason)
            return

        requested = [
            {
                "control_variable": (
                    control_variable
                    if isinstance(control_variable, str)
                    else str(control_variable)
                ),
                "intervention_value": _json_safe_intervention_value(value),
            }
            for control_variable, value in simulator_interventions.items()
        ]
        section["requested_interventions"] = requested
        if not requested:
            reason = "At least one explicit simulator intervention is required."
            section.update(
                {
                    "status": "FAILED",
                    "skipped_reason": reason,
                    "limitations": [reason],
                }
            )
            limitations.append(reason)
            mark("intervention_simulation", "FAILED", reason)
            return

        section["skipped_reason"] = None
        section["limitations"] = [
            "Simulator comparisons are exploratory and do not establish identification or causal effects."
        ]
        limitations.extend(section["limitations"])
        try:
            scenario = registry.get_simulator_scenario(selected_dataset_id)
        except (KeyError, ValueError) as exc:
            reason = f"Simulator scenario is unavailable: {exc}"
            section["status"] = "UNAVAILABLE"
            section["skipped_reason"] = reason
            section["limitations"].append(reason)
            section["experiments"] = [
                {
                    **request,
                    "status": "UNAVAILABLE",
                    "evidence_classification": "EXPLORATORY_SIMULATOR_EXPERIMENT",
                    "reason": reason,
                }
                for request in requested
            ]
            limitations.append(reason)
            mark("intervention_simulation", "UNAVAILABLE", reason)
            return

        from causaltwin.engine.intervention_simulation import (
            simulate_intervention_comparison,
        )
        from causaltwin.engine.simulator import SimulatorConfig

        try:
            configuration = scenario["configuration"]
            scenario_seed = scenario["seed"]
            scenario_n_observations = scenario["n_observations"]
            if (
                not isinstance(configuration, dict)
                or isinstance(scenario_seed, bool)
                or not isinstance(scenario_seed, int)
                or isinstance(scenario_n_observations, bool)
                or not isinstance(scenario_n_observations, int)
            ):
                raise ValueError("Registered simulator scenario metadata is invalid.")
            config = SimulatorConfig.from_dict(configuration)
        except (KeyError, TypeError, ValueError) as exc:
            reason = f"Simulator scenario could not be used: {exc}"
            section["status"] = "FAILED"
            section["skipped_reason"] = reason
            section["limitations"].append(reason)
            section["experiments"] = [
                {
                    **request,
                    "status": "FAILED",
                    "evidence_classification": "EXPLORATORY_SIMULATOR_EXPERIMENT",
                    "reason": reason,
                }
                for request in requested
            ]
            limitations.append(reason)
            mark("intervention_simulation", "FAILED", reason)
            return

        section["seed"] = scenario_seed
        section["n_observations"] = scenario_n_observations
        experiments: list[dict[str, Any]] = []
        failed_count = 0
        for control_variable, intervention_value in simulator_interventions.items():
            request = {
                "control_variable": (
                    control_variable
                    if isinstance(control_variable, str)
                    else str(control_variable)
                ),
                "intervention_value": _json_safe_intervention_value(
                    intervention_value
                ),
            }
            try:
                simulation = simulate_intervention_comparison(
                    config,
                    scenario_id=str(scenario["scenario_id"]),
                    control_variable=control_variable,
                    intervention_value=intervention_value,
                    seed=scenario_seed,
                    n_observations=scenario_n_observations,
                )
            except (KeyError, RuntimeError, TypeError, ValueError) as exc:
                failed_count += 1
                reason = f"Simulator experiment failed validation or execution: {exc}"
                experiments.append(
                    {
                        **request,
                        "status": "FAILED",
                        "evidence_classification": "EXPLORATORY_SIMULATOR_EXPERIMENT",
                        "reason": reason,
                    }
                )
                section["limitations"].append(reason)
                limitations.append(reason)
                continue

            experiment = simulation.to_dict()
            experiment.update(
                {
                    "status": "COMPLETED",
                    "evidence_classification": "EXPLORATORY_SIMULATOR_EXPERIMENT",
                }
            )
            experiments.append(experiment)

        section["experiments"] = experiments
        if failed_count == 0:
            section["status"] = "COMPLETED"
            mark("intervention_simulation", "COMPLETED")
        elif failed_count == len(experiments):
            reason = "All requested simulator experiments failed validation or execution."
            section["status"] = "FAILED"
            section["skipped_reason"] = reason
            mark("intervention_simulation", "FAILED", reason)
        else:
            reason = (
                f"{failed_count} of {len(experiments)} requested simulator experiments "
                "failed validation or execution."
            )
            section["status"] = "PARTIAL"
            section["skipped_reason"] = reason
            section["limitations"].append(reason)
            limitations.append(reason)
            mark("intervention_simulation", "PARTIAL", reason)

    def finish() -> dict[str, Any]:
        run_intervention_simulation()
        for stage_name in _STAGES:
            if stage_name not in stage_status:
                mark(stage_name, "SKIPPED", "The preceding stage did not complete.")
        result["stage_status"] = stage_status
        result["limitations"] = list(dict.fromkeys(limitations))
        json.dumps(result, allow_nan=False)
        return result

    if selected_dataset_id is None:
        reason = "No telemetry dataset is registered in the current MCP session."
        mark("telemetry", "FAILED", reason)
        limitations.append(reason)
        skip_after("telemetry", reason)
        return finish()

    result["dataset"]["dataset_id"] = selected_dataset_id
    try:
        data = registry.get_dataset(selected_dataset_id)
    except (KeyError, ValueError) as exc:
        reason = f"Telemetry dataset could not be resolved: {exc}"
        mark("telemetry", "FAILED", reason)
        limitations.append(reason)
        skip_after("telemetry", reason)
        return finish()

    fingerprint = compute_dataset_fingerprint(data)
    result["dataset"].update(
        {
            "row_count": int(len(data)),
            "dataset_fingerprint": fingerprint,
        }
    )
    mark("telemetry", "COMPLETED")

    try:
        quality = TelemetryQualityMonitor().assess(data)
    except (TypeError, ValueError) as exc:
        reason = f"Data-quality assessment failed: {exc}"
        mark("data_quality", "FAILED", reason)
        limitations.append(reason)
        skip_after("data_quality", reason)
        return finish()

    quality_payload = quality.to_dict()
    for issue in quality_payload["issues"]:
        issue["example_indices"] = [
            _json_safe_index_label(label)
            for label in issue["example_indices"]
        ]
    result["data_quality"] = quality_payload
    if quality.has_failures:
        reason = (
            "Telemetry failed data-quality validation; regime assessment, discovery, "
            "identification, and estimation were not run."
        )
        mark("data_quality", "FAILED", reason)
        limitations.append(reason)
        skip_after("data_quality", reason)
        return finish()
    mark("data_quality", "COMPLETED")
    if quality.has_warnings:
        limitations.append(
            "Data-quality warnings were reported; downstream results should be interpreted cautiously."
        )

    regime_bounds = (
        regime_reference_start,
        regime_reference_end,
        regime_current_start,
        regime_current_end,
    )
    supplied_regime_bounds = tuple(value is not None for value in regime_bounds)
    if any(supplied_regime_bounds) and not all(supplied_regime_bounds):
        reason = (
            "All four regime window bounds must be supplied together, or all omitted."
        )
        mark("regime_assessment", "FAILED", reason)
        result["regime_assessment"]["observational"] = {
            "status": "FAILED",
            "reason": reason,
        }
        limitations.append(reason)
        skip_after("regime_assessment", reason)
        return finish()

    if all(supplied_regime_bounds):
        try:
            reference = normalize_row_window(
                len(data), regime_reference_start, regime_reference_end
            )
            current = normalize_row_window(
                len(data), regime_current_start, regime_current_end
            )
            if not (reference[1] <= current[0] or current[1] <= reference[0]):
                raise ValueError("Reference and current windows must not overlap.")
        except ValueError as exc:
            reason = f"Invalid regime windows: {exc}"
            mark("regime_assessment", "FAILED", reason)
            result["regime_assessment"]["observational"] = {
                "status": "FAILED",
                "reason": reason,
            }
            limitations.append(reason)
            skip_after("regime_assessment", reason)
            return finish()

        try:
            regime_report = RegimeMonitor().assess(
                data.iloc[reference[0] : reference[1]],
                data.iloc[current[0] : current[1]],
            )
        except (TypeError, ValueError) as exc:
            reason = f"Regime assessment failed: {exc}"
            mark("regime_assessment", "FAILED", reason)
            result["regime_assessment"]["observational"] = {
                "status": "FAILED",
                "reason": reason,
            }
            limitations.append(reason)
            skip_after("regime_assessment", reason)
            return finish()

        result["regime_assessment"]["observational"] = {
            "status": regime_report.status,
            "reference_window": {
                "start": reference[0],
                "end": reference[1],
                "row_count": reference[1] - reference[0],
            },
            "current_window": {
                "start": current[0],
                "end": current[1],
                "row_count": current[1] - current[0],
            },
            "report": regime_report.to_dict(),
        }
        if regime_report.status == "INSUFFICIENT_DATA":
            mark(
                "regime_assessment",
                "INSUFFICIENT_DATA",
                "The regime monitor did not have sufficient observations.",
            )
            limitations.append(
                "Observational regime assessment was insufficient; this does not establish stability."
            )
        else:
            mark("regime_assessment", "COMPLETED")
            if regime_report.status == "CHANGE_DETECTED":
                limitations.append(
                    "The observational regime monitor detected changes; this is not evidence of a causal mechanism change."
                )
            else:
                limitations.append(
                    "The observational regime monitor reported STABLE; this does not prove that the selected discovery window is homogeneous."
                )
    else:
        reason = (
            "Reference and current windows were not supplied; no observational regime comparison was performed."
        )
        result["regime_assessment"]["observational"] = {
            "status": "UNAVAILABLE",
            "reason": reason,
        }
        mark("regime_assessment", "UNAVAILABLE", reason)
        limitations.append(reason)

    try:
        window_start, window_end = normalize_row_window(
            len(data), start_row=start_row, end_row=end_row
        )
        boundary_evidence = assess_row_window_boundaries(
            len(data),
            start_row=window_start,
            end_row=window_end,
            boundary_positions=known_boundary_positions,
        )
    except ValueError as exc:
        reason = f"Invalid discovery window or boundary evidence: {exc}"
        mark("discovery_window", "FAILED", reason)
        limitations.append(reason)
        skip_after("discovery_window", reason)
        return finish()

    window = {
        "start_row": window_start,
        "end_row": window_end,
        "row_count": window_end - window_start,
    }
    result["discovery"]["window"] = window
    result["regime_assessment"]["known_boundary_evidence"] = (
        boundary_evidence.to_dict()
    )
    mark("discovery_window", "COMPLETED")
    limitations.append(boundary_evidence.explanation)

    try:
        config_overrides = {
            "algorithm": algorithm,
            "ci_test": ci_test,
            "alpha": alpha,
            "max_samples": max_samples,
            "seed": seed,
        }
        config = DiscoveryConfig(
            **{
                name: value
                for name, value in config_overrides.items()
                if value is not None
            }
        )
    except ValueError as exc:
        reason = f"Invalid discovery configuration: {exc}"
        mark("discovery", "FAILED", reason)
        limitations.append(reason)
        skip_after("discovery", reason)
        return finish()

    try:
        report = CausalDiscoveryEngine(config).discover(
            data,
            start_row=window_start,
            end_row=window_end,
            known_boundary_positions=known_boundary_positions,
        )
        report_id = registry.register_report(
            report, dataset_id=selected_dataset_id, reuse_identical=True
        )
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        reason = f"Causal discovery failed: {exc}"
        mark("discovery", "FAILED", reason)
        limitations.append(reason)
        skip_after("discovery", reason)
        return finish()

    result["discovery"].update(
        {"report_id": report_id, "report": report.to_dict()}
    )
    limitations.extend(report.limitations)
    if report.status != "SUCCESS":
        reason = report.reason or "Causal discovery returned insufficient data."
        mark("discovery", "INSUFFICIENT_DATA", reason)
        limitations.append(reason)
        skip_after("discovery", reason)
        return finish()
    mark("discovery", "COMPLETED")

    try:
        # Scope the content-derived model artifact to this registered dataset
        # version. Identical telemetry may be registered under a new dataset ID
        # later in the same process and must not collide with earlier lineage.
        scm = SCMBuilder().fit(
            data, report, dataset_version=selected_dataset_id
        )
        try:
            model_id = registry.register_scm(
                scm, dataset_id=selected_dataset_id, report_id=report_id
            )
        except ValueError as exc:
            # Model IDs are content-derived. A repeated investigation may have
            # already registered this exact SCM; reuse it only when lineage and
            # full serialized content match, leaving all other collisions fatal.
            if not str(exc).startswith("Duplicate model_id"):
                raise
            existing_scm = registry.get_scm(
                scm.model_id,
                dataset_id=selected_dataset_id,
                report_id=report_id,
            )
            if existing_scm.to_dict() != scm.to_dict():
                raise
            model_id = scm.model_id
    except (KeyError, TypeError, ValueError) as exc:
        reason = f"PartialSCM construction or lineage validation failed: {exc}"
        mark("scm_construction", "FAILED", reason)
        limitations.append(reason)
        skip_after("scm_construction", reason)
        return finish()

    result["discovery"]["model_id"] = model_id
    if scm.status == "INSUFFICIENT_DATA":
        reason = "The PartialSCM reports insufficient data."
        mark("scm_construction", "INSUFFICIENT_DATA", reason)
        limitations.append(reason)
        skip_after("scm_construction", reason)
        return finish()
    mark("scm_construction", "COMPLETED")

    if not treatment or not outcome or treatment == outcome:
        reason = "Treatment and outcome must be non-empty, distinct variables."
        mark("intervention_identification", "FAILED", reason)
        limitations.append(reason)
        skip_after("intervention_identification", reason)
        return finish()
    unknown_variables = [
        variable
        for variable in (treatment, outcome)
        if variable not in report.variables
    ]
    if unknown_variables:
        reason = f"Unknown treatment/outcome variable(s) in discovery report: {unknown_variables}."
        mark("intervention_identification", "FAILED", reason)
        limitations.append(reason)
        skip_after("intervention_identification", reason)
        return finish()

    try:
        identification = InterventionIdentifier().identify(
            scm, report, treatment, outcome
        )
        identification_id = registry.register_identification(
            identification, model_id=model_id, report_id=report_id
        )
    except (KeyError, TypeError, ValueError) as exc:
        reason = f"Intervention identification failed: {exc}"
        mark("intervention_identification", "FAILED", reason)
        limitations.append(reason)
        skip_after("intervention_identification", reason)
        return finish()

    identification_payload = identification.to_dict()
    result["interventions"]["candidates"].append(
        {
            "treatment": treatment,
            "outcome": outcome,
            "identification_id": identification_id,
            "identification": identification_payload,
        }
    )
    if identification.status != "IDENTIFIED":
        reason = (
            f"Identification returned {identification.status}; effect estimation was not run."
        )
        mark("intervention_identification", "ABSTAINED", reason)
        result["effect_estimates"].append(
            {"status": "SKIPPED", "reason": reason}
        )
        mark("effect_estimation", "SKIPPED", reason)
        limitations.append(reason)
        return finish()
    mark("intervention_identification", "COMPLETED")

    if target_value is None:
        reason = "Effect estimation was not run because target_value was not supplied."
        result["effect_estimates"].append(
            {"status": "SKIPPED", "reason": reason}
        )
        mark("effect_estimation", "SKIPPED", reason)
        limitations.append(reason)
        return finish()

    estimation_reasons: list[str] = []
    if identification.rigour != "FORMAL":
        estimation_reasons.append("formal identification is required")
    if identification.effect_type != "total":
        estimation_reasons.append("only total effects are supported")
    if identification.adjustment_set is None:
        estimation_reasons.append("no valid adjustment set was returned")
    if identification.possibly_directed_path_exists is False:
        estimation_reasons.append(
            "the PAG has no possibly directed treatment-to-outcome path"
        )
    if not single_regime_confirmed:
        estimation_reasons.append(
            "single_regime_confirmed was not explicitly confirmed"
        )

    if estimation_reasons:
        reason = (
            "Effect estimation was not run because "
            + "; ".join(estimation_reasons)
            + "."
        )
        result["effect_estimates"].append(
            {"status": "SKIPPED", "reason": reason}
        )
        mark("effect_estimation", "SKIPPED", reason)
        limitations.append(reason)
        return finish()

    if not temporal_continuity_confirmed:
        limitations.append(
            "Temporal continuity was not confirmed; the estimator may use its documented row-bootstrap fallback."
        )
    try:
        estimate = CausalEffectEstimator().estimate(
            data,
            identification,
            scm,
            target_value=target_value,
            baseline_value=baseline_value,
            single_regime_confirmed=single_regime_confirmed,
            temporal_continuity_confirmed=temporal_continuity_confirmed,
            discovery_report=report,
        )
    except (TypeError, ValueError) as exc:
        reason = f"Estimator validation failed; no effect result was produced: {exc}"
        result["effect_estimates"].append(
            {"status": "ABSTAINED", "reason": reason}
        )
        mark("effect_estimation", "FAILED", reason)
        limitations.append(reason)
        return finish()

    estimate_payload = estimate.to_dict()
    result["effect_estimates"].append(estimate_payload)
    if estimate.status == "ESTIMATED":
        mark("effect_estimation", "COMPLETED")
    else:
        reason = (
            f"The estimator abstained with status {estimate.status}; no numeric effect was returned."
        )
        mark("effect_estimation", "ABSTAINED", reason)
        limitations.extend(estimate.limitations)
        limitations.extend(estimate.reasoning)
    return finish()
