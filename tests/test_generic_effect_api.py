"""API integration tests for generic PAG-GAC identification and effect estimation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.server import app
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.generic_ingestion import dataset_specification_from_json
from causaltwin.mcp.session import SessionRegistry
from causaltwin.scm.builder import compute_dataset_fingerprint
from causaltwin.specification import DatasetSpecification


@pytest.fixture
def client() -> TestClient:
    app.state.session_registry = SessionRegistry()
    return TestClient(app)


def _spec(*, outcome_type: str = "continuous", actionable: bool = True, outcome_role: bool = True) -> DatasetSpecification:
    treatment_roles = ("observed", "actionable") if actionable else ("observed",)
    outcome_roles = ("observed", "outcome") if outcome_role else ("observed",)
    return dataset_specification_from_json(json.dumps({
        "identifier": "generic_effect_test",
        "version": "1.4",
        "domain_identifier": "process",
        "variables": [
            {
                "identifier": "driver",
                "display_name": "Driver",
                "roles": treatment_roles,
                "data_type": "continuous",
                "unit": "unit",
                "discovery_eligible": True,
                "estimation_eligible": True,
                "intervention_eligible": actionable,
            },
            {
                "identifier": "response",
                "display_name": "Response",
                "roles": outcome_roles,
                "data_type": outcome_type,
                "unit": "response-unit",
                "validation": {"allowed_values": [0, 1]} if outcome_type == "binary" else None,
                "discovery_eligible": True,
                "estimation_eligible": True,
            },
            {
                "identifier": "witness",
                "display_name": "Witness",
                "roles": ("observed",),
                "data_type": "continuous",
                "unit": "unit",
                "discovery_eligible": True,
                "estimation_eligible": True,
            },
        ],
        "time": None,
    }))


def _data(n: int = 320, *, binary_treatment: bool = False, binary_outcome: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(51)
    witness = rng.normal(size=n)
    if binary_treatment:
        driver = (rng.uniform(size=n) < 1 / (1 + np.exp(-0.6 * witness))).astype(int)
    else:
        driver = 0.4 * witness + rng.normal(size=n)
    linear = 1.2 + 1.5 * driver + 0.3 * witness + rng.normal(scale=0.5, size=n)
    if binary_outcome:
        probability = 1 / (1 + np.exp(-linear))
        response = (rng.uniform(size=n) < probability).astype(int)
    else:
        response = linear
    return pd.DataFrame({"driver": driver, "response": response, "witness": witness})


def _registered_case(
    client: TestClient,
    *,
    spec: DatasetSpecification | None = None,
    data: pd.DataFrame | None = None,
    ambiguous: bool = False,
    spec_version_in_report: str | None = None,
) -> tuple[str, str, pd.DataFrame]:
    spec = spec or _spec()
    data = data if data is not None else _data()
    registry = app.state.session_registry
    dataset_id = registry.register_dataset(data, specification=spec)
    second_edge = (
        DiscoveredEdge("driver", "response", "CIRCLE", "CIRCLE", "driver o-o response")
        if ambiguous
        else DiscoveredEdge("driver", "response", "TAIL", "ARROW", "driver --> response")
    )
    report = DiscoveryReport(
        status="SUCCESS",
        algorithm="fci",
        ci_test="kci",
        alpha=0.05,
        n_rows_input=len(data),
        n_rows_used=len(data),
        n_rows_window=len(data),
        window_start_row=0,
        window_end_row=len(data),
        variables=("witness", "driver", "response"),
        edges=(
            DiscoveredEdge("witness", "driver", "TAIL", "ARROW", "witness --> driver"),
            second_edge,
        ),
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label=None,
        enforce_setpoint_tiers=False,
        assumptions=("Synthetic test graph fixture; not a discovery result.",),
        limitations=(),
        source_dataset_fingerprint=compute_dataset_fingerprint(data),
        dataset_specification_identifier=spec.identifier,
        dataset_specification_version=spec_version_in_report or spec.version,
    )
    investigation_id = registry.register_report(report, dataset_id=dataset_id)
    return dataset_id, investigation_id, data


def _request(client: TestClient, dataset_id: str, investigation_id: str, **overrides):
    body = {
        "investigation_id": investigation_id,
        "treatment": "driver",
        "outcome": "response",
        "target_value": 0.8,
        "baseline_value": -0.4,
        "single_regime_confirmed": True,
        **overrides,
    }
    return client.post(f"/api/datasets/{dataset_id}/effects", json=body)


def test_generic_continuous_effect_estimates_with_provenance(client: TestClient) -> None:
    dataset_id, investigation_id, _ = _registered_case(client)
    response = _request(client, dataset_id, investigation_id)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "ESTIMATED"
    assert result["identification"]["status"] == "IDENTIFIED"
    assert result["estimation"]["status"] == "ESTIMATED"
    assert result["effect"]["estimated_effect"] > 0
    assert result["effect"]["outcome_unit"] == "response-unit"
    assert "ci_lower" in result["effect"] and "ci_upper" in result["effect"]
    assert result["evidence_classification"] == "observationally_estimated_effect_not_an_executed_intervention"
    assert result["actual_intervention_executed"] is False
    assert result["specification_version"] == "1.4"
    assert result["identification_id"]


def test_generic_binary_outcome_uses_declared_binary_type(client: TestClient) -> None:
    dataset_id, investigation_id, _ = _registered_case(
        client, spec=_spec(outcome_type="binary"), data=_data(binary_outcome=True)
    )
    result = _request(client, dataset_id, investigation_id).json()
    assert result["identification"]["status"] == "IDENTIFIED"
    assert result["estimation"]["status"] == "ESTIMATED"
    assert result["estimation"]["outcome_type"] == "binary"
    assert result["effect"]["estimator_name"] == "logistic_g_computation"


def test_generic_binary_treatment_requires_explicit_binary_contrast(client: TestClient) -> None:
    dataset_id, investigation_id, _ = _registered_case(
        client,
        spec=dataset_specification_from_json(json.dumps({
            "identifier": "binary_treatment",
            "version": "1",
            "domain_identifier": "process",
            "variables": [
                {
                    "identifier": "driver", "display_name": "Driver", "roles": ("observed", "actionable"),
                    "data_type": "binary", "validation": {"allowed_values": [0, 1]},
                    "discovery_eligible": True, "estimation_eligible": True, "intervention_eligible": True,
                },
                {"identifier": "response", "display_name": "Response", "roles": ("observed", "outcome"), "data_type": "continuous", "discovery_eligible": True, "estimation_eligible": True},
                {"identifier": "witness", "display_name": "Witness", "roles": ("observed",), "data_type": "continuous", "discovery_eligible": True},
            ],
        })),
        data=_data(binary_treatment=True),
    )
    response = _request(client, dataset_id, investigation_id, target_value=1, baseline_value=0)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "ESTIMATED"
    assert result["effect"]["estimated_effect"] is not None


def test_generic_effect_requires_explicit_action_and_outcome_roles(client: TestClient) -> None:
    dataset_id, investigation_id, _ = _registered_case(client, spec=_spec(actionable=False))
    result = _request(client, dataset_id, investigation_id).json()
    assert result["status"] == "UNSUPPORTED"
    assert result["identification"]["status"] == "NOT_RUN"
    assert result["effect"] is None

    dataset_id, investigation_id, _ = _registered_case(client, spec=_spec(outcome_role=False))
    result = _request(client, dataset_id, investigation_id).json()
    assert result["status"] == "UNSUPPORTED"
    assert "outcome role" in result["identification"]["reason"]


def test_identification_failure_skips_estimation_and_preserves_uncertainty(client: TestClient) -> None:
    dataset_id, investigation_id, _ = _registered_case(client, ambiguous=True)
    result = _request(client, dataset_id, investigation_id).json()
    assert result["status"] == "IDENTIFICATION_NOT_SUPPORTED"
    assert result["identification"]["status"] == "UNSUPPORTED"
    assert result["estimation"]["status"] == "SKIPPED"
    assert result["effect"] is None
    assert any(
        edge["source_endpoint"] == "CIRCLE" and edge["target_endpoint"] == "CIRCLE"
        for edge in result["graph"]["edges"]
    )


def test_support_abstention_and_regime_confirmation_are_preserved(client: TestClient) -> None:
    dataset_id, investigation_id, _ = _registered_case(client)
    unsupported = _request(client, dataset_id, investigation_id, target_value=100.0)
    assert unsupported.status_code == 200
    result = unsupported.json()
    assert result["identification"]["status"] == "IDENTIFIED"
    assert result["estimation"]["status"] == "UNSUPPORTED"
    assert result["estimation"]["estimated_effect"] is None

    not_confirmed = _request(client, dataset_id, investigation_id, single_regime_confirmed=False)
    result = not_confirmed.json()
    assert result["estimation"]["status"] == "UNSUPPORTED"
    assert any("Single-regime" in reason for reason in result["estimation"]["reasoning"])


def test_generic_effect_rejects_dataset_report_spec_and_window_mismatches(client: TestClient) -> None:
    dataset_id, investigation_id, _ = _registered_case(client)
    other_id = app.state.session_registry.register_dataset(
        _data(), specification=_spec()
    )
    cross_dataset = _request(client, other_id, investigation_id)
    assert cross_dataset.status_code == 409
    mismatch_id, mismatch_report, _ = _registered_case(
        client, spec_version_in_report="old-version"
    )
    mismatch = _request(client, mismatch_id, mismatch_report)
    assert mismatch.status_code == 409
    incompatible_window = _request(client, dataset_id, investigation_id, start_row=10, end_row=200)
    assert incompatible_window.status_code == 409
    unknown_outcome = _request(client, dataset_id, investigation_id, outcome="not_declared")
    assert unknown_outcome.status_code == 422


def test_generic_integer_count_outcome_is_not_inferred_as_binary(client: TestClient) -> None:
    integer_spec = _spec(outcome_type="integer_count")
    dataset_id, investigation_id, _ = _registered_case(
        client, spec=integer_spec, data=_data()
    )
    result = _request(client, dataset_id, investigation_id).json()
    assert result["status"] == "UNSUPPORTED"
    assert result["effect"] is None
    assert "integer_count" in result["identification"]["reason"]


def test_generic_continuous_0_1_values_remain_continuous_when_declared(client: TestClient) -> None:
    data = _data()
    data["response"] = (data["response"] > data["response"].median()).astype(int)
    dataset_id, investigation_id, _ = _registered_case(client, data=data)
    result = _request(client, dataset_id, investigation_id).json()
    assert result["estimation"]["status"] == "ESTIMATED"
    assert result["estimation"]["outcome_type"] == "continuous"
