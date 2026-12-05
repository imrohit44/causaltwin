"""Dataset/specification compatibility checks for engineer-declared DAGs.

These checks establish data-contract compatibility only. They do not perform
causal identification, validate the truth of declared edges, or authorize a
prediction on a later dataset without revalidation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.engineer_graph import EngineerDeclaredDAG
from causaltwin.specification import DatasetSpecification


@dataclass(frozen=True)
class CompatibilityIssue:
    """One machine-readable compatibility problem."""

    code: str
    message: str
    variable: str | None = None
    details: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class CompatibilityReport:
    """Result of checking a declaration against one registered dataset."""

    compatible: bool
    dataset_id: str | None
    graph_id: str | None
    checked_variables: tuple[str, ...]
    issues: tuple[CompatibilityIssue, ...]


def validate_engineer_dag_compatibility(
    graph: EngineerDeclaredDAG,
    *,
    dataset_id: str,
    data: pd.DataFrame,
    specification: DatasetSpecification,
    treatment: str | None = None,
    outcome: str | None = None,
) -> CompatibilityReport:
    """Check declaration lineage, roles, supported types, and observed values.

    ``dataset_id``, ``data`` and ``specification`` must come from the caller's
    trusted registry lookup. This function does not resolve IDs or cache its
    result. Supported mechanisms are continuous and binary numeric variables.
    """
    issues: list[CompatibilityIssue] = []

    def add(code: str, message: str, variable: str | None = None, **details: Any) -> None:
        issues.append(CompatibilityIssue(code, message, variable, tuple(sorted(details.items()))))

    graph_valid = isinstance(graph, EngineerDeclaredDAG)
    data_valid = isinstance(data, pd.DataFrame)
    specification_valid = isinstance(specification, DatasetSpecification)
    if not graph_valid:
        add("invalid_graph", "graph must be an EngineerDeclaredDAG.")
    if not data_valid:
        add("invalid_dataset_data", "data must be a pandas DataFrame.")
    if not specification_valid:
        add("invalid_specification", "specification must be a DatasetSpecification.")
    if not isinstance(dataset_id, str) or not dataset_id or dataset_id.strip() != dataset_id or any(ch.isspace() for ch in dataset_id):
        add("invalid_dataset_id", "dataset_id must be a non-empty registry ID without whitespace.")

    if not graph_valid:
        return CompatibilityReport(False, dataset_id if isinstance(dataset_id, str) else None, None, (), tuple(issues))

    if isinstance(dataset_id, str) and graph.dataset_id != dataset_id:
        add("dataset_id_mismatch", "Declared graph is bound to a different registered dataset ID.", expected=graph.dataset_id, actual=dataset_id)

    if data_valid:
        try:
            actual_fingerprint = compute_dataset_fingerprint(data)
        except (TypeError, ValueError) as exc:
            add("dataset_fingerprint_unavailable", "Dataset contents could not be fingerprinted.", error_type=type(exc).__name__)
        else:
            if actual_fingerprint != graph.dataset_fingerprint:
                add("dataset_fingerprint_mismatch", "Dataset contents do not match the declaration fingerprint.", expected=graph.dataset_fingerprint, actual=actual_fingerprint)

    if not specification_valid:
        return CompatibilityReport(False, dataset_id if isinstance(dataset_id, str) else None, graph.graph_id, graph.variables, tuple(issues))

    if graph.specification_identifier != specification.identifier:
        add("specification_id_mismatch", "Dataset specification ID does not match the declaration.", expected=graph.specification_identifier, actual=specification.identifier)
    if graph.specification_version != specification.version:
        add("specification_version_mismatch", "Dataset specification version does not match the declaration.", expected=graph.specification_version, actual=specification.version)

    declared = specification.variable_map
    columns = set(data.columns) if data_valid else set()
    column_names = list(data.columns) if data_valid else []
    supported_types = {"continuous", "binary"}

    for name in graph.variables:
        variable = declared.get(name)
        if variable is None:
            add("variable_not_in_specification", "Graph variable is not declared by the dataset specification.", name)
        if name not in columns:
            add("variable_missing_from_data", "Graph variable is not present in the observed dataset.", name)
        elif column_names.count(name) > 1:
            add("duplicate_data_column", "Graph variable has duplicate DataFrame columns and cannot be selected unambiguously.", name)
        if variable is None:
            continue

        roles = set(variable.roles)
        if "observed" not in roles:
            add("variable_not_observed", "Graph variables must have the observed role.", name)
        if "ignored" in roles:
            add("variable_ignored", "Ignored variables cannot be used by the declared graph.", name)
        if not variable.discovery_eligible:
            add("variable_not_discovery_eligible", "Graph variables must be discovery eligible.", name)
        if not variable.estimation_eligible:
            add("variable_not_estimation_eligible", "Graph variables must be estimation eligible.", name)
        if variable.data_type not in supported_types:
            add("unsupported_variable_type", "Only continuous and binary variables are supported by fitted-DAG mechanisms.", name, data_type=variable.data_type)

        if not data_valid or name not in columns or column_names.count(name) > 1:
            continue
        series = data[name]
        if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(series.dtype):
            add("variable_not_numeric", "Variable must use a numeric, non-boolean dtype; values are not coerced.", name, dtype=str(series.dtype))
            continue
        null_mask = series.isna()
        if bool(null_mask.any()):
            add("null_values", "Variable contains missing values; values are not imputed.", name, count=int(null_mask.sum()))
            continue
        try:
            values = series.to_numpy(dtype=np.float64, copy=False)
        except (TypeError, ValueError, OverflowError):
            add("variable_not_numeric", "Variable values cannot be represented as finite numeric data without coercion.", name, dtype=str(series.dtype))
            continue
        finite = np.isfinite(values)
        if not finite.all():
            add("non_finite_values", "Variable contains non-finite values.", name, count=int((~finite).sum()))
            continue
        if variable.data_type == "binary" and not np.isin(values, (0.0, 1.0)).all():
            bad = values[~np.isin(values, (0.0, 1.0))]
            add("invalid_binary_values", "Binary variables must contain exactly 0 or 1.", name, count=int(bad.size))
            continue

        constraints = variable.validation
        if constraints is not None:
            if constraints.minimum is not None and np.any(values < constraints.minimum):
                add("below_declared_minimum", "Observed values fall below the declared minimum.", name, minimum=constraints.minimum)
            if constraints.maximum is not None and np.any(values > constraints.maximum):
                add("above_declared_maximum", "Observed values exceed the declared maximum.", name, maximum=constraints.maximum)
            if constraints.allowed_values is not None:
                allowed = np.asarray(constraints.allowed_values)
                if not np.isin(values, allowed).all():
                    add("outside_declared_values", "Observed values include values outside the declared allowed_values.", name)

    for selected, role, label in ((treatment, "actionable", "treatment"), (outcome, "outcome", "outcome")):
        if selected is None:
            continue
        if selected not in graph.variables:
            add(f"{label}_not_in_graph", f"Selected {label} must be included in the declared graph.", selected)
        variable = declared.get(selected)
        if variable is None:
            add(f"{label}_not_in_specification", f"Selected {label} is not declared by the dataset specification.", selected)
            continue
        if role not in variable.roles:
            add(f"{label}_role_missing", f"Selected {label} lacks the required {role!r} role.", selected)
        if not variable.estimation_eligible:
            add(f"{label}_not_estimation_eligible", f"Selected {label} must be estimation eligible.", selected)
        if label == "treatment" and not variable.intervention_eligible:
            add("treatment_not_intervention_eligible", "Selected treatment must be explicitly intervention eligible.", selected)

    return CompatibilityReport(
        compatible=not issues,
        dataset_id=dataset_id if isinstance(dataset_id, str) else None,
        graph_id=graph.graph_id,
        checked_variables=graph.variables,
        issues=tuple(issues),
    )


def validate_registered_engineer_dag(
    graph: EngineerDeclaredDAG,
    registry: "SessionRegistry",
    *,
    treatment: str | None = None,
    outcome: str | None = None,
) -> CompatibilityReport:
    """Resolve and validate a declaration against its registered dataset.

    No caller-supplied data or specification is accepted. Each registry lookup
    uses the declaration's dataset ID, and successful results are never cached.
    """
    from causaltwin.dataset_store import DatasetStoreError
    from causaltwin.mcp.session import SessionRegistry

    graph_id = graph.graph_id if isinstance(graph, EngineerDeclaredDAG) else None
    dataset_id = graph.dataset_id if isinstance(graph, EngineerDeclaredDAG) else None

    def failure(code: str, message: str, *, error_type: str | None = None) -> CompatibilityReport:
        details = () if error_type is None else (("error_type", error_type),)
        issue = CompatibilityIssue(code, message, details=details)
        return CompatibilityReport(False, dataset_id, graph_id, graph.variables if isinstance(graph, EngineerDeclaredDAG) else (), (issue,))

    if not isinstance(graph, EngineerDeclaredDAG):
        return failure("invalid_graph", "graph must be an EngineerDeclaredDAG.")
    if not isinstance(registry, SessionRegistry):
        return failure("invalid_registry", "registry must be a SessionRegistry.")

    try:
        data = registry.get_dataset(graph.dataset_id)
        specification = registry.get_dataset_specification(graph.dataset_id)
        registered_fingerprint = registry.get_dataset_fingerprint(graph.dataset_id)
    except KeyError:
        return failure("dataset_not_found", "The declared dataset ID is not registered.")
    except (DatasetStoreError, OSError, ValueError, TypeError) as exc:
        return failure("dataset_unavailable", "The registered dataset or its metadata could not be retrieved safely.", error_type=type(exc).__name__)
    except Exception as exc:
        # Registry/storage implementations may surface backend-specific errors.
        # Return a structured failure without exposing paths or raw exception text.
        return failure("dataset_unavailable", "The registered dataset or its metadata could not be retrieved safely.", error_type=type(exc).__name__)

    if specification is None:
        return failure("specification_missing", "The registered dataset has no DatasetSpecification.")

    try:
        recomputed_fingerprint = compute_dataset_fingerprint(data)
    except Exception as exc:
        return failure("dataset_fingerprint_unavailable", "The registered dataset could not be fingerprinted.", error_type=type(exc).__name__)

    report = validate_engineer_dag_compatibility(
        graph,
        dataset_id=graph.dataset_id,
        data=data,
        specification=specification,
        treatment=treatment,
        outcome=outcome,
    )
    if registered_fingerprint != recomputed_fingerprint:
        registry_issue = CompatibilityIssue(
            "registry_fingerprint_mismatch",
            "The registry fingerprint does not match the retrieved dataset contents.",
            details=(("registered", registered_fingerprint), ("recomputed", recomputed_fingerprint)),
        )
        return CompatibilityReport(
            False, report.dataset_id, report.graph_id, report.checked_variables,
            (*report.issues, registry_issue),
        )
    return report
