"""Conservative PAG-to-PartialSCM builder for CausalTwin."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.discovery.models import DiscoveryReport
from causaltwin.scm.consistency import (
    compute_discovery_report_fingerprint,
    graph_edge_metadata,
    validate_discovery_report,
    validate_discovery_scm_consistency,
)
from causaltwin.scm.models import (
    AncestralSpec,
    DataProvenance,
    DiscoveryMetadata,
    MechanismStatus,
    ObservationalSummary,
    PartialSCM,
    SCMStatus,
    VariableModel,
    _resolve_discovery_window,
)

SCHEMA_VERSION = "1.0.0"


def _compute_model_id(
    schema_version: str,
    provenance: DataProvenance,
    discovery_meta: DiscoveryMetadata,
    assumed_exogenous_roots: tuple[str, ...],
) -> str:
    payload = {
        "schema_version": schema_version,
        "dataset_fingerprint": provenance.dataset_fingerprint,
        "dataset_version": provenance.dataset_version,
        "discovery": discovery_meta.to_dict(),
        "assumed_exogenous_roots": list(assumed_exogenous_roots),
    }
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _build_observational_summary(
    data: pd.DataFrame,
    variable: str,
    peer_variables: tuple[str, ...],
) -> ObservationalSummary | None:
    """Compute non-causal descriptive statistics safely for a single variable."""
    if variable not in data.columns:
        return None
    series = data[variable]
    if isinstance(series, pd.DataFrame) or pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(series.dtype):
        return ObservationalSummary(
            n_total=int(len(data)),
            n_finite=0,
            n_missing_or_non_finite=int(len(data)),
            mean=None,
            std=None,
            min_value=None,
            max_value=None,
            top_correlations={},
        )

    arr = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    fin_mask = np.isfinite(arr)
    fin = arr[fin_mask]
    n_total = int(len(arr))
    n_finite = int(len(fin))
    n_missing = n_total - n_finite

    if n_finite == 0:
        return ObservationalSummary(
            n_total=n_total,
            n_finite=0,
            n_missing_or_non_finite=n_missing,
            mean=None,
            std=None,
            min_value=None,
            max_value=None,
            top_correlations={},
        )

    mean_val = float(np.mean(fin))
    std_val = float(np.std(fin, ddof=1)) if n_finite > 1 else 0.0
    min_val = float(np.min(fin))
    max_val = float(np.max(fin))

    corrs: dict[str, float] = {}
    if n_finite >= 3 and std_val > 1e-12:
        for peer in peer_variables:
            if peer == variable or peer not in data.columns:
                continue
            p_series = data[peer]
            if (
                isinstance(p_series, pd.DataFrame)
                or pd.api.types.is_bool_dtype(p_series.dtype)
                or not pd.api.types.is_numeric_dtype(p_series.dtype)
            ):
                continue
            p_arr = p_series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            both = fin_mask & np.isfinite(p_arr)
            if int(np.sum(both)) < 3:
                continue
            a_sub = arr[both]
            b_sub = p_arr[both]
            if float(np.std(a_sub, ddof=1)) <= 1e-12 or float(np.std(b_sub, ddof=1)) <= 1e-12:
                continue
            r = float(np.corrcoef(a_sub, b_sub)[0, 1])
            if np.isfinite(r):
                corrs[peer] = r

    top_corrs = dict(
        sorted(corrs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    )
    return ObservationalSummary(
        n_total=n_total,
        n_finite=n_finite,
        n_missing_or_non_finite=n_missing,
        mean=mean_val,
        std=std_val,
        min_value=min_val,
        max_value=max_val,
        top_correlations=top_corrs,
    )


class SCMBuilder:
    """Constructs a deeply immutable PartialSCM from observable data and a DiscoveryReport."""

    def fit(
        self,
        data: pd.DataFrame,
        discovery_report: DiscoveryReport,
        *,
        dataset_version: str | None = None,
        assumed_exogenous_roots: tuple[str, ...] = (),
    ) -> PartialSCM:
        """Translate a PAG DiscoveryReport and telemetry into a PartialSCM."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        if not isinstance(discovery_report, DiscoveryReport):
            raise TypeError("discovery_report must be a DiscoveryReport.")

        validate_discovery_report(
            discovery_report,
            row_count=len(data),
            data_columns=tuple(str(column) for column in data.columns),
        )
        window_start, window_end = _resolve_discovery_window(
            row_count=len(data),
            n_rows_input=discovery_report.n_rows_input,
            n_rows_used=discovery_report.n_rows_used,
            n_rows_window=discovery_report.n_rows_window,
            window_start_row=discovery_report.window_start_row,
            window_end_row=discovery_report.window_end_row,
        )
        n_rows_window = window_end - window_start

        window_data = data.iloc[window_start:window_end]
        timestamp_start = discovery_report.window_timestamp_start
        timestamp_end = discovery_report.window_timestamp_end
        if (
            discovery_report.n_rows_window is None
            and discovery_report.window_start_row is None
            and discovery_report.window_end_row is None
            and (timestamp_start is not None or timestamp_end is not None)
        ):
            raise ValueError(
                "Discovery timestamp metadata requires explicit row-window metadata."
            )
        if (timestamp_start is None) != (timestamp_end is None):
            raise ValueError(
                "Discovery timestamp metadata must include both selected-window bounds."
            )
        if timestamp_start is not None:
            window_index = window_data.index
            if (
                not isinstance(window_index, pd.DatetimeIndex)
                or not window_index.is_monotonic_increasing
                or window_index.hasnans
                or timestamp_start != window_index[0].isoformat()
                or timestamp_end != window_index[-1].isoformat()
            ):
                raise ValueError(
                    "Discovery timestamp metadata does not match the selected source-data window."
                )

        roots = tuple(dict.fromkeys(str(r) for r in assumed_exogenous_roots))
        unknown_roots = [r for r in roots if r not in discovery_report.variables]
        if unknown_roots:
            raise ValueError(
                f"assumed_exogenous_roots contains unknown variables: {unknown_roots}."
            )

        dataset_fingerprint = compute_dataset_fingerprint(data)
        if (
            discovery_report.source_dataset_fingerprint is not None
            and discovery_report.source_dataset_fingerprint != dataset_fingerprint
        ):
            raise ValueError(
                "DiscoveryReport source dataset fingerprint does not match the supplied data."
            )

        provenance = DataProvenance(
            n_rows=int(len(data)),
            columns=tuple(str(c) for c in data.columns),
            dtypes={str(c): str(dt) for c, dt in data.dtypes.items()},
            dataset_fingerprint=dataset_fingerprint,
            dataset_version=dataset_version,
            subsampled=discovery_report.subsampled,
            sampling_strategy=discovery_report.sampling_strategy,
        )
        discovery_meta = DiscoveryMetadata(
            status=discovery_report.status,
            algorithm=discovery_report.algorithm,
            ci_test=discovery_report.ci_test,
            alpha=discovery_report.alpha,
            n_rows_input=discovery_report.n_rows_input,
            n_rows_used=discovery_report.n_rows_used,
            enforce_setpoint_tiers=discovery_report.enforce_setpoint_tiers,
            regime_label=discovery_report.regime_label,
            n_rows_window=n_rows_window,
            window_start_row=window_start,
            window_end_row=window_end,
            source_dataset_fingerprint=discovery_report.source_dataset_fingerprint,
            discovery_report_fingerprint=compute_discovery_report_fingerprint(
                discovery_report
            ),
            graph_edges=graph_edge_metadata(discovery_report),
            boundary_evidence=discovery_report.boundary_evidence,
        )
        model_id = _compute_model_id(
            SCHEMA_VERSION, provenance, discovery_meta, roots
        )

        variables = discovery_report.variables
        assumptions = list(discovery_report.assumptions)
        limitations = list(discovery_report.limitations) + [
            "No causal structural equations are fitted; definite PAG edges represent ancestral relationships rather than direct physical mechanisms.",
            "Observational summaries are descriptive only (causal_claim=False) and cannot be interpreted as interventional effects.",
        ]

        if discovery_report.status == "INSUFFICIENT_DATA":
            var_models = {
                var: VariableModel(
                    variable=var,
                    mechanism_status="INSUFFICIENT_DATA",
                    ancestral_spec=AncestralSpec(),
                    mechanism_parents=(),
                    provenance="insufficient_data",
                    observational_summary=_build_observational_summary(
                        window_data, var, variables
                    ),
                )
                for var in variables
            }
            if discovery_report.reason:
                limitations.append(f"Discovery insufficient: {discovery_report.reason}")
            scm = PartialSCM(
                schema_version=SCHEMA_VERSION,
                model_id=model_id,
                status="INSUFFICIENT_DATA",
                regime_label=discovery_report.regime_label,
                data_provenance=provenance,
                discovery_metadata=discovery_meta,
                variables=variables,
                variable_models=var_models,
                assumptions=tuple(assumptions),
                limitations=tuple(limitations),
            )
            validate_discovery_scm_consistency(discovery_report, scm)
            return scm

        # Classify PAG edges per variable without arbitrary orientation
        def_anc: dict[str, list[str]] = {v: [] for v in variables}
        poss_anc: dict[str, list[str]] = {v: [] for v in variables}
        conf: dict[str, list[str]] = {v: [] for v in variables}
        ambig: dict[str, list[str]] = {v: [] for v in variables}
        undir: dict[str, list[str]] = {v: [] for v in variables}

        for edge in discovery_report.edges:
            src, tgt = edge.source, edge.target
            sep, tep = edge.source_endpoint, edge.target_endpoint
            if sep == "TAIL" and tep == "ARROW":
                def_anc[tgt].append(src)
            elif sep == "ARROW" and tep == "TAIL":
                def_anc[src].append(tgt)
            elif sep == "CIRCLE" and tep == "ARROW":
                poss_anc[tgt].append(src)
            elif sep == "ARROW" and tep == "CIRCLE":
                poss_anc[src].append(tgt)
            elif sep == "ARROW" and tep == "ARROW":
                conf[src].append(tgt)
                conf[tgt].append(src)
            elif sep == "CIRCLE" and tep == "CIRCLE":
                ambig[src].append(tgt)
                ambig[tgt].append(src)
            elif sep == "TAIL" and tep == "TAIL":
                undir[src].append(tgt)
                undir[tgt].append(src)
            else:
                raise ValueError(
                    f"Unsupported edge endpoint combination ({sep!r}, {tep!r}) "
                    f"for edge {edge.notation!r}."
                )

        if roots:
            assumptions.append(
                f"Domain-assumed exogenous roots (does not establish intervention identifiability): {list(roots)}."
            )

        var_models: dict[str, VariableModel] = {}
        any_assumed = False

        for var in variables:
            spec = AncestralSpec(
                definite_ancestors=tuple(sorted(set(def_anc[var]))),
                possible_ancestors_or_confounded=tuple(sorted(set(poss_anc[var]))),
                confirmed_confounded_with=tuple(sorted(set(conf[var]))),
                ambiguous_neighbors=tuple(sorted(set(ambig[var]))),
                undirected_neighbors=tuple(sorted(set(undir[var]))),
            )

            if var in roots and not (
                spec.definite_ancestors
                or spec.possible_ancestors_or_confounded
                or spec.confirmed_confounded_with
                or spec.ambiguous_neighbors
                or spec.undirected_neighbors
            ):
                m_status: MechanismStatus = "ASSUMED_EXOGENOUS_ROOT"
                var_prov = "domain_assumed"
                any_assumed = True
            elif spec.confirmed_confounded_with:
                m_status = "CONFOUNDED"
                var_prov = "discovered"
            elif (
                spec.possible_ancestors_or_confounded
                or spec.ambiguous_neighbors
                or spec.undirected_neighbors
            ):
                m_status = "AMBIGUOUS"
                var_prov = "discovered"
            else:
                m_status = "ANCESTRAL_ONLY"
                var_prov = "discovered"

            var_models[var] = VariableModel(
                variable=var,
                mechanism_status=m_status,
                ancestral_spec=spec,
                mechanism_parents=(),
                provenance=var_prov,
                observational_summary=_build_observational_summary(
                    window_data, var, variables
                ),
            )

        scm_status: SCMStatus = "PARTIAL_ASSUMED" if any_assumed else "ANCESTRAL_ONLY"
        scm = PartialSCM(
            schema_version=SCHEMA_VERSION,
            model_id=model_id,
            status=scm_status,
            regime_label=discovery_report.regime_label,
            data_provenance=provenance,
            discovery_metadata=discovery_meta,
            variables=variables,
            variable_models=var_models,
            assumptions=tuple(assumptions),
            limitations=tuple(limitations),
        )
        validate_discovery_scm_consistency(discovery_report, scm)
        return scm
