"""Offline causal evaluation harness for CausalTwin."""

from __future__ import annotations

from causaltwin.evaluation.benchmark import (
    LatentProjectedGraph,
    compute_pairwise_jaccard_stability,
    derive_latent_projected_edges,
    run_benchmark,
    run_regime_evaluation,
    score_discovery_report,
    verify_scm_ambiguity_preservation,
)
from causaltwin.evaluation.effect_evaluation import (
    DEFAULT_INTERVENTION_SPECS,
    InterventionEvalSpec,
    evaluate_single_intervention,
    run_effect_evaluation,
    write_effect_evaluation_json,
)

__all__ = [
    "DEFAULT_INTERVENTION_SPECS",
    "InterventionEvalSpec",
    "LatentProjectedGraph",
    "compute_pairwise_jaccard_stability",
    "derive_latent_projected_edges",
    "evaluate_single_intervention",
    "run_benchmark",
    "run_regime_evaluation",
    "run_effect_evaluation",
    "score_discovery_report",
    "verify_scm_ambiguity_preservation",
    "write_effect_evaluation_json",
]
