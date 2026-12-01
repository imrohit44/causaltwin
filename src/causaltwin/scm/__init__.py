"""Structural Causal Model (SCM) representation, identification, and estimation package."""

from __future__ import annotations

from causaltwin.scm.builder import SCMBuilder, compute_dataset_fingerprint
from causaltwin.scm.estimator import (
    CausalEffectEstimate,
    CausalEffectEstimator,
    EffectEstimatorConfig,
)
from causaltwin.scm.identifier import (
    InterventionIdentificationResult,
    InterventionIdentifier,
    is_valid_adjustment_set,
)
from causaltwin.scm.models import (
    AncestralSpec,
    DataProvenance,
    DiscoveryMetadata,
    ObservationalSummary,
    PartialSCM,
    VariableModel,
)

__all__ = [
    "AncestralSpec",
    "CausalEffectEstimate",
    "CausalEffectEstimator",
    "DataProvenance",
    "DiscoveryMetadata",
    "EffectEstimatorConfig",
    "InterventionIdentificationResult",
    "InterventionIdentifier",
    "ObservationalSummary",
    "PartialSCM",
    "SCMBuilder",
    "VariableModel",
    "compute_dataset_fingerprint",
    "is_valid_adjustment_set",
]
