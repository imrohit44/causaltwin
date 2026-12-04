"""CausalTwin: Industrial causal intelligence engine."""

from __future__ import annotations

__version__ = "0.1.0"

from causaltwin.specification import (
    FACTORY_DATASET_SPECIFICATION,
    DatasetCapabilityAssessment,
    DatasetSpecification,
    EventFieldSpecification,
    EventSpecification,
    OperationCapability,
    TimeSpecification,
    VariableSpecification,
    VariableValidation,
    assess_dataset_capabilities,
    factory_dataset_specification,
)

__all__ = [
    "__version__",
    "FACTORY_DATASET_SPECIFICATION",
    "DatasetCapabilityAssessment",
    "DatasetSpecification",
    "EventFieldSpecification",
    "EventSpecification",
    "OperationCapability",
    "TimeSpecification",
    "VariableSpecification",
    "VariableValidation",
    "assess_dataset_capabilities",
    "factory_dataset_specification",
]
