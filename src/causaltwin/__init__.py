"""CausalTwin: Industrial causal intelligence engine."""

from __future__ import annotations

__version__ = "0.1.0"

from causaltwin.engineer_graph import EngineerDeclaredDAG, EngineerDeclaredEdge
from causaltwin.investigation import (
    EngineerDeclaredGraphReference,
    Investigation,
    InvestigationEvent,
    ObservationalGraphReference,
    VariableMapping,
)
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
    "EngineerDeclaredDAG",
    "EngineerDeclaredEdge",
    "Investigation",
    "InvestigationEvent",
    "VariableMapping",
    "ObservationalGraphReference",
    "EngineerDeclaredGraphReference",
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
