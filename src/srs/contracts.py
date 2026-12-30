"""Typed experiment contracts; these describe data, not validated metrics."""
from dataclasses import dataclass, field
from typing import Any, Literal

OperatorFamily = Literal["directed_load_aware", "undirected_laplacian", "spectral_time_series"]

@dataclass(frozen=True)
class ExperimentMetadata:
    experiment_id: str
    operator_family: OperatorFamily
    sampling_interval_seconds: float
    provenance: str
    missingness_policy: str
    workload_model: str
    notes: str = ""

@dataclass
class FeatureRecord:
    timestamp: str
    features: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class ModelComparison:
    name: Literal["sri_only", "spectral_only", "combined"]
    split_id: str
    metrics: dict[str, float]
