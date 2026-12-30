"""Experimental feature-fusion boundary.

No canonical composite score is defined here. Keep feature families separate until
units, orientation, calibration, missingness, and validation protocol are frozen.
"""
from .contracts import FeatureRecord

def combine_feature_records(sri: FeatureRecord, spectral: FeatureRecord) -> FeatureRecord:
    if sri.timestamp != spectral.timestamp:
        raise ValueError("Feature records must share an aligned timestamp")
    overlap = set(sri.features) & set(spectral.features)
    if overlap:
        raise ValueError(f"Duplicate feature keys: {sorted(overlap)}")
    return FeatureRecord(
        timestamp=sri.timestamp,
        features={**sri.features, **spectral.features},
        metadata={"fusion_status": "unvalidated_feature_concatenation"},
    )
