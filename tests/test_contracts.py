import pytest
from srs.contracts import ExperimentMetadata, FeatureRecord
from srs.fusion import combine_feature_records

def test_fusion_keeps_feature_families_separate():
    a = FeatureRecord("t0", {"sri_load": 0.8})
    b = FeatureRecord("t0", {"spectral_energy": 1.2})
    out = combine_feature_records(a, b)
    assert out.features == {"sri_load": 0.8, "spectral_energy": 1.2}
    assert out.metadata["fusion_status"] == "unvalidated_feature_concatenation"

def test_fusion_rejects_misaligned_records():
    with pytest.raises(ValueError):
        combine_feature_records(FeatureRecord("t0"), FeatureRecord("t1"))

def test_fusion_rejects_duplicate_feature_names():
    with pytest.raises(ValueError):
        combine_feature_records(FeatureRecord("t0", {"x": 1}), FeatureRecord("t0", {"x": 2}))
