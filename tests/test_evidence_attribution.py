import numpy as np
import pytest

from srs.evidence_attribution import evaluate_evidence_attribution


def test_structural_dominance_when_architecture_is_more_predictive():
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(30), 4)
    latent = rng.normal(size=30)
    y = np.repeat((latent > 0).astype(float), 4)
    architecture = np.repeat(1 / (1 + np.exp(-3 * latent)), 4)
    telemetry = np.clip(architecture + rng.normal(0, 0.32, len(y)), 0.01, 0.99)
    combined = np.clip(architecture * 0.95 + telemetry * 0.05, 0.01, 0.99)
    result = evaluate_evidence_attribution(
        y, architecture, telemetry, combined, groups=groups,
        bootstrap_samples=300, seed=7,
    )
    assert result["sample_count"] == 120
    assert result["independent_group_count"] == 30
    assert result["metrics"]["architecture_only"]["brier_score"] < result["metrics"]["telemetry_only"]["brier_score"]
    assert result["evidence_state"] in {
        "structural_dominant", "structural_contribution", "insufficient_evidence"
    }


def test_complementary_sources_are_detected():
    rng = np.random.default_rng(8)
    groups = np.repeat(np.arange(40), 3)
    a, b = rng.normal(size=40), rng.normal(size=40)
    y = np.repeat((a + b > 0).astype(float), 3)
    p_a = np.repeat(1 / (1 + np.exp(-1.1 * a)), 3)
    p_b = np.repeat(1 / (1 + np.exp(-1.1 * b)), 3)
    p_ab = np.repeat(1 / (1 + np.exp(-1.6 * (a + b))), 3)
    result = evaluate_evidence_attribution(
        y, p_a, p_b, p_ab, groups=groups, bootstrap_samples=300, seed=9,
    )
    assert result["evidence_state"] == "complementary_evidence"


def test_rejects_invalid_probabilities():
    y = np.array([0, 1] * 6, dtype=float)
    p = np.full(12, 0.5)
    with pytest.raises(ValueError, match="probabilities"):
        evaluate_evidence_attribution(y, p, p, np.full(12, 1.2), bootstrap_samples=200)


def test_requires_multiple_independent_groups():
    y = np.array([0, 1] * 6, dtype=float)
    p = np.linspace(0.1, 0.9, 12)
    with pytest.raises(ValueError, match="five independent"):
        evaluate_evidence_attribution(
            y, p, p, p, groups=np.zeros(12), bootstrap_samples=200
        )
