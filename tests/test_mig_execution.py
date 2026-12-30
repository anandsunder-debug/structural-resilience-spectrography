from srs.mig_execution import (
    MIG_VERSION, PHASE45_CAPABILITY, build_phase45_seed_job,
    validate_phase45_seed_job,
)


def test_phase45_job_uses_mig_v01_invoke_envelope():
    job = build_phase45_seed_job(17, {"experiment_seed": 20261230})
    payload = validate_phase45_seed_job(job)
    assert job["header"]["mig_version"] == MIG_VERSION
    assert job["capability"] == PHASE45_CAPABILITY
    assert job["header"]["idempotency_key"] == "phase45:20261230:17"
    assert payload["seed"] == 17


def test_phase45_job_rejects_wrong_capability():
    job = build_phase45_seed_job(17, {"experiment_seed": 20261230})
    job["capability"] = "srs.unknown"
    try:
        validate_phase45_seed_job(job)
    except ValueError as exc:
        assert "unsupported experiment capability" in str(exc)
    else:
        raise AssertionError("invalid capability should be rejected")


def test_phase45_job_requires_deadline():
    job = build_phase45_seed_job(17, {"experiment_seed": 20261230})
    job["header"]["deadline_ms"] = 0
    try:
        validate_phase45_seed_job(job)
    except ValueError as exc:
        assert "deadline_ms" in str(exc)
    else:
        raise AssertionError("missing deadline should be rejected")
