from dataclasses import replace

from srs.phase45_capacity_recovery import (
    CapacityRecoveryConfig,
    run_capacity_aware_recovery_experiment,
)


def test_serial_and_parallel_phase45_are_numerically_identical():
    base = CapacityRecoveryConfig(
        seeds=tuple(range(5)),
        graph_families=("ring", "star"),
        load_levels=(0.65,),
        bootstrap_samples=100,
        workers=1,
    )
    serial = run_capacity_aware_recovery_experiment(base)
    parallel = run_capacity_aware_recovery_experiment(replace(base, workers=2))
    assert serial["scenarios"] == parallel["scenarios"]
    assert serial["arm_means"] == parallel["arm_means"]
    assert serial["contrasts"] == parallel["contrasts"]
    assert serial["difference_in_differences"] == parallel["difference_in_differences"]


def test_phase45_worker_count_must_be_positive():
    config = CapacityRecoveryConfig(seeds=tuple(range(5)), workers=0)
    try:
        config.validate()
    except ValueError as exc:
        assert "workers" in str(exc)
    else:
        raise AssertionError("zero workers should be rejected")
