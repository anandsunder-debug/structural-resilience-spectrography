from srs.phase45_capacity_recovery import CapacityRecoveryConfig
from srs.phase46_parallel_benchmark import run_parallel_performance_benchmark


def test_phase46_measures_workers_and_checks_exact_equivalence():
    config = CapacityRecoveryConfig(
        seeds=tuple(range(5)),
        graph_families=("ring",),
        load_levels=(0.65,),
        bootstrap_samples=100,
        workers=1,
    )
    result = run_parallel_performance_benchmark(config, worker_counts=(1, 2), repeats=2)
    assert result["numerical_equivalence_verified"] is True
    assert result["simulation_count_per_run"] == 20
    assert set(result["measurements"]) == {"1", "2"}
    for item in result["measurements"].values():
        assert item["median_wall_seconds"] > 0
        assert item["simulations_per_second"] > 0
        assert item["numerically_identical_across_repeats"] is True
        assert item["numerically_identical_to_first_worker_count"] is True


def test_phase46_rejects_invalid_worker_counts_and_repeats():
    config = CapacityRecoveryConfig(seeds=tuple(range(5)), bootstrap_samples=100)
    for workers, repeats in [((1, 0), 1), ((1, 1), 1), ((1,), 0)]:
        try:
            run_parallel_performance_benchmark(config, workers, repeats)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid benchmark parameters should fail")
