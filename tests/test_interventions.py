import numpy as np
import pytest

from srs.interventions import (
    RedundantDependencyConfig,
    apply_redundant_dependency_intervention,
)


def test_group_a_adds_requested_edges_without_removing_or_reweighting_existing():
    adjacency = np.array([
        [0.0, 0.5, 0.0, 0.5],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])
    result = apply_redundant_dependency_intervention(
        adjacency, RedundantDependencyConfig(additions=2, seed=19)
    )
    changed = result["adjacency"]
    assert np.count_nonzero(changed) == np.count_nonzero(adjacency) + 2
    assert np.all(changed[adjacency > 0] == adjacency[adjacency > 0])
    assert np.all(changed[adjacency == 0] >= 0)
    assert len(result["edges_added"]) == 2
    assert result["metadata"]["original_edges_preserved"] is True


def test_group_a_is_deterministic_and_does_not_mutate_input():
    adjacency = np.zeros((5, 5), dtype=float)
    adjacency[0, 1] = adjacency[1, 2] = adjacency[2, 3] = adjacency[3, 4] = 1
    before = adjacency.copy()
    config = RedundantDependencyConfig(additions=2, seed=7)
    first = apply_redundant_dependency_intervention(adjacency, config)
    second = apply_redundant_dependency_intervention(adjacency, config)
    assert np.array_equal(first["adjacency"], second["adjacency"])
    assert first["edges_added"] == second["edges_added"]
    assert np.array_equal(adjacency, before)


@pytest.mark.parametrize("matrix", [
    np.zeros((2, 2)),
    np.array([[0.0, -1.0], [0.0, 0.0]]),
    np.array([[0.0, np.nan], [0.0, 0.0]]),
    np.array([[1.0, 0.0], [0.0, 0.0]]),
])
def test_group_a_rejects_invalid_graphs(matrix):
    with pytest.raises(ValueError):
        apply_redundant_dependency_intervention(matrix)


def test_group_a_rejects_too_many_additions():
    with pytest.raises(ValueError, match="exceed available"):
        apply_redundant_dependency_intervention(
            np.zeros((3, 3)), RedundantDependencyConfig(additions=7)
        )
