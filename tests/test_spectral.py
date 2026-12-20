import numpy as np
import pytest
import scipy.linalg
import scipy.sparse

from jepa_maze_spectral.spectral import (
    corrected_resistance,
    diffusion_distance,
    eigenmap_distance,
    knn_graph,
    laplacian_spectrum,
    naive_resistance,
    per_component,
)


def graph(n, edges):
    adjacency = np.zeros((n, n))
    for i, j in edges:
        adjacency[i, j] = adjacency[j, i] = 1.0
    return adjacency


def path(n):
    return graph(n, [(i, i + 1) for i in range(n - 1)])


def cycle(n):
    return graph(n, [(i, (i + 1) % n) for i in range(n)])


def triangle_with_tail():
    return graph(5, [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)])


def random_connected_graph(n=30, seed=0):
    rng = np.random.default_rng(seed)
    adjacency = cycle(n)
    upper = np.triu(rng.random((n, n)) < 0.15, k=1)
    adjacency = np.maximum(adjacency, (upper | upper.T).astype(float))
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def noisy_circle(n=200, seed=0):
    rng = np.random.default_rng(seed)
    angles = 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.cos(angles), np.sin(angles)]) + 0.05 * rng.normal(size=(n, 2))


def test_knn_graph_is_symmetric_unweighted_and_reaches_k_neighbours():
    x = noisy_circle()
    adjacency = knn_graph(x, k=5)
    assert scipy.sparse.issparse(adjacency)
    dense = adjacency.toarray()
    assert np.array_equal(dense, dense.T)
    assert set(np.unique(dense)) == {0.0, 1.0}
    assert np.all(np.diag(dense) == 0)
    assert dense.sum(axis=1).min() >= 5


def test_knn_graph_keeps_a_link_when_only_one_side_chose_it():
    x = np.array([[0.0], [1.0], [1.1], [5.0]])
    dense = knn_graph(x, k=1).toarray()
    assert dense[3, 2] == 1.0 and dense[2, 3] == 1.0


def test_a_disconnected_graph_is_refused():
    x = np.vstack([noisy_circle(50), noisy_circle(50) + 100.0])
    adjacency = knn_graph(x, k=5)
    for distance in (naive_resistance, corrected_resistance, laplacian_spectrum):
        with pytest.raises(ValueError, match="connected"):
            distance(adjacency)


def test_naive_resistance_on_a_path_is_the_hop_count():
    n = 6
    expected = np.abs(np.subtract.outer(np.arange(n), np.arange(n))).astype(float)
    assert np.allclose(naive_resistance(path(n)), expected)


def test_naive_resistance_on_a_cycle_is_two_arcs_in_parallel():
    n = 7
    hops = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    expected = hops * (n - hops) / n
    assert np.allclose(naive_resistance(cycle(n)), expected)


def von_luxburg_correction(adjacency):
    naive = naive_resistance(adjacency)
    degrees = adjacency.sum(axis=1)
    corrected = (
        naive
        - 1.0 / degrees[:, None]
        - 1.0 / degrees[None, :]
        + 2.0 * adjacency / np.outer(degrees, degrees)
    )
    np.fill_diagonal(corrected, 0.0)
    return corrected


@pytest.mark.parametrize(
    "adjacency",
    [path(5), cycle(8), triangle_with_tail(), random_connected_graph(seed=1)],
    ids=["path", "cycle", "triangle-with-tail", "random"],
)
def test_closed_form_matches_the_pseudo_inverse_definition(adjacency):
    assert np.allclose(corrected_resistance(adjacency), von_luxburg_correction(adjacency))


def test_corrected_resistance_on_a_cycle():
    n = 9
    linear = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    hops = np.minimum(linear, n - linear)
    expected = hops * (n - hops) / n - 1.0 + (hops == 1) / 2.0
    np.fill_diagonal(expected, 0.0)
    assert np.allclose(corrected_resistance(cycle(n)), expected)


def test_paper_counterexample_values_and_triangle_inequality_failure():
    naive = naive_resistance(triangle_with_tail())
    corrected = corrected_resistance(triangle_with_tail())
    assert np.allclose([naive[0, 4], naive[0, 2], naive[2, 4]], [8 / 3, 2 / 3, 2.0])
    assert np.allclose([corrected[0, 4], corrected[0, 2], corrected[2, 4]], [7 / 6, 1 / 6, 2 / 3])
    assert corrected[0, 4] > corrected[0, 2] + corrected[2, 4]
    root = np.sqrt(corrected)
    assert root[0, 4] <= root[0, 2] + root[2, 4]


def test_distinct_nodes_can_be_at_zero_corrected_and_one_step_diffusion_distance():
    assert np.isclose(corrected_resistance(path(3))[0, 2], 0.0)
    assert np.isclose(diffusion_distance(path(3), t=1)[0, 2], 0.0)


def transition_diffusion(adjacency, t):
    degrees = adjacency.sum(axis=1)
    powered = np.linalg.matrix_power(adjacency / degrees[:, None], t) / np.sqrt(degrees)[None, :]
    gaps = powered[:, None, :] - powered[None, :, :]
    return np.sqrt(degrees.sum()) * np.linalg.norm(gaps, axis=2)


@pytest.mark.parametrize("t", [0, 1, 2, 8])
def test_spectral_diffusion_matches_the_transition_matrix_definition(t):
    adjacency = random_connected_graph(seed=2)
    assert np.allclose(diffusion_distance(adjacency, t), transition_diffusion(adjacency, t))


def squared_diffusion_at_half_step(spectrum, steps):
    weights = (1.0 - spectrum.eigenvalues) ** steps
    scaled = spectrum.eigenvectors / np.sqrt(spectrum.degrees)[:, None]
    gaps = scaled[:, None, :] - scaled[None, :, :]
    return spectrum.volume * np.einsum("ijl,l->ij", gaps**2, weights)


def test_corrected_resistance_sums_diffusion_distances_from_t_equal_one():
    adjacency = random_connected_graph(seed=3)
    spectrum = laplacian_spectrum(adjacency)
    assert np.max(np.abs(1.0 - spectrum.eigenvalues)) < 0.99
    total = sum(squared_diffusion_at_half_step(spectrum, steps) for steps in range(2, 3000))
    assert np.allclose(total / spectrum.volume, corrected_resistance(adjacency))
    assert np.allclose(
        squared_diffusion_at_half_step(spectrum, 8), diffusion_distance(adjacency, 4) ** 2
    )


def test_eigenmap_distance_uses_the_first_nontrivial_eigenvectors():
    adjacency = cycle(12)
    distance = eigenmap_distance(adjacency, dim=2)
    spectrum = laplacian_spectrum(adjacency)
    embedding = spectrum.eigenvectors[:, :2]
    assert np.allclose(distance[0, 6], np.linalg.norm(embedding[0] - embedding[6]))
    radii = np.linalg.norm(embedding - embedding.mean(axis=0), axis=1)
    assert np.allclose(radii, radii[0])
    with pytest.raises(ValueError):
        eigenmap_distance(adjacency, dim=0)


def all_distances(adjacency):
    return {
        "naive resistance": naive_resistance(adjacency),
        "corrected resistance": corrected_resistance(adjacency),
        "diffusion t=8": diffusion_distance(adjacency, t=8),
        "eigenmaps d=2": eigenmap_distance(adjacency, dim=2),
    }


def test_every_distance_is_a_symmetric_non_negative_matrix_with_zero_diagonal():
    adjacency = knn_graph(noisy_circle(), k=10)
    for name, distance in all_distances(adjacency).items():
        assert distance.shape == (200, 200), name
        assert np.allclose(distance, distance.T), name
        assert np.all(np.diag(distance) == 0), name
        assert distance.min() >= -1e-10, name


def triangle_violation(distance):
    through = distance[:, :, None] + distance[None, :, :]
    return np.max(distance[:, None, :] - through)


def test_triangle_inequality_holds_where_the_distance_is_a_metric():
    adjacency = random_connected_graph(seed=4)
    metrics = {
        "naive resistance": naive_resistance(adjacency),
        "root of corrected resistance": np.sqrt(corrected_resistance(adjacency)),
        "diffusion t=8": diffusion_distance(adjacency, t=8),
        "eigenmaps d=2": eigenmap_distance(adjacency, dim=2),
    }
    for name, distance in metrics.items():
        assert triangle_violation(distance) <= 1e-10, name


def test_invalid_graphs_are_refused():
    with pytest.raises(ValueError, match="symmetric"):
        corrected_resistance(np.triu(cycle(5)))
    looped = cycle(5)
    looped[0, 0] = 1.0
    with pytest.raises(ValueError, match="self-loops"):
        corrected_resistance(looped)
    with pytest.raises(ValueError, match="non-negative"):
        diffusion_distance(cycle(5), t=-1)


def test_per_component_matches_each_component_and_separates_them():
    first, second = cycle(6), path(4)
    adjacency = scipy.linalg.block_diag(first, second)
    distances = per_component(corrected_resistance, adjacency)
    assert np.allclose(distances[:6, :6], corrected_resistance(first))
    assert np.allclose(distances[6:, 6:], corrected_resistance(second))
    assert np.all(np.isinf(distances[:6, 6:])) and np.all(np.isinf(distances[6:, :6]))


def test_per_component_equals_the_distance_on_a_connected_graph():
    adjacency = random_connected_graph(seed=5)
    expected = diffusion_distance(adjacency, 4)
    assert np.allclose(per_component(lambda a: diffusion_distance(a, 4), adjacency), expected)
