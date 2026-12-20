import numpy as np
import pytest

from jepa_maze_spectral.prh import (
    canonical_correlations,
    cells,
    positive_graph,
    procrustes_disparity,
)


def ring_walks(n=40, length=200, seed=0):
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, size=(n, 1)) + np.cumsum(
        rng.normal(0, 0.15, size=(n, length + 1)), axis=1
    )
    return 4.0 + 3.0 * np.stack([np.cos(angles), np.sin(angles)], axis=-1)


def test_cells_number_the_grid_row_by_row():
    assert cells(np.array([[0.1, 0.1], [0.1, 0.6], [0.6, 0.1], [7.99, 7.99]])).tolist() == [
        0,
        1,
        16,
        255,
    ]


def test_the_spectral_embedding_is_centred_and_whitened_under_the_marginal():
    graph = positive_graph(ring_walks())
    _, embedding = graph.spectrum(4)
    p = graph.marginal
    assert np.allclose(p @ embedding, 0.0, atol=1e-8)
    assert np.allclose(embedding.T @ (p[:, None] * embedding), np.eye(4), atol=1e-8)


def test_the_first_two_eigenfunctions_of_a_ring_are_its_cosine_and_sine():
    walks = ring_walks()
    graph = positive_graph(walks)
    _, embedding = graph.spectrum(2)
    points = walks.reshape(-1, 2)
    rows = graph.locate(points)
    angle = np.arctan2(points[:, 1] - 4.0, points[:, 0] - 4.0)
    harmonics = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    assert canonical_correlations(embedding[rows], harmonics).min() > 0.95


def test_the_graph_keeps_its_largest_component_and_locates_missing_cells_as_minus_one():
    main = np.array([[[0.2, 0.2], [0.7, 0.2], [1.2, 0.2], [0.7, 0.2]]])
    stray = np.array([[[6.2, 6.2], [6.7, 6.2], [6.2, 6.2], [6.7, 6.2]]])
    graph = positive_graph(np.concatenate([main, main, stray]))
    assert graph.nodes.tolist() == [0, 16, 32]
    assert np.isclose(graph.pairs.sum(), 1.0)
    assert graph.locate(np.array([[0.7, 0.2], [6.2, 6.2]])).tolist() == [1, -1]


def test_the_dimension_must_leave_out_the_trivial_eigenvector():
    graph = positive_graph(ring_walks())
    with pytest.raises(ValueError):
        graph.spectrum(len(graph.nodes))


def test_canonical_correlations_are_one_for_an_invertible_linear_map_and_small_for_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 5))
    assert np.allclose(canonical_correlations(x, x @ rng.normal(size=(5, 5)) + 3.0), 1.0)
    assert canonical_correlations(x, rng.normal(size=(2000, 5))).max() < 0.15


def test_canonical_correlations_ignore_a_collapsed_direction():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 3))
    padded = np.concatenate([x, np.zeros((500, 2))], axis=1)
    assert len(canonical_correlations(padded, x)) == 3


def test_procrustes_ignores_rotation_scale_and_shift_but_not_shear():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    assert procrustes_disparity(2.5 * x @ rotation + 1.0, x) < 1e-10
    assert procrustes_disparity(x @ np.diag([1.0, 1.0, 10.0]), x) > 0.3
