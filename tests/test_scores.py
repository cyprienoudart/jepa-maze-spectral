import numpy as np
import pytest
from ripser import ripser

from jepa_maze_spectral.scores import (
    detection_score,
    diagrams,
    euclidean_distances,
    rips_diagrams,
)
from jepa_maze_spectral.shapes import noisy_shape


def test_a_clean_circle_in_the_plane_scores_close_to_one():
    h1 = rips_diagrams(noisy_shape("circle", 200, 2, 0.0, seed=0))[1]
    assert detection_score(h1, 1) > 0.95


def test_a_sphere_has_no_persistent_loop():
    h1 = rips_diagrams(noisy_shape("sphere", 300, 3, 0.0, seed=0))[1]
    assert detection_score(h1, 0) > 0.8
    assert detection_score(h1, 1) < 0.2


def test_a_sphere_has_one_persistent_void():
    h2 = rips_diagrams(noisy_shape("sphere", 150, 3, 0.0, seed=0), maxdim=2)[2]
    assert detection_score(h2, 1) > 0.9


def test_two_linked_circles_have_two_loops():
    h1 = rips_diagrams(noisy_shape("linked_circles", 200, 3, 0.0, seed=0))[1]
    assert detection_score(h1, 2) > 0.9


def test_score_is_the_relative_gap_after_the_m_th_bar():
    diagram = np.array([[1.0, 5.0], [1.0, 2.0], [1.0, 4.0]])
    assert detection_score(diagram, 1) == pytest.approx((4 - 3) / 4)
    assert detection_score(diagram, 2) == pytest.approx((3 - 1) / 3)


def test_score_without_enough_or_with_exactly_enough_bars():
    diagram = np.array([[1.0, 2.0], [1.0, 3.0]])
    assert detection_score(diagram, 3) == 0.0
    assert detection_score(diagram, 2) == 1.0
    assert detection_score(np.empty((0, 2)), 1) == 0.0
    assert detection_score(np.empty((0, 2)), 0) == 1.0


def test_low_death_birth_ratios_zero_the_score():
    diagram = np.array([[1.0, 1.24], [1.0, 1.01]])
    assert detection_score(diagram, 1) == 0.0
    assert detection_score(diagram, 0) == 1.0
    assert detection_score(diagram, 1, min_ratio=1.1) == pytest.approx((0.24 - 0.01) / 0.24)


def test_one_high_ratio_keeps_every_bar():
    diagram = np.array([[1.0, 1.3], [1.0, 1.2]])
    assert detection_score(diagram, 1) == pytest.approx((0.3 - 0.2) / 0.3)


def test_distance_matrix_input_matches_points_input():
    points = noisy_shape("circle", 100, 5, 0.05, seed=2)
    np.testing.assert_allclose(rips_diagrams(points)[1], ripser(points)["dgms"][1], rtol=1e-6)


def test_infinite_distances_become_twice_the_largest_finite_one():
    distances = euclidean_distances(noisy_shape("circle", 60, 2, 0.0, seed=0))
    far = distances.copy()
    far[0, 1] = far[1, 0] = np.inf
    capped = distances.copy()
    capped[0, 1] = capped[1, 0] = 2 * distances.max()
    np.testing.assert_allclose(diagrams(far)[1], diagrams(capped)[1])
