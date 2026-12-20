import numpy as np
import pytest

from jepa_maze_spectral.geometry import (
    WINDOW,
    bottleneck,
    cell_centers,
    geodesic_spearman,
    jaggedness,
    moving_average,
    path_length,
    pick_anchors,
    route_ends,
    routes,
    spearman_interval,
)
from jepa_maze_spectral.maze import MAZES


def walk_between(maze, a, b):
    return maze.walking_distances(np.stack([a, b]))[0, 1]


def test_moving_average_keeps_only_full_windows():
    path = np.arange(20, dtype=float)[:, None] * np.ones((1, 3))
    smooth = moving_average(path, 5)
    assert smooth.shape == (16, 3)
    assert np.allclose(smooth[:, 0], np.arange(2, 18))


def test_moving_average_refuses_a_path_shorter_than_the_window():
    with pytest.raises(ValueError):
        moving_average(np.zeros((WINDOW - 1, 2)))


def test_jaggedness_of_a_straight_path_only_counts_the_trimmed_ends():
    n = 100
    path = np.linspace(0, 1, n)[:, None] * np.array([[3.0, 4.0]])
    assert jaggedness(path) == pytest.approx((n - 1) / (n - WINDOW))


def test_jaggedness_grows_with_a_zigzag():
    t = np.arange(100, dtype=float)
    zigzag = np.stack([t, 3.0 * (t % 2)], axis=1)
    assert jaggedness(zigzag) > 3.0


def test_jaggedness_is_scale_invariant():
    path = np.random.default_rng(0).normal(size=(50, 4)).cumsum(axis=0)
    assert jaggedness(1e-4 * path) == pytest.approx(jaggedness(path))


def test_bottleneck_of_identical_diagrams_is_zero():
    diagram = np.array([[0.1, 0.5], [0.2, 0.3]])
    assert bottleneck(diagram, diagram) == 0.0


def test_bottleneck_to_an_empty_diagram_is_half_the_longest_bar():
    diagram = np.array([[0.1, 0.5], [0.2, 0.3]])
    assert bottleneck(diagram, np.empty((0, 2))) == pytest.approx(0.2)
    assert bottleneck(np.empty((0, 2)), diagram) == pytest.approx(0.2)


def test_bottleneck_matches_a_shifted_point_and_sends_noise_to_the_diagonal():
    first = np.array([[0.0, 1.0], [0.40, 0.42]])
    second = np.array([[0.05, 1.1]])
    assert bottleneck(first, second) == pytest.approx(0.1)


def test_bottleneck_prefers_the_diagonal_when_points_are_far_apart():
    first = np.array([[0.0, 0.2]])
    second = np.array([[5.0, 5.4]])
    assert bottleneck(first, second) == pytest.approx(0.2)


def test_geodesic_spearman_is_one_along_a_straight_corridor():
    positions = np.stack([np.linspace(0.5, 7.5, 80), np.full(80, 0.5)], axis=1)
    walk = MAZES["pillar"].walking_distances(positions)
    anchors = pick_anchors(len(positions), 10)
    latents = 3.0 * positions @ np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])
    assert geodesic_spearman(latents, walk, anchors) > 0.99
    assert geodesic_spearman(latents, walk, anchors, local=1.0) > 0.98


def test_geodesic_spearman_drops_when_the_latent_ignores_the_wall():
    centers = cell_centers(MAZES["u"])
    walk = MAZES["u"].walking_distances(centers)
    anchors = pick_anchors(len(centers), 20)
    assert geodesic_spearman(centers, walk, anchors) < 0.95


def test_pick_anchors_draws_distinct_frames():
    anchors = pick_anchors(300, 150)
    assert len(np.unique(anchors)) == 150
    assert len(pick_anchors(20, 150)) == 20


def test_spearman_interval_brackets_the_estimate():
    rng = np.random.default_rng(1)
    x = rng.normal(size=12)
    y = x + rng.normal(scale=0.5, size=12)
    interval = spearman_interval(x, y, draws=500)
    assert interval.low <= interval.value <= interval.high
    assert spearman_interval(x, 2 * x, draws=200).low == pytest.approx(1.0)


def test_route_stays_free_and_is_no_longer_than_the_walk():
    maze = MAZES["u"]
    start, goal = np.array([1.5, 0.5]), np.array([6.5, 0.5])
    route = maze.route(start, goal, 0.1)
    assert np.allclose(route[0], start) and np.allclose(route[-1], goal)
    assert maze.is_free(route).all()
    walk = maze.walking_distances(np.stack([start, goal]))[0, 1]
    assert np.linalg.norm(goal - start) < path_length(route) <= walk
    assert np.max(np.linalg.norm(np.diff(route, axis=0), axis=1)) <= 0.1 + 1e-9


def test_route_ends_start_with_the_longest_walk_and_keep_long_pairs():
    maze = MAZES["two_pillars"]
    ends = route_ends(maze)
    longest = walk_between(maze, *ends[0])
    centers = cell_centers(maze)
    assert longest == pytest.approx(maze.walking_distances(centers).max())
    assert len(ends) == 5
    assert all(walk_between(maze, a, b) >= longest / 2 - 1e-9 for a, b in ends[1:])


def test_routes_of_the_true_positions_are_smooth():
    for path in routes(MAZES["pillar"]):
        assert 1.0 < jaggedness(path) < 1.3
