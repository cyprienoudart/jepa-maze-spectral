import numpy as np
import pytest

from jepa_maze_spectral.data import (
    LONG_BAR,
    collect_trajectories,
    collect_uniform,
    h1_persistence,
    load_trajectories,
    load_uniform,
    path,
    save,
)
from jepa_maze_spectral.maze import IMAGE, MAZES, RADIUS, SIZE, maxmin

PILLAR = MAZES["pillar"]


def test_the_three_maps_share_one_size_and_differ_in_blocks():
    assert {m.loops for m in MAZES.values()} == {0, 1, 2}
    for maze in MAZES.values():
        assert maze.background().shape == (IMAGE, IMAGE)
        for x0, y0, x1, y1 in maze.blocks:
            assert 0 <= x0 < x1 <= SIZE and 0 <= y0 < y1 <= SIZE


def test_walls_and_pillar_are_not_free():
    points = np.array([[4.0, 4.0], [0.1, 4.0], [4.0, 7.9], [2.0, 2.0], [3.0 - RADIUS / 2, 4.0]])
    assert PILLAR.is_free(points).tolist() == [False, False, False, True, False]


def test_a_step_into_the_pillar_stops_at_its_side():
    position = np.array([[2.5, 4.0]])
    for _ in range(5):
        position = PILLAR.step(position, np.array([[1.0, 0.0]]))
    assert PILLAR.is_free(position).all()
    assert 3.0 - RADIUS - 0.05 < position[0, 0] <= 3.0 - RADIUS


def test_a_diagonal_step_slides_along_the_wall():
    position = PILLAR.step(np.array([[1.0, 0.35]]), np.array([[1.0, -1.0]]))
    assert position[0, 0] > 1.3
    assert position[0, 1] > RADIUS


def test_random_walks_stay_in_free_space():
    for maze in MAZES.values():
        positions, actions = maze.random_walks(20, 50, np.random.default_rng(0))
        assert positions.shape == (20, 51, 2) and actions.shape == (20, 50, 2)
        assert maze.is_free(positions).all()
        assert np.abs(actions).max() <= 1.0


def test_render_draws_the_agent_where_it_is():
    image = PILLAR.render(np.array([1.0, 7.0]))
    assert image.shape == (IMAGE, IMAGE) and image.dtype == np.uint8
    rows, cols = np.nonzero(image > 128)
    assert cols.mean() == pytest.approx(7.5, abs=0.25)
    assert rows.mean() == pytest.approx(7.5, abs=0.25)
    assert image[32, 32] == 128
    assert image[60, 60] == 0


def test_walking_around_the_pillar_costs_more_than_the_straight_line():
    points = np.array([[2.0, 4.0], [6.0, 4.0], [1.0, 1.0], [7.0, 1.0]])
    walk = PILLAR.walking_distances(points)
    assert walk[0, 1] > 4.0 + 0.5
    assert walk[0, 1] == pytest.approx(walk[1, 0])
    assert walk[2, 3] == pytest.approx(6.0, rel=0.03)


def test_the_u_wall_forces_the_long_way_round():
    walk = MAZES["u"].walking_distances(np.array([[2.0, 1.0], [6.0, 1.0]]))
    assert walk[0, 1] > 10.0


def test_maxmin_spreads_points():
    rng = np.random.default_rng(0)
    pool = np.concatenate([rng.normal(0, 0.01, (500, 2)), [[5.0, 5.0]]])
    chosen = maxmin(pool, 2, rng)
    assert 500 in chosen


@pytest.mark.parametrize("name", sorted(MAZES))
def test_true_positions_have_the_map_number_of_loops(name):
    uniform = collect_uniform(MAZES[name], 8000, 600, seed=0)
    bars = h1_persistence(uniform.positions)
    assert np.sum(bars >= LONG_BAR) == MAZES[name].loops


def test_saved_data_loads_back(tmp_path):
    trajectories = collect_trajectories(PILLAR, 3, 4, seed=0)
    save(trajectories, path("pillar", "train", tmp_path))
    loaded = load_trajectories("pillar", "train", tmp_path)
    assert loaded.images.shape == (3, 5, IMAGE, IMAGE)
    np.testing.assert_array_equal(loaded.positions, trajectories.positions)
    uniform = collect_uniform(PILLAR, 200, 20, seed=0)
    save(uniform, path("pillar", "uniform", tmp_path))
    assert load_uniform("pillar", tmp_path).walk.shape == (20, 20)
    with pytest.raises(KeyError):
        load_trajectories("pillar", "test", tmp_path)
