import math

import numpy as np

from jepa_maze_spectral.maze import MAZES, maxmin
from jepa_maze_spectral.track import TRACKED, assess_if_detected, checkpoints, onset

BY_NAME = {m.name: m for m in TRACKED}


def free_points(map_name, n, seed=0):
    rng = np.random.default_rng(seed)
    pool = MAZES[map_name].sample_free(6 * n, rng)
    return pool[maxmin(pool, n, rng)]


def lift(points, dim=32, seed=0):
    frame, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(dim, 2)))
    return 1e-3 * points @ frame.T


def test_tracks_resistance_and_rips_only():
    assert set(BY_NAME) == {"resistance", "rips"}


def test_onset_gives_the_first_step_and_the_step_held_to_the_end():
    steps = [0, 1, 3, 10, 30, 100]
    assert onset(steps, [False, True, False, True, True, True]) == (1, 10)
    assert onset(steps, [False, True, True, True, True, False]) == (1, None)
    assert onset(steps, [False] * 6) == (None, None)
    assert onset(steps, [True] * 6) == (0, 0)


def test_checkpoints_are_sorted_by_step(tmp_path):
    for step in (2000, 0, 33):
        (tmp_path / f"step_{step:05d}.pt").touch()
    assert [step for step, _ in checkpoints(tmp_path)] == [0, 33, 2000]


def test_a_tiny_latent_of_the_pillar_map_is_held_with_its_null():
    positions = free_points("pillar", 300)
    result = assess_if_detected(lift(positions), positions, MAZES["pillar"], BY_NAME["resistance"])
    assert result["held"] and len(result["cut_persistence"]) == 12


def test_an_undetected_latent_skips_the_null():
    positions = free_points("pillar", 300)
    noise = np.random.default_rng(1).normal(size=(300, 32))
    result = assess_if_detected(noise, positions, MAZES["pillar"], BY_NAME["resistance"])
    assert not result["detected"] and not result["held"]
    assert math.isnan(result["margin"]) and "cut_persistence" not in result
