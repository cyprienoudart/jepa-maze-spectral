import numpy as np
import pytest

from jepa_maze_spectral.latent import (
    METHODS,
    Method,
    assess,
    h1_diagram,
    margin,
    normalize,
    persistence,
    sector_cuts,
    sweep,
)
from jepa_maze_spectral.maze import MAZES, maxmin

BY_NAME = {m.name: m for m in METHODS}


def free_points(map_name, n, seed=0):
    rng = np.random.default_rng(seed)
    pool = MAZES[map_name].sample_free(6 * n, rng)
    return pool[maxmin(pool, n, rng)]


def lift(points, dim=32, seed=0):
    frame, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(dim, 2)))
    return 1e-3 * points @ frame.T


def test_normalize_centers_and_sets_unit_rms_radius():
    points = np.random.default_rng(0).normal(5.0, 3.0, size=(200, 4))
    scaled = normalize(points)
    assert np.allclose(scaled.mean(axis=0), 0.0)
    assert np.isclose(np.mean(np.sum(scaled**2, axis=1)), 1.0)


def test_normalize_keeps_a_collapsed_cloud_finite():
    assert np.all(normalize(np.ones((10, 3))) == 0.0)


def test_each_sector_cut_removes_one_wedge_around_each_center():
    angles = np.deg2rad(np.arange(360) + 0.5)
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    keeps = sector_cuts(ring, np.zeros((1, 2)), 12, np.deg2rad(60.0))
    assert len(keeps) == 12
    assert all((~keep).sum() == 60 for keep in keeps)
    removed = np.rad2deg(angles[~keeps[3]])
    assert np.all((removed > 60.0) & (removed < 120.0))
    assert len(sector_cuts(ring, np.zeros((2, 2)), 12, np.deg2rad(60.0))) == 24


def test_graph_methods_add_up_the_loops_of_disconnected_components():
    angles = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    two = np.concatenate([circle, circle + 100.0])
    diagram = h1_diagram(two, Method("resistance", "resistance", 5))
    assert persistence(diagram, 2) > 0.5 * persistence(diagram, 1) > 0


def test_margin_handles_a_cut_with_no_loop():
    assert margin(1.0, 0.0) == float("inf")
    assert margin(0.0, 0.0) == 0.0
    assert margin(2.0, 0.5) == 4.0


@pytest.mark.parametrize("name", ["resistance", "diffusion", "geodesic_k10"])
def test_a_tiny_latent_of_the_pillar_map_holds_its_loop(name):
    positions = free_points("pillar", 300)
    result = assess(lift(positions), positions, MAZES["pillar"], BY_NAME[name])
    assert result["detected"] and result["held"]


@pytest.mark.parametrize("name", ["resistance", "geodesic_k10"])
def test_the_u_map_has_no_loop(name):
    positions = free_points("u", 300)
    result = assess(lift(positions), positions, MAZES["u"], BY_NAME[name])
    assert not result["detected"]


def test_a_shuffled_latent_loses_the_null():
    positions = free_points("pillar", 300)
    noise = np.random.default_rng(1).normal(size=(300, 32))
    result = assess(noise, positions, MAZES["pillar"], BY_NAME["resistance"])
    assert not result["held"]


def test_sweep_needs_half_of_the_k_values():
    held = {"detected": True, "held": True}
    missed = {"detected": False, "held": False}
    results = [{"method": "rips", **held}] + [
        {"method": f"geodesic_k{k}", **(held if k < 10 else missed)} for k in (5, 10, 20, 40)
    ]
    assert not sweep(results)["held"]
    results[2] = {"method": "geodesic_k10", **held}
    assert sweep(results)["held"]
