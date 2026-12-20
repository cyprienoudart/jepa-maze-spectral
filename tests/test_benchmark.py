import numpy as np
import pytest

from jepa_maze_spectral.benchmark import (
    PANELS,
    PAPER,
    Method,
    collapse_noise,
    dimension_cell,
    highest_homology,
    noise_cell,
    noise_cells,
    noise_levels,
    panels_of,
    reference_noise,
    summarize,
)
from jepa_maze_spectral.shapes import LOOPS, VOIDS


def test_noise_grid_follows_the_paper_ranges():
    assert np.allclose(noise_levels("circle"), np.arange(8) * 0.05)
    assert noise_levels("eyeglasses")[-1] == pytest.approx(0.15)
    assert reference_noise("circle") == 0.25
    assert reference_noise("eyeglasses") == pytest.approx(0.15)


def test_panels_score_the_true_hole_counts_except_the_sphere_loop_control():
    for p in PANELS:
        truth = (LOOPS if p.homology == 1 else VOIDS)[p.shape]
        if p.negative_control:
            assert truth == 0 and p.holes == 1
        else:
            assert p.holes == truth
    assert {(p.shape, p.homology) for p in PANELS if p.homology == 2} == {
        ("sphere", 2),
        ("torus", 2),
    }


def test_each_method_runs_up_to_the_highest_homology_it_is_scored_on():
    sphere = panels_of("sphere")
    assert highest_homology(Method("resistance", k=15), sphere) == 1
    assert highest_homology(Method("resistance", k=100), sphere) == 2
    assert highest_homology(Method("euclidean"), sphere) == 2


def test_every_paper_reading_names_a_scored_panel():
    scored = {(p.shape, p.homology, m.family) for p in PANELS for m in p.methods}
    assert set(PAPER) <= scored


def test_collapse_noise_is_where_the_mean_stays_below_the_level():
    sigmas = np.array([0.0, 0.1, 0.2, 0.3])
    assert collapse_noise(sigmas, [1.0, 0.5, 0.0, 0.0]) == 0.2
    assert collapse_noise(sigmas, [1.0, 0.0, 0.3, 0.0]) == 0.3
    assert collapse_noise(sigmas, [1.0, 0.9, 0.8, 0.1]) is None
    assert collapse_noise(sigmas, [0.0, 0.0, 0.0, 0.0]) == 0.0


def test_a_clean_circle_is_detected_by_every_method():
    rows = noise_cell("circle", 0.0, seed=0, n=120)
    assert {row["family"] for row in rows} == {"euclidean", "resistance", "diffusion", "eigenmap"}
    assert all(row["score"] > 0.9 for row in rows)


def test_spectral_distances_cope_with_the_disconnected_linked_circles():
    rows = noise_cell("linked_circles", 0.0, seed=0, n=240)
    graph_based = [row for row in rows if row["family"] in ("resistance", "diffusion")]
    assert graph_based and all(row["score"] > 0.9 for row in graph_based)


def test_dimension_cell_records_the_ambient_dimension():
    rows = dimension_cell(3, seed=0, n=150)
    assert {row["ambient_dim"] for row in rows} == {3}
    assert len(rows) == 4


def test_summarize_averages_seeds_along_the_axis():
    rows = [
        {"method": "a", "sigma": 0.0, "score": 1.0},
        {"method": "a", "sigma": 0.0, "score": 0.5},
        {"method": "a", "sigma": 0.1, "score": 0.0},
        {"method": "a", "sigma": 0.1, "score": 0.0},
    ]
    curve = summarize(rows, ("method",), "sigma")[("a",)]
    assert np.allclose(curve["x"], [0.0, 0.1])
    assert np.allclose(curve["mean"], [0.75, 0.0])
    assert np.allclose(curve["std"], [0.25, 0.0])
    assert curve["seeds"] == 2


def test_noise_cells_carry_both_sample_sizes_to_the_computation():
    cells = noise_cells(["sphere"], 2, [0], n=160, void_n=120)
    assert [cell.name for cell in cells] == ["sphere_sigma0.0000_seed0", "sphere_sigma0.3500_seed0"]
    rows = noise_cell(*cells[0].arguments)
    assert {row["n"] for row in rows if row["homology"] == 1} == {160}
    assert {row["n"] for row in rows if row["homology"] == 2} == {120}


def test_paper_readings_agree_with_their_own_collapse():
    for (shape, _, _), reading in PAPER.items():
        if reading.collapse is not None and reading.collapse <= reference_noise(shape):
            assert reading.reference_score < 0.05
