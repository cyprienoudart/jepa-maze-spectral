import numpy as np
import pytest

from jepa_maze_spectral.choices import (
    RESISTANCE_DISTANCES,
    SENSITIVITY_DISTANCES,
    VOID_DISTANCES,
    Distance,
    concentration_cell,
    coordinate_weights,
    eigenmap_cell,
    eigenmap_with,
    holding_settings,
    leading_share,
    nearest_neighbor_distances,
    persistence_ratio,
    predicted_death,
    resistance_cell,
    sensitivity_cell,
    spectrum_cell,
    top_bars,
    void_cell,
)
from jepa_maze_spectral.spectral import corrected_resistance, laplacian_spectrum, naive_resistance


def cycle(n):
    adjacency = np.zeros((n, n))
    for i in range(n):
        adjacency[i, (i + 1) % n] = adjacency[(i + 1) % n, i] = 1.0
    return adjacency


def triangle_with_tail():
    adjacency = np.zeros((5, 5))
    for i, j in [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)]:
        adjacency[i, j] = adjacency[j, i] = 1.0
    return adjacency


def test_coordinate_weights_rebuild_both_resistances_from_the_spectrum():
    adjacency = triangle_with_tail()
    spectrum = laplacian_spectrum(adjacency)
    for family, reference in (
        ("naive_resistance", naive_resistance),
        ("corrected_resistance", corrected_resistance),
    ):
        weights = coordinate_weights(spectrum.eigenvalues, family)
        embedding = spectrum.eigenvectors * weights / np.sqrt(spectrum.degrees)[:, None]
        rebuilt = ((embedding[:, None, :] - embedding[None, :, :]) ** 2).sum(axis=2)
        assert np.allclose(rebuilt, reference(adjacency))


def test_diffusion_weights_decay_faster_with_more_steps():
    eigenvalues = np.linspace(0.01, 0.9, 20)
    short, long = (coordinate_weights(eigenvalues, "diffusion", t) for t in (2, 64))
    assert np.all(np.diff(short) < 0)
    assert leading_share(long) > leading_share(short)
    with pytest.raises(ValueError):
        coordinate_weights(eigenvalues, "unknown")


def test_leading_share_is_the_squared_weight_on_the_first_pair():
    assert leading_share(np.array([1.0, 1.0, 0.0, 0.0])) == 1.0
    assert leading_share(np.array([1.0, 1.0, 1.0, 1.0])) == 0.5


def test_the_three_eigenmap_normalizations_agree_on_a_regular_graph():
    adjacency = cycle(40)
    symmetric = eigenmap_with(adjacency, 2, "symmetric")
    random_walk = eigenmap_with(adjacency, 2, "random_walk")
    unnormalized = eigenmap_with(adjacency, 2, "unnormalized")
    assert np.allclose(random_walk, symmetric / np.sqrt(2))
    assert np.allclose(unnormalized, symmetric)
    with pytest.raises(ValueError):
        eigenmap_with(adjacency, 2, "unknown")


def test_random_walk_eigenmaps_divide_by_the_square_root_of_the_degree():
    adjacency = triangle_with_tail()
    spectrum = laplacian_spectrum(adjacency)
    coordinates = spectrum.eigenvectors[:, :1] / np.sqrt(spectrum.degrees)[:, None]
    expected = np.abs(coordinates - coordinates.T)
    assert np.allclose(eigenmap_with(adjacency, 1, "random_walk"), expected)


def test_top_bars_are_sorted_by_persistence_and_skip_infinite_bars():
    diagram = np.array([[0.0, 1.0], [0.5, 3.0], [0.2, np.inf], [1.0, 1.5]])
    assert np.array_equal(top_bars(diagram, 2), [[0.5, 3.0], [0.0, 1.0]])
    assert persistence_ratio(top_bars(diagram)) == pytest.approx(1.0 / 2.5)
    assert persistence_ratio([[0.0, 1.0]]) == 0.0


def test_holding_settings_keep_the_near_best_and_need_a_floor():
    means = {"a": 0.9, "b": 0.85, "c": 0.5}
    assert holding_settings(means) == {"a", "b"}
    assert holding_settings({"a": 0.2, "b": 0.19}) == set()


def test_nearest_neighbor_distances_ignore_the_point_itself():
    points = np.array([[0.0], [1.0], [3.0]])
    distances = np.abs(points - points.T)
    assert np.array_equal(nearest_neighbor_distances(distances), [1.0, 1.0, 2.0])


def test_clean_circle_rips_loop_dies_at_the_predicted_chord():
    row = concentration_cell(10, 0.0, 0, n=300)[0]
    assert predicted_death(10, 0.0) == pytest.approx(np.sqrt(3))
    assert row["death"] == pytest.approx(np.sqrt(3), abs=0.02)
    assert row["birth"] == pytest.approx(2 * np.sin(np.pi / 300), rel=0.01)
    assert row["score"] == 1.0


def test_noise_concentrates_distances_in_high_dimension():
    low, high = (concentration_cell(d, 0.2, 0, n=200)[0] for d in (2, 50))
    assert high["concentration"] > 3 * low["concentration"]
    assert high["predicted_death"] == pytest.approx(np.sqrt(3 + 2 * 50 * 0.04))


def test_distance_labels_are_unique_and_unknown_families_fail():
    for distances in (SENSITIVITY_DISTANCES, RESISTANCE_DISTANCES):
        labels = [d.label for d in distances]
        assert len(labels) == len(set(labels))
    with pytest.raises(ValueError, match="Unknown"):
        Distance("unknown", k=5).distances(np.random.default_rng(0).normal(size=(30, 3)))


def test_cells_run_end_to_end_on_small_inputs():
    spectrum = spectrum_cell(10, 0.1, 0, n=80)[0]
    assert len(spectrum["eigenvalues"]) == 79
    assert set(spectrum["shares"]) == {
        "naive_resistance",
        "corrected_resistance",
        "diffusion t=8",
        "diffusion t=64",
    }
    resistance = resistance_cell(0.1, 0, n=120)
    assert {r["method"] for r in resistance} == {d.label for d in RESISTANCE_DISTANCES}
    assert all("diagram" in r for r in resistance)
    sensitivity = sensitivity_cell("circle", 0.1, 0, n=120)
    assert len(sensitivity) == len(SENSITIVITY_DISTANCES)
    assert all(0.0 <= r["score"] <= 1.0 for r in sensitivity)
    eigenmaps = eigenmap_cell(10, 0, n=80)
    assert {r["normalization"] for r in eigenmaps} == {"symmetric", "random_walk", "unnormalized"}
    void = void_cell("sphere", 0.1, 0, 1, n=120)
    assert void[0]["method"] == VOID_DISTANCES["sphere"][1].label
    assert void[0]["homology"] == 2
