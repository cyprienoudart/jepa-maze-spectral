import numpy as np
import pytest

from jepa_maze_spectral.latent import h1_diagram
from jepa_maze_spectral.projection import (
    LATENT_METHOD,
    PROJECTION_METHOD,
    PROJECTIONS,
    Projection,
    checkviz_colors,
    distortions,
    loop_balance,
    loop_count,
    project,
    shape_cloud,
    verdict,
)


def ring(n, center=(0.0, 0.0), radius=1.0):
    angles = 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.cos(angles), np.sin(angles)]) * radius + np.asarray(center)


def test_loop_count_reads_one_two_or_no_loops_from_the_diagram():
    rng = np.random.default_rng(0)
    assert loop_count(h1_diagram(ring(80), PROJECTION_METHOD)) == 1
    two = np.concatenate([ring(80), ring(80, (5.0, 0.0))])
    assert loop_count(h1_diagram(two, PROJECTION_METHOD)) == 2
    assert loop_count(h1_diagram(rng.normal(size=(150, 2)), PROJECTION_METHOD)) == 0


def test_latent_method_counts_the_loop_of_a_noisy_circle_in_high_dimension():
    assert loop_count(h1_diagram(shape_cloud("circle", 0, 300), LATENT_METHOD)) == 1


def test_loop_balance_splits_kept_lost_and_created():
    assert loop_balance(2, 1) == {"kept": 1, "lost": 1, "created": 0}
    assert loop_balance(0, 1) == {"kept": 0, "lost": 0, "created": 1}
    assert loop_balance(1, 1) == {"kept": 1, "lost": 0, "created": 0}


def test_verdict_confronts_the_projection_with_the_latent():
    assert verdict(True, True) == "faithful"
    assert verdict(True, False) == "lost"
    assert verdict(False, True) == "created"
    assert verdict(False, False) == "absent"


def test_projections_cover_pca_and_three_seeds_of_umap_and_tsne():
    names = [p.name for p in PROJECTIONS]
    assert names == ["pca", "umap_s0", "umap_s1", "umap_s2", "tsne_s0", "tsne_s1", "tsne_s2"]


@pytest.mark.parametrize("family", ["pca", "umap", "tsne"])
def test_projection_is_two_dimensional_and_reproducible(family):
    points = shape_cloud("circle", 0, 120)
    first = project(points, Projection(family, 1))
    assert first.shape == (120, 2)
    assert np.allclose(first, project(points, Projection(family, 1)))


def test_unknown_projection_family_is_refused():
    with pytest.raises(KeyError):
        project(shape_cloud("circle", 0, 50), Projection("isomap", 0))


def test_an_isometric_projection_has_no_distortion():
    flat = np.random.default_rng(0).uniform(size=(100, 2))
    points = np.column_stack([flat, np.zeros((100, 3))])
    scores, pointwise = distortions(points, points[:, :2])
    assert scores["trustworthiness"] == pytest.approx(1.0)
    assert scores["continuity"] == pytest.approx(1.0)
    assert np.allclose(pointwise["false"], 0.0)
    assert np.allclose(pointwise["missing"], 0.0)


def test_distortions_are_reproducible():
    points = shape_cloud("circle", 0, 150)
    projected = project(points, Projection("pca", 0))
    first, _ = distortions(points, projected)
    second, _ = distortions(points, projected)
    assert first == second


def test_folding_a_circle_onto_a_segment_creates_false_neighbours():
    points = ring(100)
    _, pointwise = distortions(points, np.column_stack([points[:, 0], np.zeros(100)]))
    assert pointwise["false"].max() > 0.2


def test_checkviz_colours_white_red_blue_and_dark():
    colours = checkviz_colors(np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0, 1.0]))
    assert np.allclose(colours[0], [1, 1, 1])
    assert np.allclose(colours[1], [1, 0, 0])
    assert np.allclose(colours[2], [0, 0, 1])
    assert np.allclose(colours[3], [0, 0, 0])
    assert np.allclose(checkviz_colors(np.zeros(3), np.zeros(3)), 1.0)
