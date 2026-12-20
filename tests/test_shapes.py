import numpy as np
import pytest
from scipy.spatial.distance import pdist

from jepa_maze_spectral.shapes import (
    SHAPES,
    TORUS_CENTER_RADIUS,
    TORUS_TUBE_RADIUS,
    eyeglasses,
    noisy_shape,
    orthonormal_embedding,
    torus,
)


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_clean_embedding_keeps_every_pairwise_distance(name):
    intrinsic = SHAPES[name](200, np.random.default_rng(np.random.SeedSequence(3).spawn(3)[0]))
    embedded = noisy_shape(name, 200, 50, 0.0, seed=3)
    assert embedded.shape == (200, 50)
    np.testing.assert_allclose(pdist(embedded), pdist(intrinsic), atol=1e-10)


def test_embedding_basis_is_orthonormal():
    basis = orthonormal_embedding(3, 20, np.random.default_rng(0))
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)


def test_embedding_refuses_a_smaller_ambient_space():
    with pytest.raises(ValueError):
        orthonormal_embedding(3, 2, np.random.default_rng(0))


def test_noise_is_isotropic_with_the_requested_scale():
    clean = noisy_shape("circle", 2000, 30, 0.0, seed=1)
    noisy = noisy_shape("circle", 2000, 30, 0.2, seed=1)
    noise = noisy - clean
    np.testing.assert_allclose(noise.std(axis=0), 0.2, rtol=0.1)


def test_same_seed_same_cloud_and_other_seed_other_cloud():
    a = noisy_shape("torus", 100, 10, 0.1, seed=7)
    np.testing.assert_array_equal(a, noisy_shape("torus", 100, 10, 0.1, seed=7))
    assert not np.allclose(a, noisy_shape("torus", 100, 10, 0.1, seed=8))


def test_torus_is_uniform_on_the_surface_not_in_angles():
    points = torus(40000, np.random.default_rng(0))
    radial = np.hypot(points[:, 0], points[:, 1])
    cos_tube = (radial - TORUS_CENTER_RADIUS) / TORUS_TUBE_RADIUS
    surface_mean = TORUS_TUBE_RADIUS / (2 * TORUS_CENTER_RADIUS)
    assert abs(cos_tube.mean() - surface_mean) < 0.02


def test_eyeglasses_is_a_closed_curve_with_a_bottleneck_of_0_7():
    points = eyeglasses(1000, np.random.default_rng(0))
    steps = np.linalg.norm(np.diff(np.vstack([points, points[:1]]), axis=0), axis=1)
    assert steps.max() < 1.1 * steps.mean()
    middle = np.abs(points[:, 0]) < 0.3
    np.testing.assert_allclose(np.abs(points[middle, 1]), 0.35)
