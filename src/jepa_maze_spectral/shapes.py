"""Reference shapes of the synthetic benchmark, noisy and embedded in R^d."""

from collections.abc import Callable

import numpy as np

CIRCLE_RADIUS = 1.0
TORUS_TUBE_RADIUS = 1.0
TORUS_CENTER_RADIUS = 2.0
EYEGLASSES_CENTER_OFFSET = 1.5
EYEGLASSES_BOTTLENECK = 0.7


def circle(n: int, rng: np.random.Generator) -> np.ndarray:
    angles = 2 * np.pi * np.arange(n) / n
    return CIRCLE_RADIUS * np.column_stack([np.cos(angles), np.sin(angles)])


def linked_circles(n: int, rng: np.random.Generator) -> np.ndarray:
    first = circle(n // 2, rng)
    second = circle(n - n // 2, rng)
    flat = np.column_stack([first, np.zeros(len(first))])
    upright = np.column_stack([second[:, 0] + CIRCLE_RADIUS, np.zeros(len(second)), second[:, 1]])
    return np.concatenate([flat, upright])


def eyeglasses(n: int, rng: np.random.Generator) -> np.ndarray:
    half_gap = EYEGLASSES_BOTTLENECK / 2
    cut = np.arcsin(half_gap / CIRCLE_RADIUS)
    arc_length = CIRCLE_RADIUS * (2 * np.pi - 2 * cut)
    joint = EYEGLASSES_CENTER_OFFSET - CIRCLE_RADIUS * np.cos(cut)
    bridge_length = 2 * joint
    total = 2 * arc_length + 2 * bridge_length
    s = total * np.arange(n) / n

    left = s < arc_length
    bottom = (s >= arc_length) & (s < arc_length + bridge_length)
    right = (s >= arc_length + bridge_length) & (s < 2 * arc_length + bridge_length)
    top = s >= 2 * arc_length + bridge_length

    left_angle = cut + s / CIRCLE_RADIUS
    right_angle = cut + (s - arc_length - bridge_length) / CIRCLE_RADIUS
    x = np.select(
        [left, bottom, right, top],
        [
            -EYEGLASSES_CENTER_OFFSET + CIRCLE_RADIUS * np.cos(left_angle),
            -joint + (s - arc_length),
            EYEGLASSES_CENTER_OFFSET - CIRCLE_RADIUS * np.cos(right_angle),
            joint - (s - 2 * arc_length - bridge_length),
        ],
    )
    y = np.select(
        [left, bottom, right, top],
        [
            CIRCLE_RADIUS * np.sin(left_angle),
            np.full(n, -half_gap),
            -CIRCLE_RADIUS * np.sin(right_angle),
            np.full(n, half_gap),
        ],
    )
    return np.column_stack([x, y])


def sphere(n: int, rng: np.random.Generator) -> np.ndarray:
    points = rng.standard_normal((n, 3))
    return CIRCLE_RADIUS * points / np.linalg.norm(points, axis=1, keepdims=True)


def torus(n: int, rng: np.random.Generator) -> np.ndarray:
    r, big_r = TORUS_TUBE_RADIUS, TORUS_CENTER_RADIUS
    tube_angles = np.empty(0)
    while len(tube_angles) < n:
        candidates = 2 * np.pi * rng.random(2 * n)
        accepted = rng.random(2 * n) < (big_r + r * np.cos(candidates)) / (big_r + r)
        tube_angles = np.concatenate([tube_angles, candidates[accepted]])
    tube_angles = tube_angles[:n]
    ring_angles = 2 * np.pi * rng.random(n)
    radial = big_r + r * np.cos(tube_angles)
    return np.column_stack(
        [radial * np.cos(ring_angles), radial * np.sin(ring_angles), r * np.sin(tube_angles)]
    )


SHAPES: dict[str, Callable[[int, np.random.Generator], np.ndarray]] = {
    "circle": circle,
    "linked_circles": linked_circles,
    "eyeglasses": eyeglasses,
    "sphere": sphere,
    "torus": torus,
}

LOOPS = {"circle": 1, "linked_circles": 2, "eyeglasses": 1, "sphere": 0, "torus": 2}
VOIDS = {"sphere": 1, "torus": 1}


def orthonormal_embedding(intrinsic_dim: int, ambient_dim: int, rng: np.random.Generator):
    if ambient_dim < intrinsic_dim:
        raise ValueError(f"Cannot embed R^{intrinsic_dim} isometrically in R^{ambient_dim}.")
    basis, _ = np.linalg.qr(rng.standard_normal((ambient_dim, intrinsic_dim)))
    return basis


def noisy_shape(name: str, n: int, ambient_dim: int, sigma: float, seed: int) -> np.ndarray:
    shape_rng, basis_rng, noise_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    )
    points = SHAPES[name](n, shape_rng)
    embedded = points @ orthonormal_embedding(points.shape[1], ambient_dim, basis_rng).T
    return embedded + sigma * noise_rng.standard_normal(embedded.shape)
