from dataclasses import dataclass

import numpy as np

from jepa_maze_spectral.scores import detection_score, diagrams, euclidean_distances
from jepa_maze_spectral.shapes import noisy_shape
from jepa_maze_spectral.spectral import (
    corrected_resistance,
    diffusion_distance,
    eigenmap_distance,
    knn_graph,
    per_component,
)

POINTS = 1000
VOID_POINTS = 500
AMBIENT_DIM = 50
SEEDS = (0, 1, 2)
NOISE_LEVELS = 8
MAX_NOISE = 0.35
MAX_NOISE_BY_SHAPE = {"eyeglasses": 0.15}
DIMENSIONS = (2, 10, 20, 30, 40, 50)
DIMENSION_SWEEP_SHAPE = "circle"
DIMENSION_SWEEP_NOISE = 0.25
REFERENCE_NOISE = 0.25
COLLAPSE_LEVEL = 0.05


@dataclass(frozen=True)
class Method:
    family: str
    k: int | None = None
    t: int | None = None
    dim: int | None = None

    @property
    def label(self) -> str:
        if self.family == "euclidean":
            return "Euclidean"
        if self.family == "resistance":
            return f"Eff. resist. k={self.k}"
        if self.family == "diffusion":
            return f"Diffusion k={self.k}, t={self.t}"
        return f"Lap. eig. k={self.k}, d={self.dim}"

    def distances(self, points: np.ndarray) -> np.ndarray:
        if self.family == "euclidean":
            return euclidean_distances(points)
        graph = knn_graph(points, self.k)
        if self.family == "resistance":
            return per_component(corrected_resistance, graph)
        if self.family == "diffusion":
            return per_component(lambda part: diffusion_distance(part, self.t), graph)
        return per_component(lambda part: eigenmap_distance(part, self.dim), graph)


EUCLIDEAN = Method("euclidean")


def resistance(k: int) -> Method:
    return Method("resistance", k=k)


def diffusion(k: int, t: int) -> Method:
    return Method("diffusion", k=k, t=t)


def eigenmap(k: int, dim: int) -> Method:
    return Method("eigenmap", k=k, dim=dim)


@dataclass(frozen=True)
class Panel:
    shape: str
    homology: int
    holes: int
    title: str
    methods: tuple[Method, ...]
    negative_control: bool = False


def panel(
    shape, homology, holes, title, resistance_k, diffusion_kt, eigenmap_dim, negative_control=False
) -> Panel:
    methods = (
        EUCLIDEAN,
        resistance(resistance_k),
        diffusion(*diffusion_kt),
        eigenmap(15, eigenmap_dim),
    )
    return Panel(shape, homology, holes, title, methods, negative_control)


PANELS = (
    panel("circle", 1, 1, "Circle (1 loop)", 100, (15, 8), 2),
    panel("eyeglasses", 1, 1, "Eyeglasses (1 loop)", 15, (15, 64), 2),
    panel("sphere", 1, 1, "Sphere (0 loops), s1: low is right", 15, (100, 64), 5, True),
    panel("torus", 1, 2, "Torus (2 loops)", 100, (15, 8), 5),
    panel("linked_circles", 1, 2, "Linked circles (2 loops)", 15, (15, 8), 5),
    panel("sphere", 2, 1, "Sphere (1 void)", 100, (100, 8), 5),
    panel("torus", 2, 1, "Torus (1 void)", 100, (15, 8), 5),
)

DIMENSION_METHODS = (EUCLIDEAN, resistance(100), diffusion(100, 8), eigenmap(15, 2))

SHAPES = tuple(dict.fromkeys(p.shape for p in PANELS))


def noise_levels(shape: str, count: int = NOISE_LEVELS) -> np.ndarray:
    return np.round(np.linspace(0.0, MAX_NOISE_BY_SHAPE.get(shape, MAX_NOISE), count), 6)


def reference_noise(shape: str) -> float:
    return min(REFERENCE_NOISE, MAX_NOISE_BY_SHAPE.get(shape, MAX_NOISE))


def panels_of(shape: str) -> tuple[Panel, ...]:
    return tuple(p for p in PANELS if p.shape == shape)


def highest_homology(method: Method, panels: tuple[Panel, ...]) -> int:
    return max(p.homology for p in panels if method in p.methods)


def score_methods(points, panels: tuple[Panel, ...]) -> list[dict]:
    methods = tuple(dict.fromkeys(m for p in panels for m in p.methods))
    diagrams_by_method = {
        method: diagrams(method.distances(points), maxdim=highest_homology(method, panels))
        for method in methods
    }
    return [
        {
            "homology": p.homology,
            "family": method.family,
            "method": method.label,
            "score": detection_score(diagrams_by_method[method][p.homology], p.holes),
        }
        for p in panels
        for method in p.methods
    ]


def noise_cell(
    shape: str, sigma: float, seed: int, n: int = POINTS, void_n: int = VOID_POINTS
) -> list[dict]:
    rows = []
    for homology, size in ((1, n), (2, void_n)):
        panels = tuple(p for p in panels_of(shape) if p.homology == homology)
        if not panels:
            continue
        points = noisy_shape(shape, size, AMBIENT_DIM, sigma, seed)
        cell = {"shape": shape, "sigma": sigma, "seed": seed, "ambient_dim": AMBIENT_DIM, "n": size}
        rows += [cell | row for row in score_methods(points, panels)]
    return rows


@dataclass(frozen=True)
class NoiseCell:
    shape: str
    sigma: float
    seed: int
    n: int
    void_n: int

    @property
    def name(self) -> str:
        return f"{self.shape}_sigma{self.sigma:.4f}_seed{self.seed}"

    @property
    def arguments(self) -> tuple:
        return (self.shape, self.sigma, self.seed, self.n, self.void_n)


def noise_cells(shapes, levels: int, seeds, n: int, void_n: int) -> list[NoiseCell]:
    return [
        NoiseCell(shape, float(sigma), seed, n, void_n)
        for shape in shapes
        for sigma in noise_levels(shape, levels)
        for seed in seeds
    ]


def dimension_cell(ambient_dim: int, seed: int, n: int = POINTS) -> list[dict]:
    points = noisy_shape(DIMENSION_SWEEP_SHAPE, n, ambient_dim, DIMENSION_SWEEP_NOISE, seed)
    sweep = Panel(DIMENSION_SWEEP_SHAPE, 1, 1, "Circle", DIMENSION_METHODS)
    return [
        {
            "shape": DIMENSION_SWEEP_SHAPE,
            "sigma": DIMENSION_SWEEP_NOISE,
            "seed": seed,
            "ambient_dim": ambient_dim,
            "n": n,
        }
        | row
        for row in score_methods(points, (sweep,))
    ]


def collapse_noise(sigmas, means, level: float = COLLAPSE_LEVEL) -> float | None:
    above = np.flatnonzero(np.asarray(means) >= level)
    if len(above) == 0:
        return float(sigmas[0])
    last = above[-1]
    return None if last == len(sigmas) - 1 else float(sigmas[last + 1])


@dataclass(frozen=True)
class PaperReading:
    collapse: float | None
    reference_score: float


PAPER = {
    ("circle", 1, "euclidean"): PaperReading(0.21, 0.0),
    ("circle", 1, "resistance"): PaperReading(0.35, 1.0),
    ("circle", 1, "diffusion"): PaperReading(None, 1.0),
    ("circle", 1, "eigenmap"): PaperReading(None, 1.0),
    ("eyeglasses", 1, "euclidean"): PaperReading(None, 0.08),
    ("eyeglasses", 1, "resistance"): PaperReading(None, 0.1),
    ("eyeglasses", 1, "diffusion"): PaperReading(None, 0.2),
    ("linked_circles", 1, "euclidean"): PaperReading(0.125, 0.0),
    ("linked_circles", 1, "resistance"): PaperReading(0.3, 0.1),
    ("linked_circles", 1, "diffusion"): PaperReading(None, 0.35),
    ("linked_circles", 1, "eigenmap"): PaperReading(None, 0.2),
    ("sphere", 1, "euclidean"): PaperReading(None, 0.05),
    ("sphere", 1, "resistance"): PaperReading(None, 0.05),
    ("sphere", 1, "diffusion"): PaperReading(None, 0.05),
    ("torus", 1, "euclidean"): PaperReading(0.22, 0.0),
    ("torus", 1, "resistance"): PaperReading(None, 0.1),
    ("torus", 1, "diffusion"): PaperReading(None, 0.15),
    ("sphere", 2, "euclidean"): PaperReading(0.16, 0.0),
    ("sphere", 2, "resistance"): PaperReading(0.27, 0.75),
    ("sphere", 2, "diffusion"): PaperReading(None, 0.85),
    ("torus", 2, "euclidean"): PaperReading(0.17, 0.0),
    ("torus", 2, "resistance"): PaperReading(0.3, 0.1),
    ("torus", 2, "diffusion"): PaperReading(0.35, 0.2),
}

PAPER_DIMENSION = {
    "euclidean": {2: 0.8, 10: 0.5, 20: 0.3, 30: 0.1, 40: 0.0, 50: 0.0},
    "resistance": {2: 0.95, 10: 0.95, 20: 0.95, 30: 0.95, 40: 0.9, 50: 0.95},
    "diffusion": {2: 0.95, 10: 0.95, 20: 0.95, 30: 0.95, 40: 0.9, 50: 0.9},
}


def summarize(rows: list[dict], keys: tuple[str, ...], axis: str) -> dict:
    grouped: dict = {}
    for row in rows:
        group = tuple(row[k] for k in keys)
        grouped.setdefault(group, {}).setdefault(row[axis], []).append(row["score"])
    return {
        group: {
            "x": np.array(sorted(values)),
            "mean": np.array([np.mean(values[x]) for x in sorted(values)]),
            "std": np.array([np.std(values[x]) for x in sorted(values)]),
            "seeds": min(len(v) for v in values.values()),
        }
        for group, values in grouped.items()
    }
