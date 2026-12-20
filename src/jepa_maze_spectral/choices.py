from dataclasses import dataclass

import numpy as np
import scipy.linalg
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA

from jepa_maze_spectral.scores import detection_score, diagrams, euclidean_distances
from jepa_maze_spectral.shapes import LOOPS, VOIDS, noisy_shape
from jepa_maze_spectral.spectral import (
    corrected_resistance,
    diffusion_distance,
    eigenmap_distance,
    knn_graph,
    laplacian_spectrum,
    naive_resistance,
    per_component,
)

POINTS = 1000
AMBIENT_DIM = 50
SEEDS = (0, 1, 2)
NOISE_GRID = tuple(float(s) for s in np.round(np.linspace(0.0, 0.35, 8), 6))

SPECTRUM_KS = (15, 100)
SPECTRUM_NOISE = (0.0, 0.1, 0.25)
SPECTRUM_TS = (8, 64)
CIRCLE_PAIR = 2

RESISTANCE_KS = (15, 100)

SENSITIVITY_SHAPES = ("circle", "torus")
SENSITIVITY_NOISE = (0.1, 0.2, 0.3)
KS = (5, 10, 15, 30, 100)
TS = (2, 8, 32, 64)
PCA_AXES = (2, 10, 20)
HOLD_FRACTION = 0.9
HOLD_FLOOR = 0.3

CONCENTRATION_DIMS = (2, 10, 20, 50)
CLEAN_CIRCLE_DEATH_SQUARED = 3.0

EIGENMAP_DIMS = (2, 10, 20, 30, 40, 50)
EIGENMAP_NOISE = 0.25
EIGENMAP_K = 15
EIGENMAP_AXES = 2
NORMALIZATIONS = ("symmetric", "random_walk", "unnormalized")

VOID_NOISE = {"sphere": (0.2, 0.25, 0.3), "torus": (0.05, 0.15, 0.25)}


@dataclass(frozen=True)
class Distance:
    family: str
    k: int | None = None
    t: int | None = None
    axes: int | None = None
    normalization: str | None = None

    @property
    def label(self) -> str:
        if self.family == "euclidean":
            return "Euclidean"
        if self.family == "pca":
            return f"PCA {self.axes} + Euclidean"
        if self.family == "diffusion":
            return f"Diffusion k={self.k}, t={self.t}"
        if self.family == "eigenmap":
            return f"Lap. eig. {self.normalization} k={self.k}, d={self.axes}"
        return f"{self.family.replace('_', ' ').capitalize()} k={self.k}"

    def distances(self, points: np.ndarray) -> np.ndarray:
        if self.family == "euclidean":
            return euclidean_distances(points)
        if self.family == "pca":
            return euclidean_distances(PCA(n_components=self.axes).fit_transform(points))
        graph = knn_graph(points, self.k)
        return per_component(self._graph_distance, graph)

    def _graph_distance(self, adjacency: np.ndarray) -> np.ndarray:
        if self.family == "corrected_resistance":
            return corrected_resistance(adjacency)
        if self.family == "corrected_resistance_root":
            return np.sqrt(corrected_resistance(adjacency))
        if self.family == "naive_resistance":
            return naive_resistance(adjacency)
        if self.family == "diffusion":
            return diffusion_distance(adjacency, self.t)
        if self.family == "eigenmap":
            return eigenmap_with(adjacency, self.axes, self.normalization)
        raise ValueError(f"Unknown distance family {self.family!r}.")


def eigenmap_with(adjacency: np.ndarray, axes: int, normalization: str) -> np.ndarray:
    if normalization == "symmetric":
        return eigenmap_distance(adjacency, axes)
    if normalization == "random_walk":
        spectrum = laplacian_spectrum(adjacency)
        coordinates = spectrum.eigenvectors[:, :axes] / np.sqrt(spectrum.degrees)[:, None]
        return squareform(pdist(coordinates))
    if normalization == "unnormalized":
        dense = np.asarray(adjacency, dtype=float)
        _, vectors = scipy.linalg.eigh(np.diag(dense.sum(axis=1)) - dense)
        return squareform(pdist(vectors[:, 1 : axes + 1]))
    raise ValueError(f"Unknown normalization {normalization!r}.")


def coordinate_weights(eigenvalues: np.ndarray, family: str, t: int | None = None) -> np.ndarray:
    if family == "diffusion":
        return (1.0 - eigenvalues) ** t
    if family == "corrected_resistance":
        return (1.0 - eigenvalues) / np.sqrt(eigenvalues)
    if family == "naive_resistance":
        return 1.0 / np.sqrt(eigenvalues)
    raise ValueError(f"Unknown weighting {family!r}.")


def leading_share(weights: np.ndarray, count: int = CIRCLE_PAIR) -> float:
    squared = np.asarray(weights) ** 2
    return float(squared[:count].sum() / squared.sum())


WEIGHTINGS = (
    ("naive_resistance", None),
    ("corrected_resistance", None),
    *(("diffusion", t) for t in SPECTRUM_TS),
)


def spectrum_cell(k: int, sigma: float, seed: int, n: int = POINTS) -> list[dict]:
    points = noisy_shape("circle", n, AMBIENT_DIM, sigma, seed)
    spectrum = laplacian_spectrum(knn_graph(points, k))
    eigenvalues = spectrum.eigenvalues
    row = {
        "k": k,
        "sigma": sigma,
        "seed": seed,
        "n": n,
        "eigenvalues": eigenvalues.tolist(),
        "shares": {
            weighting_label(family, t): leading_share(coordinate_weights(eigenvalues, family, t))
            for family, t in WEIGHTINGS
        },
    }
    return [row]


def weighting_label(family: str, t: int | None) -> str:
    return f"{family} t={t}" if t is not None else family


def score_rows(
    points: np.ndarray, distances, homology: int, holes: int, keep_diagram: bool = False
) -> list[dict]:
    rows = []
    for distance in distances:
        diagram = diagrams(distance.distances(points), maxdim=homology)[homology]
        kept = {"diagram": diagram.tolist()} if keep_diagram else {}
        rows.append(
            kept
            | {
                "family": distance.family,
                "method": distance.label,
                "k": distance.k,
                "t": distance.t,
                "axes": distance.axes,
                "normalization": distance.normalization,
                "homology": homology,
                "score": detection_score(diagram, holes),
                "top_bars": top_bars(diagram).tolist(),
            }
        )
    return rows


def top_bars(diagram: np.ndarray, count: int = 3) -> np.ndarray:
    finite = diagram[np.isfinite(diagram[:, 1])]
    order = np.argsort(finite[:, 0] - finite[:, 1])
    return finite[order[:count]]


def persistence_ratio(bars) -> float:
    bars = np.asarray(bars, dtype=float).reshape(-1, 2)
    if len(bars) < 2:
        return 0.0
    persistence = bars[:, 1] - bars[:, 0]
    return float(persistence[1] / persistence[0])


RESISTANCE_DISTANCES = tuple(
    Distance(family, k=k)
    for k in RESISTANCE_KS
    for family in ("naive_resistance", "corrected_resistance", "corrected_resistance_root")
)


def resistance_cell(sigma: float, seed: int, n: int = POINTS) -> list[dict]:
    points = noisy_shape("circle", n, AMBIENT_DIM, sigma, seed)
    cell = {"shape": "circle", "sigma": sigma, "seed": seed, "n": n}
    return [cell | row for row in score_rows(points, RESISTANCE_DISTANCES, 1, 1, keep_diagram=True)]


SENSITIVITY_DISTANCES = (
    Distance("euclidean"),
    *(Distance("pca", axes=a) for a in PCA_AXES),
    *(Distance("corrected_resistance", k=k) for k in KS),
    *(Distance("diffusion", k=k, t=t) for k in KS for t in TS),
)


def sensitivity_cell(shape: str, sigma: float, seed: int, n: int = POINTS) -> list[dict]:
    points = noisy_shape(shape, n, AMBIENT_DIM, sigma, seed)
    cell = {"shape": shape, "sigma": sigma, "seed": seed, "n": n}
    return [cell | row for row in score_rows(points, SENSITIVITY_DISTANCES, 1, LOOPS[shape])]


def holding_settings(means: dict, fraction: float = HOLD_FRACTION, floor: float = HOLD_FLOOR):
    best = max(means.values())
    if best < floor:
        return set()
    return {setting for setting, mean in means.items() if mean >= fraction * best}


def nearest_neighbor_distances(distances: np.ndarray) -> np.ndarray:
    masked = distances + np.diag(np.full(len(distances), np.inf))
    return masked.min(axis=1)


def predicted_death(ambient_dim: int, sigma: float) -> float:
    return float(np.sqrt(CLEAN_CIRCLE_DEATH_SQUARED + 2 * ambient_dim * sigma**2))


def concentration_cell(ambient_dim: int, sigma: float, seed: int, n: int = POINTS) -> list[dict]:
    points = noisy_shape("circle", n, ambient_dim, sigma, seed)
    distances = euclidean_distances(points)
    diagram = diagrams(distances, maxdim=1)[1]
    bars = top_bars(diagram, 1)
    birth, death = bars[0] if len(bars) else (np.nan, np.nan)
    nearest = float(np.median(nearest_neighbor_distances(distances)))
    pairwise = float(np.median(distances[np.triu_indices(n, 1)]))
    row = {
        "ambient_dim": ambient_dim,
        "sigma": sigma,
        "seed": seed,
        "n": n,
        "nearest": nearest,
        "pairwise": pairwise,
        "concentration": nearest / pairwise,
        "birth": float(birth),
        "death": float(death),
        "predicted_death": predicted_death(ambient_dim, sigma),
        "score": detection_score(diagram, 1),
    }
    return [row]


EIGENMAP_DISTANCES = tuple(
    Distance("eigenmap", k=EIGENMAP_K, axes=EIGENMAP_AXES, normalization=name)
    for name in NORMALIZATIONS
)


def degree_variation(points: np.ndarray, k: int = EIGENMAP_K) -> float:
    degrees = np.asarray(knn_graph(points, k).sum(axis=1)).ravel()
    return float(degrees.std() / degrees.mean())


def eigenmap_cell(ambient_dim: int, seed: int, n: int = POINTS) -> list[dict]:
    points = noisy_shape("circle", n, ambient_dim, EIGENMAP_NOISE, seed)
    cell = {
        "shape": "circle",
        "sigma": EIGENMAP_NOISE,
        "ambient_dim": ambient_dim,
        "seed": seed,
        "n": n,
        "degree_variation": degree_variation(points),
    }
    return [cell | row for row in score_rows(points, EIGENMAP_DISTANCES, 1, 1)]


VOID_DISTANCES = {
    "sphere": (Distance("corrected_resistance", k=100), Distance("diffusion", k=100, t=8)),
    "torus": (Distance("corrected_resistance", k=100), Distance("diffusion", k=15, t=8)),
}


def void_cell(shape: str, sigma: float, seed: int, method: int, n: int = POINTS) -> list[dict]:
    points = noisy_shape(shape, n, AMBIENT_DIM, sigma, seed)
    cell = {"shape": shape, "sigma": sigma, "seed": seed, "n": n}
    distance = VOID_DISTANCES[shape][method]
    return [cell | row for row in score_rows(points, (distance,), 2, VOIDS[shape])]
