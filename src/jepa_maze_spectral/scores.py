"""Persistence diagrams of point clouds or distance matrices, and the hole detection score."""

import numpy as np
from ripser import ripser
from scipy.spatial.distance import pdist, squareform

MIN_DEATH_BIRTH_RATIO = 1.25


def euclidean_distances(points: np.ndarray) -> np.ndarray:
    return squareform(pdist(points))


def diagrams(distances: np.ndarray, maxdim: int = 1) -> list[np.ndarray]:
    finite = np.isfinite(distances)
    capped = np.where(finite, distances, 2 * distances[finite].max())
    return ripser(capped, maxdim=maxdim, distance_matrix=True)["dgms"]


def rips_diagrams(points: np.ndarray, maxdim: int = 1) -> list[np.ndarray]:
    return diagrams(euclidean_distances(points), maxdim=maxdim)


def passes_ratio_threshold(diagram: np.ndarray, min_ratio: float = MIN_DEATH_BIRTH_RATIO) -> bool:
    births, deaths = diagram[:, 0], diagram[:, 1]
    with np.errstate(divide="ignore"):
        ratios = np.where(births > 0, deaths / births, np.inf)
    return bool(np.any(ratios > min_ratio))


def detection_score(
    diagram: np.ndarray, holes: int, min_ratio: float = MIN_DEATH_BIRTH_RATIO
) -> float:
    if holes == 0:
        return 1.0 - detection_score(diagram, 1, min_ratio)
    if not passes_ratio_threshold(diagram, min_ratio):
        return 0.0
    persistence = np.sort(diagram[:, 1] - diagram[:, 0])[::-1]
    if len(persistence) < holes:
        return 0.0
    if len(persistence) == holes:
        return 1.0
    last, next_one = persistence[holes - 1], persistence[holes]
    return float((last - next_one) / last)
