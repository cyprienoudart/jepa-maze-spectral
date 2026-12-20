from dataclasses import dataclass

import numpy as np
import scipy.linalg
from scipy.sparse.csgraph import connected_components
from scipy.spatial import procrustes

from jepa_maze_spectral.maze import SIZE

CELL = 0.5
RANK_TOLERANCE = 1e-6


def cells(positions: np.ndarray, cell: float = CELL) -> np.ndarray:
    side = int(np.ceil(SIZE / cell))
    ij = np.clip(np.floor(np.asarray(positions) / cell).astype(np.int64), 0, side - 1)
    return ij[..., 0] * side + ij[..., 1]


@dataclass(frozen=True)
class PositiveGraph:
    nodes: np.ndarray
    pairs: np.ndarray
    cell: float

    @property
    def marginal(self) -> np.ndarray:
        return self.pairs.sum(axis=1)

    def spectrum(self, dim: int) -> tuple[np.ndarray, np.ndarray]:
        if not 1 <= dim < len(self.nodes):
            raise ValueError(f"The embedding dimension must lie in [1, {len(self.nodes) - 1}].")
        scale = 1.0 / np.sqrt(self.marginal)
        operator = scale[:, None] * self.pairs * scale[None, :]
        eigenvalues, eigenvectors = scipy.linalg.eigh(operator)
        order = np.argsort(eigenvalues)[::-1][1 : dim + 1]
        return eigenvalues[order], eigenvectors[:, order] * scale[:, None]

    def locate(self, positions: np.ndarray) -> np.ndarray:
        wanted = cells(positions, self.cell)
        index = np.clip(np.searchsorted(self.nodes, wanted), 0, len(self.nodes) - 1)
        return np.where(self.nodes[index] == wanted, index, -1)


def positive_graph(positions: np.ndarray, cell: float = CELL) -> PositiveGraph:
    visited = cells(positions, cell)
    sources, targets = visited[:, :-1].ravel(), visited[:, 1:].ravel()
    nodes, inverse = np.unique(np.concatenate([sources, targets]), return_inverse=True)
    counts = np.zeros((len(nodes), len(nodes)))
    np.add.at(counts, (inverse[: len(sources)], inverse[len(sources) :]), 1.0)
    pairs = counts + counts.T
    _, labels = connected_components(pairs, directed=False)
    keep = labels == np.bincount(labels).argmax()
    pairs = pairs[np.ix_(keep, keep)]
    return PositiveGraph(nodes[keep], pairs / pairs.sum(), cell)


def _whitened_basis(x: np.ndarray) -> np.ndarray:
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    return u[:, s > RANK_TOLERANCE * s[0]]


def canonical_correlations(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    overlap = _whitened_basis(x).T @ _whitened_basis(y)
    return np.clip(np.linalg.svd(overlap, compute_uv=False), 0.0, 1.0)


def procrustes_disparity(x: np.ndarray, y: np.ndarray) -> float:
    return float(procrustes(y, x)[2])
