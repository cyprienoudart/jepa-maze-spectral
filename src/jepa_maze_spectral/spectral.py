"""Spectral distances on the symmetric kNN graph, after Damrich, Berens and Kobak (NeurIPS 2024).

Every distance is returned as a dense n x n matrix, ready for ``ripser(d, distance_matrix=True)``.
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import kneighbors_graph


@dataclass(frozen=True)
class Spectrum:
    """Nontrivial eigenpairs of the symmetrically normalized Laplacian of a connected graph."""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    degrees: np.ndarray

    @property
    def volume(self) -> float:
        return float(self.degrees.sum())


def knn_graph(x: np.ndarray, k: int) -> scipy.sparse.csr_matrix:
    """Unweighted symmetric kNN graph: i, j linked if either is a k-neighbour of the other."""
    directed = kneighbors_graph(x, n_neighbors=k, mode="connectivity", include_self=False)
    return directed.maximum(directed.T).tocsr()


def _dense_adjacency(adjacency) -> np.ndarray:
    dense = adjacency.toarray() if scipy.sparse.issparse(adjacency) else np.asarray(adjacency)
    dense = dense.astype(float)
    if dense.ndim != 2 or dense.shape[0] != dense.shape[1]:
        raise ValueError("The adjacency matrix must be square.")
    if not np.allclose(dense, dense.T):
        raise ValueError("The adjacency matrix must be symmetric.")
    if np.any(np.diag(dense) != 0):
        raise ValueError("The graph must not have self-loops.")
    n_components, _ = connected_components(dense, directed=False)
    if n_components != 1:
        raise ValueError(
            f"The graph has {n_components} connected components; it must be connected."
        )
    return dense


def laplacian_spectrum(adjacency) -> Spectrum:
    """Eigendecomposition of L_sym = I - D^-1/2 A D^-1/2, without the trivial first eigenpair."""
    dense = _dense_adjacency(adjacency)
    degrees = dense.sum(axis=1)
    scale = 1.0 / np.sqrt(degrees)
    laplacian = np.eye(len(dense)) - scale[:, None] * dense * scale[None, :]
    eigenvalues, eigenvectors = scipy.linalg.eigh(laplacian)
    return Spectrum(eigenvalues[1:], eigenvectors[:, 1:], degrees)


def naive_resistance(adjacency) -> np.ndarray:
    """Effective resistance R_ij = L+_ii + L+_jj - 2 L+_ij from the pseudo-inverse of L = D - A."""
    dense = _dense_adjacency(adjacency)
    pseudo_inverse = scipy.linalg.pinvh(np.diag(dense.sum(axis=1)) - dense)
    diagonal = np.diag(pseudo_inverse)
    return diagonal[:, None] + diagonal[None, :] - 2.0 * pseudo_inverse


def _squared_distances(embedding: np.ndarray) -> np.ndarray:
    return squareform(pdist(embedding, metric="sqeuclidean"))


def corrected_resistance(adjacency) -> np.ndarray:
    """Von Luxburg's corrected effective resistance by the closed form of Proposition 6.1."""
    spectrum = laplacian_spectrum(adjacency)
    decay = (1.0 - spectrum.eigenvalues) / np.sqrt(spectrum.eigenvalues)
    embedding = spectrum.eigenvectors * decay / np.sqrt(spectrum.degrees)[:, None]
    return _squared_distances(embedding)


def diffusion_distance(adjacency, t: int) -> np.ndarray:
    """Diffusion distance after t random-walk steps, scaled by sqrt(vol(G)) as in equation (4)."""
    if t < 0:
        raise ValueError("The number of diffusion steps must be non-negative.")
    spectrum = laplacian_spectrum(adjacency)
    decay = (1.0 - spectrum.eigenvalues) ** t
    embedding = spectrum.eigenvectors * decay / np.sqrt(spectrum.degrees)[:, None]
    return np.sqrt(spectrum.volume * _squared_distances(embedding))


def eigenmap_distance(adjacency, dim: int) -> np.ndarray:
    """Euclidean distance in the Laplacian eigenmaps embedding of dimension dim (equation 3)."""
    spectrum = laplacian_spectrum(adjacency)
    if not 1 <= dim <= len(spectrum.eigenvalues):
        raise ValueError(f"The embedding dimension must lie in [1, {len(spectrum.eigenvalues)}].")
    return squareform(pdist(spectrum.eigenvectors[:, :dim]))
