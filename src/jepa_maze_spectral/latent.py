from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components, dijkstra

from jepa_maze_spectral.data import load_trajectories, load_uniform
from jepa_maze_spectral.maze import Maze
from jepa_maze_spectral.model import JEPA
from jepa_maze_spectral.scores import detection_score, diagrams, euclidean_distances
from jepa_maze_spectral.spectral import corrected_resistance, diffusion_distance, knn_graph
from jepa_maze_spectral.train import Config, encode, run_dir

SPECTRAL_K = 15
DIFFUSION_T = 8
GEODESIC_KS = (5, 10, 20, 40)
CUTS_PER_CENTER = 12
CUT_WIDTH = np.deg2rad(60.0)
DETECTED = 0.5
HELD_MARGIN = 2.0
TRAJECTORY_SEED = 0
SAMPLINGS = ("uniform", "trajectories")


@dataclass(frozen=True)
class Method:
    name: str
    kind: str
    k: int = 0


METHODS = (
    Method("rips", "rips"),
    Method("resistance", "resistance", SPECTRAL_K),
    Method("diffusion", "diffusion", SPECTRAL_K),
    *(Method(f"geodesic_k{k}", "geodesic", k) for k in GEODESIC_KS),
)


@dataclass(frozen=True)
class Cloud:
    images: np.ndarray
    positions: np.ndarray


def normalize(points: np.ndarray) -> np.ndarray:
    centered = np.asarray(points, dtype=np.float64) - np.mean(points, axis=0)
    scale = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    if scale == 0:
        return centered
    return centered / scale


def centers(maze: Maze) -> np.ndarray:
    return np.array([((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in maze.blocks])


def sector_cuts(
    positions: np.ndarray, around: np.ndarray, count: int, width: float
) -> list[np.ndarray]:
    keeps = []
    for center in np.atleast_2d(around):
        offset = positions - center
        angle = np.arctan2(offset[:, 1], offset[:, 0])
        for i in range(count):
            gap = np.angle(np.exp(1j * (angle - 2 * np.pi * i / count)))
            keeps.append(np.abs(gap) > width / 2)
    return keeps


def graph_distances(points: np.ndarray, graph, kind: str) -> np.ndarray:
    if kind == "resistance":
        return corrected_resistance(graph)
    if kind == "diffusion":
        return diffusion_distance(graph, DIFFUSION_T)
    if kind == "geodesic":
        lengths = graph.multiply(euclidean_distances(points)).tocsr()
        return dijkstra(lengths, directed=False)
    raise KeyError(f"Unknown graph method {kind!r}")


def h1_diagram(points: np.ndarray, method: Method) -> np.ndarray:
    if method.kind == "rips":
        return diagrams(euclidean_distances(points))[1]
    graph = knn_graph(points, min(method.k, len(points) - 1))
    _, labels = connected_components(graph, directed=False)
    parts = [np.empty((0, 2))]
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        if len(members) < 3:
            continue
        subgraph = graph[members][:, members]
        parts.append(diagrams(graph_distances(points[members], subgraph, method.kind))[1])
    return np.concatenate(parts)


def persistence(diagram: np.ndarray, rank: int) -> float:
    lengths = np.sort(diagram[:, 1] - diagram[:, 0])[::-1]
    return float(lengths[rank - 1]) if len(lengths) >= rank else 0.0


def margin(full: float, cut: float) -> float:
    if cut == 0:
        return float("inf") if full > 0 else 0.0
    return full / cut


def assess(
    points: np.ndarray, positions: np.ndarray, maze: Maze, method: Method, width: float = CUT_WIDTH
) -> dict:
    cloud = normalize(points)
    rank = max(maze.loops, 1)
    full = h1_diagram(cloud, method)
    cut_tops = [
        persistence(h1_diagram(cloud[keep], method), rank)
        for keep in sector_cuts(positions, centers(maze), CUTS_PER_CENTER, width)
    ]
    score = detection_score(full, rank)
    top = persistence(full, rank)
    held_margin = margin(top, max(cut_tops))
    return {
        "method": method.name,
        "rank": rank,
        "score": score,
        "s1": detection_score(full, 1),
        "persistence": top,
        "cut_persistence": cut_tops,
        "margin": held_margin,
        "detected": bool(score >= DETECTED),
        "held": bool(score >= DETECTED and held_margin >= HELD_MARGIN),
        "bars": len(full),
    }


def final_checkpoint(run: Path) -> Path:
    return max(run.glob("step_*.pt"))


def encoder_latents(checkpoint: Path, images: np.ndarray) -> np.ndarray:
    model = JEPA()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return encode(model, images, torch.device("cpu"))


def cloud(map_name: str, sampling: str, n: int, root: Path | None = None) -> Cloud:
    if sampling == "uniform":
        uniform = load_uniform(map_name, root)
        if n > len(uniform.positions):
            raise ValueError(f"Only {len(uniform.positions)} uniform points are stored.")
        return Cloud(uniform.images[:n], uniform.positions[:n])
    if sampling == "trajectories":
        trajectories = load_trajectories(map_name, "eval", root)
        images = trajectories.images.reshape(-1, *trajectories.images.shape[-2:])
        positions = trajectories.positions.reshape(-1, 2)
        chosen = np.random.default_rng(TRAJECTORY_SEED).choice(len(images), n, replace=False)
        return Cloud(images[chosen], positions[chosen])
    raise KeyError(f"Unknown sampling {sampling!r}, expected one of {SAMPLINGS}")


TRUTH = "truth"
SWEEP_MAJORITY = 2


def points_of(
    root: Path, map_name: str, source: str, seed: int, sampling: str, n: int
) -> tuple[np.ndarray, np.ndarray]:
    sample = cloud(map_name, sampling, n, root)
    if source == TRUTH:
        return sample.positions, sample.positions
    checkpoint = final_checkpoint(run_dir(root, Config(map_name, source, seed)))
    return encoder_latents(checkpoint, sample.images), sample.positions


def assess_all(points: np.ndarray, positions: np.ndarray, maze: Maze) -> list[dict]:
    return [assess(points, positions, maze, method) for method in METHODS]


def sweep(results: list[dict]) -> dict:
    geodesic = [r for r in results if r["method"].startswith("geodesic_")]
    return {
        "method": "geodesic_sweep",
        "detected": sum(r["detected"] for r in geodesic) >= SWEEP_MAJORITY,
        "held": sum(r["held"] for r in geodesic) >= SWEEP_MAJORITY,
    }
