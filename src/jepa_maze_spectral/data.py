from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from ripser import ripser

from jepa_maze_spectral import data_dir
from jepa_maze_spectral.maze import MAZES, Maze, maxmin

SPLITS = {"train": 0, "eval": 1}
UNIFORM_SEED = 2
LONG_BAR = 0.5


@dataclass(frozen=True)
class Trajectories:
    images: np.ndarray
    actions: np.ndarray
    positions: np.ndarray


@dataclass(frozen=True)
class Uniform:
    images: np.ndarray
    positions: np.ndarray
    walk: np.ndarray


def collect_trajectories(maze: Maze, n: int, length: int, seed: int) -> Trajectories:
    positions, actions = maze.random_walks(n, length, np.random.default_rng(seed))
    return Trajectories(
        images=maze.render(positions),
        actions=actions.astype(np.float32),
        positions=positions.astype(np.float32),
    )


def collect_uniform(maze: Maze, candidates: int, n: int, seed: int) -> Uniform:
    rng = np.random.default_rng(seed)
    pool = maze.sample_free(candidates, rng)
    positions = pool[maxmin(pool, n, rng)]
    return Uniform(
        images=maze.render(positions),
        positions=positions.astype(np.float32),
        walk=maze.walking_distances(positions).astype(np.float32),
    )


def h1_persistence(points: np.ndarray) -> np.ndarray:
    bars = ripser(np.asarray(points, dtype=np.float64), maxdim=1)["dgms"][1]
    return np.sort(bars[:, 1] - bars[:, 0])[::-1]


def path(map_name: str, part: str, root: Path | None = None) -> Path:
    if map_name not in MAZES:
        raise KeyError(f"Unknown map {map_name!r}, expected one of {sorted(MAZES)}")
    return (root or data_dir()) / "mazes" / map_name / f"{part}.npz"


def save(record: Trajectories | Uniform, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.stem + ".partial.npz")
    np.savez_compressed(partial, **{f.name: getattr(record, f.name) for f in fields(record)})
    partial.rename(target)


def load_trajectories(map_name: str, split: str, root: Path | None = None) -> Trajectories:
    if split not in SPLITS:
        raise KeyError(f"Unknown split {split!r}, expected one of {sorted(SPLITS)}")
    with np.load(path(map_name, split, root)) as stored:
        return Trajectories(**{f.name: stored[f.name] for f in fields(Trajectories)})


def load_uniform(map_name: str, root: Path | None = None) -> Uniform:
    with np.load(path(map_name, "uniform", root)) as stored:
        return Uniform(**{f.name: stored[f.name] for f in fields(Uniform)})
