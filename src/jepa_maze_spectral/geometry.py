from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from jepa_maze_spectral.maze import SIZE, Maze

WINDOW = 9
ROUTES = 5
ROUTE_SPACING = 0.1
ANCHORS = 150
FRAMES = 1500
LOCAL_CELLS = 1.0
BOOTSTRAPS = 2000


def moving_average(path: np.ndarray, window: int = WINDOW) -> np.ndarray:
    path = np.asarray(path, dtype=np.float64)
    if len(path) < window:
        raise ValueError(f"A path of {len(path)} steps is shorter than the window {window}.")
    total = np.cumsum(np.vstack([np.zeros((1, path.shape[1])), path]), axis=0)
    return (total[window:] - total[:-window]) / window


def path_length(path: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def jaggedness(path: np.ndarray, window: int = WINDOW) -> float:
    smooth = path_length(moving_average(path, window))
    raw = path_length(np.asarray(path, dtype=np.float64))
    if smooth == 0:
        return float("inf") if raw > 0 else 1.0
    return raw / smooth


def cell_centers(maze: Maze) -> np.ndarray:
    axis = np.arange(int(SIZE)) + 0.5
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    return grid[maze.is_free(grid)]


def route_ends(maze: Maze, count: int = ROUTES, seed: int = 0) -> list[tuple[np.ndarray, ...]]:
    centers = cell_centers(maze)
    walk = maze.walking_distances(centers)
    i, j = np.unravel_index(np.argmax(walk), walk.shape)
    ends = [(centers[i], centers[j])]
    rng = np.random.default_rng(seed)
    while len(ends) < count:
        a, b = rng.choice(len(centers), 2, replace=False)
        if walk[a, b] >= walk[i, j] / 2:
            ends.append((centers[a], centers[b]))
    return ends


def routes(maze: Maze, count: int = ROUTES, seed: int = 0) -> list[np.ndarray]:
    return [maze.route(a, b, ROUTE_SPACING) for a, b in route_ends(maze, count, seed)]


def pick_anchors(count: int, anchors: int = ANCHORS, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).choice(count, min(anchors, count), replace=False)


def geodesic_spearman(
    latents: np.ndarray, walk: np.ndarray, anchors: np.ndarray, local: float | None = None
) -> float:
    latents = np.asarray(latents, dtype=np.float64)
    distances = np.linalg.norm(latents[anchors][:, None] - latents[None], axis=-1)
    truth = walk[anchors]
    keep = np.ones(truth.shape, dtype=bool)
    keep[np.arange(len(anchors)), anchors] = False
    if local is not None:
        keep &= truth <= local
    return float(spearmanr(distances[keep], truth[keep]).statistic)


def bottleneck(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(second, dtype=np.float64).reshape(-1, 2)
    n, m = len(a), len(b)
    if n + m == 0:
        return 0.0
    cost = np.zeros((n + m, n + m))
    cost[:n, :m] = np.maximum(
        np.abs(a[:, None, 0] - b[None, :, 0]), np.abs(a[:, None, 1] - b[None, :, 1])
    )
    cost[:n, m:] = np.inf
    cost[n:, :m] = np.inf
    cost[np.arange(n), m + np.arange(n)] = (a[:, 1] - a[:, 0]) / 2
    cost[n + np.arange(m), np.arange(m)] = (b[:, 1] - b[:, 0]) / 2
    levels = np.unique(cost[np.isfinite(cost)])
    low, high = 0, len(levels) - 1
    while low < high:
        middle = (low + high) // 2
        blocked = cost > levels[middle]
        rows, cols = linear_sum_assignment(blocked)
        if blocked[rows, cols].any():
            low = middle + 1
        else:
            high = middle
    return float(levels[low])


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float


def spearman_interval(
    x: np.ndarray, y: np.ndarray, draws: int = BOOTSTRAPS, seed: int = 0, level: float = 0.95
) -> Interval:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        pick = rng.integers(len(x), size=len(x))
        if np.ptp(x[pick]) == 0 or np.ptp(y[pick]) == 0:
            continue
        values.append(spearmanr(x[pick], y[pick]).statistic)
    tail = (1 - level) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return Interval(float(spearmanr(x, y).statistic), float(low), float(high))
