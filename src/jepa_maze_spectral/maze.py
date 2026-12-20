from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

SIZE = 8.0
RADIUS = 0.3
STEP = 0.4
SUBSTEPS = 12
IMAGE = 64
PIXELS_PER_CELL = IMAGE / SIZE
BLOCK_LEVEL = 0.5
GRID_RESOLUTION = 16


@dataclass(frozen=True)
class Maze:
    name: str
    blocks: tuple[tuple[float, float, float, float], ...]
    loops: int

    def clearance(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        x, y = points[..., 0], points[..., 1]
        distance = np.minimum(np.minimum(x, SIZE - x), np.minimum(y, SIZE - y))
        for x0, y0, x1, y1 in self.blocks:
            dx = np.maximum(np.maximum(x0 - x, x - x1), 0.0)
            dy = np.maximum(np.maximum(y0 - y, y - y1), 0.0)
            distance = np.minimum(distance, np.hypot(dx, dy))
        return distance

    def is_free(self, points: np.ndarray) -> np.ndarray:
        return self.clearance(points) > RADIUS

    def step(self, positions: np.ndarray, actions: np.ndarray) -> np.ndarray:
        position = np.array(positions, dtype=np.float64)
        delta = STEP * np.clip(actions, -1.0, 1.0) / SUBSTEPS
        along_x = delta * np.array([1.0, 0.0])
        along_y = delta * np.array([0.0, 1.0])
        for _ in range(SUBSTEPS):
            moved = position
            for move in (delta, along_x, along_y):
                candidate = position + move
                take = self.is_free(candidate) & (moved == position).all(axis=-1)
                moved = np.where(take[..., None], candidate, moved)
            position = moved
        return position

    def background(self) -> np.ndarray:
        centers = (np.arange(IMAGE) + 0.5) / PIXELS_PER_CELL
        x = centers[None, :]
        y = SIZE - centers[:, None]
        image = np.zeros((IMAGE, IMAGE))
        for x0, y0, x1, y1 in self.blocks:
            inside = (x > x0) & (x < x1) & (y > y0) & (y < y1)
            image[inside] = BLOCK_LEVEL
        return image

    def render(self, positions: np.ndarray, chunk: int = 2048) -> np.ndarray:
        positions = np.asarray(positions, dtype=np.float64)
        flat = positions.reshape(-1, 2)
        background = self.background()
        pixel = (np.arange(IMAGE) + 0.5) / PIXELS_PER_CELL
        images = np.empty((len(flat), IMAGE, IMAGE), dtype=np.uint8)
        for start in range(0, len(flat), chunk):
            part = flat[start : start + chunk]
            dx = pixel[None, None, :] - part[:, 0, None, None]
            dy = (SIZE - pixel)[None, :, None] - part[:, 1, None, None]
            distance = np.hypot(dx, dy) * PIXELS_PER_CELL
            agent = np.clip(RADIUS * PIXELS_PER_CELL + 0.5 - distance, 0.0, 1.0)
            value = np.maximum(background[None], agent)
            images[start : start + chunk] = np.round(255 * value).astype(np.uint8)
        return images.reshape(positions.shape[:-1] + (IMAGE, IMAGE))

    def sample_free(self, n: int, rng: np.random.Generator) -> np.ndarray:
        found = np.empty((0, 2))
        while len(found) < n:
            candidates = rng.uniform(0.0, SIZE, size=(2 * n, 2))
            found = np.concatenate([found, candidates[self.is_free(candidates)]])
        return found[:n]

    def random_walks(
        self, n: int, length: int, rng: np.random.Generator, keep: float = 0.75
    ) -> tuple[np.ndarray, np.ndarray]:
        positions = np.empty((n, length + 1, 2))
        actions = np.empty((n, length, 2))
        positions[:, 0] = self.sample_free(n, rng)
        action = rng.uniform(-1.0, 1.0, size=(n, 2))
        for t in range(length):
            fresh = rng.uniform(-1.0, 1.0, size=(n, 2))
            if t > 0:
                action = np.where(rng.random((n, 1)) < keep, action, fresh)
            actions[:, t] = action
            positions[:, t + 1] = self.step(positions[:, t], action)
        return positions, actions

    def walking_graph(self) -> tuple[np.ndarray, np.ndarray, csr_matrix]:
        h = 1.0 / GRID_RESOLUTION
        side = int(SIZE * GRID_RESOLUTION)
        axis = (np.arange(side) + 0.5) * h
        gx, gy = np.meshgrid(axis, axis, indexing="ij")
        nodes = np.stack([gx.ravel(), gy.ravel()], axis=1)
        free = self.is_free(nodes).reshape(side, side)
        index = np.arange(side * side).reshape(side, side)
        rows, cols, weights = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            i0, i1 = max(0, -di), side - max(0, di)
            j0, j1 = max(0, -dj), side - max(0, dj)
            a = index[i0:i1, j0:j1]
            b = index[i0 + di : i1 + di, j0 + dj : j1 + dj]
            middle = (nodes[a.ravel()] + nodes[b.ravel()]) / 2
            valid = (
                free[i0:i1, j0:j1].ravel()
                & free[i0 + di : i1 + di, j0 + dj : j1 + dj].ravel()
                & self.is_free(middle)
            )
            rows.append(a.ravel()[valid])
            cols.append(b.ravel()[valid])
            weights.append(np.full(valid.sum(), h * np.hypot(di, dj)))
        graph = coo_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(side * side, side * side),
        ).tocsr()
        return nodes, np.flatnonzero(free.ravel()), graph

    def walking_distances(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        nodes, free_nodes, graph = self.walking_graph()
        offset, nearest = cKDTree(nodes[free_nodes]).query(points)
        anchors = free_nodes[nearest]
        sources, inverse = np.unique(anchors, return_inverse=True)
        between = dijkstra(graph, directed=False, indices=sources)[:, sources]
        distances = between[np.ix_(inverse, inverse)] + offset[:, None] + offset[None, :]
        np.fill_diagonal(distances, 0.0)
        return distances

    def sees(self, start: np.ndarray, end: np.ndarray, spacing: float = 0.02) -> bool:
        count = max(2, int(np.ceil(np.linalg.norm(end - start) / spacing)) + 1)
        return bool(np.all(self.is_free(np.linspace(start, end, count))))

    def route(self, start: np.ndarray, goal: np.ndarray, spacing: float) -> np.ndarray:
        nodes, free_nodes, graph = self.walking_graph()
        tree = cKDTree(nodes[free_nodes])
        source, target = free_nodes[tree.query([start, goal])[1]]
        _, previous = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
        chain = [target]
        while chain[-1] != source:
            chain.append(previous[chain[-1]])
        grid_path = np.vstack([start, nodes[chain[::-1]], goal])
        corners = [grid_path[0]]
        i = 0
        while i < len(grid_path) - 1:
            j = len(grid_path) - 1
            while j > i + 1 and not self.sees(grid_path[i], grid_path[j]):
                j -= 1
            corners.append(grid_path[j])
            i = j
        corners = np.array(corners)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))])
        samples = np.linspace(0.0, arc[-1], max(2, int(np.ceil(arc[-1] / spacing)) + 1))
        return np.stack([np.interp(samples, arc, corners[:, k]) for k in range(2)], axis=1)


MAZES = {
    "pillar": Maze("pillar", ((3.0, 3.0, 5.0, 5.0),), loops=1),
    "u": Maze("u", ((3.0, 0.0, 5.0, 5.0),), loops=0),
    "two_pillars": Maze("two_pillars", ((1.0, 3.0, 3.0, 5.0), (5.0, 3.0, 7.0, 5.0)), loops=2),
}


def maxmin(points: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    chosen = np.empty(n, dtype=np.int64)
    chosen[0] = rng.integers(len(points))
    nearest = np.linalg.norm(points - points[chosen[0]], axis=1)
    for k in range(1, n):
        chosen[k] = int(np.argmax(nearest))
        nearest = np.minimum(nearest, np.linalg.norm(points - points[chosen[k]], axis=1))
    return chosen
