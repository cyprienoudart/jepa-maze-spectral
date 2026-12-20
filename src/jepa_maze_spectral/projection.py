from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP
from zadu.zadu import ZADU

from jepa_maze_spectral.benchmark import AMBIENT_DIM, REFERENCE_NOISE
from jepa_maze_spectral.latent import DETECTED, SPECTRAL_K, Method, assess, h1_diagram, normalize
from jepa_maze_spectral.maze import Maze
from jepa_maze_spectral.scores import detection_score
from jepa_maze_spectral.shapes import LOOPS, noisy_shape

SEEDS = (0, 1, 2)
MAX_LOOPS = 3
NEIGHBORS = 15
SHAPE_POINTS = 1000
REFERENCE_SHAPES = ("circle", "torus")
LATENT_METHOD = Method("resistance", "resistance", SPECTRAL_K)
PROJECTION_METHOD = Method("rips", "rips")
FAMILIES = ("pca", "umap", "tsne")


@dataclass(frozen=True)
class Projection:
    family: str
    seed: int

    @property
    def name(self) -> str:
        return self.family if self.family == "pca" else f"{self.family}_s{self.seed}"


PROJECTIONS = (
    Projection("pca", 0),
    *(Projection("umap", seed) for seed in SEEDS),
    *(Projection("tsne", seed) for seed in SEEDS),
)


def project(points: np.ndarray, projection: Projection) -> np.ndarray:
    cloud = normalize(points)
    if projection.family == "pca":
        return PCA(2).fit_transform(cloud)
    if projection.family == "umap":
        return UMAP(
            n_components=2, random_state=projection.seed, n_jobs=1, compatibility_layout=True
        ).fit_transform(cloud)
    if projection.family == "tsne":
        return TSNE(2, init="random", random_state=projection.seed).fit_transform(cloud)
    raise KeyError(f"Unknown projection family {projection.family!r}, expected {FAMILIES}")


def loop_count(diagram: np.ndarray, max_loops: int = MAX_LOOPS) -> int:
    scores = [detection_score(diagram, m) for m in range(1, max_loops + 1)]
    best = int(np.argmax(scores))
    return best + 1 if scores[best] >= DETECTED else 0


def loop_balance(reference: int, projected: int) -> dict:
    kept = min(reference, projected)
    return {"kept": kept, "lost": reference - kept, "created": projected - kept}


def verdict(latent_held: bool, projection_held: bool) -> str:
    if latent_held and projection_held:
        return "faithful"
    if latent_held:
        return "lost"
    return "created" if projection_held else "absent"


DISTORTION_SPEC = [
    {"id": "tnc", "params": {"k": NEIGHBORS}},
    {"id": "mrre", "params": {"k": NEIGHBORS}},
    {"id": "snc", "params": {}},
]


def distortions(points: np.ndarray, projected: np.ndarray) -> tuple[dict, dict]:
    measures, local = ZADU(DISTORTION_SPEC, normalize(points), return_local=True).measure(projected)
    scores = {key: float(value) for part in measures for key, value in part.items()}
    pointwise = {
        "false": 1.0 - np.asarray(local[0]["local_trustworthiness"], dtype=float),
        "missing": 1.0 - np.asarray(local[0]["local_continuity"], dtype=float),
    }
    return scores, pointwise


def checkviz_colors(false: np.ndarray, missing: np.ndarray) -> np.ndarray:
    def scaled(values):
        top = np.max(values)
        return values / top if top > 0 else np.zeros_like(values)

    f, m = scaled(false), scaled(missing)
    return np.clip(np.column_stack([1 - m, 1 - f - m, 1 - f]), 0.0, 1.0)


def summary(assessment: dict) -> dict:
    return {key: assessment[key] for key in ("score", "margin", "held")}


def shape_cloud(name: str, seed: int, n: int = SHAPE_POINTS) -> np.ndarray:
    return noisy_shape(name, n, AMBIENT_DIM, REFERENCE_NOISE, seed)


def compare(
    points: np.ndarray, positions: np.ndarray | None, maze: Maze | None
) -> tuple[dict, dict]:
    latent_count = loop_count(h1_diagram(normalize(points), LATENT_METHOD))
    latent_null = assess(points, positions, maze, LATENT_METHOD) if maze is not None else None
    rows, maps = [], {}
    for projection in PROJECTIONS:
        projected = project(points, projection)
        count = loop_count(h1_diagram(normalize(projected), PROJECTION_METHOD))
        scores, pointwise = distortions(points, projected)
        row = {
            "projection": projection.name,
            "family": projection.family,
            "seed": projection.seed,
            "loops": count,
            **loop_balance(latent_count, count),
            "distortions": scores,
        }
        if maze is not None:
            null = assess(projected, positions, maze, LATENT_METHOD)
            rips = assess(projected, positions, maze, PROJECTION_METHOD)
            row["null"] = summary(null)
            row["rips_null"] = summary(rips)
            row["verdict"] = verdict(latent_null["held"], null["held"])
        rows.append(row)
        maps[projection.name] = projected
        maps[f"{projection.name}_false"] = pointwise["false"]
        maps[f"{projection.name}_missing"] = pointwise["missing"]
    latent = {"loops": latent_count}
    if latent_null is not None:
        latent["null"] = summary(latent_null)
    return {"latent": latent, "projections": rows}, maps


def expected_loops(name: str) -> int:
    return LOOPS[name]
