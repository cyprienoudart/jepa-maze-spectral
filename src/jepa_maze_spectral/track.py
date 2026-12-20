import json
from pathlib import Path

import numpy as np

from jepa_maze_spectral.latent import (
    DETECTED,
    METHODS,
    assess,
    cloud,
    encoder_latents,
    h1_diagram,
    normalize,
)
from jepa_maze_spectral.maze import Maze
from jepa_maze_spectral.scores import detection_score

TRACKED = tuple(m for m in METHODS if m.name in ("resistance", "rips"))
SAMPLING = "uniform"
POINTS = 1000
PROBE_READABLE = 0.5
GEOMETRY_READABLE = 0.5


def checkpoints(run: Path) -> list[tuple[int, Path]]:
    return sorted((int(path.stem.split("_")[1]), path) for path in run.glob("step_*.pt"))


def health(run: Path) -> dict[int, dict]:
    history = json.loads((run / "metrics.json").read_text())["history"]
    return {record["step"]: record for record in history}


def assess_if_detected(points: np.ndarray, positions: np.ndarray, maze: Maze, method) -> dict:
    rank = max(maze.loops, 1)
    score = detection_score(h1_diagram(normalize(points), method), rank)
    if score < DETECTED:
        return {
            "method": method.name,
            "rank": rank,
            "score": score,
            "margin": float("nan"),
            "detected": False,
            "held": False,
        }
    return assess(points, positions, maze, method)


def assess_checkpoint(checkpoint: Path, maze: Maze, root: Path) -> list[dict]:
    sample = cloud(maze.name, SAMPLING, POINTS, root)
    latents = encoder_latents(checkpoint, sample.images)
    return [assess_if_detected(latents, sample.positions, maze, m) for m in TRACKED]


def onset(steps: list[int], flags: list[bool]) -> tuple[int | None, int | None]:
    first = next((step for step, flag in zip(steps, flags, strict=True) if flag), None)
    held = None
    for step, flag in reversed(list(zip(steps, flags, strict=True))):
        if not flag:
            break
        held = step
    return first, held
