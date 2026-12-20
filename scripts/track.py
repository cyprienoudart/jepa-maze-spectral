import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from jepa_maze_spectral import data_dir
from jepa_maze_spectral.losses import REGULARIZERS
from jepa_maze_spectral.maze import MAZES
from jepa_maze_spectral.track import (
    GEOMETRY_READABLE,
    PROBE_READABLE,
    TRACKED,
    assess_checkpoint,
    checkpoints,
    health,
    onset,
)
from jepa_maze_spectral.train import Config, run_dir

SEEDS = {"pillar": (0, 1), "u": (0, 1), "two_pillars": (0,)}
MEASURES = ("position", "geometry", *(m.name for m in TRACKED))


def runs(maps, regularizers):
    for map_name in maps:
        for regularizer in regularizers:
            for seed in SEEDS[map_name]:
                yield map_name, regularizer, seed


def cell_path(root: Path, map_name, regularizer, seed, step) -> Path:
    return (
        root / "track" / "5.12" / map_name / regularizer / f"seed{seed}" / f"step_{step:05d}.json"
    )


def cells(root: Path, maps, regularizers, steps):
    for map_name, regularizer, seed in runs(maps, regularizers):
        run = run_dir(root, Config(map_name, regularizer, seed))
        for step, _ in checkpoints(run):
            if steps is None or step in steps:
                yield map_name, regularizer, seed, step


def compute(root: Path, cell) -> tuple[tuple, float]:
    torch.set_num_threads(1)
    target = cell_path(root, *cell)
    if target.exists():
        return cell, 0.0
    start = time.perf_counter()
    map_name, regularizer, seed, step = cell
    run = run_dir(root, Config(map_name, regularizer, seed))
    checkpoint = dict(checkpoints(run))[step]
    results = assess_checkpoint(checkpoint, MAZES[map_name], root)
    seconds = time.perf_counter() - start
    measured = health(run)[step]
    record = {
        "map": map_name,
        "regularizer": regularizer,
        "seed": seed,
        "step": step,
        "seconds": seconds,
        "probe_r2": measured["probe_r2"],
        "geodesic_spearman": measured["geodesic_spearman"],
        "results": results,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.stem + ".partial.json")
    partial.write_text(json.dumps(record, indent=1))
    partial.rename(target)
    return cell, seconds


def run_all(root: Path, todo: list, workers: int) -> None:
    start = time.perf_counter()
    todo.sort(key=lambda cell: cell[0] != "two_pillars")
    with ProcessPoolExecutor(workers) as pool:
        for cell, seconds in pool.map(compute, [root] * len(todo), todo):
            print(" ".join(map(str, cell)), f"{seconds:.0f}s", flush=True)
    print(f"total {time.perf_counter() - start:.0f}s")


def series(root: Path, map_name, regularizer, seed) -> list[dict]:
    folder = root / "track" / "5.12" / map_name / regularizer / f"seed{seed}"
    files = [f for f in folder.glob("step_*.json") if not f.stem.endswith(".partial")]
    return sorted((json.loads(f.read_text()) for f in files), key=lambda r: r["step"])


def flags(records: list[dict]) -> dict[str, list[bool]]:
    by_method = {
        m.name: [
            next(r for r in rec["results"] if r["method"] == m.name)["held"] for rec in records
        ]
        for m in TRACKED
    }
    return {
        "position": [rec["probe_r2"] >= PROBE_READABLE for rec in records],
        "geometry": [rec["geodesic_spearman"] >= GEOMETRY_READABLE for rec in records],
        **by_method,
    }


def shown(value) -> str:
    return "-" if value is None else str(value)


def table(root: Path) -> str:
    lines = [
        "onset step per run: first / held to step 2000 ('-' = never); "
        f"position = probe R2 >= {PROBE_READABLE}, geometry = Spearman >= {GEOMETRY_READABLE}, "
        "loop = s_m >= 0.5 and sector margin >= 2 (u: false loop, s_1)",
        "| map | regularizer | seed | checkpoints | " + " | ".join(MEASURES) + " |",
        "|" + "---|" * (4 + len(MEASURES)),
    ]
    for map_name, regularizer, seed in runs(MAZES, REGULARIZERS):
        records = series(root, map_name, regularizer, seed)
        if not records:
            continue
        steps = [r["step"] for r in records]
        marks = flags(records)
        values = [" / ".join(map(shown, onset(steps, marks[m]))) for m in MEASURES]
        lines.append(
            f"| {map_name} | {regularizer} | {seed} | {len(records)} | " + " | ".join(values) + " |"
        )
    return "\n".join(lines)


def figure(root: Path, map_name: str, target: Path) -> None:
    fig, axes = plt.subplots(1, len(REGULARIZERS), figsize=(5 * len(REGULARIZERS), 4), sharey=True)
    styles = {0: "-", 1: "--"}
    colors = {"resistance": "C0", "rips": "C1", "probe_r2": "C2", "geodesic_spearman": "C3"}
    for ax, regularizer in zip(axes, REGULARIZERS, strict=True):
        for seed in SEEDS[map_name]:
            records = series(root, map_name, regularizer, seed)
            if not records:
                continue
            steps = np.array([max(r["step"], 0.5) for r in records])
            for key in ("probe_r2", "geodesic_spearman"):
                values = [r[key] for r in records]
                ax.plot(steps, values, styles[seed], color=colors[key], label=f"{key} s{seed}")
            for method in TRACKED:
                results = [
                    next(x for x in r["results"] if x["method"] == method.name) for r in records
                ]
                scores = np.array([x["score"] for x in results])
                held = np.array([x["held"] for x in results])
                color = colors[method.name]
                ax.plot(
                    steps, scores, styles[seed], color=color, label=f"{method.name} s_m s{seed}"
                )
                ax.scatter(steps[held], scores[held], color=color, marker="o", s=30, zorder=3)
        ax.axhline(0.5, color="grey", lw=0.6)
        ax.set_xscale("log")
        ax.set_ylim(-0.2, 1.05)
        ax.set_xlabel("training step (0 shown at 0.5)")
        ax.set_title(f"{map_name}, {regularizer}")
    axes[0].set_ylabel("score (dot = loop held at sector null)")
    handles, labels = max(
        (ax.get_legend_handles_labels() for ax in axes), key=lambda hl: len(hl[1])
    )
    if labels:
        axes[-1].legend(handles, labels, fontsize=6, loc="lower right")
    fig.tight_layout()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=110)
    plt.close(fig)


def report(root: Path) -> None:
    figures = root / "figures" / "5.12"
    text = table(root)
    print(text)
    figures.mkdir(parents=True, exist_ok=True)
    (figures / "table.txt").write_text(text + "\n")
    for map_name in MAZES:
        figure(root, map_name, figures / f"track_{map_name}.png")


def main():
    parser = argparse.ArgumentParser(description="Spectral persistence along JEPA training.")
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--maps", nargs="+", default=list(MAZES), choices=list(MAZES))
    parser.add_argument(
        "--regularizers", nargs="+", default=list(REGULARIZERS), choices=REGULARIZERS
    )
    parser.add_argument("--steps", nargs="+", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = data_dir()
    if args.command == "run":
        todo = list(cells(root, args.maps, args.regularizers, args.steps))
        run_all(root, todo, args.workers)
    report(root)


if __name__ == "__main__":
    main()
