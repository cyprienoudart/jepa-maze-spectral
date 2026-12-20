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
from jepa_maze_spectral.latent import (
    METHODS,
    SAMPLINGS,
    TRUTH,
    assess_all,
    points_of,
    sweep,
)
from jepa_maze_spectral.losses import REGULARIZERS
from jepa_maze_spectral.maze import MAZES

SEEDS = {"pillar": (0, 1), "u": (0, 1), "two_pillars": (0,)}
SIZES = (500, 1000)
COLUMNS = [m.name for m in METHODS] + ["geodesic_sweep"]


def cells(maps, sources, samplings, sizes):
    for map_name in maps:
        for source in sources:
            seeds = (0,) if source == TRUTH else SEEDS[map_name]
            for seed in seeds:
                for sampling in samplings:
                    for n in sizes:
                        yield map_name, source, seed, sampling, n


def cell_path(root: Path, map_name, source, seed, sampling, n) -> Path:
    return root / "latent" / "5.8" / map_name / source / f"seed{seed}_{sampling}_n{n}.json"


def compute(root: Path, cell) -> tuple[tuple, float]:
    torch.set_num_threads(1)
    target = cell_path(root, *cell)
    if target.exists():
        return cell, 0.0
    start = time.perf_counter()
    map_name, source, seed, sampling, n = cell
    points, positions = points_of(root, map_name, source, seed, sampling, n)
    results = assess_all(points, positions, MAZES[map_name])
    seconds = time.perf_counter() - start
    record = {
        "map": map_name,
        "source": source,
        "seed": seed,
        "sampling": sampling,
        "n": n,
        "seconds": seconds,
        "results": results + [sweep(results)],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.stem + ".partial.json")
    partial.write_text(json.dumps(record, indent=1))
    partial.rename(target)
    return cell, seconds


def run(root: Path, todo: list, workers: int) -> None:
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for cell, seconds in pool.map(compute, [root] * len(todo), todo):
            print(" ".join(map(str, cell)), f"{seconds:.0f}s", flush=True)
    print(f"total {time.perf_counter() - start:.0f}s")


def load(root: Path) -> list[dict]:
    files = sorted((root / "latent" / "5.8").glob("*/*/*.json"))
    return [json.loads(f.read_text()) for f in files if not f.stem.endswith(".partial")]


def verdict(result: dict) -> str:
    if result["held"]:
        return "held"
    return "loop" if result["detected"] else "-"


def table(records: list[dict], sampling: str, n: int) -> str:
    lines = [
        f"sampling {sampling}, n = {n}: s_m / sector margin / verdict "
        "(pillar m = 1, two_pillars m = 2, u: s_1 is a false loop)",
        "| map | source | seed | " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * (3 + len(COLUMNS)),
    ]
    chosen = [r for r in records if r["sampling"] == sampling and r["n"] == n]
    order = {name: i for i, name in enumerate(MAZES)}
    sources = {name: i for i, name in enumerate((TRUTH, *REGULARIZERS))}
    chosen.sort(key=lambda r: (order[r["map"]], sources[r["source"]], r["seed"]))
    for record in chosen:
        values = []
        for result in record["results"]:
            if "score" in result:
                values.append(f"{result['score']:.2f} / {result['margin']:.1f} / {verdict(result)}")
            else:
                values.append(verdict(result))
        lines.append(
            f"| {record['map']} | {record['source']} | {record['seed']} | "
            + " | ".join(values)
            + " |"
        )
    return "\n".join(lines)


def heatmap(records: list[dict], sampling: str, n: int, target: Path) -> None:
    chosen = [r for r in records if r["sampling"] == sampling and r["n"] == n]
    order = {name: i for i, name in enumerate(MAZES)}
    sources = {name: i for i, name in enumerate((TRUTH, *REGULARIZERS))}
    chosen.sort(key=lambda r: (order[r["map"]], sources[r["source"]], r["seed"]))
    if not chosen:
        return
    names = [m.name for m in METHODS]
    scores = np.array([[res["score"] for res in r["results"][: len(names)]] for r in chosen])
    fig, ax = plt.subplots(figsize=(1.3 * len(names) + 3, 0.38 * len(chosen) + 1.5))
    image = ax.imshow(scores, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i, record in enumerate(chosen):
        for j, result in enumerate(record["results"][: len(names)]):
            text = f"{result['margin']:.1f}" if np.isfinite(result["margin"]) else "inf"
            mark = "*" if result["held"] else ""
            color = "black" if result["score"] > 0.6 else "white"
            ax.text(j, i, text + mark, ha="center", va="center", fontsize=7, color=color)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    labels = [f"{r['map']} {r['source']} s{r['seed']}" for r in chosen]
    ax.set_yticks(range(len(chosen)), labels, fontsize=8)
    ax.set_title(f"s_m (colour), sector margin (text, * = held), {sampling}, n = {n}")
    fig.colorbar(image, ax=ax, fraction=0.03)
    fig.tight_layout()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=110)
    plt.close(fig)


def report(root: Path) -> None:
    records = load(root)
    figures = root / "figures" / "5.8"
    texts = []
    for sampling in SAMPLINGS:
        for n in SIZES:
            texts.append(table(records, sampling, n))
            heatmap(records, sampling, n, figures / f"scores_{sampling}_n{n}.png")
    text = "\n\n".join(texts)
    print(text)
    figures.mkdir(parents=True, exist_ok=True)
    (figures / "table.txt").write_text(text + "\n")


def main():
    parser = argparse.ArgumentParser(description="Spectral persistence of the JEPA latent space.")
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--maps", nargs="+", default=list(MAZES), choices=list(MAZES))
    parser.add_argument(
        "--sources", nargs="+", default=[TRUTH, *REGULARIZERS], choices=[TRUTH, *REGULARIZERS]
    )
    parser.add_argument("--samplings", nargs="+", default=list(SAMPLINGS), choices=SAMPLINGS)
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = data_dir()
    if args.command == "run":
        todo = list(cells(args.maps, args.sources, args.samplings, args.sizes))
        run(root, todo, args.workers)
    report(root)


if __name__ == "__main__":
    main()
