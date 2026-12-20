import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from jepa_maze_spectral import data_dir
from jepa_maze_spectral.latent import TRUTH, centers, points_of
from jepa_maze_spectral.losses import REGULARIZERS
from jepa_maze_spectral.maze import MAZES
from jepa_maze_spectral.projection import (
    FAMILIES,
    PROJECTIONS,
    REFERENCE_SHAPES,
    SEEDS,
    checkviz_colors,
    compare,
    shape_cloud,
)

RUN_SEEDS = {"pillar": (0, 1), "u": (0, 1), "two_pillars": (0,)}
SAMPLING = "uniform"
POINTS = 1000
SHAPE = "shape"
MEASURES = (
    "trustworthiness",
    "continuity",
    "mrre_false",
    "mrre_missing",
    "steadiness",
    "cohesiveness",
)
VERDICTS = ("faithful", "lost", "created", "absent")


def cells(maps, sources, shapes, seeds):
    for map_name in maps:
        for source in sources:
            for seed in (0,) if source == TRUTH else RUN_SEEDS[map_name]:
                yield map_name, source, seed
    for name in shapes:
        for seed in seeds:
            yield SHAPE, name, seed


def cell_path(root: Path, group, source, seed, n) -> Path:
    return root / "projection" / "5.11" / group / source / f"seed{seed}_n{n}.json"


def compute(root: Path, cell, n: int) -> tuple[tuple, float]:
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    target = cell_path(root, *cell, n)
    if target.exists():
        return cell, 0.0
    start = time.perf_counter()
    group, source, seed = cell
    if group == SHAPE:
        record, maps = compare(shape_cloud(source, seed, n), None, None)
    else:
        points, positions = points_of(root, group, source, seed, SAMPLING, n)
        record, maps = compare(points, positions, MAZES[group])
        maps["positions"] = positions
    seconds = time.perf_counter() - start
    record.update({"group": group, "source": source, "seed": seed, "n": n, "seconds": seconds})
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.stem + ".partial.npz")
    np.savez_compressed(partial, **maps)
    partial.rename(target.with_suffix(".npz"))
    partial = target.with_name(target.stem + ".partial.json")
    partial.write_text(json.dumps(record, indent=1))
    partial.rename(target)
    return cell, seconds


def run(root: Path, todo: list, n: int, workers: int) -> None:
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for cell, seconds in pool.map(compute, [root] * len(todo), todo, [n] * len(todo)):
            print(" ".join(map(str, cell)), f"{seconds:.0f}s", flush=True)
    print(f"total {time.perf_counter() - start:.0f}s")


def load(root: Path, n: int) -> list[dict]:
    files = sorted((root / "projection" / "5.11").glob(f"*/*/*_n{n}.json"))
    records = [json.loads(f.read_text()) for f in files if not f.stem.endswith(".partial")]
    order = {name: i for i, name in enumerate((*MAZES, SHAPE))}
    sources = {name: i for i, name in enumerate((TRUTH, *REGULARIZERS, *REFERENCE_SHAPES))}
    return sorted(records, key=lambda r: (order[r["group"]], sources[r["source"]], r["seed"]))


def label(record: dict) -> str:
    return f"{record['group']} {record['source']} s{record['seed']}"


def per_cloud_table(records: list[dict]) -> str:
    names = [p.name for p in PROJECTIONS]
    lines = [
        "loops: latent (corrected resistance, k = 15) then each 2D projection (Rips); "
        "maze clouds add the sector-null verdict of the projection, corrected resistance on both "
        "sides (F faithful, L lost, C created, - absent), with s_m / margin, and the Rips margin",
        "| cloud | latent | latent null | " + " | ".join(names) + " |",
        "|" + "---|" * (3 + len(names)),
    ]
    marks = {"faithful": "F", "lost": "L", "created": "C", "absent": "-"}
    for record in records:
        latent = record["latent"]
        null = latent.get("null")
        null_text = (
            f"{null['score']:.2f} / {null['margin']:.1f}" + (" held" if null["held"] else "")
            if null
            else "n/a"
        )
        cells_text = []
        for row in record["projections"]:
            text = str(row["loops"])
            if "verdict" in row:
                text += f" {marks[row['verdict']]} ({row['null']['score']:.2f} / "
                text += f"{row['null']['margin']:.1f}; Rips {row['rips_null']['margin']:.1f})"
            cells_text.append(text)
        lines.append(
            f"| {label(record)} | {latent['loops']} | {null_text} | "
            + " | ".join(cells_text)
            + " |"
        )
    return "\n".join(lines)


def rates(rows: list[dict], references: list[int]) -> dict:
    total = sum(references)
    return {
        "projections": len(rows),
        "latent_loops": total,
        "kept": sum(r["kept"] for r in rows) / total if total else float("nan"),
        "lost": sum(r["lost"] for r in rows) / total if total else float("nan"),
        "created_per_projection": sum(r["created"] for r in rows) / len(rows),
    }


def summary_table(records: list[dict], title: str) -> str:
    lines = [
        title,
        "| projection | n | latent loops | kept | lost | created / proj. | "
        + " | ".join(VERDICTS)
        + " | Rips held | "
        + " | ".join(MEASURES)
        + " |",
        "|" + "---|" * (7 + len(VERDICTS) + len(MEASURES)),
    ]
    for family in FAMILIES:
        rows, references = [], []
        for record in records:
            for row in record["projections"]:
                if row["family"] == family:
                    rows.append(row)
                    references.append(record["latent"]["loops"])
        if not rows:
            continue
        summary = rates(rows, references)
        verdicts = [str(sum(r.get("verdict") == v for r in rows)) for v in VERDICTS]
        rips_held = str(sum(r["rips_null"]["held"] for r in rows if "rips_null" in r))
        if not any("verdict" in r for r in rows):
            verdicts = ["n/a"] * len(VERDICTS)
            rips_held = "n/a"
        means = [f"{np.mean([r['distortions'][m] for r in rows]):.3f}" for m in MEASURES]
        lines.append(
            f"| {family} | {summary['projections']} | {summary['latent_loops']} | "
            f"{summary['kept']:.2f} | {summary['lost']:.2f} | "
            f"{summary['created_per_projection']:.2f} | "
            + " | ".join(verdicts)
            + f" | {rips_held} | "
            + " | ".join(means)
            + " |"
        )
    return "\n".join(lines)


def colour_of(maps, record) -> np.ndarray:
    if "positions" in maps:
        offset = maps["positions"] - centers(MAZES[record["group"]]).mean(axis=0)
        return np.arctan2(offset[:, 1], offset[:, 0])
    return np.arange(len(maps["pca"]))


def projection_figure(root: Path, record: dict, target: Path) -> None:
    with np.load(
        cell_path(root, record["group"], record["source"], record["seed"], record["n"]).with_suffix(
            ".npz"
        )
    ) as stored:
        maps = dict(stored)
    colour = colour_of(maps, record)
    fig, axes = plt.subplots(1, len(PROJECTIONS), figsize=(2.6 * len(PROJECTIONS), 2.9))
    for ax, row in zip(axes, record["projections"], strict=True):
        coords = maps[row["projection"]]
        ax.scatter(coords[:, 0], coords[:, 1], c=colour, s=2, cmap="twilight")
        title = f"{row['projection']}: {row['loops']} loop(s)"
        if "verdict" in row:
            title += (
                f"\n{row['verdict']}, s={row['null']['score']:.2f}, m={row['null']['margin']:.1f}"
            )
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(f"{label(record)}: latent {record['latent']['loops']} loop(s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(target, dpi=110)
    plt.close(fig)


def misleading_case(records: list[dict]) -> tuple[dict, dict] | None:
    for wanted in ("created", "lost"):
        cases = [
            (strength(record, row), i, record, row)
            for i, (record, row) in enumerate(
                (record, row) for record in records for row in record["projections"]
            )
            if row.get("verdict") == wanted
        ]
        if cases:
            _, _, record, row = max(cases, key=lambda case: (case[0], -case[1]))
            return record, row
    return None


def strength(record: dict, row: dict) -> float:
    if row["verdict"] == "created":
        return row["null"]["score"]
    return record["latent"]["null"]["score"]


def checkviz_figure(root: Path, record: dict, row: dict, target: Path) -> None:
    with np.load(
        cell_path(root, record["group"], record["source"], record["seed"], record["n"]).with_suffix(
            ".npz"
        )
    ) as stored:
        maps = dict(stored)
    coords = maps[row["projection"]]
    false, missing = maps[f"{row['projection']}_false"], maps[f"{row['projection']}_missing"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    axes[0].scatter(coords[:, 0], coords[:, 1], c=colour_of(maps, record), s=4, cmap="twilight")
    axes[0].set_title("projection, coloured by angle around the block centre", fontsize=9)
    axes[1].scatter(coords[:, 0], coords[:, 1], c=checkviz_colors(false, missing), s=6)
    axes[1].set_title("CheckViz: red = false neighbours, blue = missing, dark = both", fontsize=9)
    grid = np.linspace(0, 1, 64)
    axes[2].imshow(
        checkviz_colors(*[g.ravel() for g in np.meshgrid(grid, grid)]).reshape(64, 64, 3),
        origin="lower",
        extent=(0, 1, 0, 1),
    )
    axes[2].set_xlabel("false neighbours (scaled)")
    axes[2].set_ylabel("missing neighbours (scaled)")
    axes[2].set_title("colour key", fontsize=9)
    for ax in axes[:2]:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
    latent = record["latent"]["null"]
    fig.suptitle(
        f"{label(record)}, {row['projection']}: {row['verdict']} loop "
        f"(latent s={latent['score']:.2f}, margin {latent['margin']:.1f}; "
        f"projection s={row['null']['score']:.2f}, margin {row['null']['margin']:.1f})",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(target, dpi=120)
    plt.close(fig)


def report(root: Path, n: int) -> None:
    records = load(root, n)
    figures = root / "figures" / "5.11" / f"n{n}"
    figures.mkdir(parents=True, exist_ok=True)
    mazes = [r for r in records if r["group"] != SHAPE and r["source"] != TRUTH]
    truths = [r for r in records if r["source"] == TRUTH]
    shapes = [r for r in records if r["group"] == SHAPE]
    texts = [
        summary_table(mazes, f"JEPA latents (uniform n = {n}): rates and mean distortion"),
        summary_table(
            [r for r in mazes if r["source"] in ("vicreg", "svreg")],
            "VICReg + SVReg latents only",
        ),
        summary_table(truths, "control: true 2D positions taken as the latent"),
        summary_table(shapes, "reference shapes (circle, torus in R^50, noise 0.25)"),
        per_cloud_table(records),
    ]
    case = misleading_case(mazes)
    if case is not None:
        record, row = case
        checkviz_figure(root, record, row, figures / "checkviz.png")
        texts.append(f"CheckViz case: {label(record)} {row['projection']} ({row['verdict']})")
    for record in records:
        name = f"{record['group']}_{record['source']}_s{record['seed']}"
        projection_figure(root, record, figures / f"projections_{name}.png")
    text = "\n\n".join(texts)
    print(text)
    (figures / "table.txt").write_text(text + "\n")


def main():
    parser = argparse.ArgumentParser(description="Topological fidelity of 2D projections.")
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--maps", nargs="+", default=list(MAZES), choices=list(MAZES))
    parser.add_argument(
        "--sources", nargs="+", default=[TRUTH, *REGULARIZERS], choices=[TRUTH, *REGULARIZERS]
    )
    parser.add_argument(
        "--shapes", nargs="+", default=list(REFERENCE_SHAPES), choices=REFERENCE_SHAPES
    )
    parser.add_argument("--shape-seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--n", type=int, default=POINTS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = data_dir()
    if args.command == "run":
        todo = list(cells(args.maps, args.sources, args.shapes, args.shape_seeds))
        run(root, todo, args.n, args.workers)
    report(root, args.n)


if __name__ == "__main__":
    main()
