import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jepa_maze_spectral import data_dir
from jepa_maze_spectral.benchmark import (
    DIMENSION_METHODS,
    DIMENSIONS,
    NOISE_LEVELS,
    PANELS,
    PAPER,
    PAPER_DIMENSION,
    POINTS,
    SEEDS,
    SHAPES,
    VOID_POINTS,
    Method,
    Panel,
    collapse_noise,
    dimension_cell,
    noise_cell,
    noise_levels,
    reference_noise,
    score_methods,
    summarize,
)
from jepa_maze_spectral.shapes import noisy_shape

COLORS = {
    "euclidean": "black",
    "resistance": "tab:pink",
    "diffusion": "tab:blue",
    "eigenmap": "tab:purple",
}


def results_root(n: int) -> Path:
    return data_dir() / "benchmark" / "5.4" / f"n{n}"


def figures_root() -> Path:
    return data_dir() / "figures" / "5.4"


def write_json(target: Path, payload) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    partial.write_text(json.dumps(payload, indent=1))
    partial.rename(target)


def timed(job, *args) -> list[dict]:
    start = time.time()
    rows = job(*args)
    seconds = time.time() - start
    return [row | {"seconds": seconds} for row in rows]


def run_cells(jobs: list[tuple[Path, Callable, tuple]], workers: int) -> None:
    pending = [(target, job, args) for target, job, args in jobs if not target.exists()]
    print(f"{len(jobs) - len(pending)} cells cached, {len(pending)} to compute", flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(timed, job, *args): target for target, job, args in pending}
        for done, (future, target) in enumerate(futures.items(), start=1):
            rows = future.result()
            write_json(target, rows)
            print(
                f"[{done}/{len(pending)}] {target.stem}: {rows[0]['seconds']:.1f} s, "
                f"elapsed {time.time() - start:.0f} s",
                flush=True,
            )


def grid(args) -> None:
    root = results_root(args.n) / f"noise_void{args.void_n}"
    jobs = [
        (
            root / f"{shape}_sigma{sigma:.4f}_seed{seed}.json",
            noise_cell,
            (shape, sigma, seed, args.n),
        )
        for shape in args.shapes
        for sigma in noise_levels(shape, args.levels)
        for seed in args.seeds
    ]
    run_cells(jobs, args.workers)


def dimensions(args) -> None:
    root = results_root(args.n) / "dimension"
    jobs = [
        (root / f"d{dim}_seed{seed}.json", dimension_cell, (dim, seed, args.n))
        for dim in args.dimensions
        for seed in args.seeds
    ]
    run_cells(jobs, args.workers)


def load(folder: Path) -> list[dict]:
    return [row for path in sorted(folder.glob("*.json")) for row in json.loads(path.read_text())]


def value_at(curve: dict, x: float) -> float | None:
    hits = np.flatnonzero(np.isclose(curve["x"], x))
    return float(curve["mean"][hits[0]]) if len(hits) else None


def noise_figure(curves: dict, target: Path, title: str) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
    for ax, p in zip(axes.flat, PANELS, strict=False):
        for method in p.methods:
            curve = curves.get((p.shape, p.homology, method.label))
            if curve is None:
                continue
            color = COLORS[method.family]
            ax.plot(curve["x"], curve["mean"], color=color, label=method.label, marker=".")
            ax.fill_between(
                curve["x"],
                curve["mean"] - curve["std"],
                curve["mean"] + curve["std"],
                color=color,
                alpha=0.2,
            )
            reading = PAPER.get((p.shape, p.homology, method.family))
            if reading is not None:
                ax.scatter(
                    [reference_noise(p.shape)],
                    [reading.reference_score],
                    facecolors="none",
                    edgecolors=color,
                    s=80,
                    zorder=3,
                )
        ax.set_title(p.title, fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("noise std σ")
        ax.legend(fontsize=7, loc="upper right")
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.0,
        0.5,
        "lines: ours, mean ± std over seeds\nrings: paper, read on Fig. 6-7",
        fontsize=10,
    )
    axes[0, 0].set_ylabel("detection score")
    axes[1, 0].set_ylabel("detection score")
    fig.suptitle(title)
    fig.tight_layout()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120)
    plt.close(fig)


def dimension_figure(curves: dict, target: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in DIMENSION_METHODS:
        curve = curves.get((method.label,))
        if curve is None:
            continue
        color = COLORS[method.family]
        ax.plot(curve["x"], curve["mean"], color=color, label=method.label, marker=".")
        ax.fill_between(
            curve["x"],
            curve["mean"] - curve["std"],
            curve["mean"] + curve["std"],
            color=color,
            alpha=0.2,
        )
        paper = PAPER_DIMENSION.get(method.family)
        if paper:
            ax.plot(list(paper), list(paper.values()), color=color, ls=":", alpha=0.8)
    ax.set_xlabel("ambient dimension d")
    ax.set_ylabel("loop detection score")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Circle, σ = 0.25 (dotted: paper Fig. 8a)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120)
    plt.close(fig)


def describe_collapse(sigma: float | None, top: float) -> str:
    return f"> {top:g}" if sigma is None else f"{sigma:.3g}"


def noise_table(curves: dict) -> list[str]:
    lines = [
        "| shape | H | method | ours: σ at 0 | paper: σ at 0 | ours: s(σ_ref) | paper: s(σ_ref) "
        "| σ_ref | seeds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in PANELS:
        top = float(noise_levels(p.shape)[-1])
        sigma_ref = reference_noise(p.shape)
        for method in p.methods:
            curve = curves.get((p.shape, p.homology, method.label))
            if curve is None:
                continue
            reading = PAPER.get((p.shape, p.homology, method.family))
            ours_collapse = (
                "n/a"
                if p.negative_control
                else describe_collapse(collapse_noise(curve["x"], curve["mean"]), top)
            )
            paper_collapse = (
                "–"
                if reading is None
                else "n/a"
                if p.negative_control
                else describe_collapse(reading.collapse, top)
            )
            ours_score = value_at(curve, sigma_ref)
            lines.append(
                f"| {p.shape} | {p.homology} | {method.label} | {ours_collapse} | {paper_collapse} "
                f"| {'–' if ours_score is None else f'{ours_score:.2f}'} "
                f"| {'–' if reading is None else f'{reading.reference_score:.2f}'} "
                f"| {sigma_ref:g} | {curve['seeds']} |"
            )
    return lines


def dimension_table(curves: dict) -> list[str]:
    lines = ["| method | " + " | ".join(f"d={d}" for d in DIMENSIONS) + " |"]
    lines.append("|---|" + "---|" * len(DIMENSIONS))
    for method in DIMENSION_METHODS:
        curve = curves.get((method.label,))
        if curve is None:
            continue
        paper = PAPER_DIMENSION.get(method.family, {})
        cells = []
        for d in DIMENSIONS:
            ours = value_at(curve, d)
            ours_text = "–" if ours is None else f"{ours:.2f}"
            cells.append(f"{ours_text} ({paper[d]:.2f})" if d in paper else ours_text)
        lines.append(f"| {method.label} | " + " | ".join(cells) + " |")
    return lines


def report(args) -> None:
    root = results_root(args.n)
    noise_rows = load(root / f"noise_void{args.void_n}")
    dimension_rows = load(root / "dimension")
    lines = [f"n = {args.n} points (H1 and dimension sweep), {args.void_n} points (H2)"]
    if noise_rows:
        curves = summarize(noise_rows, ("shape", "homology", "method"), "sigma")
        noise_figure(
            curves,
            figures_root() / f"noise_n{args.n}_void{args.void_n}.png",
            f"Hole detection score against noise in R^50, n = {args.n} (H1), {args.void_n} (H2)",
        )
        lines += ["", "Noise grid in R^50, ours against the paper:", *noise_table(curves)]
        seconds = sum(
            {(r["shape"], r["sigma"], r["seed"]): r["seconds"] for r in noise_rows}.values()
        )
        lines.append(f"compute: {seconds / 60:.1f} min of cell time")
    if dimension_rows:
        curves = summarize(dimension_rows, ("method",), "ambient_dim")
        dimension_figure(curves, figures_root() / f"dimension_n{args.n}.png")
        lines += ["", "Circle, σ = 0.25, score against d, ours (paper):", *dimension_table(curves)]
    text = "\n".join(lines)
    target = figures_root() / f"table_n{args.n}_void{args.void_n}.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text + "\n")
    print(text)


def circle(args) -> None:
    methods = (
        Method("euclidean"),
        Method("resistance", k=15),
        Method("resistance", k=100),
        Method("diffusion", k=15, t=8),
    )
    check = Panel("circle", 1, 1, "Circle", methods)
    scores: dict[str, list[float]] = {}
    for seed in args.seeds:
        points = noisy_shape("circle", args.n, 50, 0.25, seed)
        for row in score_methods(points, (check,)):
            scores.setdefault(row["method"], []).append(row["score"])
    for label, values in scores.items():
        listed = " / ".join(f"{v:.3f}" for v in values)
        print(f"{label}: s1 = {np.mean(values):.3f} ± {np.std(values):.3f} ({listed})")


def main():
    parser = argparse.ArgumentParser(
        description="Synthetic benchmark of Damrich et al. (Fig. 7, 8)."
    )
    parser.add_argument("command", choices=["grid", "dimensions", "report", "circle"])
    parser.add_argument("--n", type=int, default=POINTS)
    parser.add_argument("--void-n", type=int, default=VOID_POINTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--levels", type=int, default=NOISE_LEVELS)
    parser.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=SHAPES)
    parser.add_argument("--dimensions", type=int, nargs="+", default=list(DIMENSIONS))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    {"grid": grid, "dimensions": dimensions, "report": report, "circle": circle}[args.command](args)


if __name__ == "__main__":
    main()
