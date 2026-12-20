import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from jepa_maze_spectral import data_dir
from jepa_maze_spectral.data import load_trajectories, load_uniform
from jepa_maze_spectral.geometry import (
    FRAMES,
    LOCAL_CELLS,
    bottleneck,
    geodesic_spearman,
    jaggedness,
    pick_anchors,
    routes,
    spearman_interval,
)
from jepa_maze_spectral.latent import (
    METHODS,
    TRUTH,
    centers,
    encoder_latents,
    final_checkpoint,
    h1_diagram,
    normalize,
)
from jepa_maze_spectral.losses import REGULARIZERS
from jepa_maze_spectral.maze import MAZES
from jepa_maze_spectral.train import Config, run_dir

SEEDS = {"pillar": (0, 1), "u": (0, 1), "two_pillars": (0,)}
UNIFORM = 1000
SPECTRAL = next(m for m in METHODS if m.name == "resistance")
SAMPLE_SEED = 0
MEASURES = {
    "rho_ren": "geodesic rho (Ren)",
    "rho_local": "local rho",
    "rho_all_pairs": "all-pairs rho (5.7)",
    "jaggedness": "jaggedness",
    "probe_r2": "probe R2",
    "bottleneck": "bottleneck to truth",
}
COLORS = {"sg": "tab:orange", "vicreg": "tab:blue", "svreg": "tab:green", "collapsed": "0.5"}
MARKERS = {"pillar": "o", "u": "s", "two_pillars": "^"}
SHOWN = ("pillar", 0, ("sg", "vicreg", "svreg"))


def held_out_frames(map_name: str, root: Path):
    trajectories = load_trajectories(map_name, "eval", root)
    half = trajectories.images.shape[1] // 2
    images = trajectories.images[:, half:].reshape(-1, *trajectories.images.shape[-2:])
    positions = trajectories.positions[:, half:].reshape(-1, 2)
    chosen = np.random.default_rng(SAMPLE_SEED).choice(len(images), FRAMES, replace=False)
    return images[chosen], positions[chosen]


def spectral_record(root: Path, map_name: str, source: str, seed: int) -> dict:
    path = root / "latent" / "5.8" / map_name / source / f"seed{seed}_uniform_n{UNIFORM}.json"
    record = json.loads(path.read_text())
    return next(r for r in record["results"] if r["method"] == SPECTRAL.name)


def topology(spectral: dict, maze) -> float:
    return spectral["score"] if maze.loops else 1.0 - spectral["s1"]


def measure(points, frames, paths, walk, anchors, truth_diagram, maze, spectral) -> tuple:
    diagram = h1_diagram(normalize(points["uniform"]), SPECTRAL)
    row = {
        "rho_ren": geodesic_spearman(frames, walk, anchors),
        "rho_local": geodesic_spearman(frames, walk, anchors, LOCAL_CELLS),
        "jaggedness": float(np.mean([jaggedness(p) for p in paths])),
        "bottleneck": bottleneck(diagram, truth_diagram),
        "s_m": spectral["score"],
        "s1": spectral["s1"],
        "margin": spectral["margin"],
        "held": spectral["held"],
        "topology": topology(spectral, maze),
    }
    return row, diagram


def run_map(root: Path, map_name: str) -> tuple[list[dict], dict]:
    maze = MAZES[map_name]
    uniform = load_uniform(map_name, root)
    uniform_images, uniform_positions = uniform.images[:UNIFORM], uniform.positions[:UNIFORM]
    frame_images, frame_positions = held_out_frames(map_name, root)
    walk = maze.walking_distances(frame_positions)
    anchors = pick_anchors(len(frame_positions))
    route_positions = routes(maze)
    route_images = [maze.render(p) for p in route_positions]
    truth_diagram = h1_diagram(normalize(uniform_positions), SPECTRAL)
    truth_row, _ = measure(
        {"uniform": uniform_positions},
        frame_positions,
        route_positions,
        walk,
        anchors,
        truth_diagram,
        maze,
        spectral_record(root, map_name, TRUTH, 0),
    )
    rows = [{"map": map_name, "source": TRUTH, "seed": 0, "probe_r2": 1.0, **truth_row}]
    shown = {"truth": (uniform_positions, truth_diagram, route_positions[0])}
    for regularizer in REGULARIZERS:
        for seed in SEEDS[map_name]:
            run = run_dir(root, Config(map_name, regularizer, seed))
            checkpoint = final_checkpoint(run)
            health = json.loads((run / "metrics.json").read_text())["history"][-1]
            uniform_latents = encoder_latents(checkpoint, uniform_images)
            frame_latents = encoder_latents(checkpoint, frame_images)
            paths = [encoder_latents(checkpoint, images) for images in route_images]
            row, diagram = measure(
                {"uniform": uniform_latents},
                frame_latents,
                paths,
                walk,
                anchors,
                truth_diagram,
                maze,
                spectral_record(root, map_name, regularizer, seed),
            )
            rows.append(
                {
                    "map": map_name,
                    "source": regularizer,
                    "seed": seed,
                    "probe_r2": health["probe_r2"],
                    "rho_all_pairs": health["geodesic_spearman"],
                    "checkpoint": checkpoint.name,
                    **row,
                }
            )
            shown[(regularizer, seed)] = (uniform_latents, diagram, paths[0])
            print(map_name, regularizer, seed, flush=True)
    return rows, {"positions": uniform_positions, "shown": shown, "maze": maze}


def table(rows: list[dict]) -> str:
    lines = [
        "| map | source | seed | s_m | margin | held | geodesic rho (Ren) | local rho "
        "| all-pairs rho (5.7) | jaggedness | probe R2 | bottleneck |",
        "|" + "---|" * 12,
    ]
    for r in rows:
        lines.append(
            f"| {r['map']} | {r['source']} | {r['seed']} | {r['s_m']:.2f} | {r['margin']:.1f} | "
            f"{'yes' if r['held'] else 'no'} | {r['rho_ren']:.2f} | {r['rho_local']:.2f} | "
            f"{r.get('rho_all_pairs', float('nan')):.2f} | {r['jaggedness']:.2f} | "
            f"{r['probe_r2']:.3f} | {r['bottleneck']:.3f} |"
        )
    return "\n".join(lines)


def value(row: dict, key: str) -> float:
    return float(np.log(row["margin"])) if key == "log_margin" else float(row[key])


def correlations(rows: list[dict]) -> tuple[str, dict]:
    runs = [r for r in rows if r["source"] != TRUTH]
    loops = [r for r in runs if MAZES[r["map"]].loops]
    groups = (
        ("loop maps", loops, "s_m", list(MEASURES)),
        ("all maps", runs, "topology", list(MEASURES)),
        ("all maps", runs, "log_margin", list(MEASURES)),
        ("loop maps", loops, "jaggedness", ["rho_ren", "rho_local", "probe_r2", "bottleneck"]),
    )
    lines, found = [], {}
    for label, chosen, key, measures in groups:
        x = np.array([value(r, key) for r in chosen])
        for measure in measures:
            y = np.array([value(r, measure) for r in chosen])
            interval = spearman_interval(x, y)
            name = f"{label} ({len(chosen)} runs) | {key} ~ {measure}"
            found[name] = interval.__dict__
            lines.append(
                f"{name}: Spearman {interval.value:+.2f} "
                f"[{interval.low:+.2f}, {interval.high:+.2f}]"
            )
    return "\n".join(lines), found


def scatter(rows: list[dict], target: Path) -> None:
    runs = [r for r in rows if r["source"] != TRUTH]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, measure in zip(axes, ("rho_ren", "jaggedness", "probe_r2"), strict=True):
        for r in runs:
            ax.scatter(
                r[measure],
                r["topology"],
                c=COLORS[r["source"]],
                marker=MARKERS[r["map"]],
                edgecolors="black" if r["held"] else "none",
                s=70,
            )
        ax.set_xlabel(MEASURES[measure])
        ax.set_ylabel("topology score (s_m, or 1 - s_1 on u)")
        if measure == "jaggedness":
            ax.set_xscale("log")
    handles = [
        plt.Line2D([], [], color=c, marker="o", linestyle="", label=n) for n, c in COLORS.items()
    ] + [plt.Line2D([], [], color="k", marker=m, linestyle="", label=n) for n, m in MARKERS.items()]
    axes[0].legend(handles=handles, fontsize=8, loc="lower right")
    fig.suptitle("Spectral topology against Ren et al. geometry, final checkpoint (edge = held)")
    fig.tight_layout()
    fig.savefig(target, dpi=110)
    plt.close(fig)


def divergence(rows: list[dict], views: dict, target: Path) -> None:
    map_name, seed, regularizers = SHOWN
    view = views[map_name]
    maze, positions = view["maze"], view["positions"]
    offset = positions - centers(maze)[0]
    angle = np.arctan2(offset[:, 1], offset[:, 0])
    by_key = {(r["source"], r["seed"]): r for r in rows if r["map"] == map_name}
    fig, axes = plt.subplots(2, len(regularizers), figsize=(5 * len(regularizers), 9.5))
    truth_diagram = view["shown"]["truth"][1]
    for column, regularizer in enumerate(regularizers):
        latents, diagram, path = view["shown"][(regularizer, seed)]
        mean = latents.mean(axis=0)
        _, _, axes_pc = np.linalg.svd(latents - mean, full_matrices=False)
        flat = (latents - mean) @ axes_pc[:2].T
        route = (path - mean) @ axes_pc[:2].T
        top = axes[0, column]
        top.scatter(*flat.T, c=angle, cmap="hsv", s=5)
        top.plot(*route.T, color="black", linewidth=1)
        top.set_aspect("equal", adjustable="datalim")
        r = by_key[(regularizer, seed)]
        top.set_title(
            f"{regularizer}: rho {r['rho_ren']:.2f}, J {r['jaggedness']:.2f}, "
            f"R2 {r['probe_r2']:.2f}\ns_1 {r['s_m']:.2f}, margin {r['margin']:.1f}, "
            f"held {'yes' if r['held'] else 'no'}",
            fontsize=10,
        )
        bottom = axes[1, column]
        for points, color, label in ((truth_diagram, "0.6", "truth"), (diagram, "C3", "latent")):
            bottom.scatter(points[:, 0], points[:, 1], s=10, c=color, label=label)
        limit = max(truth_diagram.max(), diagram.max()) * 1.05
        bottom.plot([0, limit], [0, limit], color="k", linewidth=0.5)
        bottom.set_xlabel("birth")
        bottom.set_ylabel("death")
        bottom.set_title(f"H1, corrected resistance (k = 15), bottleneck {r['bottleneck']:.3f}")
        bottom.legend(fontsize=8)
    fig.suptitle(
        f"{map_name}, seed {seed}: PCA of the latent (colour = angle around the pillar, "
        "line = route 1) and H1 diagrams"
    )
    fig.tight_layout()
    fig.savefig(target, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Spectral topology against Ren et al. geometry.")
    parser.add_argument("--maps", nargs="+", default=list(MAZES), choices=list(MAZES))
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = data_dir()
    start = time.perf_counter()
    rows, views = [], {}
    for map_name in args.maps:
        found, views[map_name] = run_map(root, map_name)
        rows.extend(found)
    text = table(rows)
    stats, intervals = correlations(rows)
    figures = root / "figures" / "5.10"
    figures.mkdir(parents=True, exist_ok=True)
    report = f"{text}\n\n{stats}\n"
    print(report)
    (figures / "table.txt").write_text(report)
    partial = figures / "geometry.partial.json"
    partial.write_text(json.dumps({"rows": rows, "correlations": intervals}, indent=1))
    partial.rename(figures / "geometry.json")
    scatter(rows, figures / "topology_vs_geometry.png")
    if SHOWN[0] in views:
        divergence(rows, views, figures / "divergence.png")
    print(f"total {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
