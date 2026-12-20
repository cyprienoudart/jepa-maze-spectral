import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

from jepa_maze_spectral import data_dir
from jepa_maze_spectral.data import load_trajectories, load_uniform
from jepa_maze_spectral.losses import REGULARIZERS
from jepa_maze_spectral.maze import MAZES, SIZE
from jepa_maze_spectral.model import JEPA, LATENT
from jepa_maze_spectral.prh import (
    CELL,
    canonical_correlations,
    positive_graph,
    procrustes_disparity,
)
from jepa_maze_spectral.scores import detection_score, diagrams, euclidean_distances
from jepa_maze_spectral.spectral import corrected_resistance, knn_graph
from jepa_maze_spectral.train import device, encode

DIMS = (2, 8, LATENT)
NEIGHBOURS = 15


def checkpoints(run):
    return sorted(run.glob("step_*.pt"))


def latents(model, checkpoint, images, where):
    model.load_state_dict(torch.load(checkpoint, map_location=where))
    return encode(model, images, where).reshape(-1, LATENT)


def spectral_score(points, holes):
    graph = knn_graph(points, NEIGHBOURS)
    if connected_components(graph, directed=False)[0] > 1:
        return float("nan")
    return detection_score(diagrams(corrected_resistance(graph))[1], holes)


def figure(maze, embedding, uniform_points, profiles, target):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for i, ax in enumerate(axes[:3]):
        ax.scatter(*uniform_points.T, c=embedding[:, i], s=6, cmap="coolwarm")
        for x0, y0, x1, y1 in maze.blocks:
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color="0.6"))
        ax.set_xlim(0, SIZE)
        ax.set_ylim(0, SIZE)
        ax.set_aspect("equal")
        ax.set_title(f"{maze.name}: eigenfunction {i + 1} of the transition graph")
    for label, rho in profiles.items():
        axes[3].plot(np.arange(1, len(rho) + 1), rho, label=label)
    axes[3].set_xlabel("canonical pair")
    axes[3].set_ylabel("correlation with the 32 eigenfunctions")
    axes[3].set_ylim(0, 1.02)
    axes[3].legend(fontsize=7)
    fig.tight_layout()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Compare JEPA latents to the spectral embedding of the positive-pair graph."
    )
    parser.add_argument("--maps", nargs="+", default=list(MAZES), choices=list(MAZES))
    parser.add_argument("--cell", type=float, default=CELL)
    args = parser.parse_args()
    root = data_dir()
    where = device()
    model = JEPA().to(where)
    start = time.perf_counter()
    rows = []
    for map_name in args.maps:
        maze = MAZES[map_name]
        eval_set = load_trajectories(map_name, "eval", root)
        uniform = load_uniform(map_name, root)
        graph = positive_graph(eval_set.positions, args.cell)
        eigenvalues, embedding = graph.spectrum(LATENT + 1)
        embedding = embedding[:, :LATENT]
        states = graph.locate(eval_set.positions.reshape(-1, 2))
        kept = states >= 0
        targets = embedding[states[kept]]
        spots = graph.locate(uniform.positions)
        print(
            f"{map_name}: {len(graph.nodes)} cells of {args.cell}, eigenvalues 1-3 "
            f"{np.round(eigenvalues[:3], 3).tolist()}, gap at {LATENT} "
            f"{eigenvalues[LATENT - 1] - eigenvalues[LATENT]:.4f}, eval states kept "
            f"{kept.sum()}/{kept.size}, uniform kept {(spots >= 0).sum()}/{spots.size}"
        )
        spectral_points = embedding[spots[spots >= 0]]
        for dim in DIMS:
            h1 = diagrams(euclidean_distances(spectral_points[:, :dim]))[1]
            score = detection_score(h1, maze.loops)
            print(f"{map_name}: spectral embedding k={dim}, Rips s_{maze.loops} = {score:.3f}")
            rows.append({"map": map_name, "embedding": dim, "s": score})
        print(
            "map | regularizer | seed | step | CCA k=2 | CCA k=8 | CCA k=32 | Procrustes k=32 | "
            "CCA k=32 at step 0 | latent spectral s"
        )
        profiles = {}
        for regularizer in REGULARIZERS:
            for run in sorted((root / "runs" / map_name / regularizer).glob("seed*")):
                saved = checkpoints(run)
                initial = latents(model, saved[0], eval_set.images, where)[kept]
                final = latents(model, saved[-1], eval_set.images, where)[kept]
                rho = canonical_correlations(final, targets)
                record = {
                    "map": map_name,
                    "regularizer": regularizer,
                    "seed": run.name,
                    "step": int(saved[-1].stem.split("_")[1]),
                    "cca": {
                        dim: float(canonical_correlations(final, targets[:, :dim]).mean())
                        for dim in DIMS
                    },
                    "procrustes": procrustes_disparity(final, targets),
                    "cca_initial": float(canonical_correlations(initial, targets).mean()),
                    "latent_spectral_s": spectral_score(
                        latents(model, saved[-1], uniform.images, where), maze.loops
                    ),
                }
                rows.append(record)
                if run.name == "seed0":
                    profiles[regularizer] = np.pad(rho, (0, LATENT - len(rho)))
                cca = record["cca"]
                print(
                    f"{map_name} | {regularizer} | {run.name} | {record['step']} | "
                    f"{cca[2]:.3f} | {cca[8]:.3f} | {cca[LATENT]:.3f} | "
                    f"{record['procrustes']:.3f} | {record['cca_initial']:.3f} | "
                    f"{record['latent_spectral_s']:.3f}",
                    flush=True,
                )
        figure(
            maze,
            embedding[spots[spots >= 0]],
            uniform.positions[spots >= 0],
            profiles,
            root / "figures" / "5.9" / f"{map_name}.png",
        )
    target = root / "figures" / "5.9" / "prh.json"
    partial = target.with_name("prh.partial.json")
    partial.write_text(json.dumps(rows, indent=1))
    partial.rename(target)
    print(f"total seconds: {time.perf_counter() - start:.0f}")


if __name__ == "__main__":
    main()
