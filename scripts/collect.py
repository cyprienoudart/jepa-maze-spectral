import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jepa_maze_spectral import data_dir
from jepa_maze_spectral.data import (
    LONG_BAR,
    SPLITS,
    UNIFORM_SEED,
    collect_trajectories,
    collect_uniform,
    h1_persistence,
    path,
    save,
)
from jepa_maze_spectral.maze import MAZES, SIZE


def figure(maze, train, uniform, bars, target):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(train.images[0, 0], cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"{maze.name}: frame 0 of trajectory 0")
    for walk in train.positions[:10]:
        axes[1].plot(walk[:, 0], walk[:, 1], lw=0.8)
    axes[1].set_title("10 training trajectories")
    walk = uniform.walk[0]
    axes[2].scatter(uniform.positions[:, 0], uniform.positions[:, 1], c=walk, s=6)
    axes[2].scatter(*uniform.positions[0], c="red", s=30)
    axes[2].set_title("maxmin points, walking distance from red")
    for ax in axes[1:3]:
        for x0, y0, x1, y1 in maze.blocks:
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color="0.6"))
        ax.set_xlim(0, SIZE)
        ax.set_ylim(0, SIZE)
        ax.set_aspect("equal")
    axes[3].bar(np.arange(len(bars[:10])), bars[:10])
    axes[3].axhline(LONG_BAR, color="red", ls="--")
    axes[3].set_title("10 longest H1 bars (cells)")
    fig.tight_layout()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Collect maze trajectories and uniform points.")
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=50)
    parser.add_argument("--length", type=int, default=100)
    parser.add_argument("--candidates", type=int, default=20000)
    parser.add_argument("--points", type=int, default=1000)
    args = parser.parse_args()
    sizes = {"train": args.train, "eval": args.eval}
    root = data_dir()
    print("map | split | trajectories | frames | seconds | MB")
    summary = []
    for maze in MAZES.values():
        records = {}
        for split, seed in SPLITS.items():
            start = time.perf_counter()
            records[split] = collect_trajectories(maze, sizes[split], args.length, seed)
            target = path(maze.name, split, root)
            save(records[split], target)
            seconds = time.perf_counter() - start
            frames = records[split].images.shape[0] * records[split].images.shape[1]
            megabytes = target.stat().st_size / 1e6
            row = (maze.name, split, sizes[split], frames, f"{seconds:.1f}", f"{megabytes:.1f}")
            print(" | ".join(map(str, row)))
        start = time.perf_counter()
        uniform = collect_uniform(maze, args.candidates, args.points, UNIFORM_SEED)
        target = path(maze.name, "uniform", root)
        save(uniform, target)
        seconds = time.perf_counter() - start
        print(
            f"{maze.name} | uniform | - | {args.points} | {seconds:.1f} | "
            f"{target.stat().st_size / 1e6:.1f}"
        )
        bars = h1_persistence(uniform.positions)
        long = int(np.sum(bars >= LONG_BAR))
        noise = bars[long] if long < len(bars) else 0.0
        summary.append((maze.name, maze.loops, long, bars[:3], noise))
        figure(maze, records["train"], uniform, bars, root / "figures" / "5.6" / f"{maze.name}.png")
    print("map | expected loops | long H1 bars | longest bars | longest short bar")
    for name, expected, long, top, noise in summary:
        top = ", ".join(f"{b:.2f}" for b in top)
        print(f"{name} | {expected} | {long} | {top} | {noise:.2f}")


if __name__ == "__main__":
    main()
