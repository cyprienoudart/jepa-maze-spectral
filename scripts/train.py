import argparse
import time

from jepa_maze_spectral import data_dir
from jepa_maze_spectral.data import load_trajectories, load_uniform
from jepa_maze_spectral.losses import REGULARIZERS
from jepa_maze_spectral.maze import MAZES
from jepa_maze_spectral.train import Config, device, train


def main():
    parser = argparse.ArgumentParser(description="Train small action-conditioned JEPAs.")
    parser.add_argument("--maps", nargs="+", default=list(MAZES), choices=list(MAZES))
    parser.add_argument(
        "--regularizers", nargs="+", default=list(REGULARIZERS), choices=list(REGULARIZERS)
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--steps", type=int, default=Config.steps)
    parser.add_argument("--checkpoints", type=int, default=Config.checkpoints)
    args = parser.parse_args()
    root = data_dir()
    where = device()
    print(f"device: {where}")
    print("map | regularizer | seed | probe R2 | geodesic Spearman | latent std | seconds")
    start = time.perf_counter()
    for map_name in args.maps:
        train_set = load_trajectories(map_name, "train", root)
        eval_set = load_trajectories(map_name, "eval", root)
        uniform = load_uniform(map_name, root)
        for regularizer in args.regularizers:
            for seed in args.seeds:
                config = Config(
                    map_name, regularizer, seed, steps=args.steps, checkpoints=args.checkpoints
                )
                summary = train(config, train_set, eval_set, uniform, root, where)
                last = summary["history"][-1]
                print(
                    f"{map_name} | {regularizer} | {seed} | {last['probe_r2']:.3f} | "
                    f"{last['geodesic_spearman']:.3f} | {last['latent_std']:.3g} | "
                    f"{summary['seconds']:.0f}",
                    flush=True,
                )
    print(f"total seconds: {time.perf_counter() - start:.0f}")


if __name__ == "__main__":
    main()
