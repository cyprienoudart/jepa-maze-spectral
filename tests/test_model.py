import numpy as np
import torch

from jepa_maze_spectral.data import collect_trajectories, collect_uniform
from jepa_maze_spectral.maze import IMAGE, MAZES
from jepa_maze_spectral.model import JEPA, LATENT
from jepa_maze_spectral.train import Config, checkpoint_steps, geodesic_spearman, train, windows


def test_jepa_shapes_follow_the_rollout():
    model = JEPA()
    frames = torch.randint(0, 256, (5, 4, IMAGE, IMAGE), dtype=torch.uint8)
    actions = torch.rand(5, 3, 2)
    latents, predicted = model(frames, actions)
    assert latents.shape == (5, 4, LATENT)
    assert predicted.shape == (5, 3, LATENT)


def test_rollout_feeds_each_prediction_into_the_next_step():
    model = JEPA()
    start = torch.randn(2, LATENT)
    actions = torch.rand(2, 2, 2)
    rolled = model.predictor.rollout(start, actions)
    first = model.predictor(start, actions[:, 0])
    second = model.predictor(first, actions[:, 1])
    torch.testing.assert_close(rolled[:, 1], second)


def test_checkpoints_are_log_spaced_and_include_both_ends():
    steps = checkpoint_steps(3000, 24)
    assert steps[0] == 0 and steps[1] == 1 and steps[-1] == 3000
    assert steps == sorted(set(steps))
    gaps = np.diff(steps)
    assert gaps[-1] > 50 * gaps[1]


def test_windows_pair_each_action_with_the_frame_it_leaves():
    rng = np.random.default_rng(0)
    images = np.arange(3 * 11).reshape(3, 11, 1, 1).repeat(2, 2).repeat(2, 3).astype(np.uint8)
    actions = np.arange(3 * 10, dtype=np.float32).reshape(3, 10, 1).repeat(2, 2)
    trajectories = type("T", (), {"images": images, "actions": actions})
    frames, chosen = windows(trajectories, 16, 3, rng)
    assert frames.shape == (16, 4, 2, 2) and chosen.shape == (16, 3, 2)
    trajectory, start = np.divmod(frames[:, 0, 0, 0].astype(int), 11)
    np.testing.assert_array_equal(chosen[:, 0, 0], trajectory * 10 + start)
    np.testing.assert_array_equal(frames[:, 3, 0, 0], frames[:, 0, 0, 0] + 3)


def test_geodesic_spearman_is_one_for_an_isometry():
    points = np.random.default_rng(0).normal(size=(40, 2))
    walk = np.linalg.norm(points[:, None] - points[None], axis=-1)
    assert geodesic_spearman(2 * points, walk) > 0.999


def test_a_short_run_writes_checkpoints_and_health(tmp_path):
    maze = MAZES["pillar"]
    train_set = collect_trajectories(maze, 6, 10, 0)
    eval_set = collect_trajectories(maze, 2, 10, 1)
    uniform = collect_uniform(maze, 500, 30, 2)
    config = Config("pillar", "svreg", 0, steps=4, batch=8, checkpoints=3, probe_frames=40)
    summary = train(config, train_set, eval_set, uniform, tmp_path, torch.device("cpu"))
    folder = tmp_path / "runs" / "pillar" / "svreg" / "seed0"
    assert (folder / "metrics.json").exists()
    assert [r["step"] for r in summary["history"]] == checkpoint_steps(4, 3)
    assert len(list(folder.glob("step_*.pt"))) == len(summary["history"])
    assert np.isfinite(summary["history"][-1]["geodesic_spearman"])
