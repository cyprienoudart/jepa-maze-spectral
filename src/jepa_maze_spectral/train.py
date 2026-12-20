import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from jepa_maze_spectral.data import Trajectories, Uniform
from jepa_maze_spectral.losses import REGULARIZERS, objective
from jepa_maze_spectral.model import JEPA


@dataclass(frozen=True)
class Config:
    map_name: str
    regularizer: str
    seed: int
    steps: int = 3000
    batch: int = 128
    horizon: int = 3
    lr: float = 3e-4
    weight_decay: float = 1e-4
    checkpoints: int = 24
    probe_frames: int = 5000


def checkpoint_steps(steps: int, count: int) -> list[int]:
    spaced = np.geomspace(1, steps, count)
    return [0] + sorted({int(round(s)) for s in spaced})


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def run_dir(root: Path, config: Config) -> Path:
    return root / "runs" / config.map_name / config.regularizer / f"seed{config.seed}"


@torch.no_grad()
def encode(model: JEPA, images: np.ndarray, where: torch.device, chunk: int = 1024) -> np.ndarray:
    model.eval()
    flat = images.reshape(-1, *images.shape[-2:])
    parts = [
        model.encoder(torch.from_numpy(flat[i : i + chunk]).to(where)).cpu()
        for i in range(0, len(flat), chunk)
    ]
    model.train()
    return torch.cat(parts).numpy().reshape(*images.shape[:-2], -1)


def probe_r2(train_latents, train_positions, eval_latents, eval_positions) -> float:
    probe = Ridge(alpha=1e-3).fit(train_latents, train_positions)
    return float(probe.score(eval_latents, eval_positions))


def geodesic_spearman(latents: np.ndarray, walk: np.ndarray) -> float:
    upper = np.triu_indices(len(latents), k=1)
    distances = np.linalg.norm(latents[:, None] - latents[None], axis=-1)
    return float(spearmanr(distances[upper], walk[upper]).statistic)


def health(model, probe_set, eval_set: Trajectories, uniform: Uniform, where) -> dict:
    probe_images, probe_positions = probe_set
    train_latents = encode(model, probe_images, where)
    eval_latents = encode(model, eval_set.images, where).reshape(
        -1, model.encoder.head.out_features
    )
    uniform_latents = encode(model, uniform.images, where)
    centered = uniform_latents - uniform_latents.mean(axis=0)
    return {
        "probe_r2": probe_r2(
            train_latents, probe_positions, eval_latents, eval_set.positions.reshape(-1, 2)
        ),
        "geodesic_spearman": geodesic_spearman(uniform_latents, uniform.walk),
        "latent_std": float(centered.std(axis=0).mean()),
    }


def windows(train: Trajectories, batch: int, horizon: int, rng: np.random.Generator):
    count, length = train.actions.shape[:2]
    which = rng.integers(count, size=batch)
    start = rng.integers(length - horizon + 1, size=batch)
    offsets = start[:, None] + np.arange(horizon + 1)
    frames = train.images[which[:, None], offsets]
    actions = train.actions[which[:, None], offsets[:, :-1]]
    return frames, actions


def train(
    config: Config,
    train_set: Trajectories,
    eval_set: Trajectories,
    uniform: Uniform,
    root: Path,
    where: torch.device | None = None,
) -> dict:
    if config.regularizer not in REGULARIZERS:
        raise KeyError(f"Unknown regularizer {config.regularizer!r}, expected {REGULARIZERS}")
    where = where or device()
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    model = JEPA().to(where)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    flat_images = train_set.images[:, :-1].reshape(-1, *train_set.images.shape[-2:])
    flat_positions = train_set.positions[:, :-1].reshape(-1, 2)
    chosen = rng.choice(
        len(flat_images), size=min(config.probe_frames, len(flat_images)), replace=False
    )
    probe_set = (flat_images[chosen], flat_positions[chosen])
    target = run_dir(root, config)
    target.mkdir(parents=True, exist_ok=True)
    saves = set(checkpoint_steps(config.steps, config.checkpoints))
    history = []
    losses = {}
    start = time.perf_counter()
    for step in range(config.steps + 1):
        if step in saves:
            record = {"step": step, **health(model, probe_set, eval_set, uniform, where)}
            history.append({**record, **losses})
            torch.save(model.state_dict(), target / f"step_{step:05d}.pt")
        if step == config.steps:
            break
        frames, actions = windows(train_set, config.batch, config.horizon, rng)
        latents, predicted = model(
            torch.from_numpy(frames).to(where), torch.from_numpy(actions).to(where)
        )
        loss, parts = objective(config.regularizer, latents, predicted, generator)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step + 1 in saves:
            losses = {k: v.item() for k, v in parts.items()}
    summary = {
        "config": asdict(config),
        "device": str(where),
        "seconds": time.perf_counter() - start,
        "history": history,
    }
    partial = target / "metrics.partial.json"
    partial.write_text(json.dumps(summary, indent=1))
    partial.rename(target / "metrics.json")
    return summary
