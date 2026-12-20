import torch
from torch import nn

from jepa_maze_spectral.maze import IMAGE

LATENT = 32
ACTION = 2
CHANNELS = (32, 64, 128, 128)
HIDDEN = 256


class Encoder(nn.Module):
    def __init__(self, latent: int = LATENT, channels: tuple[int, ...] = CHANNELS):
        super().__init__()
        layers = []
        previous = 1
        for width in channels:
            layers += [nn.Conv2d(previous, width, 4, stride=2, padding=1), nn.GELU()]
            previous = width
        self.features = nn.Sequential(*layers)
        side = IMAGE // 2 ** len(channels)
        self.head = nn.Linear(previous * side * side, latent)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = images.float().unsqueeze(-3) / 255.0
        batch = x.shape[:-3]
        x = self.features(x.reshape(-1, *x.shape[-3:]))
        return self.head(x.flatten(1)).reshape(*batch, -1)


class Predictor(nn.Module):
    def __init__(self, latent: int = LATENT, action: int = ACTION, hidden: int = HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent + action, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent),
        )

    def forward(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return latent + self.net(torch.cat([latent, action], dim=-1))

    def rollout(self, start: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        steps = []
        latent = start
        for t in range(actions.shape[1]):
            latent = self(latent, actions[:, t])
            steps.append(latent)
        return torch.stack(steps, dim=1)


class JEPA(nn.Module):
    def __init__(self, latent: int = LATENT):
        super().__init__()
        self.encoder = Encoder(latent)
        self.predictor = Predictor(latent)

    def forward(self, frames: torch.Tensor, actions: torch.Tensor):
        latents = self.encoder(frames)
        predicted = self.predictor.rollout(latents[:, 0], actions)
        return latents, predicted
