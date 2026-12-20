import torch
import torch.nn.functional as F

REGULARIZERS = ("sg", "vicreg", "svreg", "collapsed")
EPS = 1e-4
VICREG_VARIANCE = 25.0
VICREG_COVARIANCE = 1.0
VICREG_PREDICTION = 25.0
SVREG_FLOOR = 1.0
SVREG_DIRECTIONS = 64
SVREG_WEIGHT = 10.0


def prediction(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(predicted, target)


def std(values: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(values.var(dim=0) + EPS)


def std_floor(values: torch.Tensor, floor: float) -> torch.Tensor:
    return F.relu(floor - std(values)).mean()


def squared_std_floor(values: torch.Tensor, floor: float) -> torch.Tensor:
    return F.relu(floor - std(values)).pow(2).mean()


def vicreg(latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = latents.reshape(-1, latents.shape[-1])
    variance = std_floor(flat, 1.0)
    centered = flat - flat.mean(dim=0)
    covariance = centered.T @ centered / (len(flat) - 1)
    off = covariance - torch.diag(torch.diag(covariance))
    return variance, off.pow(2).sum() / flat.shape[-1]


def random_directions(dim: int, count: int, generator: torch.Generator) -> torch.Tensor:
    directions = torch.randn(dim, count, generator=generator)
    return directions / directions.norm(dim=0, keepdim=True)


def svreg(latents: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    flat = latents.reshape(-1, latents.shape[-1])
    directions = random_directions(flat.shape[-1], SVREG_DIRECTIONS, generator).to(flat)
    return squared_std_floor(flat @ directions, SVREG_FLOOR)


def objective(
    regularizer: str, latents: torch.Tensor, predicted: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    target = latents[:, 1:]
    if regularizer == "sg":
        loss = prediction(predicted, target.detach())
        return loss, {"prediction": loss}
    error = prediction(predicted, target)
    if regularizer == "collapsed":
        return error, {"prediction": error}
    if regularizer == "vicreg":
        variance, covariance = vicreg(latents)
        loss = (
            VICREG_PREDICTION * error + VICREG_VARIANCE * variance + VICREG_COVARIANCE * covariance
        )
        return loss, {"prediction": error, "variance": variance, "covariance": covariance}
    if regularizer == "svreg":
        floor = svreg(latents, generator)
        return error + SVREG_WEIGHT * floor, {"prediction": error, "floor": floor}
    raise KeyError(f"Unknown regularizer {regularizer!r}, expected {REGULARIZERS}")
