import pytest
import torch

from jepa_maze_spectral.losses import (
    REGULARIZERS,
    SVREG_FLOOR,
    objective,
    random_directions,
    std_floor,
    svreg,
    vicreg,
)


def generator():
    return torch.Generator().manual_seed(0)


def test_std_floor_is_zero_above_the_floor_and_positive_below():
    wide = 3 * torch.randn(4000, 8)
    assert std_floor(wide, 1.0).item() == 0.0
    assert std_floor(0.1 * wide, 1.0).item() > 0.5


def test_random_directions_are_unit_vectors():
    directions = random_directions(32, 10, generator())
    torch.testing.assert_close(directions.norm(dim=0), torch.ones(10))


def test_svreg_sees_a_latent_squeezed_on_one_axis():
    spread = 2 * SVREG_FLOOR * torch.randn(4000, 32)
    assert svreg(spread, generator()).item() == pytest.approx(0.0, abs=1e-3)
    squeezed = spread.clone()
    squeezed[:, 1:] *= 1e-3
    assert svreg(squeezed, generator()).item() > 0.5


def test_vicreg_covariance_sees_correlated_axes():
    independent = torch.randn(4000, 4)
    correlated = independent.clone()
    correlated[:, 1] = correlated[:, 0]
    assert vicreg(correlated)[1] > 10 * vicreg(independent)[1]


def test_stop_gradient_leaves_targets_without_gradient():
    latents = torch.randn(6, 4, 8, requires_grad=True)
    predicted = torch.randn(6, 3, 8, requires_grad=True)
    loss, _ = objective("sg", latents, predicted, generator())
    loss.backward()
    assert latents.grad is None or latents.grad.abs().sum() == 0
    latents.grad = None
    loss, _ = objective("collapsed", latents, predicted, generator())
    loss.backward()
    assert latents.grad[:, 1:].abs().sum() > 0


def test_a_collapsed_latent_is_only_penalized_by_the_regularizers():
    latents = torch.zeros(6, 4, 8)
    predicted = torch.zeros(6, 3, 8)
    totals = {r: objective(r, latents, predicted, generator())[0].item() for r in REGULARIZERS}
    assert totals["collapsed"] == 0.0 and totals["sg"] == 0.0
    assert totals["vicreg"] > 0 and totals["svreg"] > 0


def test_an_unknown_regularizer_is_refused():
    with pytest.raises(KeyError):
        objective("ema", torch.zeros(2, 2, 4), torch.zeros(2, 1, 4), generator())
