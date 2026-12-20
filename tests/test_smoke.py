import numpy as np
import pytest
from ripser import ripser

import jepa_maze_spectral


def test_package_has_a_version():
    assert jepa_maze_spectral.__version__


def test_data_dir_comes_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv(jepa_maze_spectral.DATA_ENV, raising=False)
    with pytest.raises(RuntimeError):
        jepa_maze_spectral.data_dir()
    monkeypatch.setenv(jepa_maze_spectral.DATA_ENV, str(tmp_path))
    assert jepa_maze_spectral.data_dir() == tmp_path


def test_a_clean_circle_has_one_long_h1_bar():
    angles = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    h1 = ripser(circle, maxdim=1)["dgms"][1]
    assert np.sum(h1[:, 1] - h1[:, 0] > 0.5) == 1
