"""tools/coarsen_cache.py: the coarse cache is the step_skip path's data, on a grid of factor * dt."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from mdgan.data.dataset import WindowDataset, coarsen
from mdgan.data.preprocess import PREPROCESS_VERSION, SystemData

TOOL = Path(__file__).resolve().parents[1] / "tools" / "coarsen_cache.py"


def _tool():
    spec = importlib.util.spec_from_file_location("coarsen_cache", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _system(n=5, t=1003, seed=0):
    d = np.random.default_rng(seed).normal(0, 0.05, (n, t, 3)).astype(np.float32)
    return SystemData("SYN", d, 1.0, np.full((n, 3), 4.5), {"preprocess_version": PREPROCESS_VERSION, "units": "nm"})


def test_coarse_cache_is_the_step_skip_data(tmp_path):
    src = tmp_path / "fine.npz"
    _system().save(src)
    out = tmp_path / "coarse.npz"
    assert _tool().main([str(src), "10", str(out)]) == 0
    fine, coarse = SystemData.load(src), SystemData.load(out)
    assert coarse.displacements.shape == (5, 100, 3) and coarse.displacements.dtype == np.float32
    assert coarse.dt_ps == 10.0
    expected = coarsen(fine.displacements.astype(np.float64), 10, 0).astype(np.float32)
    np.testing.assert_array_equal(coarse.displacements, expected)
    assert coarse.meta["coarsen_factor"] == 10 and coarse.meta["coarsen_steps_dropped_at_end"] == 3
    assert coarse.meta["n_steps"] == 100 and coarse.meta["dt_ps"] == 10.0 and coarse.meta["units"] == "nm"
    assert coarse.meta["preprocess_version"] == PREPROCESS_VERSION
    json.dumps(coarse.meta)
    # the training windows from the coarse cache at step_skip 1 are those from the fine cache at step_skip 10
    a = WindowDataset(fine, block_len=4, step_skip=10, window_offset_max_steps=8)
    b = WindowDataset(coarse, block_len=4, step_skip=1, window_offset_max_steps=8)
    assert a.sigma_nm == pytest.approx(b.sigma_nm, rel=1e-6)
    np.testing.assert_allclose(a.windows.numpy(), b.windows.numpy(), rtol=0, atol=1e-5)
    assert a.block_sum_variance(3) == pytest.approx(b.block_sum_variance(3), rel=1e-5)


def test_refuses_to_overwrite(tmp_path):
    src = tmp_path / "fine.npz"
    _system().save(src)
    out = tmp_path / "coarse.npz"
    out.write_text("x")
    with pytest.raises(SystemExit):
        _tool().main([str(src), "10", str(out)])
