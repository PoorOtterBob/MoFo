"""Standalone unit tests for MoFo core model."""
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ts_benchmark.baselines.time_series_library.patchs.MoFo import MoFo


@pytest.mark.parametrize("periodic", [24, 12])
@pytest.mark.parametrize("device_name", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_mofo_forward_backward(periodic, device_name):
    torch.manual_seed(0)
    device = torch.device(device_name)
    cfg = SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=96, pred_len=24, enc_in=7, d_model=16,
        periodic=periodic, head=4, d_layers=1, bias=1, cias=1,
    )
    model = MoFo(cfg).to(device)
    x = torch.randn(2, 96, 7, device=device, requires_grad=True)
    x_mark = torch.zeros(2, 96, 4, device=device)
    y = model(x, x_mark, None, None)
    assert y.shape == (2, 24, 7)
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
