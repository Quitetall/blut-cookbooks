"""The trainer's step records carry the peak GPU memory the process reserved
(`vram_peak_mb`, from `torch.cuda.max_memory_reserved`), beside the existing
`vram_mb` that is what is allocated after the step. Off the GPU the peak is
absent, not 0. These run on the CPU: `torch.cuda` is stubbed."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import blut_core.trainer as trainer  # noqa: E402
from blut_core import build_ingredient  # noqa: E402
from blut_core.checkpoint_slot import ENV_CHECKPOINT_DIR  # noqa: E402

MIB = 1024 * 1024


@pytest.fixture(autouse=True)
def _no_slot(monkeypatch):
    monkeypatch.delenv(ENV_CHECKPOINT_DIR, raising=False)


def _stub_cuda(monkeypatch, available=True):
    """Stub the three torch.cuda calls the trainer makes, on the real module
    (replacing the module would break torch's own seeding)."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 100 * MIB)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved",
                        lambda device=None: calls.append(device) or 900 * MIB + 1)
    return calls


def test_peak_is_max_memory_reserved_and_vram_stays_allocated(monkeypatch):
    calls = _stub_cuda(monkeypatch)
    assert trainer._vram_peak_mb("cuda:0") == 900
    assert calls == ["cuda:0"]
    assert trainer._vram_mb("cuda:0") == 100, "vram is still memory allocated"


def test_peak_is_absent_on_the_cpu(monkeypatch):
    calls = _stub_cuda(monkeypatch)
    assert trainer._vram_peak_mb("cpu") is None
    assert calls == [], "the CPU never asks CUDA"
    _stub_cuda(monkeypatch, available=False)
    assert trainer._vram_peak_mb("cuda:0") is None


class _Rec:
    def __init__(self):
        self.lines = []

    def __call__(self, metrics, kind=None):
        self.lines.append(dict(metrics, kind=kind))


def _train(tmp_path):
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 1)

        def forward(self, rows):
            return self.lin(torch.tensor([r["x"] for r in rows])).squeeze(-1)

    def loss(out, rows):
        return torch.nn.functional.mse_loss(out, torch.tensor([r["y"] for r in rows]))

    rec = _Rec()
    config = {
        "dataset_path": "unused", "output_dir": str(tmp_path),
        "optimizer": {"kind": "optimizer", "name": "sgd", "config": {"lr": 0.1}},
        "scheduler": {"kind": "scheduler", "name": "constant", "config": {"warmup_epochs": 0}},
        "step": {"kind": "step", "name": "standard", "config": {}},
        "epochs": 1, "batch_size": 2, "device": "cpu", "log_every_steps": 1,
    }
    rows = [{"x": [float(i), 1.0], "y": 0.5} for i in range(4)]
    trainer.train_loop(config, {"model": Net(), "loss": loss, "logging": rec,
                                "step": build_ingredient("step", "standard", {}),
                                "checkpoint": lambda p, path: torch.save(p, path)}, rows)
    return rec.lines


def test_cpu_step_records_have_no_peak(tmp_path, monkeypatch):
    _stub_cuda(monkeypatch)  # a CUDA host that trains on the cpu
    steps = [m for m in _train(tmp_path) if m["kind"] == "step"]
    assert steps and all("vram_peak_mb" not in m for m in steps)


def test_step_records_carry_the_peak_when_the_device_has_one(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "_vram_peak_mb", lambda device: 42)
    steps = [m for m in _train(tmp_path) if m["kind"] == "step"]
    assert steps and all(m["vram_peak_mb"] == 42 for m in steps)
