"""Trainable-only checkpoints, the export hook, on the CPU.

A model that trains a head on a frozen base checkpoints only what trains: the
parameters with requires_grad, their optimizer state, and the buffers. The
frozen base is recorded by name, shape and dtype, and a resume onto a
different base is refused. A run resumed from such a checkpoint ends exactly
where an uninterrupted one does. After training, rank 0 exports the trained
model into `<output_dir>/export` once.
"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import blut_core.trainer as trainer  # noqa: E402
from blut_core import build_ingredient  # noqa: E402
from blut_core import checkpoint as ckpt  # noqa: E402
from blut_core.checkpoint_slot import (  # noqa: E402
    ENV_ATTEMPT_ID, ENV_CHECKPOINT_DIR, ENV_RESUME, ENV_RUN_ID, Slot,
)

STEPS_PER_EPOCH = 10
EPOCHS = 2
WIDTH = 256


class Crash(Exception):
    """Stands in for the node going away."""


class HeadOnBase(torch.nn.Module):
    """A frozen base, a frozen norm whose running statistics still move in
    train mode, and a small trainable head."""

    def __init__(self, width=WIDTH, dtype=torch.float32, extra_head=False):
        super().__init__()
        self.base = torch.nn.Sequential(torch.nn.Linear(4, width), torch.nn.ReLU(),
                                        torch.nn.Linear(width, width)).to(dtype)
        self.norm = torch.nn.BatchNorm1d(width).to(dtype)
        # Dropout makes the loss depend on the RNG.
        self.drop = torch.nn.Dropout(0.3)
        self.head = torch.nn.Linear(width, 1).to(dtype)
        if extra_head:
            self.head2 = torch.nn.Linear(width, 1).to(dtype)
        for p in list(self.base.parameters()) + list(self.norm.parameters()):
            p.requires_grad_(False)

    def forward(self, x):
        return self.head(self.drop(self.norm(self.base(x.to(self.head.weight.dtype)))))


def _model(**kw):
    torch.manual_seed(0)
    return HeadOnBase(**kw)


def _rows():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(40, 4, generator=g)
    y = x.sum(dim=1) * 0.5
    return [{"x": x[i].tolist(), "y": float(y[i])} for i in range(40)]


def _config(out: Path, **extra):
    cfg = {
        "dataset_path": "unused",
        "output_dir": str(out),
        "optimizer": {"kind": "optimizer", "name": "adamw", "config": {"lr": 1e-2}},
        "scheduler": {"kind": "scheduler", "name": "constant", "config": {}},
        "epochs": EPOCHS,
        "batch_size": 4,
        "device": "cpu",
        "checkpoint_every_steps": 3,
        "trainable_only": True,
    }
    cfg.update(extra)
    return cfg


def _run(out: Path, losses: list, epoch_losses: list, crash_at=None, model=None, **extra):
    """One trainer run; `crash_at` raises on that step call of this run."""
    calls = [0]

    def step(model, optimizer, loss_fn, batch, **kw):
        calls[0] += 1
        if crash_at is not None and calls[0] == crash_at:
            raise Crash(f"node lost at call {crash_at}")
        x = torch.tensor([r["x"] for r in batch])
        y = torch.tensor([[r["y"]] for r in batch])
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x).float(), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        return loss

    def emit(metrics, kind=None):
        if kind == "epoch":
            epoch_losses.append(metrics["loss"])

    ingredients = {
        "model": model if model is not None else _model(),
        "loss": None,
        "step": step,
        "logging": emit,
        "checkpoint": lambda payload, path: torch.save(payload, path),
    }
    trainer.train_loop(_config(out, **extra), ingredients, _rows())
    return torch.load(out / "model.pt", weights_only=True)


def _slot_env(monkeypatch, slot_dir: Path, resume: bool, attempt: str):
    monkeypatch.setenv(ENV_CHECKPOINT_DIR, str(slot_dir))
    monkeypatch.setenv(ENV_RESUME, "1" if resume else "0")
    monkeypatch.setenv(ENV_RUN_ID, "job-1")
    monkeypatch.setenv(ENV_ATTEMPT_ID, attempt)


def _no_slot(monkeypatch):
    monkeypatch.delenv(ENV_CHECKPOINT_DIR, raising=False)


TRAINABLE = {"head.weight", "head.bias"}
BUFFERS = {"norm.running_mean", "norm.running_var", "norm.num_batches_tracked"}
FROZEN = ["base.0.weight", "base.0.bias", "base.2.weight", "base.2.bias",
          "norm.weight", "norm.bias"]


def _tensor_bytes(obj) -> int:
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v) for v in obj)
    return 0


# ---- what a trainable-only checkpoint holds ---------------------------------

def test_the_checkpoint_holds_only_the_trainable_state(tmp_path, monkeypatch):
    slot_dir = tmp_path / "slot"
    _slot_env(monkeypatch, slot_dir, resume=False, attempt="job-1/a/1")
    model_pt = _run(tmp_path / "small", [], [])
    small = Slot(slot_dir, False).checkpoints()
    assert [s for s, _ in small] == [20, 18], "the newest two, the final one included"
    payload = ckpt.load(small[0][1], require_sidecar=True)

    assert set(payload["model"]) == TRAINABLE | BUFFERS
    assert payload["trainable_only"] is True
    assert [e[0] for e in payload["frozen_manifest"]] == FROZEN
    assert payload["frozen_manifest"][2] == ["base.2.weight", [WIDTH, WIDTH], "float32"]
    assert payload["frozen_fingerprint"] == ckpt.frozen_fingerprint(payload["frozen_manifest"])
    # Optimizer state for the two head tensors, nothing for the frozen base.
    assert len(payload["opt"]["state"]) == 2
    trained = {k: v for k, v in _model().state_dict().items() if k in TRAINABLE | BUFFERS}
    weights = _tensor_bytes(payload["model"])
    assert weights == _tensor_bytes(trained)
    # The final model.pt is the same trainable-only form.
    assert set(model_pt["model"]) == TRAINABLE | BUFFERS
    assert model_pt["frozen_fingerprint"] == payload["frozen_fingerprint"]

    # The same run checkpointing whole: the base dominates the file.
    full_dir = tmp_path / "full-slot"
    _slot_env(monkeypatch, full_dir, resume=False, attempt="job-2/a/1")
    _run(tmp_path / "full", [], [], trainable_only=False)
    full = Slot(full_dir, False).checkpoints()
    full_payload = ckpt.load(full[0][1], require_sidecar=True)
    assert "trainable_only" not in full_payload
    base_bytes = _tensor_bytes(full_payload["model"]) - weights
    assert base_bytes > 60 * weights
    small_size, full_size = small[0][1].stat().st_size, full[0][1].stat().st_size
    assert full_size - small_size >= base_bytes, (small_size, full_size)
    assert small_size * 10 < full_size, (small_size, full_size)
    assert (tmp_path / "small" / "model.pt").stat().st_size * 10 < \
        (tmp_path / "full" / "model.pt").stat().st_size


def test_load_trainable_restores_the_trained_model(tmp_path, monkeypatch):
    _no_slot(monkeypatch)
    model = _model()
    saved = _run(tmp_path / "out", [], [], model=model)
    fresh = _model()
    ckpt.load_trainable(fresh, saved, where="model.pt")
    for name, value in model.state_dict().items():
        assert torch.equal(fresh.state_dict()[name], value), name


# ---- resume -----------------------------------------------------------------

def test_cpu_resume_gives_identical_losses(tmp_path, monkeypatch, capsys):
    _no_slot(monkeypatch)
    base_losses, base_epochs = [], []
    base_model = _model()
    _run(tmp_path / "baseline", base_losses, base_epochs, model=base_model)
    assert len(base_losses) == STEPS_PER_EPOCH * EPOCHS

    slot_dir = tmp_path / "slot"
    _slot_env(monkeypatch, slot_dir, resume=False, attempt="job-1/a/1")
    first = []
    with pytest.raises(Crash):
        _run(tmp_path / "a1", first, [], crash_at=14)
    assert [s for s, _ in Slot(slot_dir, False).checkpoints()] == [12, 9]

    _slot_env(monkeypatch, slot_dir, resume=True, attempt="job-1/a/2")
    capsys.readouterr()
    second, second_epochs = [], []
    resumed_model = _model()
    _run(tmp_path / "a2", second, second_epochs, model=resumed_model)
    out = capsys.readouterr().out
    assert "resumed from step-0000000012.pt: step 12/20, epoch 2, batch 2/10" in out
    assert "trainable_only: checkpoints hold 5 tensors" in out

    assert first[:12] + second == base_losses
    assert second_epochs == base_epochs[1:]
    # Every tensor, the frozen base and the running statistics included.
    for name, value in base_model.state_dict().items():
        assert torch.equal(resumed_model.state_dict()[name], value), name


@pytest.mark.parametrize("other, why", [
    (dict(width=WIDTH // 2), "base.0.weight was float32[256, 4], is float32[128, 4]"),
    (dict(dtype=torch.float64), "base.0.weight was float32[256, 4], is float64[256, 4]"),
])
def test_a_frozen_base_mismatch_is_refused(tmp_path, monkeypatch, other, why):
    slot_dir = tmp_path / "slot"
    _slot_env(monkeypatch, slot_dir, resume=False, attempt="job-1/a/1")
    with pytest.raises(Crash):
        _run(tmp_path / "a1", [], [], crash_at=5)

    _slot_env(monkeypatch, slot_dir, resume=True, attempt="job-1/a/2")
    with pytest.raises(ckpt.CheckpointError) as e:
        _run(tmp_path / "a2", [], [], model=_model(**other))
    assert "step-0000000003.pt was trained on a different frozen base" in str(e.value)
    assert why in str(e.value)


def test_a_different_trainable_set_is_refused():
    payload = ckpt.trainable_payload(_model())
    # Same frozen base, one more trainable module: the checkpoint lacks its keys.
    with pytest.raises(ckpt.CheckpointError, match=r"lacks trainable keys \['head2.weight'"):
        ckpt.load_trainable(_model(extra_head=True), payload)
    # A parameter that trained is frozen now: the frozen base differs.
    model = _model()
    model.head.bias.requires_grad_(False)
    with pytest.raises(ckpt.CheckpointError,
                       match="head.bias is a frozen parameter the checkpoint does not record"):
        ckpt.load_trainable(model, payload)
    # A full state dict is not a trainable-only checkpoint.
    with pytest.raises(ckpt.CheckpointError, match="not a trainable-only checkpoint"):
        ckpt.load_trainable(_model(), {"model": _model().state_dict()})
    # Nothing is loaded before the checks pass.
    target = _model(extra_head=True)
    before = {k: v.clone() for k, v in target.state_dict().items()}
    payload["model"]["head.weight"] = torch.full_like(payload["model"]["head.weight"], 9.0)
    with pytest.raises(ckpt.CheckpointError):
        ckpt.load_trainable(target, payload)
    for name, value in target.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_a_model_with_nothing_to_train_is_refused(tmp_path, monkeypatch):
    _no_slot(monkeypatch)
    model = _model()
    for p in model.parameters():
        p.requires_grad_(False)
    with pytest.raises(ckpt.CheckpointError, match="no parameter with requires_grad"):
        _run(tmp_path / "out", [], [], model=model)


def test_the_slot_requires_the_frozen_base_record(tmp_path):
    slot = Slot(tmp_path / "slot", resume=False)
    payload = {"model": {}, "opt": {}, "config": {}, "step": 1, "rng": {},
               "trainable_only": True}
    with pytest.raises(ckpt.CheckpointError, match="frozen_fingerprint"):
        slot.save(payload, step=1, epoch=1)

    # A trainable-only checkpoint without its record is skipped on resume.
    path = slot.path_for(1)
    ckpt.save({**payload, "fingerprint": "fp", "world_size": 1}, path)
    assert slot.load_latest("fp", 1) == (None, None)
    ckpt.save({**payload, "fingerprint": "fp", "world_size": 1, "frozen_fingerprint": "x",
               "frozen_manifest": []}, path)
    loaded, where = slot.load_latest("fp", 1)
    assert where == path and loaded["frozen_fingerprint"] == "x"


@pytest.mark.parametrize("extra, why", [
    ({"ema": {"kind": "ema", "name": "exponential", "config": {}}}, "does not cover an ema"),
    ({"trainable_only": "yes"}, "trainable_only must be true or false"),
])
def test_unrunnable_trainable_only_options_are_refused(tmp_path, monkeypatch, extra, why):
    _no_slot(monkeypatch)
    with pytest.raises(ValueError, match=why):
        _run(tmp_path / "out", [], [], **extra)


# ---- export -----------------------------------------------------------------

EXPORT_CODE = '''
import json
import torch

CALLS = []

def make_export(tag="x"):
    def export(model, export_dir, summary):
        CALLS.append(dict(summary))
        (export_dir / "head.pt").write_bytes(b"")
        torch.save(model.head.state_dict(), export_dir / "head.pt")
        (export_dir / "summary.json").write_text(json.dumps({"tag": tag, **summary}))
    return export

def make_silent_export():
    def export(model, export_dir, summary):
        CALLS.append("silent")
    return export
'''


@pytest.fixture
def export_pkg(tmp_path, monkeypatch):
    code = tmp_path / "code"
    pkg = code / "exportpkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "exports.py").write_text(textwrap.dedent(EXPORT_CODE))
    monkeypatch.syspath_prepend(str(code))
    yield code
    for name in [m for m in sys.modules if m.startswith("exportpkg")]:
        del sys.modules[name]


def _python_export(target, **kwargs):
    return {"kind": "checkpoint", "name": "python",
            "config": {"target": target, "kwargs": kwargs}}


def test_the_export_runs_once_after_training(tmp_path, monkeypatch, export_pkg, capsys):
    _no_slot(monkeypatch)
    out = tmp_path / "out"
    # A stale export of a killed attempt is replaced, not merged into.
    (out / "export").mkdir(parents=True)
    (out / "export" / "stale.bin").write_bytes(b"old")
    epoch_losses = []
    model = _model()
    _run(out, [], epoch_losses, model=model, code_dirs=[str(export_pkg)],
         export=_python_export("exportpkg.exports:make_export", tag="board"))
    from exportpkg.exports import CALLS
    assert len(CALLS) == 1
    summary = CALLS[0]
    assert summary == {"step": 20, "optimizer_steps": 20, "micro_step": 20, "epochs": EPOCHS,
                       "final_loss": epoch_losses[-1], "trainable_only": True}
    files = sorted(p.name for p in (out / "export").iterdir())
    assert files == ["head.pt", "summary.json"]
    assert json.loads((out / "export" / "summary.json").read_text())["tag"] == "board"
    head = torch.load(out / "export" / "head.pt", weights_only=True)
    assert torch.equal(head["weight"], model.head.weight)
    assert (out / "model.pt").is_file(), "the export is beside model.pt"
    text = capsys.readouterr().out
    assert text.index("checkpoint saved to") < text.index("exporting with checkpoint:python")


def test_an_export_that_writes_nothing_fails_the_run(tmp_path, monkeypatch, export_pkg):
    _no_slot(monkeypatch)
    with pytest.raises(RuntimeError, match="export python wrote nothing"):
        _run(tmp_path / "out", [], [],
             export=_python_export("exportpkg.exports:make_silent_export"))


def test_an_export_outside_code_dirs_is_refused_before_training(tmp_path, monkeypatch,
                                                                export_pkg):
    _no_slot(monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    losses = []
    with pytest.raises(ValueError, match="outside the hashed code_dirs"):
        _run(tmp_path / "out", losses, [], code_dirs=[str(elsewhere)],
             export=_python_export("exportpkg.exports:make_export"))
    assert losses == []


@pytest.mark.parametrize("export, why", [
    ({"kind": "checkpoint", "name": "atomic_save", "config": {}},
     "export must be a checkpoint exporter"),
    ({"kind": "model", "name": "save_adapter", "config": {}},
     "export must be a checkpoint exporter"),
    ("save_adapter", "export must be a checkpoint exporter"),
])
def test_an_export_that_is_not_an_exporter_is_refused(tmp_path, monkeypatch, export, why):
    _no_slot(monkeypatch)
    losses = []
    with pytest.raises(ValueError, match=why):
        _run(tmp_path / "out", losses, [], export=export)
    assert losses == []


def test_save_adapter_refuses_a_model_without_an_adapter(tmp_path, monkeypatch):
    _no_slot(monkeypatch)
    with pytest.raises(TypeError, match="save_adapter needs a peft model"):
        _run(tmp_path / "out", [], [],
             export={"kind": "checkpoint", "name": "save_adapter", "config": {}})


class FakePeft(torch.nn.Module):
    """What the stock exporters call on a peft model, recorded."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)
        self.peft_config = {"default": "lora"}
        self.calls = []

    def save_pretrained(self, path, safe_serialization=True):
        self.calls.append(("save_pretrained", safe_serialization))
        (Path(path) / "adapter_model.bin").write_bytes(b"adapter")

    def merge_and_unload(self, safe_merge=False):
        self.calls.append(("merge_and_unload", safe_merge))
        outer = self

        class Merged:
            def save_pretrained(self, path, safe_serialization=True):
                outer.calls.append(("merged.save_pretrained", safe_serialization))
                (Path(path) / "model.safetensors").write_bytes(b"merged")
        return Merged()


def test_the_stock_exporters_call_peft(tmp_path):
    model = FakePeft()
    adapter = build_ingredient("checkpoint", "save_adapter", {})
    adapter(model, tmp_path, {})
    assert model.calls == [("save_pretrained", True)]
    model.calls.clear()
    merge = build_ingredient("checkpoint", "merge_lora", {"safe_serialization": False})
    merge(model, tmp_path, {})
    assert model.calls == [("merge_and_unload", True), ("merged.save_pretrained", False)]
    plain = torch.nn.Linear(2, 2)
    with pytest.raises(TypeError, match="merge_lora needs a peft LoRA model"):
        merge(plain, tmp_path, {})


# ---- a real LoRA (peft): checkpoint, kill, resume, export ---------------------

COLLATE_CODE = '''
import torch

def collate(rows):
    ids = torch.tensor([r["ids"] for r in rows], dtype=torch.long)
    return {"input_ids": ids, "labels": ids.clone()}
'''


def _tiny_lora():
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    config = transformers.GPT2Config(n_layer=2, n_embd=32, n_head=2, vocab_size=64,
                                     n_positions=16)
    base = transformers.GPT2LMHeadModel(config)
    lora = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"],
                           fan_in_fan_out=True, lora_dropout=0.0)
    return peft.get_peft_model(base, lora)


def _lora_run(out: Path, losses: list, code: Path, crash_at=None, model=None, **extra):
    calls = [0]

    def step(model, optimizer, loss_fn, batch, **kw):
        calls[0] += 1
        if crash_at is not None and calls[0] == crash_at:
            raise Crash(f"node lost at call {crash_at}")
        optimizer.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        return loss

    g = torch.Generator().manual_seed(3)
    rows = [{"ids": torch.randint(0, 64, (8,), generator=g).tolist()} for _ in range(24)]
    cfg = _config(out, epochs=2, collate="lorapkg.data:collate", code_dirs=[str(code)],
                  checkpoint_every_steps=2,
                  export={"kind": "checkpoint", "name": "merge_lora", "config": {}})
    cfg.update(extra)
    ingredients = {
        "model": model if model is not None else _tiny_lora(),
        "loss": None,
        "step": step,
        "logging": lambda metrics, kind=None: None,
        "checkpoint": lambda payload, path: torch.save(payload, path),
    }
    trainer.train_loop(cfg, ingredients, rows)


def test_a_lora_run_checkpoints_resumes_and_exports(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    code = tmp_path / "code"
    (code / "lorapkg").mkdir(parents=True)
    (code / "lorapkg" / "__init__.py").write_text("")
    (code / "lorapkg" / "data.py").write_text(textwrap.dedent(COLLATE_CODE))
    monkeypatch.syspath_prepend(str(code))
    try:
        _no_slot(monkeypatch)
        base_losses = []
        _lora_run(tmp_path / "baseline", base_losses, code)
        assert len(base_losses) == 12

        slot_dir = tmp_path / "slot"
        _slot_env(monkeypatch, slot_dir, resume=False, attempt="job-1/a/1")
        first = []
        with pytest.raises(Crash):
            _lora_run(tmp_path / "a1", first, code, crash_at=8)
        newest = Slot(slot_dir, False).checkpoints()[0]
        assert newest[0] == 6
        payload = ckpt.load(newest[1], require_sidecar=True)
        assert payload["model"], "the adapter is checkpointed"
        assert all("lora_" in k for k in payload["model"] if k.endswith("weight")
                   and "ln_" not in k), sorted(payload["model"])
        assert not any(k.endswith("c_attn.base_layer.weight") for k in payload["model"])

        _slot_env(monkeypatch, slot_dir, resume=True, attempt="job-1/a/2")
        second = []
        _lora_run(tmp_path / "a2", second, code)
        assert first[:6] + second == base_losses

        # The merged export loads without peft and computes what the
        # baseline's merged export computes.
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        logits = []
        for run in ("baseline", "a2"):
            merged = transformers.GPT2LMHeadModel.from_pretrained(str(tmp_path / run / "export"))
            merged.eval()
            with torch.no_grad():
                logits.append(merged(ids).logits)
        assert torch.equal(logits[0], logits[1])
    finally:
        for name in [m for m in sys.modules if m.startswith("lorapkg")]:
            del sys.modules[name]


# ---- DDP over gloo, two processes -------------------------------------------

DDP_WORKER = '''
"""Two gloo ranks under torchrun: trainable_only checkpoints and a python
export. Usage: WORKER OUT_DIR CRASH_AT (CRASH_AT > 0: rank 0 raises on that
step call). Rank 0 writes its per-step losses to OUT_DIR/losses.json."""
import json
import os
import sys
from pathlib import Path

import torch

import blut_core.trainer as trainer


class HeadOnBase(torch.nn.Module):
    # No BatchNorm here: under DDP each rank updates its running statistics
    # from its own batch, and the trainer's replica check then fails.
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(4, 16)
        self.norm = torch.nn.LayerNorm(16)
        self.register_buffer("scale", torch.full((16,), 0.5))
        self.drop = torch.nn.Dropout(0.3)
        self.head = torch.nn.Linear(16, 1)
        for p in list(self.base.parameters()) + list(self.norm.parameters()):
            p.requires_grad_(False)

    def forward(self, x):
        return self.head(self.drop(self.norm(self.base(x)) * self.scale))


def main():
    out, crash_at = Path(sys.argv[1]), int(sys.argv[2])
    g = torch.Generator().manual_seed(7)
    x = torch.randn(40, 4, generator=g)
    rows = [{"x": x[i].tolist(), "y": float(x[i].sum() * 0.5)} for i in range(40)]
    torch.manual_seed(0)
    model = HeadOnBase()
    losses, calls = [], [0]

    def step(model, optimizer, loss_fn, batch, **kw):
        calls[0] += 1
        if crash_at and calls[0] == crash_at and os.environ.get("RANK") == "0":
            raise RuntimeError(f"node lost at call {crash_at}")
        xb = torch.tensor([r["x"] for r in batch])
        yb = torch.tensor([[r["y"]] for r in batch])
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(xb), yb)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        return loss

    config = {
        "dataset_path": "unused", "output_dir": str(out / "ckpt"),
        "optimizer": {"kind": "optimizer", "name": "adamw", "config": {"lr": 1e-2}},
        "scheduler": {"kind": "scheduler", "name": "constant", "config": {}},
        "epochs": 1, "batch_size": 2, "device": "cpu", "pin_memory": False,
        "checkpoint_every_steps": 3, "trainable_only": True,
        "export": {"kind": "checkpoint", "name": "python",
                   "config": {"target": "ddpexport:make_export"}},
    }
    ingredients = {"model": model, "loss": None, "step": step,
                   "logging": lambda *a, **k: None,
                   "checkpoint": lambda payload, path: torch.save(payload, path)}
    try:
        trainer.train_loop(config, ingredients, rows)
    finally:
        if os.environ.get("RANK", "0") == "0":
            (out / "losses.json").write_text(json.dumps(losses))


if __name__ == "__main__":
    main()
'''

DDP_EXPORT = '''
import os

def make_export():
    def export(model, export_dir, summary):
        with open(os.environ["EXPORT_LOG"], "a") as f:
            f.write(os.environ.get("RANK", "?") + "\\n")
        (export_dir / "step.txt").write_text(str(summary["step"]))
    return export
'''


def _ddp(tmp_path, tag, crash_at, slot_dir=None, resume=False):
    code = tmp_path / "ddpcode"
    if not code.exists():
        code.mkdir()
        (code / "worker.py").write_text(textwrap.dedent(DDP_WORKER))
        (code / "ddpexport.py").write_text(textwrap.dedent(DDP_EXPORT))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(trainer.__file__).resolve().parents[1]), str(code)])
    env.pop(ENV_CHECKPOINT_DIR, None)
    if slot_dir is not None:
        env.update({ENV_CHECKPOINT_DIR: str(slot_dir), ENV_RESUME: "1" if resume else "0",
                    ENV_RUN_ID: "job-ddp", ENV_ATTEMPT_ID: f"job-ddp/{tag}"})
    out = tmp_path / tag
    out.mkdir()
    env["EXPORT_LOG"] = str(out / "exports.log")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           "--nproc_per_node", "2", str(code / "worker.py"), str(out), str(crash_at)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    losses = json.loads((out / "losses.json").read_text()) if (out / "losses.json").exists() else None
    return proc, losses, out


@pytest.mark.skipif(not torch.distributed.is_available(), reason="no torch.distributed")
def test_ddp_trainable_only_resume_and_a_rank0_export(tmp_path):
    proc, base, base_out = _ddp(tmp_path, "base", 0)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert (base_out / "exports.log").read_text() == "0\n", "rank 0 exports, once"
    slot_dir = tmp_path / "slot"
    proc, first, first_out = _ddp(tmp_path, "a1", 4, slot_dir)
    assert proc.returncode != 0, "the first attempt crashes"
    assert not (first_out / "exports.log").exists(), "a failed run exports nothing"
    newest = Slot(slot_dir, False).checkpoints()[0][1]
    kept = TRAINABLE | {"scale"}
    assert set(ckpt.load(newest, require_sidecar=True)["model"]) == kept

    proc, second, out = _ddp(tmp_path, "a2", 0, slot_dir, resume=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "resumed from step-0000000003.pt: step 3/10" in proc.stdout, \
        proc.stdout + proc.stderr[-2000:]
    assert first[:3] + second == base, "rank 0's losses continue across the resume"
    assert (out / "exports.log").read_text() == "0\n"
    assert (out / "ckpt" / "export" / "step.txt").read_text() == "10"
    resumed = torch.load(out / "ckpt" / "model.pt", weights_only=True)
    uninterrupted = torch.load(base_out / "ckpt" / "model.pt", weights_only=True)
    assert resumed["frozen_fingerprint"] == uninterrupted["frozen_fingerprint"]
    assert resumed["model"].keys() == uninterrupted["model"].keys() == kept
    for name, value in uninterrupted["model"].items():
        assert torch.equal(resumed["model"][name], value), name
