"""Optimizer steps in the generic trainer: grad_accum windows, max_steps,
the optimizer hooks (clip before, EMA and step count after) and resume inside
an epoch.

KnightLM's loops (and the hf_trainer image-text loop) step a
`transformers.get_scheduler` once per optimizer step (the `per_step`
scheduler), accumulate a token-weighted loss over `grad_accum` micro-batches,
and stop at `max_steps`. These tests pin that the trainer does the same
arithmetic, and that a run that sets none of it trains exactly as the
per-batch loop always has.
"""
import json
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import blut_core.trainer as trainer  # noqa: E402
from blut_core import build_ingredient, status  # noqa: E402
from blut_core.checkpoint_slot import (  # noqa: E402
    ENV_ATTEMPT_ID, ENV_CHECKPOINT_DIR, ENV_RESUME, ENV_RUN_ID,
)


@pytest.fixture(autouse=True)
def _no_slot(monkeypatch):
    monkeypatch.delenv(ENV_CHECKPOINT_DIR, raising=False)


class RowModel(torch.nn.Module):
    """A regression model over raw rows (the trainer's default collate hands
    the step a list of rows)."""

    def __init__(self, dtype=torch.float32, dropout=0.0, width=3):
        super().__init__()
        self.lin = torch.nn.Linear(width, 4, dtype=dtype)
        self.drop = torch.nn.Dropout(dropout)
        self.out = torch.nn.Linear(4, 1, dtype=dtype)
        self.dtype = dtype

    def forward(self, rows):
        x = torch.tensor([r["x"] for r in rows], dtype=self.dtype)
        return self.out(self.drop(torch.tanh(self.lin(x)))).squeeze(-1)


def _mse(output, rows):
    y = torch.tensor([r["y"] for r in rows], dtype=output.dtype)
    return torch.nn.functional.mse_loss(output, y)


def _rows(n, width=3, seed=7):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, width, generator=g, dtype=torch.float64)
    y = x.sum(dim=1) * 0.5 + 0.1
    return [{"x": x[i].tolist(), "y": float(y[i])} for i in range(n)]


def _model(**kw):
    torch.manual_seed(0)
    return RowModel(**kw)


def _config(out, **extra):
    cfg = {
        "dataset_path": "unused",
        "output_dir": str(out),
        "optimizer": {"kind": "optimizer", "name": "sgd", "config": {"lr": 0.1}},
        "scheduler": {"kind": "scheduler", "name": "constant", "config": {"warmup_epochs": 0}},
        "epochs": 1,
        "batch_size": 4,
        "device": "cpu",
        "shuffle": False,
    }
    cfg.update(extra)
    return cfg


class Recorder:
    """The `logging` ingredient: keeps every metric line."""

    def __init__(self):
        self.lines = []

    def __call__(self, metrics, kind=None):
        self.lines.append(dict(metrics, kind=kind))

    def of(self, kind):
        return [m for m in self.lines if m["kind"] == kind]


def _run(out, rows, step="standard", step_config=None, model=None, loss=_mse, **extra):
    """One train_loop; returns (final weights, recorder)."""
    rec = Recorder()
    step_fn = step if callable(step) else build_ingredient("step", step, step_config or {})
    ingredients = {
        "model": model if model is not None else _model(dtype=torch.float64),
        "loss": loss,
        "step": step_fn,
        "logging": rec,
        "checkpoint": lambda payload, path: torch.save(payload, path),
    }
    config = _config(out, **extra)
    if not callable(step):
        config["step"] = {"kind": "step", "name": step, "config": step_config or {}}
    trainer.train_loop(config, ingredients, rows)
    return torch.load(Path(out) / "model.pt", weights_only=True)["model"], rec


def _relayed(text):
    return [json.loads(line[len(status.RELAY_PREFIX):])
            for line in text.splitlines() if line.startswith(status.RELAY_PREFIX)]


def _close(a, b, rtol=1e-12, atol=1e-15):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.allclose(a[k], b[k], rtol=rtol, atol=atol), (k, a[k], b[k])


def _equal(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


# ---------------------------------------------------------------------------
# Epoch mode: a run without the new options trains as it always has
# ---------------------------------------------------------------------------

def test_without_the_options_the_loop_is_the_per_batch_loop_bit_for_bit(tmp_path):
    """The trainer against a hand-written copy of the per-batch loop it has
    always run: seed, a DataLoader drawing from one seeded generator, the epoch
    scheduler stepped before each epoch, the standard step per batch. Dropout
    makes the losses depend on every RNG draw. (This test passes unchanged on
    the trainer from before grad_accum existed.)"""
    rows = _rows(24)
    config = dict(
        optimizer={"kind": "optimizer", "name": "adamw", "config": {"lr": 1e-2}},
        scheduler={"kind": "scheduler", "name": "cosine",
                   "config": {"total_epochs": 3, "warmup_epochs": 1}},
        epochs=3, batch_size=5, shuffle=True, seed=11, log_every_steps=1)
    losses = []

    def loss(output, batch):
        value = _mse(output, batch)
        losses.append(value.item())
        return value

    weights, rec = _run(tmp_path / "t", rows, model=_model(dropout=0.3), loss=loss,
                        step_config={"max_grad_norm": 0.5}, **config)
    assert all("lr" not in m for m in rec.of("step")), "a per-batch run's step lines are unchanged"
    assert all("n_steps" not in m for m in rec.of("epoch"))

    ref_losses = []
    trainer.seed_everything(11)
    model = _model(dropout=0.3)
    trainer.seed_everything(11)
    opt = build_ingredient("optimizer", "adamw", {"lr": 1e-2},
                           named_params=list(model.named_parameters()))
    sched = build_ingredient("scheduler", "cosine", {"total_epochs": 3, "warmup_epochs": 1},
                             optimizer=opt)
    g = torch.Generator()
    g.manual_seed(11)
    loader = torch.utils.data.DataLoader(
        rows, batch_size=5, sampler=torch.utils.data.RandomSampler(rows, generator=g),
        generator=g, collate_fn=lambda b: b)
    for epoch in range(1, 4):
        sched.step(epoch)
        model.train()
        for batch in loader:
            opt.zero_grad()
            value = _mse(model(batch), batch)
            ref_losses.append(value.item())
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
    assert losses == ref_losses
    _equal(weights, model.state_dict())


# ---------------------------------------------------------------------------
# grad_accum: one optimizer step per window
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("max_grad_norm", [0.0, 0.05])
def test_a_grad_accum_4_update_equals_one_batch_4x_as_large(tmp_path, max_grad_norm):
    """float64 on the CPU: four micro-batches of 4, each loss divided by the
    window's 4, step once; against batches of 16. With the clip on, the
    pre-step hook clips the window's whole gradient once (clipping per
    micro-batch would not match)."""
    rows = _rows(32)
    opt = {"kind": "optimizer", "name": "sgd", "config": {"lr": 0.05, "momentum": 0.9}}
    step_config = {"max_grad_norm": max_grad_norm}
    accum, rec = _run(tmp_path / "a", rows, step_config=step_config, optimizer=opt,
                      batch_size=4, grad_accum=4, epochs=2, log_every_steps=1)
    whole, whole_rec = _run(tmp_path / "w", rows, step_config=step_config, optimizer=opt,
                            batch_size=16, epochs=2, log_every_steps=1)
    _close(accum, whole)
    assert not torch.equal(accum["lin.weight"], _model(dtype=torch.float64).lin.weight), \
        "the model trained"
    steps = rec.of("step")
    assert [m["step"] for m in steps] == [1, 2, 3, 4], "one step per window"
    assert [m["loss"] for m in steps] == pytest.approx(
        [m["loss"] for m in whole_rec.of("step")], rel=1e-12)
    assert all(m["lr"] == 0.05 for m in steps), "a window run logs the LR it trained at"
    if max_grad_norm:
        assert all(m["grad_norm"] > max_grad_norm for m in steps), "the clip was active"
    else:
        assert all("grad_norm" not in m for m in steps)
    epochs = rec.of("epoch")
    assert [(m["n_batches"], m["n_steps"]) for m in epochs] == [(8, 2), (8, 2)]


def test_the_last_short_window_is_scaled_by_its_own_length(tmp_path):
    """20 rows in micro-batches of 4 with grad_accum 4: windows of 4 and 1.
    The flushed window's loss is divided by 1, not 4, so its update is a
    full-size step on its own rows."""
    rows = _rows(20)
    weights, rec = _run(tmp_path / "a", rows, step_config={"max_grad_norm": 0.0},
                        batch_size=4, grad_accum=4, log_every_steps=1)
    assert [m["step"] for m in rec.of("step")] == [1, 2]
    assert rec.of("epoch")[0]["n_batches"] == 5

    model = _model(dtype=torch.float64)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for part in (rows[:16], rows[16:]):
        opt.zero_grad()
        _mse(model(part), part).backward()
        opt.step()
    _close(weights, model.state_dict())


def test_a_window_step_gets_the_micro_batches_and_steps_the_optimizer_itself(tmp_path):
    seen = []

    def window_step(model, optimizer, loss_fn, window):
        seen.append(len(window))
        optimizer.zero_grad()
        total = sum(loss_fn(model(b), b) * (len(b) / sum(map(len, window))) for b in window)
        total.backward()
        optimizer.step()
        return {"loss": total, "rows": float(sum(map(len, window)))}

    window_step.window = True
    rows = _rows(20)
    _, rec = _run(tmp_path / "a", rows, step=window_step, batch_size=4, grad_accum=2,
                  epochs=2, log_every_steps=1,
                  scheduler={"kind": "scheduler", "name": "per_step",
                             "config": {"schedule": "constant_with_warmup",
                                        "warmup_steps": 6}})
    assert seen == [2, 2, 1, 2, 2, 1]
    steps = rec.of("step")
    assert [m["rows"] for m in steps] == [8.0, 8.0, 4.0] * 2
    # The post-step hooks saw the step's own optimizer steps: each window
    # moved the per-step warmup on by one.
    assert [m["lr"] for m in steps] == pytest.approx([0.1 * k / 6 for k in range(6)])


def test_steps_that_cannot_take_a_window_are_refused(tmp_path):
    rows = _rows(8)

    def per_batch(model, optimizer, loss_fn, batch):
        return torch.tensor(1.0)

    with pytest.raises(ValueError, match="takes one batch and steps the optimizer itself"):
        _run(tmp_path / "a", rows, step=per_batch, grad_accum=2)
    with pytest.raises(ValueError, match="takes one batch"):
        _run(tmp_path / "b", rows, step="mixed_precision", grad_accum=2)
    with pytest.raises(ValueError, match="accumulates gradients itself"):
        _run(tmp_path / "c", rows, step="gradient_accumulation",
             step_config={"accumulation_steps": 2}, grad_accum=2)
    with pytest.raises(ValueError, match="max_steps counts optimizer steps"):
        _run(tmp_path / "d", rows, step="gradient_accumulation",
             step_config={"accumulation_steps": 2}, max_steps=1)
    for bad in (0, -1, "4", True, 2.0):
        with pytest.raises(ValueError, match="grad_accum must be a positive integer"):
            _run(tmp_path / "e", rows, grad_accum=bad)
    with pytest.raises(ValueError, match="ema must be an ema ingredient"):
        _run(tmp_path / "f", rows, ema={"kind": "scheduler", "name": "exponential"})


def test_micro_loss_metrics_are_window_weighted_and_grad_norm_is_the_trainers(tmp_path):
    base = build_ingredient("step", "standard", {"max_grad_norm": 10.0})

    def micro(model, loss_fn, batch):
        loss = base.micro_loss(model, loss_fn, batch)
        return {"loss": loss, "rows": float(len(batch))}

    class Step:
        micro_loss = staticmethod(micro)
        clip = base.clip

        def __call__(self, *a):
            raise AssertionError("under grad_accum the trainer runs micro_loss")

    rows = _rows(12)
    _, rec = _run(tmp_path / "a", rows, step=Step(), batch_size=4, grad_accum=2,
                  log_every_steps=1)
    steps = rec.of("step")
    assert [m["rows"] for m in steps] == [4.0, 4.0], "each micro-batch's share of the window"
    assert all(m["grad_norm"] > 0 for m in steps)

    def bad(model, loss_fn, batch):
        return {"loss": base.micro_loss(model, loss_fn, batch), "grad_norm": 1.0}

    Step.micro_loss = staticmethod(bad)
    with pytest.raises(ValueError, match="grad_norm"):
        _run(tmp_path / "b", rows, step=Step(), batch_size=4, grad_accum=2)


# ---------------------------------------------------------------------------
# token_weighted: the language loss's arithmetic over a window
# ---------------------------------------------------------------------------

TOKEN_CODE = '''
import torch

VOCAB = 11


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(VOCAB, 6)
        self.head = torch.nn.Linear(6, VOCAB)

    def forward(self, batch):
        return self.head(torch.tanh(self.emb(batch["input_ids"])))


def loss(logits, batch):
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, VOCAB), batch["labels"].reshape(-1), ignore_index=-100)


def collate(rows):
    return {"input_ids": torch.tensor([r["ids"] for r in rows]),
            "labels": torch.tensor([r["labels"] for r in rows])}
'''


@pytest.fixture
def token_pkg(tmp_path, monkeypatch):
    code = tmp_path / "code"
    pkg = code / "twpkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "parts.py").write_text(textwrap.dedent(TOKEN_CODE))
    monkeypatch.syspath_prepend(str(code))
    import importlib
    yield importlib.import_module("twpkg.parts")
    for name in [m for m in sys.modules if m.startswith("twpkg")]:
        del sys.modules[name]


def _token_rows():
    """12 rows of 8 tokens; each row's prompt (label -100) has its own length,
    so micro-batches carry different numbers of loss tokens."""
    g = torch.Generator().manual_seed(3)
    rows = []
    for i in range(12):
        ids = torch.randint(0, 11, (8,), generator=g).tolist()
        prompt = 1 + (i * 5) % 7
        rows.append({"ids": ids, "labels": [-100] * prompt + ids[prompt:]})
    return rows


def _token_run(tmp_path, parts, tag, step, step_config, grad_accum=3):
    torch.manual_seed(1)
    model = parts.TinyLM()
    return _run(tmp_path / tag, _token_rows(), step=step, step_config=step_config,
                model=model, loss=parts.loss, collate="twpkg.parts:collate",
                batch_size=2, grad_accum=grad_accum, log_every_steps=1,
                optimizer={"kind": "optimizer", "name": "sgd",
                           "config": {"lr": 0.5, "momentum": 0.0}})


def test_token_weighted_is_the_hf_image_text_loops_arithmetic(tmp_path, token_pkg):
    """Each micro-batch's loss times its loss tokens over the window's, then a
    clip that raises on a non-finite norm: hf_image_text_train.py's window,
    op for op, so the weights match exactly."""
    parts = token_pkg
    weights, rec = _token_run(tmp_path, parts, "tw", "token_weighted", {"max_grad_norm": 1.0})

    torch.manual_seed(1)
    model = parts.TinyLM()
    opt = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.0)
    batches = [parts.collate(_token_rows()[i:i + 2]) for i in range(0, 12, 2)]
    ref_losses = []
    for window in (batches[:3], batches[3:]):
        n_tok = sum(int(b["labels"].ne(-100).sum()) for b in window)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for b in window:
            count = int(b["labels"].ne(-100).sum())
            loss = parts.loss(model(b), b)
            (loss * (count / n_tok)).backward()
            loss_sum += float(loss.detach()) * count
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        opt.step()
        ref_losses.append(loss_sum / n_tok)
    _equal(weights, model.state_dict())
    assert [m["loss"] for m in rec.of("step")] == pytest.approx(ref_losses, rel=1e-6)

    # The counter-case: the windows' loss tokens differ, so equal shares train
    # to other weights.
    counts = [int(b["labels"].ne(-100).sum()) for b in batches]
    assert len(set(counts)) > 1
    plain, _ = _token_run(tmp_path, parts, "std", "standard", {"max_grad_norm": 1.0})
    assert not torch.equal(plain["head.weight"], weights["head.weight"])


def test_token_weighted_refuses_a_window_without_loss_tokens(token_pkg):
    step = build_ingredient("step", "token_weighted", {})
    empty = {"input_ids": torch.zeros(1, 3, dtype=torch.long),
             "labels": torch.full((1, 3), -100)}
    with pytest.raises(ValueError, match="no loss tokens"):
        step.window_weights([empty, empty])
    with pytest.raises(KeyError, match="labels_key"):
        step.window_weights([{"input_ids": empty["input_ids"]}])
    nested = build_ingredient("step", "token_weighted", {"labels_key": "lm.labels"})
    assert nested.window_weights([{"lm": {"labels": torch.tensor([[1, -100]])}},
                                  {"lm": {"labels": torch.tensor([[1, 2, 3]])}}]) == [0.25, 0.75]


# ---------------------------------------------------------------------------
# max_steps and per-step schedules
# ---------------------------------------------------------------------------

def test_max_steps_stops_mid_epoch_and_counts_optimizer_steps(tmp_path, capsys):
    rows = _rows(16)
    _, rec = _run(tmp_path / "a", rows, batch_size=2, grad_accum=2, epochs=3, max_steps=6,
                  log_every_steps=1)
    out = capsys.readouterr().out
    steps = [u for u in _relayed(out) if u["kind"] == "step"]
    assert [s["step"] for s in steps] == [1, 2, 3, 4, 5, 6]
    assert {s["total"] for s in steps} == {6}
    epochs = rec.of("epoch")
    assert [(m["epoch"], m["n_batches"], m["n_steps"]) for m in epochs] == [(1, 8, 4), (2, 4, 2)]
    assert "stopped at max_steps=6 in epoch 2 (batch 4/8)" in out
    assert "6 optimizer steps over 12 batches" in out
    done = [u for u in _relayed(out) if u["kind"] == "done"]
    assert done and done[0]["final_loss"] == pytest.approx(epochs[-1]["loss"])

    # Without grad_accum max_steps counts batches.
    _, rec = _run(tmp_path / "b", rows, batch_size=2, epochs=2, max_steps=5, log_every_steps=1)
    assert [m["step"] for m in rec.of("step")] == [1, 2, 3, 4, 5]

    with pytest.raises(ValueError, match="max_steps 13 is more than the 12 steps"):
        _run(tmp_path / "c", rows, batch_size=2, grad_accum=2, epochs=3, max_steps=13)


def test_plan_steps():
    assert trainer.plan_steps(10, 3) == (30, 30)
    assert trainer.plan_steps(10, 3, grad_accum=4) == (9, 9), "ceil(10/4) windows per epoch"
    assert trainer.plan_steps(10, 3, grad_accum=4, max_steps=5) == (5, 5)
    assert trainer.plan_steps(12, 1, batches_per_optimizer_step=3) == (12, 4)
    with pytest.raises(ValueError, match="max_steps 10 is more than the 9 steps"):
        trainer.plan_steps(10, 3, grad_accum=4, max_steps=10)


def test_the_per_step_lr_trace_is_transformers_get_scheduler_for_50_steps(tmp_path):
    transformers = pytest.importorskip("transformers")
    rows = _rows(100)
    opt_cfg = {"kind": "optimizer", "name": "adamw",
               "config": {"lr": 1e-3, "weight_decay": 0.01,
                          "param_groups": [{"match": "out.", "lr_mult": 10.0}]}}
    sched_cfg = {"kind": "scheduler", "name": "per_step",
                 "config": {"schedule": "cosine", "warmup_ratio": 0.1}}
    _, rec = _run(tmp_path / "a", rows, batch_size=1, grad_accum=2, epochs=1,
                  optimizer=opt_cfg, scheduler=sched_cfg, log_every_steps=1)
    trace = [m["lr"] for m in rec.of("step")]
    assert len(trace) == 50

    model = _model(dtype=torch.float64)
    opt = build_ingredient("optimizer", "adamw", opt_cfg["config"],
                           named_params=list(model.named_parameters()))
    ref = transformers.get_scheduler("cosine", opt, num_warmup_steps=math.ceil(0.1 * 50),
                                     num_training_steps=50)
    want = []
    for _ in range(50):
        want.append(opt.param_groups[0]["lr"])
        opt.step()
        ref.step()
    assert trace == want
    assert trace[0] == 0.0 and max(trace) == pytest.approx(1e-2), "the 10x group, warmed up"
    assert rec.of("epoch")[0]["lr"] == ref.get_last_lr()[0]

    # Without grad_accum, one optimizer step per batch: 50 batches, the same trace.
    _, rec = _run(tmp_path / "b", rows[:50], batch_size=1, epochs=1,
                  optimizer=opt_cfg, scheduler=sched_cfg, log_every_steps=1)
    assert [m["lr"] for m in rec.of("step")] == want


# ---------------------------------------------------------------------------
# The EMA post-step hook
# ---------------------------------------------------------------------------

def test_the_ema_is_updated_once_per_optimizer_step_and_written(tmp_path):
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
    rows = _rows(12)
    ema_cfg = {"kind": "ema", "name": "exponential", "config": {"decay": 0.5}}
    weights, _ = _run(tmp_path / "a", rows, step_config={"max_grad_norm": 0.0},
                      batch_size=2, grad_accum=2, ema=ema_cfg)
    ema = torch.load(tmp_path / "a" / "ema.pt", weights_only=True)["model"]

    model = _model(dtype=torch.float64)
    ref = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.5))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for i in range(0, 12, 4):
        opt.zero_grad()
        for part in (rows[i:i + 2], rows[i + 2:i + 4]):
            (_mse(model(part), part) / 2).backward()
        opt.step()
        ref.update_parameters(model)
    _close(weights, model.state_dict())
    _close(ema, ref.module.state_dict())
    assert int(ref.n_averaged) == 3
    assert not torch.equal(ema["lin.weight"], weights["lin.weight"])


# ---------------------------------------------------------------------------
# Resume inside an epoch, with a crash inside a window
# ---------------------------------------------------------------------------

class Crash(Exception):
    """Stands in for the node going away."""


def _slot_env(monkeypatch, slot_dir, resume, attempt):
    monkeypatch.setenv(ENV_CHECKPOINT_DIR, str(slot_dir))
    monkeypatch.setenv(ENV_RESUME, "1" if resume else "0")
    monkeypatch.setenv(ENV_RUN_ID, "job-1")
    monkeypatch.setenv(ENV_ATTEMPT_ID, attempt)


def _resume_run(out, losses, crash_at=None):
    """32 rows, micro-batches of 2, windows of 4: 4 steps per epoch, 2 epochs,
    a checkpoint every 2 steps, a per-step cosine, an EMA, dropout."""
    calls = [0]

    def loss(output, batch):
        calls[0] += 1
        if crash_at is not None and calls[0] == crash_at:
            raise Crash(f"node lost at micro-batch {crash_at}")
        value = _mse(output, batch)
        losses.append(value.item())
        return value

    return _run(out, _rows(32), model=_model(dropout=0.3), loss=loss,
                step_config={"max_grad_norm": 0.5}, batch_size=2, grad_accum=4, epochs=2,
                shuffle=True, checkpoint_every_steps=2, log_every_steps=1,
                optimizer={"kind": "optimizer", "name": "adamw", "config": {"lr": 1e-2}},
                scheduler={"kind": "scheduler", "name": "per_step",
                           "config": {"schedule": "cosine", "warmup_steps": 2}},
                ema={"kind": "ema", "name": "exponential", "config": {"decay": 0.9}})


def test_a_crash_inside_a_window_resumes_to_the_same_losses(tmp_path, monkeypatch, capsys):
    base_losses = []
    base_weights, base_rec = _resume_run(tmp_path / "base", base_losses)
    assert len(base_losses) == 32
    base_ema = torch.load(tmp_path / "base" / "ema.pt", weights_only=True)["model"]

    # Attempt 1 dies on the 3rd micro-batch of window 7 (micro-batch 27).
    # Step 6, in epoch 2, is the newest checkpoint: micro-batch 24.
    slot_dir = tmp_path / "slot"
    _slot_env(monkeypatch, slot_dir, resume=False, attempt="job-1/a/1")
    first = []
    with pytest.raises(Crash):
        _resume_run(tmp_path / "a1", first, crash_at=27)
    assert len(first) == 26
    payload = torch.load(slot_dir / "step-0000000006.pt", weights_only=True)
    assert (payload["epoch"], payload["batch_in_epoch"], payload["epoch_steps"]) == (2, 8, 2)
    assert (payload["micro_step"], payload["optimizer_steps"]) == (24, 6)
    assert payload["sched"]["last_epoch"] == 6, "the LR of step 7 is next"
    assert int(payload["ema"]["n_averaged"]) == 6

    _slot_env(monkeypatch, slot_dir, resume=True, attempt="job-1/a/2")
    capsys.readouterr()
    second = []
    weights, rec = _resume_run(tmp_path / "a2", second)
    out = capsys.readouterr().out
    assert "resumed from step-0000000006.pt: step 6/8, epoch 2, batch 8/16" in out
    assert len(second) == 8, "micro-batches 25..32"
    assert first[:24] + second == base_losses, "per-micro-batch losses continue exactly"
    base_steps = base_rec.of("step")
    assert [(m["step"], m["lr"], m["loss"]) for m in rec.of("step")] == \
        [(m["step"], m["lr"], m["loss"]) for m in base_steps[6:]]
    assert rec.of("epoch")[0]["loss"] == base_rec.of("epoch")[1]["loss"]
    _equal(weights, base_weights)
    _equal(torch.load(tmp_path / "a2" / "ema.pt", weights_only=True)["model"], base_ema)
    # The resumed run carried the counts on from the checkpoint.
    last = torch.load(slot_dir / "step-0000000008.pt", weights_only=True)
    assert (last["micro_step"], last["optimizer_steps"]) == (32, 8)
    assert int(last["ema"]["n_averaged"]) == 8
    assert "8 optimizer steps over 32 batches" in out


# ---------------------------------------------------------------------------
# DDP over gloo: no_sync on every micro-batch but a window's last
# ---------------------------------------------------------------------------

DDP_WORKER = '''
import json, os, sys
from pathlib import Path
import torch
sys.path.insert(0, sys.argv[2])
import blut_core.trainer as trainer


class RowModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.lin = torch.nn.Linear(3, 1, dtype=torch.float64)

    def forward(self, rows):
        x = torch.tensor([r["x"] for r in rows], dtype=torch.float64)
        return self.lin(x).squeeze(-1)


def mse(output, rows):
    return torch.nn.functional.mse_loss(output, torch.tensor([r["y"] for r in rows],
                                                             dtype=torch.float64))


out = Path(sys.argv[1])
rows = json.loads((out / "rows.json").read_text())
config = {"dataset_path": "unused", "output_dir": str(out / "model"),
          "optimizer": {"kind": "optimizer", "name": "sgd", "config": {"lr": 0.1}},
          "scheduler": {"kind": "scheduler", "name": "constant", "config": {"warmup_epochs": 0}},
          "step": {"kind": "step", "name": "standard", "config": {"max_grad_norm": 0.0}},
          "epochs": 1, "batch_size": 2, "grad_accum": 2, "device": "cpu", "shuffle": False}
step = trainer.build_ingredient("step", "standard", {"max_grad_norm": 0.0})
ingredients = {"model": RowModel(), "loss": mse, "step": step,
               "logging": lambda *a, **k: None,
               "checkpoint": lambda payload, path: torch.save(payload, path)}

# Count the gradient all-reduces: one per optimizer step, none for a window's
# other micro-batches (they run under no_sync).
import torch.distributed as dist
import torch.nn.parallel as parallel
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

reduces = []


class CountingDDP(parallel.DistributedDataParallel):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)

        def hook(state, bucket):
            reduces.append(1)
            return allreduce_hook(state, bucket)

        self.register_comm_hook(None, hook)


parallel.DistributedDataParallel = CountingDDP
trainer.train_loop(config, ingredients, rows)
(out / f"reduces-{os.environ['RANK']}.txt").write_text(str(len(reduces)))
'''


@pytest.mark.skipif(not torch.distributed.is_available(), reason="no torch.distributed")
def test_ddp_windows_equal_one_process_with_the_global_batch(tmp_path):
    """Two gloo ranks, micro-batches of 2, windows of 2: 8 rows per optimizer
    step across the ranks. Each rank's first micro-batch of a window runs
    under no_sync, so a window costs one gradient all-reduce. One process with
    batches of 8 takes the same steps."""
    rows = _rows(16)
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    worker = tmp_path / "worker.py"
    worker.write_text(textwrap.dedent(DDP_WORKER))
    env = dict(os.environ)
    env.pop(ENV_CHECKPOINT_DIR, None)
    python_dir = str(Path(trainer.__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
         str(worker), str(tmp_path), python_dir],
        env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    ddp = torch.load(tmp_path / "model" / "model.pt", weights_only=True)["model"]
    # 8 rows per rank in micro-batches of 2: 4 backward passes, 2 windows.
    assert [(tmp_path / f"reduces-{r}.txt").read_text() for r in (0, 1)] == ["2", "2"]

    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1, dtype=torch.float64)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for i in range(0, 16, 8):
        # DistributedSampler(shuffle=False) deals rows to the ranks in turn,
        # so each step's 8 rows are rows i..i+7.
        part = rows[i:i + 8]
        x = torch.tensor([r["x"] for r in part], dtype=torch.float64)
        opt.zero_grad()
        torch.nn.functional.mse_loss(
            model(x).squeeze(-1), torch.tensor([r["y"] for r in part], dtype=torch.float64)
        ).backward()
        opt.step()
    _close(ddp, {f"lin.{k}": v for k, v in model.state_dict().items()})
