"""Trainer contract v2: what the generic trainer does for a project's own loop.

A project that ports its training loop onto `blut_core.trainer` (through the
`python` ingredients and `collate` of `test_custom_code.py`) needs the trainer
to seed before its model factory draws initial weights, to move nested batches
to the device, to log the metrics its step returns beside the loss, to keep
the dataset's order when asked, to skip and count the batches its collate
cannot use, and to read a large JSONL dataset without holding it in memory.
Each claim here is paired with the refusal or the counter-case that shows the
test could fail.
"""
import dataclasses
import json
import pickle
import random
import sys
import textwrap
from collections import namedtuple

import pytest

torch = pytest.importorskip("torch")

import blut_core.trainer as trainer  # noqa: E402
from blut_core import build_ingredient, status  # noqa: E402
from blut_core.checkpoint_slot import (  # noqa: E402
    ENV_ATTEMPT_ID, ENV_CHECKPOINT_DIR, ENV_RESUME, ENV_RUN_ID,
)
from blut_core.load_dataset import LazyJsonl  # noqa: E402

# A model whose initial weights come from every RNG `seed_everything` seeds,
# and nothing seeds them itself: only the trainer's seed makes them repeat.
USER_CODE = '''
import random

import torch


class Head(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = torch.nn.Linear(2, width)
        self.out = torch.nn.Linear(width, 1)
        self.register_buffer("jitter", torch.tensor([random.random()]))

    def forward(self, batch):
        return self.out(torch.tanh(self.proj(batch["x"]))).squeeze(-1)


def make_model(width=4):
    return Head(width)


def collate(rows):
    return {"x": torch.tensor([r["x"] for r in rows], dtype=torch.float32),
            "y": torch.tensor([r["y"] for r in rows], dtype=torch.float32)}
'''


@pytest.fixture
def user_pkg(tmp_path, monkeypatch):
    code = tmp_path / "code"
    pkg = code / "v2pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "parts.py").write_text(textwrap.dedent(USER_CODE))
    monkeypatch.syspath_prepend(str(code))
    yield code
    for name in [m for m in sys.modules if m.startswith("v2pkg")]:
        del sys.modules[name]


def _write_rows(path, n=16):
    with open(path, "w") as f:
        for i in range(n):
            x = [i / n, 1 - i / n]
            f.write(json.dumps({"i": i, "x": x, "y": x[0] - x[1]}) + "\n")
    return path


def _relayed(text):
    return [json.loads(line[len(status.RELAY_PREFIX):])
            for line in text.splitlines() if line.startswith(status.RELAY_PREFIX)]


def _metric_lines(text):
    return [json.loads(line[len("BLUT_METRIC "):])
            for line in text.splitlines() if line.startswith("BLUT_METRIC ")]


def _base_config(tmp_path, **extra):
    return {
        "dataset_path": "unused",
        "output_dir": str(tmp_path / "out"),
        "optimizer": {"kind": "optimizer", "name": "adamw", "config": {"lr": 1e-3}},
        "scheduler": {"kind": "scheduler", "name": "constant", "config": {}},
        "epochs": 1,
        "batch_size": 2,
        "device": "cpu",
        **extra,
    }


def _ingredients(step, model=None):
    return {
        "model": model if model is not None else torch.nn.Linear(2, 1),
        "loss": None,
        "step": step,
        "logging": build_ingredient("logging", "blut_metric", {}),
        "checkpoint": lambda payload, path: torch.save(payload, path),
    }


# ---------------------------------------------------------------------------
# Seed before build
# ---------------------------------------------------------------------------

def _initial_params_sha(tmp_path, code, monkeypatch, seed):
    """The params sha256 of the model `main` built, taken where training
    would begin."""
    config = {
        "dataset_path": str(_write_rows(tmp_path / "rows.jsonl")),
        "output_dir": str(tmp_path / "out"),
        "model": {"kind": "model", "name": "python",
                  "config": {"target": "v2pkg.parts:make_model", "kwargs": {"width": 8}}},
        "optimizer": {"kind": "optimizer", "name": "adamw", "config": {}},
        "scheduler": {"kind": "scheduler", "name": "constant", "config": {}},
        "loss": {"kind": "loss", "name": "mse", "config": {}},
        "collate": "v2pkg.parts:collate",
        "code_dirs": [str(code)],
        "seed": seed,
        "device": "cpu",
    }
    path = tmp_path / f"config-{seed}.json"
    path.write_text(json.dumps(config))
    seen = []
    monkeypatch.setattr(trainer, "train_loop",
                        lambda cfg, ingredients, dataset: seen.append(
                            trainer._params_sha256(ingredients["model"])))
    monkeypatch.setattr(sys, "argv", ["trainer", "--config", str(path)])
    trainer.main()
    assert len(seen) == 1
    return seen[0]


def test_main_seeds_before_the_model_factory_draws_its_weights(tmp_path, user_pkg, monkeypatch):
    # Disturb every RNG between the runs: only the seed may decide the weights.
    first = _initial_params_sha(tmp_path, user_pkg, monkeypatch, seed=7)
    torch.manual_seed(12345)
    random.seed(12345)
    torch.randn(100)
    second = _initial_params_sha(tmp_path, user_pkg, monkeypatch, seed=7)
    assert first == second, "the same seed built different initial weights"
    assert _initial_params_sha(tmp_path, user_pkg, monkeypatch, seed=8) != first, \
        "the seed does not reach the factory"


def test_without_the_seed_two_builds_differ(user_pkg):
    """The counter-case: the factory itself does not seed, so the repeat above
    is the trainer's doing."""
    from v2pkg import parts
    torch.manual_seed(1)
    a = trainer._params_sha256(parts.make_model())
    b = trainer._params_sha256(parts.make_model())
    assert a != b


def test_seed_everything_seeds_python_random_and_torch():
    trainer.seed_everything(3)
    draws = (random.random(), torch.rand(1).item())
    trainer.seed_everything(3)
    assert (random.random(), torch.rand(1).item()) == draws
    # A 64-bit seed, as the stage's `seed: u64` allows, is accepted.
    trainer.seed_everything(2**64 - 1)


# ---------------------------------------------------------------------------
# Recursive device move
# ---------------------------------------------------------------------------

Pair = namedtuple("Pair", ["ids", "mask"])


@dataclasses.dataclass
class Views:
    board: torch.Tensor
    names: list
    extra: dict


class Encoding:
    """A tokenizer output: not a container, but it has a `to`."""

    def __init__(self, t):
        self.t = t

    def to(self, device):
        return Encoding(self.t.to(device))


def test_a_nested_batch_moves_every_tensor_and_keeps_its_types():
    # The meta device stands in for a GPU on a CPU-only host.
    batch = {
        "lm": {"input_ids": torch.ones(2, 3), "labels": torch.zeros(2, 3)},
        "read": (torch.ones(2), [torch.zeros(1), 5]),
        "pair": Pair(torch.ones(1), torch.ones(1)),
        "views": Views(torch.ones(2, 2), ["a", "b"], {"t": torch.ones(1)}),
        "enc": Encoding(torch.ones(1)),
        "module": torch.nn.Linear(1, 1),
        "name": "row-7",
    }
    moved = trainer._to_device(batch, "meta")
    assert moved["lm"]["input_ids"].device.type == "meta"
    assert moved["lm"]["labels"].device.type == "meta"
    assert isinstance(moved["read"], tuple)
    assert moved["read"][0].device.type == "meta"
    assert moved["read"][1][0].device.type == "meta" and moved["read"][1][1] == 5
    assert type(moved["pair"]) is Pair and moved["pair"].mask.device.type == "meta"
    assert type(moved["views"]) is Views
    assert moved["views"].board.device.type == "meta"
    assert moved["views"].extra["t"].device.type == "meta"
    assert moved["views"].names == ["a", "b"]
    assert moved["enc"].t.device.type == "meta"
    assert moved["module"] is batch["module"], "a module in a batch is not moved"
    assert next(moved["module"].parameters()).device.type == "cpu"
    assert moved["name"] == "row-7"
    # The input batch is untouched.
    assert batch["lm"]["input_ids"].device.type == "cpu"


def test_a_batch_with_nothing_to_move_is_the_same_object():
    rows = [{"x": [1, 2], "y": 0.5}, {"x": [3, 4], "y": 1.5}]
    assert trainer._to_device(rows, "meta") is rows


def test_the_loop_hands_the_step_a_moved_nested_batch(tmp_path, monkeypatch):
    seen = []

    def collate(rows):
        return {"inner": [Pair(torch.tensor([r["x"] for r in rows]), None)]}

    def step(model, optimizer, loss_fn, batch):
        seen.append(batch)
        return torch.tensor(1.0)

    monkeypatch.setattr(trainer, "prepare_dataset", lambda cfg, ds, model: (ds, collate, None))
    rows = [{"x": float(i)} for i in range(4)]
    trainer.train_loop(_base_config(tmp_path, collate="unused"), _ingredients(step), rows)
    assert len(seen) == 2
    assert all(isinstance(b["inner"][0], Pair) for b in seen)


# ---------------------------------------------------------------------------
# A step that returns {loss, **metrics}
# ---------------------------------------------------------------------------

def _dict_step(results):
    it = iter(results)

    def step(model, optimizer, loss_fn, batch):
        return next(it)

    return step


def test_dict_step_metrics_are_logged_and_only_the_loss_is_the_loss(tmp_path, capsys):
    rows = [{"x": i} for i in range(4)]  # batch_size 2 -> two steps
    results = [
        {"loss": torch.tensor(1.0), "head_loss": torch.tensor(0.5), "head_top1": 1.0},
        {"loss": torch.tensor(3.0), "head_loss": torch.tensor(1.5), "head_top1": 0.0},
    ]
    trainer.train_loop(_base_config(tmp_path, log_every_steps=1),
                       _ingredients(_dict_step(results)), rows)
    out = capsys.readouterr().out

    metric_lines = _metric_lines(out)
    assert metric_lines[0] == {"step": 1, "loss": 1.0, "epoch": 1, "head_loss": 0.5,
                               "head_top1": 1.0, "kind": "step"}
    assert metric_lines[1] == {"step": 2, "loss": 3.0, "epoch": 1, "head_loss": 1.5,
                               "head_top1": 0.0, "kind": "step"}
    epoch = metric_lines[2]
    assert epoch["kind"] == "epoch"
    assert epoch["loss"] == 2.0, "the epoch loss is the mean of the losses alone"
    assert (epoch["head_loss"], epoch["head_top1"]) == (1.0, 0.5), "epoch means"

    # What `blut logs` shows: the step updates as before, the metrics in a
    # heartbeat beside each, and the epoch means in the epoch label.
    updates = _relayed(out)
    assert updates[:4] == [
        {"kind": "step", "step": 1, "total": 2, "loss": 1.0, "lr": 2e-4, "vram_mb": 0},
        {"kind": "heartbeat", "phase": "step 1/2 head_loss=0.5000 head_top1=1.0000"},
        {"kind": "step", "step": 2, "total": 2, "loss": 3.0, "lr": 2e-4, "vram_mb": 0},
        {"kind": "heartbeat", "phase": "step 2/2 head_loss=1.5000 head_top1=0.0000"},
    ]
    assert updates[4] == {"kind": "heartbeat",
                          "phase": "epoch 1/1 loss=2.0000 head_loss=1.0000 head_top1=0.5000"}
    assert updates[-1] == {"kind": "done", "final_loss": 2.0,
                           "checkpoint_dir": str(tmp_path / "out")}
    assert "[trainer] step 1/2 loss=1.0000 head_loss=0.5000 head_top1=1.0000" in out
    assert "[trainer] epoch 1/1: loss=2.0000 head_loss=1.0000 head_top1=0.5000" in out


def test_a_plain_loss_step_reports_exactly_as_before(tmp_path, capsys):
    rows = [{"x": i} for i in range(4)]
    trainer.train_loop(_base_config(tmp_path, log_every_steps=1),
                       _ingredients(_dict_step([torch.tensor(1.0), torch.tensor(3.0)])), rows)
    out = capsys.readouterr().out
    assert [u["kind"] for u in _relayed(out)] == ["step", "step", "heartbeat", "saved", "done"]
    assert _metric_lines(out)[2] == {"epoch": 1, "loss": 2.0, "n_batches": 2, "rank": 0,
                                     "lr": 2e-4, "kind": "epoch"}


@pytest.mark.parametrize("result, match", [
    ({"head_loss": torch.tensor(1.0)}, "under 'loss'"),
    ({"loss": torch.tensor(1.0), "step": 3.0}, "not allowed"),
    ({"loss": torch.tensor(1.0), "lr": 3.0}, "not allowed"),
    ({"loss": torch.tensor(1.0), "logits": torch.ones(3)}, "3 elements"),
    ({"loss": torch.tensor(1.0), "note": "fine"}, "is a str"),
    ({"loss": torch.tensor(1.0), "ok": True}, "is a bool"),
])
def test_a_malformed_step_result_is_refused(tmp_path, result, match):
    rows = [{"x": i} for i in range(2)]
    with pytest.raises(ValueError, match=match):
        trainer.train_loop(_base_config(tmp_path), _ingredients(_dict_step([result])), rows)


# ---------------------------------------------------------------------------
# shuffle: false
# ---------------------------------------------------------------------------

def _order(tmp_path, n=12, **extra):
    seen = []

    def step(model, optimizer, loss_fn, batch):
        seen.extend(r["i"] for r in batch)
        return torch.tensor(1.0)

    rows = [{"i": i} for i in range(n)]
    trainer.train_loop(_base_config(tmp_path, epochs=2, **extra), _ingredients(step), rows)
    return seen


def test_shuffle_false_keeps_the_dataset_order_every_epoch(tmp_path):
    assert _order(tmp_path, shuffle=False) == list(range(12)) * 2


def test_shuffle_is_on_by_default_and_seeded(tmp_path):
    default = _order(tmp_path)
    assert default != list(range(12)) * 2, "the default shuffles"
    assert sorted(default[:12]) == list(range(12))
    assert _order(tmp_path, shuffle=True) == default, "explicit true is the default"
    assert _order(tmp_path) == default, "the seed fixes the order"


@pytest.mark.parametrize("key", ["shuffle", "skip_none_batches", "dataset_lazy"])
def test_an_option_that_is_not_a_boolean_is_refused(tmp_path, key):
    with pytest.raises(ValueError, match=f"{key} must be true or false"):
        trainer._flag({key: "false"}, key, True)
    assert trainer._flag({key: None}, key, True) is True
    assert trainer._flag({}, key, False) is False


# ---------------------------------------------------------------------------
# None batches from collate
# ---------------------------------------------------------------------------

def _none_collate(rows):
    """A collate that cannot use a batch holding a row marked too long."""
    if any(r.get("too_long") for r in rows):
        return None
    return {"i": torch.tensor([r["i"] for r in rows])}


def _skip_run(tmp_path, rows, losses, **extra):
    def step(model, optimizer, loss_fn, batch):
        assert batch is not None
        loss = batch["i"].float().mean()
        losses.append(float(loss))
        return loss

    # The collate a `collate` target would name, without a code_dirs package.
    original = trainer.prepare_dataset
    trainer.prepare_dataset = lambda cfg, ds, model: (ds, _none_collate, None)
    try:
        trainer.train_loop(_base_config(tmp_path, collate="unused", shuffle=False, **extra),
                           _ingredients(step), rows)
    finally:
        trainer.prepare_dataset = original


def _rows_with_long(n=8, long_at=(2, 5)):
    return [{"i": i, "too_long": i in long_at} for i in range(n)]


def test_none_batches_are_skipped_counted_and_reported(tmp_path, capsys):
    losses = []
    # batch_size 2 over 8 rows: batches {0,1} {2,3} {4,5} {6,7}; two are None.
    _skip_run(tmp_path, _rows_with_long(), losses, skip_none_batches=True, log_every_steps=1)
    assert losses == [0.5, 6.5], "only the usable batches trained"
    out = capsys.readouterr().out
    epoch = _metric_lines(out)[-1]
    assert epoch["kind"] == "epoch"
    assert (epoch["n_batches"], epoch["skipped_batches"]) == (2, 2)
    assert epoch["loss"] == 3.5
    assert "[trainer] skipped 2 batches in epoch 1 that collate returned as None" in out
    phases = [u.get("phase") for u in _relayed(out) if u["kind"] == "heartbeat"]
    assert "epoch 1/1 loss=3.5000 skipped_batches=2" in phases
    steps = [u for u in _relayed(out) if u["kind"] == "step"]
    assert [s["step"] for s in steps] == [1, 2], "a skipped batch is not a step"


def test_with_skipping_on_and_nothing_skipped_the_count_is_zero(tmp_path, capsys):
    _skip_run(tmp_path, _rows_with_long(long_at=()), [], skip_none_batches=True)
    out = capsys.readouterr().out
    assert _metric_lines(out)[-1]["skipped_batches"] == 0
    assert "epoch 1/1 loss=3.5000" in [u.get("phase") for u in _relayed(out)]


def test_a_none_batch_without_skipping_fails_the_run(tmp_path):
    with pytest.raises(RuntimeError, match="batch 2 of epoch 1; set skip_none_batches"):
        _skip_run(tmp_path, _rows_with_long(), [])


def test_an_epoch_of_only_none_batches_still_fails(tmp_path):
    with pytest.raises(RuntimeError, match=r"ran zero batches.*\(4 batches were None"):
        _skip_run(tmp_path, _rows_with_long(long_at=range(8)), [], skip_none_batches=True)


def _slot_env(monkeypatch, slot_dir, resume, attempt):
    monkeypatch.setenv(ENV_CHECKPOINT_DIR, str(slot_dir))
    monkeypatch.setenv(ENV_RESUME, "1" if resume else "0")
    monkeypatch.setenv(ENV_RUN_ID, "job-1")
    monkeypatch.setenv(ENV_ATTEMPT_ID, attempt)


class Crash(Exception):
    pass


def test_a_resumed_epoch_keeps_its_position_skip_count_and_metrics(tmp_path, monkeypatch,
                                                                   capsys):
    """A checkpoint taken after a skipped batch resumes at the batch after it:
    the position counts skipped batches, the trained count does not, and the
    epoch's metric sums carry over."""
    rows = _rows_with_long(n=12, long_at=(2,))  # batches {0,1} None{2,3} {4,5} ...

    def run(out_dir, losses, crash_at=None):
        calls = [0]

        def step(model, optimizer, loss_fn, batch):
            calls[0] += 1
            if crash_at is not None and calls[0] == crash_at:
                raise Crash()
            loss = batch["i"].float().mean()
            losses.append(float(loss))
            return {"loss": loss, "first": batch["i"][0].float()}

        original = trainer.prepare_dataset
        trainer.prepare_dataset = lambda cfg, ds, model: (ds, _none_collate, None)
        try:
            trainer.train_loop(
                _base_config(out_dir, collate="unused", shuffle=False, skip_none_batches=True,
                             epochs=2, checkpoint_every_steps=2),
                _ingredients(step), rows)
        finally:
            trainer.prepare_dataset = original

    monkeypatch.delenv(ENV_CHECKPOINT_DIR, raising=False)
    base = []
    run(tmp_path / "base", base)
    base_epochs = [m for m in _metric_lines(capsys.readouterr().out) if m["kind"] == "epoch"]

    slot_dir = tmp_path / "slot"
    _slot_env(monkeypatch, slot_dir, resume=False, attempt="job-1/a/1")
    first = []
    with pytest.raises(Crash):
        run(tmp_path / "a1", first, crash_at=4)  # the checkpoint holds step 2
    capsys.readouterr()

    _slot_env(monkeypatch, slot_dir, resume=True, attempt="job-1/a/2")
    second = []
    run(tmp_path / "a2", second)
    out = capsys.readouterr().out
    # 6 batches per epoch, one skipped: step 2 is the third batch.
    assert "resumed from step-0000000002.pt: step 2/12, epoch 1, batch 3/6" in out
    assert first[:2] + second == base, "the losses continue where they stopped"
    resumed_epochs = [m for m in _metric_lines(out) if m["kind"] == "epoch"]
    assert resumed_epochs == base_epochs, "same counts, loss and metric means"
    assert [m["skipped_batches"] for m in resumed_epochs] == [1, 1]


# ---------------------------------------------------------------------------
# dataset_lazy
# ---------------------------------------------------------------------------

def _mixed_jsonl(path, n=150):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            if i % 17 == 3:
                f.write("\n")  # a blank line is no row
            f.write(json.dumps({"i": i, "text": f"row {i} é ✓", "v": [i, i / 3]},
                               ensure_ascii=False) + "\n")
    return path


def test_a_lazy_dataset_equals_the_eager_one(tmp_path):
    path = _mixed_jsonl(tmp_path / "rows.jsonl")
    eager = trainer.load_dataset({"dataset_path": str(path)})
    lazy = trainer.load_dataset({"dataset_path": str(path), "dataset_lazy": True})
    assert isinstance(lazy, LazyJsonl) and isinstance(eager, list)
    assert len(lazy) == len(eager) == 150
    assert [lazy[i] for i in range(100)] == eager[:100]
    assert list(lazy) == eager
    assert lazy[-1] == eager[-1]
    with pytest.raises(IndexError):
        lazy[150]


def test_a_lazy_dataset_trains_like_the_eager_one(tmp_path):
    path = _write_rows(tmp_path / "rows.jsonl", n=20)

    def run(dataset, out):
        seen = []

        def step(model, optimizer, loss_fn, batch):
            seen.extend(r["i"] for r in batch)
            return torch.tensor(1.0)

        trainer.train_loop(_base_config(out, epochs=2, batch_size=3), _ingredients(step),
                           dataset)
        return seen

    eager = run(trainer.load_dataset({"dataset_path": str(path)}), tmp_path / "e")
    lazy = run(trainer.load_dataset({"dataset_path": str(path), "dataset_lazy": True}),
               tmp_path / "l")
    assert lazy == eager and len(eager) == 40


def test_a_lazy_dataset_pickles_for_a_worker_and_reads_through_its_own_handle(tmp_path):
    path = _mixed_jsonl(tmp_path / "rows.jsonl", n=10)
    lazy = LazyJsonl(path)
    assert lazy[0]["i"] == 0
    # A spawned DataLoader worker receives the dataset pickled; this round
    # trip is of our own object, in memory.
    copy = pickle.loads(pickle.dumps(lazy))
    assert copy._handle is None
    assert [copy[i] for i in range(10)] == [lazy[i] for i in range(10)]


def test_a_bad_line_fails_when_read_naming_the_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"i": 0}\n\n{"i": 1\n{"i": 2}\n')
    lazy = LazyJsonl(path)
    assert len(lazy) == 3 and lazy[0] == {"i": 0} and lazy[2] == {"i": 2}
    with pytest.raises(ValueError, match=r"rows.jsonl:3: not valid JSON"):
        lazy[1]


def test_a_file_changed_after_indexing_is_refused(tmp_path):
    path = _write_rows(tmp_path / "rows.jsonl", n=4)
    lazy = LazyJsonl(path)
    with open(path, "a") as f:
        f.write(json.dumps({"i": 99}) + "\n")
    with pytest.raises(RuntimeError, match="changed after it was indexed"):
        lazy[0]


def test_lazy_refuses_a_json_array_and_an_empty_file(tmp_path):
    array = tmp_path / "rows.json"
    array.write_text(json.dumps([{"i": 0}]))
    with pytest.raises(ValueError, match="reads JSONL"):
        trainer.load_dataset({"dataset_path": str(array), "dataset_lazy": True})
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n")
    with pytest.raises(ValueError, match="holds no rows"):
        trainer.load_dataset({"dataset_path": str(empty), "dataset_lazy": True})
