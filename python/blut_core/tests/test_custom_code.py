"""User code in the generic trainer: `python` model, loss and step, and `collate`.

The user package is written to a temporary directory, the way a project's own
code reaches the trainer through the stage's `code_dirs`. Each claim that
something works is paired with a refusal: a target outside the hashed
directories, a malformed target, a factory that returns the wrong thing.
"""
import json
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")

import blut_core.trainer as trainer  # noqa: E402
from blut_core import build_ingredient  # noqa: E402
from blut_core.custom import check_config_targets, resolve  # noqa: E402

USER_CODE = '''
import torch

class TwoPart(torch.nn.Module):
    """A frozen body and a trainable head: the shape of an adapter + head run."""
    def __init__(self, width):
        super().__init__()
        self.body = torch.nn.Linear(2, width)
        self.head = torch.nn.Linear(width, 1)
        for p in self.body.parameters():
            p.requires_grad_(False)

    def forward(self, batch):
        return self.head(torch.tanh(self.body(batch["x"]))).squeeze(-1)

def make_model(width=4):
    torch.manual_seed(0)
    return TwoPart(width)

def make_loss(aux_weight=0.0):
    def loss_fn(output, batch):
        main = torch.nn.functional.mse_loss(output, batch["y"])
        return main + aux_weight * output.pow(2).mean()
    return loss_fn

SEEN = {"steps": 0}

def make_step(clip=1.0):
    def step_fn(model, optimizer, loss_fn, batch):
        SEEN["steps"] += 1
        optimizer.zero_grad()
        loss = loss_fn(model(batch), batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        return loss
    return step_fn

def collate(rows):
    return {"x": torch.tensor([r["x"] for r in rows], dtype=torch.float32),
            "y": torch.tensor([r["y"] for r in rows], dtype=torch.float32)}

def not_a_factory_result():
    return 3
'''


@pytest.fixture
def user_pkg(tmp_path, monkeypatch):
    code = tmp_path / "code"
    pkg = code / "userpkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "parts.py").write_text(textwrap.dedent(USER_CODE))
    monkeypatch.syspath_prepend(str(code))
    yield code
    for name in [m for m in sys.modules if m.startswith("userpkg")]:
        del sys.modules[name]


def _dataset(tmp_path, n=16):
    path = tmp_path / "rows.jsonl"
    with open(path, "w") as f:
        for i in range(n):
            x = [i / n, 1 - i / n]
            f.write(json.dumps({"x": x, "y": x[0] - x[1]}) + "\n")
    return path


def _config(tmp_path, code, **extra):
    return {
        "dataset_path": str(_dataset(tmp_path)),
        "output_dir": str(tmp_path / "out"),
        "model": {"kind": "model", "name": "python",
                  "config": {"target": "userpkg.parts:make_model", "kwargs": {"width": 4}}},
        "loss": {"kind": "loss", "name": "python",
                 "config": {"target": "userpkg.parts:make_loss", "kwargs": {"aux_weight": 0.1}}},
        "step": {"kind": "step", "name": "python",
                 "config": {"target": "userpkg.parts:make_step"}},
        "optimizer": {"kind": "optimizer", "name": "adamw", "config": {"lr": 5e-2}},
        "scheduler": {"kind": "scheduler", "name": "constant", "config": {}},
        "collate": "userpkg.parts:collate",
        "code_dirs": [str(code)],
        "epochs": 3,
        "batch_size": 4,
        "device": "cpu",
        **extra,
    }


def test_a_run_trains_user_model_loss_step_and_collate(tmp_path, user_pkg, capsys):
    config = _config(tmp_path, user_pkg)
    ingredients = trainer.build_all_ingredients(config)
    model = ingredients["model"]
    frozen = model.body.weight.detach().clone()
    head = model.head.weight.detach().clone()
    trainer.train_loop(config, ingredients, trainer.load_dataset(config))

    from userpkg import parts
    assert parts.SEEN["steps"] == 3 * 4, "the user's step ran once per batch"
    assert torch.equal(model.body.weight, frozen), "a frozen parameter moved"
    assert not torch.equal(model.head.weight, head), "the head did not train"
    assert (tmp_path / "out" / "model.pt").is_file()
    out = capsys.readouterr().out
    losses = [float(line.rsplit("loss=", 1)[1]) for line in out.splitlines()
              if line.startswith("[trainer] epoch ")]
    assert len(losses) == 3, out
    assert losses[-1] < losses[0], f"the user's loss did not fall: {losses}"


def test_the_loss_kwargs_reach_the_factory(user_pkg):
    plain = build_ingredient("loss", "python", {"target": "userpkg.parts:make_loss"})
    weighted = build_ingredient(
        "loss", "python", {"target": "userpkg.parts:make_loss", "kwargs": {"aux_weight": 1.0}})
    out, batch = torch.ones(3), {"y": torch.ones(3)}
    assert float(plain(out, batch)) == 0.0
    assert float(weighted(out, batch)) == 1.0


def test_a_target_outside_the_code_dirs_is_refused(tmp_path, user_pkg):
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    config = _config(tmp_path, elsewhere)
    with pytest.raises(ValueError, match="outside the hashed code_dirs"):
        trainer.build_all_ingredients(config)


def test_a_library_function_is_refused_as_collate_when_code_dirs_are_set(tmp_path, user_pkg):
    config = _config(tmp_path, user_pkg, collate="json:dumps")
    with pytest.raises(ValueError, match="outside the hashed code_dirs"):
        check_config_targets(config)


def test_without_code_dirs_targets_are_not_location_checked(tmp_path, user_pkg):
    config = _config(tmp_path, user_pkg, code_dirs=[], collate="json:dumps")
    check_config_targets(config)


@pytest.mark.parametrize("target", ["userpkg.parts.make_loss", "userpkg.parts:", ":make_loss",
                                    "a:b:c", None])
def test_a_malformed_target_is_refused(target):
    with pytest.raises(ValueError, match="package.module:attribute"):
        resolve(target)


def test_a_missing_attribute_is_named(user_pkg):
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        resolve("userpkg.parts:nope")


def test_a_factory_returning_a_non_callable_is_refused(user_pkg):
    with pytest.raises(TypeError, match="not callable"):
        build_ingredient("loss", "python", {"target": "userpkg.parts:not_a_factory_result"})


def test_an_unknown_config_key_is_refused(user_pkg):
    with pytest.raises(ValueError, match="invalid config"):
        build_ingredient("loss", "python", {"target": "userpkg.parts:make_loss", "kw": {}})


def test_the_trainer_process_runs_user_code_as_the_stage_launches_it(tmp_path, user_pkg):
    """`python -m blut_core.trainer` with the environment `train_model` sets:
    code_dirs first on PYTHONPATH and no bytecode written into them."""
    import os
    import subprocess
    from pathlib import Path

    config = _config(tmp_path, user_pkg, epochs=1)
    path = tmp_path / "train_config.json"
    path.write_text(json.dumps(config))
    python_root = Path(trainer.__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(user_pkg), str(python_root)]),
               PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run([sys.executable, "-m", "blut_core.trainer", "--config", str(path)],
                         env=env, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    assert '"kind": "done"' in run.stdout
    assert not list(user_pkg.rglob("__pycache__")), "bytecode was written into code_dirs"
