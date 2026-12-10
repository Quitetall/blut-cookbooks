"""The per-step schedule: HF-equal curves, advanced by the optimizer's own steps."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import blut_core.trainer as trainer  # noqa: E402
from blut_core import build_ingredient  # noqa: E402
from blut_core.ingredients.scheduler.per_step import SCHEDULES, lr_lambda  # noqa: E402


def _bound(total, peak=1.0, **config):
    opt = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=peak)
    sched = build_ingredient("scheduler", "per_step", config, optimizer=opt)
    sched.bind(total)
    return opt, sched


def _lrs(opt, n):
    """The LR each of `n` optimizer steps runs at."""
    out = []
    for _ in range(n):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
    return out


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_each_schedule_matches_transformers(schedule):
    transformers = pytest.importorskip("transformers")
    total, warmup = 23, 5
    opt = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=1.0)
    kwargs = {} if schedule == "constant" else {"num_warmup_steps": warmup}
    if schedule in ("linear", "cosine"):
        kwargs["num_training_steps"] = total
    hf = transformers.get_scheduler(schedule, opt, **kwargs)
    want = []
    for _ in range(total + 2):
        want.append(opt.param_groups[0]["lr"])
        opt.step()
        hf.step()
    ours = lr_lambda(schedule, warmup if schedule != "constant" else 0, total)
    assert [ours(s) for s in range(total + 2)] == pytest.approx(want, abs=1e-12)


def test_warmup_ratio_rounds_up_and_the_schedule_follows_optimizer_steps():
    opt, sched = _bound(10, peak=2.0, schedule="linear", warmup_ratio=0.15)
    assert sched.warmup_steps == 2 and sched.total_steps == 10
    assert _lrs(opt, 4) == pytest.approx([0.0, 1.0, 2.0, 1.75])
    assert sched.steps_taken == 4 and sched.get_last_lr() == pytest.approx([1.5])


def test_a_configured_total_wins_over_the_trainer_count():
    opt, sched = _bound(100, schedule="linear", warmup_steps=0, total_steps=4)
    assert _lrs(opt, 5) == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])


def test_state_round_trips_onto_a_fresh_scheduler():
    opt, sched = _bound(8, schedule="cosine", warmup_steps=2)
    _lrs(opt, 3)
    state, opt_state = sched.state_dict(), opt.state_dict()
    opt2, sched2 = _bound(8, schedule="cosine", warmup_steps=2)
    opt2.load_state_dict(opt_state)
    sched2.load_state_dict(state)
    assert _lrs(opt2, 5) == pytest.approx(_lrs(opt, 5))


@pytest.mark.parametrize("config, message", [
    ({"schedule": "polynomial"}, "schedule must be one of"),
    ({"warmup_steps": 2, "warmup_ratio": 0.1}, "not both"),
    ({"warmup_ratio": 1.5}, "warmup_ratio"),
    ({"warmup_steps": -1}, "warmup_steps"),
    ({"total_steps": 0}, "total_steps"),
    ({"warmup_epochs": 2}, "warmup_epochs"),
])
def test_bad_configs_are_refused(config, message):
    opt = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=1.0)
    with pytest.raises((ValueError, TypeError), match=message):
        build_ingredient("scheduler", "per_step", config, optimizer=opt)


def test_unbound_and_hand_stepped_use_is_refused():
    opt = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=1.0)
    sched = build_ingredient("scheduler", "per_step", {}, optimizer=opt)
    with pytest.raises(RuntimeError, match="bound"):
        sched.get_last_lr()
    sched.bind(3)
    with pytest.raises(RuntimeError, match="already bound"):
        sched.bind(3)
    with pytest.raises(RuntimeError, match="optimizer steps"):
        sched.step(1)


def _train(tmp_path, scheduler_config, step_every=1, step_cfg=None, rows=6):
    """Run the training loop; return the LR of each optimizer step."""
    seen, calls = [], [0]

    def step(model, optimizer, loss_fn, batch, **kw):
        calls[0] += 1
        loss = model(torch.ones(1, 2)).sum()
        loss.backward()
        if calls[0] % step_every == 0:
            seen.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            optimizer.zero_grad()
        return loss.detach()

    config = {
        "dataset_path": "unused",
        "output_dir": str(tmp_path / "out"),
        "optimizer": {"kind": "optimizer", "name": "adamw", "config": {"lr": 1.0}},
        "scheduler": {"kind": "scheduler", "name": "per_step", "config": scheduler_config},
        "epochs": 2,
        "batch_size": 2,
        "device": "cpu",
    }
    if step_cfg is not None:
        config["step"] = step_cfg
    ingredients = {
        "model": torch.nn.Linear(2, 1),
        "loss": None,
        "step": step,
        "logging": lambda *a, **k: None,
        "checkpoint": lambda payload, path: torch.save(payload, path),
    }
    trainer.train_loop(config, ingredients, [{"x": i} for i in range(rows)])
    return seen


def test_the_training_loop_runs_each_optimizer_step_at_its_scheduled_lr(tmp_path, capsys):
    # 3 batches per epoch, 2 epochs: 6 steps, the schedule spanning both epochs.
    seen = _train(tmp_path, {"schedule": "linear", "warmup_steps": 2})
    assert seen == pytest.approx([0.0, 0.5, 1.0, 0.75, 0.5, 0.25])
    out = capsys.readouterr().out
    assert "per-step linear schedule: 2 warmup of 6 steps" in out
    assert "warning: the per-step schedule" not in out


def test_gradient_accumulation_counts_optimizer_steps(tmp_path, capsys):
    # 8 rows, batch 2: 4 batches per epoch, 8 over the run; 4 optimizer steps.
    seen = _train(tmp_path, {"schedule": "linear"}, step_every=2, rows=8,
                  step_cfg={"kind": "step", "name": "gradient_accumulation",
                            "config": {"accumulation_steps": 2}})
    assert seen == pytest.approx([1.0, 0.75, 0.5, 0.25])
    assert "warning: the per-step schedule" not in capsys.readouterr().out


def test_a_schedule_sized_for_other_steps_is_reported(tmp_path, capsys):
    # A custom step that accumulates without saying so: 3 of 6 steps taken.
    _train(tmp_path, {"schedule": "linear"}, step_every=2)
    assert ("warning: the per-step schedule took 3 of its 6 steps"
            in capsys.readouterr().out)
