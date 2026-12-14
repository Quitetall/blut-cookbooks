"""The HF wrapper's `metrics` line: every finite number one log event holds.

The wrapper is loaded by path, as in test_hf_trainer_runner.py; nothing here
imports transformers or torch.
"""
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

_WRAPPER = (Path(__file__).resolve().parents[2]
            / "src/backends/hf_trainer/python/hf_trainer_runner.py")


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    spec = importlib.util.spec_from_file_location("hf_trainer_runner_metrics", _WRAPPER)
    assert spec is not None and spec.loader is not None, f"cannot load {_WRAPPER}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_vram_mb", lambda: 0)
    return module


def _on_log(runner, logs, step, total=10):
    """What the Emitter's `on_log` prints for one log event, as parsed lines.
    Mirrors the callback body: the metrics line, then the status lines."""
    log_lines = runner._LogLines()
    log_lines.total = total
    out = []
    metrics = runner.metrics_line(logs, step)
    if metrics is not None:
        out.append(metrics)
    out.extend(log_lines.lines(logs, step))
    return out


def test_a_training_log_is_one_metrics_line_with_every_value(runner):
    logs = {"loss": 2.0, "grad_norm": 0.75, "learning_rate": 1e-4, "epoch": 0.5}
    out = _on_log(runner, logs, 5)
    metrics = [l for l in out if l["kind"] == "metrics"]
    assert metrics == [{"kind": "metrics", "step": 5, "values": {
        "loss": 2.0, "grad_norm": 0.75, "learning_rate": 1e-4, "epoch": 0.5}}]
    # The status lines are what they were.
    assert [l["kind"] for l in out] == ["metrics", "step"]


def test_an_eval_log_carries_its_eval_values(runner):
    logs = {"eval_loss": 1.25, "eval_runtime": 0.2, "eval_samples_per_second": 40.0,
            "epoch": 1.0}
    (metrics, *_rest) = _on_log(runner, logs, 8)
    assert metrics == {"kind": "metrics", "step": 8, "values": logs}


def test_only_finite_numbers_are_kept(runner):
    logs = {"loss": 1.0, "grad_norm": float("nan"), "ratio": float("inf"),
            "flag": True, "note": "x", "count": 3, "step": 99, "total": 4}
    line = runner.metrics_line(logs, 2)
    assert line == {"kind": "metrics", "step": 2, "values": {"loss": 1.0, "count": 3.0}}
    json.dumps(line, allow_nan=False)


def test_a_nan_loss_still_yields_the_diverged_line(runner):
    out = _on_log(runner, {"loss": float("nan"), "grad_norm": 3.0, "learning_rate": 1e-4}, 6)
    assert out == [
        {"kind": "metrics", "step": 6, "values": {"grad_norm": 3.0, "learning_rate": 1e-4}},
        {"kind": "diverged", "step": 6, "total": 10, "metric": "loss", "value": "nan"},
    ]
    for line in out:
        json.dumps(line, allow_nan=False)


def test_a_log_with_no_finite_number_has_no_metrics_line(runner):
    assert runner.metrics_line({"loss": float("nan")}, 1) is None
    assert runner.metrics_line(None, 1) is None


def test_the_emitter_prints_one_metrics_line_per_log_event(runner, capsys):
    """The callback the HF Trainer calls, built without transformers by
    standing in a TrainerCallback base, so the wiring is what is tested."""
    source = _WRAPPER.read_text()
    start = source.index("    class Emitter(TrainerCallback):")
    end = source.index("    trainer = Trainer(", start)
    namespace = {"TrainerCallback": object, "_LogLines": runner._LogLines,
                 "metrics_line": runner.metrics_line, "emit": runner.emit, "Path": Path}
    exec(compile("if True:\n" + source[start:end], str(_WRAPPER), "exec"), namespace)
    emitter = namespace["Emitter"]()
    state = SimpleNamespace(global_step=3, max_steps=10)
    emitter.on_train_begin(None, state, None)
    for logs in ({"loss": 2.0, "learning_rate": 1e-4, "grad_norm": 0.5, "epoch": 0.3},
                 {"eval_loss": 1.5, "epoch": 0.3}):
        emitter.on_log(None, state, None, logs=logs)
    lines = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l]
    assert [l["kind"] for l in lines] == ["metrics", "step", "metrics", "eval"]
    assert lines[2]["values"] == {"eval_loss": 1.5, "epoch": 0.3}


def test_report_to_stays_empty():
    # Reporting goes over the wrapper's own stdout, never a tracker
    # integration (and never blut_sdk, which is AGPL).
    source = _WRAPPER.read_text()
    assert source.count("report_to=[],") == 2
    assert not re.search(r"^\s*(import|from)\s+blut_sdk\b", source, re.MULTILINE)
