"""The run ledger's 0.1.1 behaviour: non-finite headline metrics, and the
handoff to the engine under `BLUT_TRACK=1`.

`fixtures/run_ledger_nonfinite_v1.jsonl` is the ledger these tests write for a
run whose headline metric is NaN. The Rust test `tests/run_ledger_fixture.rs`
reads the same file with the engine's `Record` type and requires no malformed
line, so the two sides are held to one set of bytes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from blut_core import run_ledger
from blut_core.run_ledger import LEDGER_FILENAME, RunLedger, track

FIXTURE = Path(__file__).parent / "fixtures" / "run_ledger_nonfinite_v1.jsonl"


@pytest.fixture
def sentinel_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """HOME and the training data dir on a fresh directory, which must hold no
    ledger afterwards unless a test writes one there on purpose."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LAMU_TRAIN_DATA_DIR", str(home / "train-data"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("BLUT_TRACK", raising=False)
    return home


def _ledgers(root: Path) -> list[Path]:
    return sorted(root.rglob(LEDGER_FILENAME))


def _write_nonfinite_run(target: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Start, then end 90 s later; any later read sees the end time.
    clock = [1_765_000_000.0, 1_765_000_090.0]
    monkeypatch.setattr(time, "time", lambda: clock.pop(0) if len(clock) > 1 else clock[0])
    with track("job-1", "hf_sft", tenant="lab", intent="smoke", experiment="E9",
               seed=3, path=target, trainer_run_id="sft-1") as run:
        run.update_identity(config_fingerprint="cfg-1")
        run.end("diverged", metrics={"final_loss": float("nan"), "best_acc": 0.5,
                                     "grad_norm": float("inf")})


def test_a_non_finite_headline_is_left_out_and_named(
    tmp_path: Path, sentinel_home: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / LEDGER_FILENAME
    _write_nonfinite_run(target, monkeypatch)
    text = target.read_text()
    assert "NaN" not in text and "Infinity" not in text and '"nan"' not in text
    started, ended = [json.loads(line) for line in text.splitlines()]
    assert started["kind"] == "run_started"
    assert ended["kind"] == "run_ended"
    assert ended["outcome"] == "diverged"
    assert ended["metrics"] == {"best_acc": 0.5}
    err = capsys.readouterr().err
    assert "final_loss" in err and "grad_norm" in err, err
    # The bytes the Rust fixture test reads.
    assert text == FIXTURE.read_text()
    assert _ledgers(sentinel_home) == []


def test_only_non_finite_headlines_leave_no_metrics_field(
    tmp_path: Path, sentinel_home: Path
) -> None:
    target = tmp_path / LEDGER_FILENAME
    ledger = RunLedger("job-2", "hf_sft", path=target)
    ledger.start()
    ledger.end("diverged", metrics={"loss": float("nan")})
    ended = json.loads(target.read_text().splitlines()[-1])
    assert "metrics" not in ended


def test_a_record_with_a_nan_is_refused_not_written(tmp_path: Path) -> None:
    target = tmp_path / LEDGER_FILENAME
    with pytest.raises(ValueError):
        run_ledger._append({"kind": "run_ended", "metrics": {"x": float("nan")}}, target)
    assert not target.exists() or target.read_text() == ""


def _lines(out: str, prefix: str) -> list[dict[str, object]]:
    return [json.loads(line[len(prefix):]) for line in out.splitlines()
            if line.startswith(prefix)]


def test_under_blut_track_the_ledger_hands_off_to_the_engine(
    tmp_path: Path, sentinel_home: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("BLUT_TRACK", "1")
    explicit = tmp_path / LEDGER_FILENAME
    for path in (None, explicit):
        with track("job-3", "hf_sft", intent="campaign", path=path,
                   trainer_run_id="sft-3", git_sha="0123abc") as run:
            run.update_identity(config_fingerprint="cfg-3", checkpoint_sha256=["d1"])
            run.end("completed", metrics={"best_acc": 0.75, "final_loss": float("nan")})
        out = capsys.readouterr().out
        assert _lines(out, "BLUT_IDENTITY ") == [
            {"git_sha": "0123abc", "trainer_run_id": "sft-3"},
            {"checkpoint_sha256": ["d1"], "config_fingerprint": "cfg-3"},
        ]
        assert _lines(out, "BLUT_SUMMARY ") == [{"best_acc": 0.75, "final_loss": "nan"}]
        assert "NaN" not in out
    # Nothing appended anywhere: not the default ledger, not an explicit one.
    assert not explicit.exists()
    assert _ledgers(sentinel_home) == []
    assert _ledgers(tmp_path) == []


def test_under_blut_track_a_run_without_keys_or_metrics_prints_nothing(
    sentinel_home: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("BLUT_TRACK", "1")
    ledger = RunLedger("job-4", "hf_sft")
    ledger.start()
    ledger.end("completed")
    assert capsys.readouterr().out == ""
    assert _ledgers(sentinel_home) == []


def test_without_blut_track_the_ledger_is_written_as_before(
    sentinel_home: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    with track("job-5", "hf_sft", trainer_run_id="sft-5") as run:
        run.end("completed", metrics={"best_acc": 0.25})
    assert "BLUT_" not in capsys.readouterr().out
    (ledger,) = _ledgers(sentinel_home)
    kinds = [json.loads(line)["kind"] for line in ledger.read_text().splitlines()]
    assert kinds == ["run_started", "run_ended"]


def test_the_package_version_is_0_1_1() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    assert 'version = "0.1.1"' in pyproject.read_text()


def test_a_blut_metric_line_writes_non_finite_values_as_strings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import blut_core.ingredients  # noqa: F401  (registers the specs)
    from blut_core.registry import build_ingredient

    emit = build_ingredient("logging", "blut_metric", {})
    line = emit({"loss": float("nan"), "up": float("inf"), "down": float("-inf"),
                 "acc": 0.5, "flag": True}, kind="step")
    assert capsys.readouterr().out == line + "\n"
    prefix = "BLUT_METRIC "
    assert line.startswith(prefix) and "NaN" not in line and "Infinity" not in line
    assert json.loads(line[len(prefix):]) == {
        "loss": "nan", "up": "inf", "down": "-inf", "acc": 0.5, "kind": "step"}
