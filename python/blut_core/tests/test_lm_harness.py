"""The lm-evaluation-harness runner, against a fake lm_eval.

``tests/fixtures/fake_lm_eval`` stands in for lm-eval 0.4: no model, no torch,
no network. Each run is a subprocess with only the fake and ``blut_core`` on
the path, and asserts afterwards that neither torch nor transformers was
imported.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from blut_core import checkpoint_layout, eval_items, lm_harness

HERE = Path(__file__).resolve().parent
PYTHON_ROOT = HERE.parents[1]
FAKE = HERE / "fixtures" / "fake_lm_eval"

RUNNER = """
import sys
from blut_core import lm_harness
rc = lm_harness.main(sys.argv[1:])
heavy = sorted(m for m in ("torch", "transformers") if m in sys.modules)
assert not heavy, f"imported {heavy}"
sys.exit(rc)
"""


def _root_checkpoint(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "gpt2"}')
    (ckpt / "tokenizer.json").write_text('{"model": "fake"}')
    return ckpt


def _run(tmp_path, ckpt, **config):
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    cfg = {"checkpoint_path": str(ckpt), "tasks": ["fake_mc", "fake_gen", "fake_ppl",
                                                    "fake_group"],
           "num_fewshot": 0, "limit": None, "device": "cpu"}
    cfg.update(config)
    cfg_path = tmp_path / "lm_harness_config.json"
    cfg_path.write_text(json.dumps(cfg))
    record = tmp_path / "kwargs.json"
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": os.pathsep.join([str(FAKE), str(PYTHON_ROOT)]),
        "FAKE_LM_EVAL_RECORD": str(record),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
    })
    output = out_dir / "eval_report.json"
    proc = subprocess.run(
        [sys.executable, "-c", RUNNER, "--config", str(cfg_path), "--output", str(output)],
        env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(output.read_text())
    items_path = out_dir / eval_items.ITEMS_FILE
    return report, items_path.read_bytes(), json.loads(record.read_text())


def test_metric_names_items_and_classification(tmp_path):
    report, items_bytes, _ = _run(tmp_path, _root_checkpoint(tmp_path))
    block = report[eval_items.SCORECARD_KEY]
    assert block["schema"] == eval_items.BLOCK_SCHEMA
    metrics = block["metrics"]
    assert sorted(metrics) == [
        "fake_gen.exact_match@flexible-extract",
        "fake_gen.exact_match@strict-match",
        "fake_mc.acc",
        "fake_mc.acc_norm",
        "fake_mc.f1",
        "fake_ppl.bits_per_byte",
        "fake_ppl.word_perplexity",
    ]
    # Means: lm-eval's per-sample values average to its reported value.
    for name, value, n in [("fake_mc.acc", 0.75, 4), ("fake_mc.acc_norm", 0.75, 4),
                           ("fake_gen.exact_match@strict-match", 1 / 3, 3),
                           ("fake_gen.exact_match@flexible-extract", 2 / 3, 3)]:
        assert metrics[name]["aggregate"] == "mean", name
        assert metrics[name]["status"] == "measured"
        assert abs(metrics[name]["value"] - value) <= 1e-12
        assert metrics[name]["n"] == n
    # Not a mean of its samples (corpus f1), or samples that are pairs.
    assert metrics["fake_mc.f1"] == {"aggregate": "opaque", "status": "measured",
                                     "value": 0.857, "n": 4, "higher_is_better": True}
    for name in ("fake_ppl.word_perplexity", "fake_ppl.bits_per_byte"):
        assert metrics[name]["aggregate"] == "opaque" and metrics[name]["n"] == 2
        assert metrics[name]["higher_is_better"] is False
    assert metrics["fake_mc.acc"]["higher_is_better"] is True
    assert metrics["fake_mc.acc"]["stderr"] == 0.25
    assert "stderr" not in metrics["fake_mc.acc_norm"]  # lm-eval said "N/A"

    lines = [json.loads(line) for line in items_bytes.decode().splitlines()]
    ids = [line["id"] for line in lines]
    # One item per scored document; the group and the opaque task have none.
    assert ids == ["fake_gen:0", "fake_gen:1", "fake_gen:2",
                   "fake_mc:0", "fake_mc:1", "fake_mc:2", "fake_mc:3"]
    assert lines[0]["scores"] == {
        "fake_gen.exact_match@flexible-extract": 1.0,
        "fake_gen.exact_match@strict-match": 1.0,
        "fake_mc.acc": None,
        "fake_mc.acc_norm": None,
    }
    assert lines[4]["scores"]["fake_mc.acc"] == 0.0
    entry = block["items"]
    assert entry["path"] == "items.jsonl" and entry["n_items"] == 7
    assert entry["sha256"] == hashlib.sha256(items_bytes).hexdigest()
    assert entry["ids_sha256"] == hashlib.sha256(
        "".join(f"{i}\n" for i in ids).encode()).hexdigest()

    # The legacy part merge_reports reads.
    assert report["tasks"]["fake_mc"]["acc"] == 0.75
    assert report["tasks"]["fake_gen"]["exact_match@strict-match"] == 1 / 3
    assert report["tasks"]["fake_group"] == {"acc": 0.7}
    assert report["n_samples"] == {"fake_mc": 4, "fake_gen": 3, "fake_ppl": 2}


def test_comparability_and_lm_eval_arguments(tmp_path):
    ckpt = _root_checkpoint(tmp_path)
    report, _, kwargs = _run(tmp_path, ckpt, tasks=["fake_mc", "fake_ppl"], num_fewshot=5,
                             limit=3, apply_chat_template=True, batch_size=4)
    comparability = report[eval_items.SCORECARD_KEY]["comparability"]
    assert comparability == {
        "lm_eval.version": "0.4.13+fake",
        "lm_eval.limit": "3",
        "lm_eval.apply_chat_template": "true",
        "lm_eval.task_version.fake_mc": "1.0",
        "lm_eval.task_version.fake_ppl": "2.0",
        "lm_eval.num_fewshot.fake_mc": "5",
        "lm_eval.num_fewshot.fake_ppl": "5",
        "tokenizer.sha256": checkpoint_layout.tokenizer_sha256(ckpt),
    }
    assert kwargs["model"] == "hf" and kwargs["log_samples"] is True
    assert kwargs["model_args"] == {"pretrained": str(ckpt)}
    assert kwargs["tasks"] == ["fake_mc", "fake_ppl"]
    assert (kwargs["num_fewshot"], kwargs["limit"], kwargs["batch_size"]) == (5, 3, 4)
    assert kwargs["apply_chat_template"] is True
    for seed, value in lm_harness.SEEDS.items():
        assert kwargs[seed] == value
    metrics = report[eval_items.SCORECARD_KEY]["metrics"]
    assert metrics["fake_mc.acc"]["n"] == 3


def test_ids_are_stable_across_runs_and_limits(tmp_path):
    ckpt = _root_checkpoint(tmp_path)
    runs = {}
    for name, limit in (("a", None), ("b", None), ("c", 2)):
        (tmp_path / name).mkdir()
        runs[name] = _run(tmp_path / name, ckpt, limit=limit)[1].decode().splitlines()
    assert runs["a"] == runs["b"]

    def ids(lines):
        return [json.loads(line)["id"] for line in lines]

    assert set(ids(runs["c"])) < set(ids(runs["a"]))
    # A document keeps its id, and its line, under a smaller limit.
    assert [line for line in runs["c"] if json.loads(line)["id"] == "fake_mc:1"] == \
        [line for line in runs["a"] if json.loads(line)["id"] == "fake_mc:1"]


def test_an_adapter_runs_on_its_base_with_peft(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base-model", "peft_type": "LORA"}))
    report, _, kwargs = _run(tmp_path, adapter, tasks=["fake_mc"])
    assert kwargs["model_args"] == {"pretrained": "org/base-model", "peft": str(adapter)}
    comparability = report[eval_items.SCORECARD_KEY]["comparability"]
    # No tokenizer beside the adapter: it is the base model's, named by id.
    assert comparability["tokenizer.source"] == "org/base-model"
    assert "tokenizer.sha256" not in comparability


def test_model_args_per_layout(tmp_path):
    ckpt = _root_checkpoint(tmp_path)
    hf = tmp_path / "gen" / "hf"
    hf.mkdir(parents=True)
    assert checkpoint_layout.lm_eval_model_args(checkpoint_layout.detect(tmp_path / "gen")) == {
        "pretrained": str(hf)}
    assert checkpoint_layout.lm_eval_model_args(checkpoint_layout.detect(ckpt)) == {
        "pretrained": str(ckpt)}
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"}))
    (adapter / "tokenizer_config.json").write_text("{}")
    assert checkpoint_layout.lm_eval_model_args(checkpoint_layout.detect(adapter)) == {
        "pretrained": "org/base", "peft": str(adapter), "tokenizer": str(adapter)}


def test_filter_names():
    assert lm_harness.metric_name("gsm8k", "exact_match", "none") == "gsm8k.exact_match"
    assert lm_harness.metric_name("gsm8k", "exact_match", "strict-match") == \
        "gsm8k.exact_match@strict-match"
    assert lm_harness.legacy_key("acc,none") == "acc"
    assert lm_harness.legacy_key("acc_stderr,none") == "acc_stderr"
    assert lm_harness.legacy_key("exact_match,flexible-extract") == \
        "exact_match@flexible-extract"
