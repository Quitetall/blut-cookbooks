"""Run EleutherAI lm-evaluation-harness on a checkpoint, item by item.

Usage (the ``eval_lm_harness`` stage runs it in its own venv, see
``LM_EVAL_PROFILE`` in ``src/backends/hf_trainer/venv.rs``):

    python -m blut_core.lm_harness --config lm_harness_config.json --output eval_report.json

The config names the checkpoint, the tasks, ``num_fewshot``, ``limit``,
``batch_size``, ``device`` and ``apply_chat_template``. lm-eval runs through
``simple_evaluate`` with ``log_samples=True`` and fixed seeds, and the report
holds:

- ``tasks``: lm-eval's own numbers per task, with the ``,none`` filter suffix
  stripped (``acc``, ``acc_stderr``) and other filters written
  ``<metric>@<filter>``. ``merge_reports`` reads ``tasks.<task>.acc``;
- ``n_samples``: how many samples each task scored;
- ``"blut.scorecard"``: the scorecard block, with ``items.jsonl`` beside the
  report.

Naming (CONTRACT.md, "Eval reports"):

- a metric is ``<task>.<metric>``, plus ``@<filter>`` for any filter but
  ``none``;
- an item is ``<task>:<doc_id>``, one per document lm-eval scored. A line
  scores every item metric of the report, with ``null`` for the other tasks'.

A metric is ``mean`` when lm-eval's per-sample values are numbers whose mean
is the value lm-eval reports; its items carry those values. Anything else,
such as ``word_perplexity`` or ``bits_per_byte`` (per-sample pairs that
lm-eval aggregates as a ratio of sums), is ``opaque``: the reported value, no
items. ``higher_is_better`` is lm-eval's own.

This module imports neither torch nor transformers itself: lm-eval does.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from blut_core import checkpoint_layout, eval_items  # noqa: E402

LM_EVAL_VERSION = "0.4.13"
"""The lm-eval release the stage's venv installs (``lm-eval[hf]==0.4.13``)."""

SEEDS = {
    "random_seed": 0,
    "numpy_random_seed": 1234,
    "torch_random_seed": 1234,
    "fewshot_random_seed": 1234,
}
"""lm-eval's seeds, passed explicitly so a release that changes its defaults
does not change what is measured."""

MEAN_TOLERANCE = 1e-9
"""How close the mean of the per-sample values must be to lm-eval's value for
the metric to count as a mean (relative above 1)."""


def metric_name(task: str, metric: str, filter_name: str) -> str:
    """``<task>.<metric>``, plus ``@<filter>`` unless the filter is ``none``."""
    name = f"{task}.{metric}"
    return name if filter_name == "none" else f"{name}@{filter_name}"


def split_key(key: str) -> tuple:
    """lm-eval's ``"<metric>,<filter>"`` result key as ``(metric, filter)``."""
    metric, _, filter_name = key.partition(",")
    return metric, (filter_name or "none")


def legacy_key(key: str) -> str:
    """A result key in the report's ``tasks`` map: ``acc,none`` is ``acc``,
    ``exact_match,strict-match`` is ``exact_match@strict-match``."""
    metric, filter_name = split_key(key)
    return metric if filter_name == "none" else f"{metric}@{filter_name}"


def _number(value):
    """`value` as a float when it is a plain number (bool included), else None."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def lm_eval_version(lm_eval) -> str:
    version = getattr(lm_eval, "__version__", None)
    if version:
        return str(version)
    try:
        from importlib.metadata import version as dist_version
        return dist_version("lm_eval")
    except Exception:  # noqa: BLE001 - any failure leaves it unknown
        return "unknown"


def convert(results: dict, *, num_fewshot, limit, apply_chat_template: bool,
            lm_eval_version: str, tokenizer: dict) -> tuple:
    """lm-eval's `results` as ``(report, items, metrics, comparability,
    item_metrics)``: the report's legacy part, the items sorted as the file
    holds them, the block's metrics computed from those items, the
    comparability map, and the names of the metrics the items score."""
    samples = results.get("samples") or {}
    reported = results.get("results") or {}
    higher = results.get("higher_is_better") or {}
    versions = results.get("versions") or {}
    n_shot = results.get("n-shot") or {}

    tasks_report = {}
    for task, values in sorted(reported.items()):
        entry = {}
        for key, value in values.items():
            number = _number(value)
            if key == "alias" or number is None or not math.isfinite(number):
                continue
            entry[legacy_key(key)] = number
        tasks_report[task] = entry

    # Per-sample values, by (task, metric, filter), then by doc.
    columns: dict = {}
    for task in sorted(samples):
        for sample in samples[task]:
            doc_id = sample["doc_id"]
            filter_name = sample.get("filter") or "none"
            names = sample.get("metrics")
            if names is None:
                names = [m for m in (higher.get(task) or {}) if m in sample]
            for metric in names:
                column = columns.setdefault((task, metric, filter_name), {})
                if doc_id in column:
                    raise ValueError(f"{task}: doc {doc_id} has two samples for "
                                     f"{metric} under filter {filter_name}")
                column[doc_id] = sample.get(metric)

    metrics: dict = {}
    item_columns: dict = {}
    for (task, metric, filter_name), column in sorted(columns.items()):
        name = metric_name(task, metric, filter_name)
        task_results = reported.get(task) or {}
        value = _number(task_results.get(f"{metric},{filter_name}"))
        stderr = _number(task_results.get(f"{metric}_stderr,{filter_name}"))
        hib = (higher.get(task) or {}).get(metric)
        hib = bool(hib) if isinstance(hib, bool) else None
        per_sample = [_number(v) for v in column.values()]
        is_mean = (
            value is not None and math.isfinite(value) and per_sample
            and all(v is not None and math.isfinite(v) for v in per_sample)
            and abs(math.fsum(per_sample) / len(per_sample) - value)
            <= MEAN_TOLERANCE * max(1.0, abs(value))
        )
        if is_mean:
            item_columns[name] = {f"{task}:{doc}": _number(v) for doc, v in column.items()}
            metrics[name] = {"task": task, "higher_is_better": hib, "stderr": stderr}
        elif value is None:
            metrics[name] = eval_items.skipped(
                "lm-eval reported no value for it", eval_items.OPAQUE, higher_is_better=hib)
        else:
            metrics[name] = eval_items.opaque(value, len(column), higher_is_better=hib,
                                              stderr=stderr)

    ids = sorted({item_id for col in item_columns.values() for item_id in col})
    items = [eval_items.Item(id=item_id, scores={name: col.get(item_id)
                                                 for name, col in item_columns.items()})
             for item_id in ids]
    items = eval_items.sort_items(items)
    for name in item_columns:
        spec = metrics[name]
        metrics[name] = eval_items.from_items(
            name, items, eval_items.MEAN,
            higher_is_better=spec["higher_is_better"], stderr=spec["stderr"])

    comparability = {
        "lm_eval.version": lm_eval_version,
        "lm_eval.limit": "none" if limit is None else str(limit),
        "lm_eval.apply_chat_template": "true" if apply_chat_template else "false",
    }
    comparability.update(tokenizer)
    for task in sorted(samples):
        if task in versions:
            comparability[f"lm_eval.task_version.{task}"] = str(versions[task])
        shots = n_shot.get(task, num_fewshot)
        comparability[f"lm_eval.num_fewshot.{task}"] = str(shots)

    n_samples = {}
    for task, counts in (results.get("n-samples") or {}).items():
        if isinstance(counts, dict) and "effective" in counts:
            n_samples[task] = counts["effective"]
    report = {"tasks": tasks_report, "n_samples": n_samples}
    return report, items, metrics, comparability, sorted(item_columns)


def run(config: dict, report_dir: Path) -> dict:
    """Run lm-eval as `config` says and return the report, having written
    ``items.jsonl`` into `report_dir`."""
    import lm_eval

    layout = checkpoint_layout.detect(Path(config["checkpoint_path"]))
    model_args = checkpoint_layout.lm_eval_model_args(layout)
    if config.get("dtype"):
        model_args["dtype"] = config["dtype"]
    tasks = list(config["tasks"])
    if not tasks:
        raise ValueError("lm_harness: no tasks")
    limit = config.get("limit")
    apply_chat_template = bool(config.get("apply_chat_template"))
    kwargs = dict(
        model="hf",
        model_args=model_args,
        tasks=tasks,
        num_fewshot=config.get("num_fewshot"),
        limit=limit,
        log_samples=True,
        apply_chat_template=apply_chat_template,
        device=config.get("device") or "cuda",
        **SEEDS,
    )
    if config.get("batch_size") is not None:
        kwargs["batch_size"] = config["batch_size"]
    print(f"[lm_harness] {layout.kind} layout; model_args={model_args}; tasks={tasks}", flush=True)
    results = lm_eval.simple_evaluate(**kwargs)
    if results is None:
        raise RuntimeError("lm_eval.simple_evaluate returned no results")
    report, items, metrics, comparability, item_metrics = convert(
        results,
        num_fewshot=config.get("num_fewshot"),
        limit=limit,
        apply_chat_template=apply_chat_template,
        lm_eval_version=lm_eval_version(lm_eval),
        tokenizer=checkpoint_layout.tokenizer_comparability(layout.tokenizer_source),
    )
    items_entry = None
    if items:
        # The same order convert() computed the means in.
        items, items_entry = eval_items.write_items(report_dir, items)
    report[eval_items.SCORECARD_KEY] = eval_items.build_block(
        metrics, items_entry, comparability, item_metrics=item_metrics if items_entry else ())
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="BLUT lm-evaluation-harness runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    with open(args.config) as f:
        config = json.load(f)
    output = Path(args.output)
    report = run(config, output.parent)
    tmp = output.with_name(output.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    tmp.replace(output)
    print(f"[lm_harness] report written to {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
