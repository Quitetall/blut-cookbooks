"""Per-item eval scores and the scorecard block of an eval report.

An eval stage that scores items one by one reports them in two files the
engine reads (the engine's docs/SCORECARD.md is the format):

- ``items.jsonl`` (``blut.items/v1``): one canonical JSON line per test item,
  sorted by id;
- the block (``blut.scorecard-block/v1``) under ``"blut.scorecard"`` in the
  report: each metric's value, how it follows from the items, the items
  file's digests, and what must be equal for two reports to be comparable.

This module is the one writer of both. A ``mean`` or ``weighted_mean`` value is
computed here FROM the items it reports, so the value and its items agree by
construction: the engine refuses a report where they differ.

Pure Python, no torch: the lm-eval runner imports it in its own venv.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

SCORECARD_KEY = "blut.scorecard"
"""Where the block sits in a report."""

BLOCK_SCHEMA = "blut.scorecard-block/v1"
ITEMS_FORMAT = "blut.items/v1"
ITEMS_FILE = "items.jsonl"
"""The items file's name, beside the report."""

MEAN = "mean"
WEIGHTED_MEAN = "weighted_mean"
OPAQUE = "opaque"
AGGREGATES = (MEAN, WEIGHTED_MEAN, OPAQUE)


@dataclass
class Item:
    """One test item: its id, its score per metric, and its weight.

    A score of ``None`` is an item that was attempted and cannot be scored. A
    non-finite score is written as ``None`` too, and makes its metric
    ``non_finite`` (see :func:`from_items`).
    """

    id: str
    scores: dict = field(default_factory=dict)
    weight: Optional[float] = None
    cluster: Optional[str] = None


def _score(value) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def item_line(item: Item) -> str:
    """The canonical line of `item`, newline included.

    ``json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)``:
    the same scores always give the same bytes and the same digest.
    """
    obj = {"id": item.id, "scores": {k: _score(v) for k, v in item.scores.items()}}
    if item.weight is not None:
        weight = float(item.weight)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"item {item.id}: weight {item.weight!r} is not a finite number >= 0")
        obj["weight"] = weight
    if item.cluster is not None:
        obj["cluster"] = str(item.cluster)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def sort_items(items: Iterable[Item]) -> list[Item]:
    """`items` sorted by id in byte order, after checking that every id is
    unique and every item scores the same metrics."""
    out = sorted(items, key=lambda it: it.id.encode("utf-8"))
    names = None
    for previous, item in zip([None] + out[:-1], out):
        if not isinstance(item.id, str) or not item.id:
            raise ValueError(f"item id {item.id!r} is not a non-empty string")
        if previous is not None and previous.id == item.id:
            raise ValueError(f"item {item.id} appears twice")
        keys = sorted(item.scores)
        if names is None:
            names = keys
        elif keys != names:
            raise ValueError(
                f"item {item.id} scores {keys}, but the first item scores {names}: "
                "every line names the same metrics (None where an item has no score)")
    return out


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ids_sha256(items: Sequence[Item]) -> str:
    """SHA-256 of the ids, each followed by a newline, in file order."""
    return sha256_hex("".join(f"{it.id}\n" for it in items).encode("utf-8"))


def items_bytes(items: Iterable[Item]) -> tuple[list[Item], bytes]:
    """The sorted items and the bytes of their file."""
    ordered = sort_items(items)
    return ordered, "".join(item_line(it) for it in ordered).encode("utf-8")


def write_items(report_dir, items: Iterable[Item], *, name: str = ITEMS_FILE,
                cluster_field: Optional[str] = None) -> tuple[list[Item], dict]:
    """Write the items file into `report_dir`; return the sorted items and the
    block's ``items`` entry."""
    ordered, data = items_bytes(items)
    if not ordered:
        raise ValueError("an items file needs at least one item")
    path = Path(report_dir) / name
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    entry = {
        "path": name,
        "sha256": sha256_hex(data),
        "format": ITEMS_FORMAT,
        "n_items": len(ordered),
        "ids_sha256": ids_sha256(ordered),
    }
    if cluster_field is not None:
        entry["cluster_field"] = cluster_field
    return ordered, entry


# ---- metrics ----------------------------------------------------------------

def _non_finite_token(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


def _decorate(metric: dict, higher_is_better, unit, stderr) -> dict:
    if higher_is_better is not None:
        metric["higher_is_better"] = bool(higher_is_better)
    if unit is not None:
        metric["unit"] = str(unit)
    if stderr is not None:
        stderr = float(stderr)
        if math.isfinite(stderr):
            metric["stderr"] = stderr
    return metric


def from_items(name: str, items: Sequence[Item], aggregate: str, *,
               higher_is_better: Optional[bool] = None, unit: Optional[str] = None,
               stderr: Optional[float] = None) -> dict:
    """The block entry of metric `name`, computed from the items' scores.

    ``mean`` averages the scores; ``weighted_mean`` weights each by its item's
    ``weight``. A ``None`` score counts neither in the value nor in ``n``. The
    sum runs in float64 over the items in the order given (pass them sorted, as
    the file holds them), so the engine's check reproduces it exactly.
    """
    if aggregate not in (MEAN, WEIGHTED_MEAN):
        raise ValueError(f"{name}: from_items computes a mean, not {aggregate!r}")
    total = 0.0
    weights = 0.0
    n = 0
    non_finite = None
    for item in items:
        if name not in item.scores:
            raise ValueError(f"item {item.id} has no score for {name}")
        raw = item.scores[name]
        if raw is None:
            continue
        score = float(raw)
        if not math.isfinite(score):
            non_finite = score if non_finite is None else non_finite
            n += 1
            continue
        if aggregate == WEIGHTED_MEAN:
            if item.weight is None:
                raise ValueError(f"item {item.id} has no weight, and {name} is a weighted mean")
            weight = float(item.weight)
        else:
            weight = 1.0
        total += weight * score
        weights += weight
        n += 1
    if non_finite is not None:
        metric = {"status": {"non_finite": {"token": _non_finite_token(non_finite)}},
                  "n": n, "aggregate": aggregate}
    elif n == 0 or weights <= 0.0:
        metric = {"status": "missing", "n": 0, "aggregate": aggregate}
    else:
        metric = {"status": "measured", "value": total / weights, "n": n, "aggregate": aggregate}
    return _decorate(metric, higher_is_better, unit, stderr)


def opaque(value, n: int, *, higher_is_better: Optional[bool] = None,
           unit: Optional[str] = None, stderr: Optional[float] = None) -> dict:
    """A metric that is not a mean of item scores, such as ``exp(mean NLL)``.

    It has no item scores, so it can only be compared over several seeds.
    """
    value = float(value)
    if math.isfinite(value):
        metric = {"status": "measured", "value": value, "n": int(n), "aggregate": OPAQUE}
    else:
        metric = {"status": {"non_finite": {"token": _non_finite_token(value)}},
                  "n": int(n), "aggregate": OPAQUE}
    return _decorate(metric, higher_is_better, unit, stderr)


def skipped(reason: str, aggregate: str, *, higher_is_better: Optional[bool] = None,
            unit: Optional[str] = None) -> dict:
    """A metric the evaluator chose not to compute."""
    if aggregate not in AGGREGATES:
        raise ValueError(f"unknown aggregate {aggregate!r}")
    return _decorate({"status": {"skipped": {"reason": str(reason)}}, "n": 0,
                      "aggregate": aggregate}, higher_is_better, unit, None)


def build_block(metrics: Mapping[str, dict], items: Optional[dict] = None,
                comparability: Optional[Mapping[str, str]] = None,
                item_metrics: Iterable[str] = ()) -> dict:
    """The scorecard block.

    `items` is the entry :func:`write_items` returned, or None without an
    items file. `item_metrics` names the items file's score columns: each must
    be a ``mean`` or ``weighted_mean`` metric of the block, and no ``opaque``
    metric may have one.
    """
    columns = set(item_metrics)
    for name in columns:
        metric = metrics.get(name)
        if metric is None:
            raise ValueError(f"the items score {name}, which the block does not report")
        if metric["aggregate"] == OPAQUE:
            raise ValueError(f"{name} is opaque, so it has no item scores")
    if columns and items is None:
        raise ValueError("item scores need an items file")
    for name, metric in metrics.items():
        if metric["aggregate"] not in AGGREGATES:
            raise ValueError(f"{name}: unknown aggregate {metric['aggregate']!r}")
    comparability = dict(comparability or {})
    for key, value in comparability.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"comparability {key!r}: {value!r} must map a string to a string")
    block = {"schema": BLOCK_SCHEMA, "metrics": {k: dict(v) for k, v in metrics.items()}}
    if items is not None:
        block["items"] = dict(items)
    if comparability:
        block["comparability"] = comparability
    return block


def block_bytes(block: dict) -> bytes:
    """The block as the example file holds it: ``json.dumps(block,
    sort_keys=True, indent=2, allow_nan=False)`` and a newline."""
    return (json.dumps(block, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


# ---- dataset-row ids ----------------------------------------------------------

def _row_line(row) -> bytes:
    return json.dumps(row, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def row_ids(path) -> list[str]:
    """The item id of each row of a dataset file, in row order.

    ``row:<first 16 hex digits of the SHA-256 of the row's line>``. For JSONL
    the line is the row's bytes without its ``\\n`` or ``\\r\\n``; blank lines
    are skipped, as the loader skips them. For a JSON array the line is the
    row as ``json.dumps(row, sort_keys=True, separators=(',', ':'),
    ensure_ascii=False)``. A line that occurs again gets ``#2``, ``#3``, … in
    file order, so every id is unique. An id depends on the row alone: not on
    the model, the batch, or the run.
    """
    path = Path(path)
    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            raise ValueError(f"{path}: expected a JSON array of rows")
        lines = [_row_line(row) for row in rows]
    else:
        lines = []
        for raw in path.read_bytes().split(b"\n"):
            line = raw[:-1] if raw.endswith(b"\r") else raw
            if not line.decode("utf-8").strip():
                continue
            lines.append(line)
    seen: dict[str, int] = {}
    ids = []
    for line in lines:
        base = "row:" + sha256_hex(line)[:16]
        k = seen.get(base, 0) + 1
        seen[base] = k
        ids.append(base if k == 1 else f"{base}#{k}")
    return ids
