"""Generic ingredient-based evaluator for BLUT core cookbook.

Reads an eval config JSON (written by the Rust evaluation stages), loads the
checkpoint and dataset, prepares the rows exactly as training does, and runs
the eval ingredient over them.

Usage:
    python -m blut_core.evaluator --config eval_config.json --output eval_report.json

The report holds the ingredient's flat metrics, as it always did. When the
ingredient scores items one by one (the built-in ones do), the evaluator also
writes ``items.jsonl`` beside the report and puts the scorecard block under
``"blut.scorecard"`` (``blut_core.eval_items``; CONTRACT.md, "Eval reports").
The items are the dataset's rows, with ids that depend on the row alone.

Every failure exits non-zero with the reason. This module used to swallow a
failed HuggingFace load into a warning, and it called its eval ingredient
without the loss function that ingredient requires, so no report it could
produce had ever been computed.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from blut_core import build_ingredient, checkpoint_layout, eval_items  # noqa: E402
from blut_core.lm_data import is_causal_lm  # noqa: E402


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return json.load(f)


def load_model(checkpoint_path: Path):
    """Load the model in `checkpoint_path`, whatever its layout
    (``blut_core.checkpoint_layout``): ``hf/`` as the generic trainer saves
    it, a model at the root or a peft adapter as the HF backend saves them.

    The generic trainer also writes ``model.pt``, a bare state dict. Loading
    one needs the model's architecture, which a checkpoint directory does not
    record, so it is not evaluable here.
    """
    return checkpoint_layout.load_causal_lm(checkpoint_layout.detect(Path(checkpoint_path)))


def resolve_device(requested: str) -> str:
    """`requested`, or the CPU when CUDA was asked for and is absent."""
    import torch
    if requested != "cpu" and not torch.cuda.is_available():
        print(f"[evaluator] {requested} requested but CUDA is unavailable; using cpu")
        return "cpu"
    return requested


def _accepts_items(fn) -> bool:
    """Whether the eval ingredient `fn` takes ``items=``. An ingredient written
    before item sinks existed may not, and is called as before."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "items" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def packed_token_rows(rows, tokenizer, text_field: str, block_size: int, blocks) -> list:
    """For each packed block, the dataset row of each of its tokens.

    Repeats ``lm_data.pack_token_blocks`` over ``lm_data.texts_from_rows``
    while remembering which row each token came from (the EOS after a row
    belongs to it), and checks that the blocks come out identical to the ones
    training's preparation built. A row whose tokens all fell in the dropped
    tail owns no token.
    """
    kept = [i for i, row in enumerate(rows)
            if isinstance(row, dict) and isinstance(row.get(text_field), str)
            and row[text_field].strip()]
    encoded = tokenizer([rows[i][text_field] for i in kept],
                        add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    stream: list = []
    owners: list = []
    for row, ids in zip(kept, encoded):
        stream.extend(ids)
        owners.extend([row] * len(ids))
        if eos is not None:
            stream.append(eos)
            owners.append(row)
    n_full = len(stream) // block_size
    cuts = [(0, len(stream))] if n_full == 0 else [
        (k * block_size, (k + 1) * block_size) for k in range(n_full)]
    if [stream[a:b] for a, b in cuts] != [list(block) for block in blocks]:
        raise RuntimeError(
            "the evaluator's row map does not reproduce the packed blocks; "
            "lm_data.pack_token_blocks changed, so the items would be misattributed")
    return [owners[a:b] for a, b in cuts]


def _file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def scorecard(sink, config: dict, rows_count: int, report_dir, tokenizer_source=None) -> dict:
    """Write `sink`'s items into `report_dir` and return the scorecard block.

    The comparability map holds what makes two of these measurements the same
    measurement: the ingredient and its config, the loss it scored with, the
    dataset's bytes, and, for packed causal-LM rows, the tokenizer and the
    packing.
    """
    eval_cfg = config["eval"]
    comparability = {
        "eval.ingredient": f"{eval_cfg['kind']}:{eval_cfg['name']}",
        "eval.config": _canonical(eval_cfg.get("config") or {}),
        "dataset.sha256": _file_sha256(config["dataset_path"]),
    }
    if config.get("loss"):
        comparability["eval.loss"] = _canonical(config["loss"])
    if tokenizer_source is not None:
        comparability.update(checkpoint_layout.tokenizer_comparability(tokenizer_source))
        comparability["data.text_field"] = str(config.get("text_field") or "text")
        comparability["data.max_seq_len"] = str(int(config.get("max_seq_len") or 512))
    items_entry = None
    items: list = []
    if sink.item_metrics:
        ids = eval_items.row_ids(config["dataset_path"])
        if len(ids) != rows_count:
            raise RuntimeError(f"{len(ids)} row ids for {rows_count} loaded rows")
        items = sink.items(ids)
        if items:
            items, items_entry = eval_items.write_items(report_dir, items)
    return eval_items.build_block(
        sink.metrics(items), items_entry, comparability,
        item_metrics=sink.item_metrics if items_entry else ())


def evaluate(config: dict, report_dir=None) -> dict:
    """Run the configured evaluation and return its metrics.

    With `report_dir`, an ingredient that reports items gets them written to
    ``report_dir/items.jsonl`` and the returned metrics carry the scorecard
    block under ``"blut.scorecard"``.
    """
    import torch

    from blut_core.ingredients.eval._specs import ItemSink
    from blut_core.trainer import load_dataset, prepare_dataset

    eval_cfg = config["eval"]
    print(f"[evaluator] building eval: {eval_cfg['kind']}:{eval_cfg['name']}")
    evaluate_fn = build_ingredient(eval_cfg["kind"], eval_cfg["name"], eval_cfg.get("config"))

    checkpoint_path = Path(config["checkpoint_path"])
    layout = checkpoint_layout.detect(checkpoint_path)
    print(f"[evaluator] loading checkpoint from {checkpoint_path} ({layout.kind} layout)")
    model = checkpoint_layout.load_causal_lm(layout)
    device = resolve_device(config.get("device") or "cuda")
    model = model.to(device)

    config = dict(config)
    if not config.get("tokenizer") and not config.get("collate"):
        # A merged adapter's name_or_path is its base model; the tokenizer
        # training saved sits beside the adapter.
        config["tokenizer"] = layout.tokenizer_source
    rows = load_dataset({"dataset_path": config["dataset_path"]})
    dataset, collate, tokenizer = prepare_dataset(config, rows, model)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=int(config.get("batch_size") or 64),
        shuffle=False, collate_fn=collate)

    # The loss training used, when the stage passed it: an eval ingredient
    # that scores with a loss (`loss_eval`) needs one.
    loss_fn = None
    loss_cfg = config.get("loss")
    if loss_cfg:
        loss_fn = build_ingredient(loss_cfg["kind"], loss_cfg["name"], loss_cfg.get("config"))
    elif is_causal_lm(model):
        loss_fn = build_ingredient("loss", "causal_lm", {})

    sink = None
    kwargs = {"device": device, "loss_fn": loss_fn}
    if report_dir is not None and _accepts_items(evaluate_fn):
        token_rows = None
        if tokenizer is not None:
            token_rows = packed_token_rows(
                rows, tokenizer, config.get("text_field") or "text",
                int(config.get("max_seq_len") or 512), dataset)
        sink = ItemSink(len(rows), token_rows)
        kwargs["items"] = sink

    unit = "token blocks" if tokenizer is not None else "rows"
    print(f"[evaluator] evaluating {len(rows)} rows as {len(dataset)} {unit} on {device}")
    metrics = dict(evaluate_fn(model, loader, **kwargs))
    metrics["n_rows"] = len(rows)
    metrics["n_items"] = len(dataset)

    if sink is not None and not sink.empty:
        metrics[eval_items.SCORECARD_KEY] = scorecard(
            sink, config, len(rows), report_dir,
            tokenizer_source=config["tokenizer"] if tokenizer is not None else None)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="BLUT core generic evaluator")
    parser.add_argument("--config", required=True, help="Path to eval config JSON")
    parser.add_argument("--output", required=True, help="Path to output eval report JSON")
    args = parser.parse_args()

    output = Path(args.output)
    metrics = evaluate(load_config(args.config), report_dir=output.parent)
    flat = {k: v for k, v in metrics.items() if k != eval_items.SCORECARD_KEY}
    print(f"[evaluator] metrics: {flat}")
    with open(output, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[evaluator] report written to {output}")


if __name__ == "__main__":
    main()
