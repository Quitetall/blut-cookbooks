"""Language-model data preparation: text rows become token ids and labels.

Two shapes, one per kind of corpus.

Packing (`texts_from_rows`, `pack_token_blocks`). The generic trainer reads a
JSONL dataset as a list of row dicts. A HuggingFace causal LM cannot consume
those rows — it needs integer token ids — and before this module existed every
batch of a `from_pretrained` run raised inside the model's embedding layer.
The trainer swallowed each exception, so a run in which not one batch trained
reported `loss=0.0000`, saved a checkpoint, and exited 0. Packing follows the
standard causal-LM recipe: tokenize every non-empty text, join them with the
end-of-sequence token, and cut the stream into blocks of `block_size`. Blocks
are all the same length, so no padding is needed and no block is ever made
entirely of ignored labels — which is what turns a padded-and-masked batch
into a NaN loss when a corpus has many blank lines (wikitext has thousands).

Segments (`row_segments`, `encode_segments`, `pad_examples`, `Batcher`). A
chat or tool-use row is one sequence per row, and only some of its text may
carry loss: the model's own reply does, the prompt and the tool results the
harness inserts at inference do not. A row says which with `segments`, its
text cut into spans `{"text": str, "loss": bool}`. `encode_segments`
tokenizes the joined text once and sets the label of every token of a
`loss: false` span to -100. A span boundary that falls inside a token is
refused: the spans would not tokenize as they do when the harness writes them
one at a time, and no label assignment of the straddling token is right.

This module has no torch dependency. The trainer turns blocks into tensors in
its collate function, so these functions can be tested without a GPU stack.
"""
from __future__ import annotations

from typing import Any, Iterable, Protocol


class Tokenizer(Protocol):
    """The slice of a HuggingFace tokenizer that packing uses."""

    eos_token_id: int | None

    def __call__(self, texts: list[str], add_special_tokens: bool = ...) -> Any: ...


def is_causal_lm(model: Any) -> bool:
    """True for a HuggingFace `PreTrainedModel`, unwrapping DDP's `.module`
    and a peft adapter model.

    A peft `PeftModel` (a LoRA over a HuggingFace model) takes the same
    keyword inputs as the model it wraps, so the steps must call it the same
    way: before peft models were unwrapped here, the standard step passed a
    LoRA model its batch dict positionally, and the first batch failed.

    Returns False when transformers is not installed: then nothing in the
    process can be a HuggingFace model.
    """
    base = getattr(model, "module", model)
    try:
        from transformers import PreTrainedModel
    except ImportError:
        return False
    # Only a model peft built is unwrapped: importing peft for every other
    # model would make this check cost a peft import.
    if type(base).__module__.split(".", 1)[0] == "peft":
        try:
            from peft import PeftModel
        except ImportError:
            return False
        if isinstance(base, PeftModel):
            base = base.get_base_model()
    return isinstance(base, PreTrainedModel)


def texts_from_rows(rows: Iterable[Any], text_field: str) -> list[str]:
    """The non-blank `text_field` values of `rows`, in order.

    Raises when no row carries a non-blank string there. A causal LM handed a
    dataset without text has nothing to learn from, and training on zero
    tokens is exactly the silent success this module exists to prevent.
    """
    rows = list(rows)
    texts = [
        row[text_field]
        for row in rows
        if isinstance(row, dict)
        and isinstance(row.get(text_field), str)
        and row[text_field].strip()
    ]
    if not texts:
        raise ValueError(
            f"none of {len(rows)} rows has a non-blank string field "
            f"'{text_field}'; set text_field to the column that holds the text"
        )
    return texts


def pack_token_blocks(
    texts: list[str], tokenizer: Tokenizer, block_size: int
) -> list[list[int]]:
    """Tokenize `texts`, join them with EOS, and cut into `block_size` blocks.

    A trailing partial block is dropped once at least one full block exists —
    the usual trade, since keeping it would need padding. A corpus shorter than
    one block becomes a single short block rather than nothing.
    """
    if block_size < 2:
        raise ValueError(f"block_size must be at least 2, got {block_size}")
    encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    stream: list[int] = []
    for ids in encoded:
        stream.extend(ids)
        if eos is not None:
            stream.append(eos)
    if len(stream) < 2:
        raise ValueError(
            f"the corpus tokenized to {len(stream)} token(s); "
            "a causal LM needs at least two to predict one"
        )
    n_full = len(stream) // block_size
    if n_full == 0:
        return [stream]
    return [stream[i * block_size : (i + 1) * block_size] for i in range(n_full)]


# ---------------------------------------------------------------------------
# Segments: one sequence per row, loss only where the row says so
# ---------------------------------------------------------------------------

IGNORE_INDEX = -100
"""The label of a token that carries no loss (PyTorch's cross-entropy default)."""


class SegmentError(ValueError):
    """A row's segments are malformed or disagree with its completion, a span
    boundary falls inside a token, or no token carries loss."""


def check_segments(segments: Any) -> list[dict]:
    """`segments` as a list of `{"text": str, "loss": bool}` spans.

    Anything else raises: a span without a boolean `loss` would otherwise be
    trained on, or masked, by accident. Other keys a span carries (a kind, an
    id) are left alone.
    """
    if not isinstance(segments, list) or not segments:
        raise SegmentError(
            "segments must be a non-empty list of {\"text\": str, \"loss\": bool} "
            f"spans, got {segments!r:.80}")
    for i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            raise SegmentError(f"segment {i} is a {type(seg).__name__}, not an object")
        if not isinstance(seg.get("text"), str):
            raise SegmentError(f"segment {i} has no string 'text'")
        if not isinstance(seg.get("loss"), bool):
            raise SegmentError(f"segment {i} has no boolean 'loss' (got {seg.get('loss')!r})")
    return segments


def row_segments(row: Any, completion_field: str = "completion",
                 segments_field: str = "segments") -> list[dict]:
    """The reply of one row as segments.

    A row with `segments` uses them; when it also has a completion, the spans
    must join to it exactly (a corpus whose two copies of the reply disagree
    is refused rather than trained on either). A row with only a completion
    is one span with loss.
    """
    if not isinstance(row, dict):
        raise SegmentError(f"a row must be an object, got {type(row).__name__}")
    segments = row.get(segments_field)
    completion = row.get(completion_field)
    if segments:
        segments = check_segments(segments)
        if completion is not None and "".join(s["text"] for s in segments) != completion:
            raise SegmentError(
                f"the row's {segments_field!r} do not join to its {completion_field!r}")
        return segments
    if not isinstance(completion, str):
        raise SegmentError(
            f"the row has neither {segments_field!r} nor a string {completion_field!r}; "
            f"keys {sorted(row)}")
    return [{"text": completion, "loss": True}]


def loss_runs(segments: list[dict]) -> list[tuple[int, bool]]:
    """`(end_char, loss)` of each run of neighbouring spans with the same flag.

    Only a change of flag needs a token boundary, so two loss spans that
    happen to meet inside a token (a call and the text the model writes after
    it) are one run and are not refused.
    """
    runs: list[tuple[int, bool]] = []
    end = 0
    for seg in segments:
        end += len(seg["text"])
        if runs and runs[-1][1] == seg["loss"]:
            runs[-1] = (end, seg["loss"])
        else:
            runs.append((end, seg["loss"]))
    return runs


def tokenize(tokenizer: Any, texts: list[str]) -> list[list[int]]:
    """Token ids of each text, no special tokens added.

    A HuggingFace tokenizer is called once on the whole list (a fast
    tokenizer encodes it in one batch). An object without `__call__` that has
    `encode(text, add_special_tokens=False)` works too, one text at a time.
    """
    if callable(tokenizer):
        out = tokenizer(texts, add_special_tokens=False)["input_ids"]
    else:
        out = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    return [list(ids) for ids in out]


def token_boundaries(text: str, cuts: Iterable[int], tokenizer: Any) -> tuple[list[int], dict[int, int]]:
    """Tokenize `text` once; return its ids and, for each character position
    in `cuts`, the number of tokens before it.

    A cut must fall between tokens: the tokens of `text[:cut]` must be the
    first tokens of `text`. Otherwise the text on either side of the cut does
    not tokenize on its own (a token straddles it, or the tokenizer merges
    across it) and `SegmentError` is raised.
    """
    cuts = sorted({c for c in cuts if 0 < c < len(text)})
    encoded = tokenize(tokenizer, [text] + [text[:c] for c in cuts])
    ids = encoded[0]
    at = {0: 0, len(text): len(ids)}
    for cut, part in zip(cuts, encoded[1:], strict=True):
        if ids[: len(part)] != part:
            raise SegmentError(
                f"a segment boundary (character {cut}) falls inside a token: "
                f"{text[max(0, cut - 20):cut]!r} | {text[cut:cut + 20]!r} does not "
                "tokenise as two pieces")
        at[cut] = len(part)
    return ids, at


def encode_segments_at(segments: list[dict], tokenizer: Any,
                       cuts: Iterable[int] = ()) -> tuple[list[int], list[int], dict[int, int]]:
    """`encode_segments`, plus the token index at each extra character
    position in `cuts` (which must also fall between tokens)."""
    segments = check_segments(segments)
    runs = loss_runs(segments)
    text = "".join(s["text"] for s in segments)
    ids, at = token_boundaries(text, [end for end, _ in runs[:-1]] + list(cuts), tokenizer)
    labels = list(ids)
    start = 0
    for end_char, loss in runs:
        end = at[end_char]
        if not loss:
            labels[start:end] = [IGNORE_INDEX] * (end - start)
        start = end
    if all(x == IGNORE_INDEX for x in labels):
        raise SegmentError("no token carries loss")
    return ids, labels, at


def encode_segments(segments: list[dict], tokenizer: Any) -> tuple[list[int], list[int]]:
    """Token ids of the joined text of `segments`, and labels that are -100
    over every token of a `loss: false` span.

    The text is tokenized once, as a whole, so the ids are those of the text
    the model sees. A boundary where the loss flag changes must fall between
    tokens (`token_boundaries`); a row in which no token carries loss is
    refused, because it can teach nothing and a batch of such rows has a NaN
    loss.
    """
    ids, labels, _ = encode_segments_at(segments, tokenizer)
    return ids, labels


class SegmentEncoder:
    """`row -> (ids, labels)` for a row of plain text (no chat template).

    The row's `prompt_field` text, when present, is a leading span without
    loss; its reply is `row_segments`. With `eos` the tokenizer's
    end-of-sequence token is appended with loss, so the model learns to stop.
    A module-level class, so a DataLoader worker can pickle it.
    """

    def __init__(self, tokenizer: Any, prompt_field: str | None = "prompt",
                 completion_field: str = "completion", segments_field: str = "segments",
                 eos: bool = True) -> None:
        self.tokenizer = tokenizer
        self.prompt_field = prompt_field
        self.completion_field = completion_field
        self.segments_field = segments_field
        self.eos = eos

    def __call__(self, row: Any) -> tuple[list[int], list[int]]:
        segments = list(row_segments(row, self.completion_field, self.segments_field))
        prompt = row.get(self.prompt_field) if self.prompt_field else None
        if prompt is not None:
            if not isinstance(prompt, str):
                raise SegmentError(f"{self.prompt_field!r} must be a string")
            segments.insert(0, {"text": prompt, "loss": False})
        ids, labels = encode_segments(segments, self.tokenizer)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if self.eos and eos is not None:
            ids.append(eos)
            labels.append(eos)
        return ids, labels


def pad_examples(examples: list[tuple[list[int], list[int]]], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad `(ids, labels)` pairs to the longest: `input_ids`,
    `attention_mask` (0 over padding) and `labels` (-100 over padding)."""
    if not examples:
        raise ValueError("pad_examples needs at least one example")
    width = max(len(ids) for ids, _ in examples)
    out: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for ids, labels in examples:
        if len(labels) != len(ids):
            raise ValueError(f"{len(ids)} ids but {len(labels)} labels")
        pad = width - len(ids)
        out["input_ids"].append(list(ids) + [pad_id] * pad)
        out["attention_mask"].append([1] * len(ids) + [0] * pad)
        out["labels"].append(list(labels) + [IGNORE_INDEX] * pad)
    return out


_END = object()


class Batcher:
    """Encodes rows from an iterable into full micro-batches of `(ids, labels)`.

    `encode(row)` returns `(ids, labels)`: a `SegmentEncoder`, or the chat
    encoding of `blut_core.image_text`, so each row's own segments decide
    where its loss falls. A row longer than `seq_len` tokens is dropped and
    counted in `dropped_long`. It is still consumed, so a position counted in
    `rows_read` stays a function of the rows read. A batch is returned only
    when full; a short tail at the end of the rows is dropped (`next_batch`
    returns None), so every optimizer step sees complete batches.
    """

    def __init__(self, rows: Iterable[Any], encode: Any, batch_size: int, seq_len: int) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        if seq_len < 2:
            raise ValueError(f"seq_len must be at least 2, got {seq_len}")
        self._rows = iter(rows)
        self.encode = encode
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rows_read = 0
        self.dropped_long = 0

    def next_batch(self) -> list[tuple[list[int], list[int]]] | None:
        batch: list[tuple[list[int], list[int]]] = []
        while len(batch) < self.batch_size:
            row = next(self._rows, _END)
            if row is _END:
                return None
            self.rows_read += 1
            ids, labels = self.encode(row)
            if len(ids) > self.seq_len:
                self.dropped_long += 1
                continue
            batch.append((ids, labels))
        return batch

    def __iter__(self):
        while (batch := self.next_batch()) is not None:
            yield batch
