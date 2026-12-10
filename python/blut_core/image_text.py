"""Image-text (vision-language) training through the generic trainer.

A vision-language model (SmolVLM, Qwen3.5 and the other models
`AutoModelForImageTextToText` loads) is trained on chat rows: one user turn,
one assistant reply. Only the reply carries loss, and inside the reply only
the spans the model writes itself.

Rows
----
    {"prompt": str, "completion": str}
    {"prompt": str, "segments": [{"text": str, "loss": bool}, ...]}
    either one with "images": [path, ...]

`segments` cut the reply into spans. A `loss: false` span is text the model
does not write: a tool result the harness inserts between two calls. When a
row has both, the spans must join to `completion` exactly. `images` are files
(absolute, or relative to the collate's `image_root`) shown in the user turn
ahead of the prompt.

Encoding
--------
`render` writes the row through the processor's chat template and cuts the
text into segments: the user turn and generation prompt (no loss), the reply
spans (each with its own flag; whitespace the template puts before the reply
goes with the first span), and the rest of the template (loss: the model must
learn to end its turn). `encode` tokenizes that text once with
`blut_core.lm_data.encode_segments_at` and stops after the first end-of-turn
token after the prompt, so trailing template text is not trained on. For a
row without `loss: false` spans the ids and labels are token for token those
of the image-text trainer (`hf_image_text_data.encode` and `collate`); for a
row with them they are those of KnightLM's `model/train/segments.encode`
(which this replaces), with the same refusals: a span boundary inside a
token, a template that does not write the reply verbatim, a row in which no
token carries loss.

With images, the processor expands each image placeholder of the prompt into
the model's image tokens and builds the pixel inputs. Those tokens sit in the
prompt, which carries no loss, so the labels of the reply are carried over
from the text-only encoding; the reply's tokens must be identical in both, or
the row is refused.

Through `train_model`
---------------------
The stock model ingredient `hf_image_text_lora` (a LoRA over
`AutoModelForImageTextToText`) and data ingredient `image_text_chat` (the
collate below) do the work; the stock `causal_lm` loss reads the model's own
loss, and the stock steps call a peft model with keyword inputs. The stage
runs a `collate` only from the hashed `code_dirs`, so the project names a
three-line function there:

    # myproj/data.py
    from blut_core import build_ingredient
    _chat = None

    def collate(rows):
        global _chat
        if _chat is None:  # once per process, DataLoader workers included
            _chat = build_ingredient("data", "image_text_chat",
                                     {"processor": "/models/smolvlm", "seq_len": 2048})
        return _chat(rows)

The collate returns None when every row of a batch is too long; set
`skip_none_batches` to skip and count such batches.

No torch, transformers or peft at module scope: the encoding functions run on
any processor-shaped object, and the tests use a fake one.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Iterable

from blut_core.lm_data import (
    IGNORE_INDEX,
    SegmentError,
    check_segments,
    encode_segments_at,
    pad_examples,
    row_segments,
)

__all__ = [
    "END_OF_TURN_TOKENS",
    "LORA_TARGET_REGEX",
    "LONG_ROW_POLICIES",
    "ImageTextChat",
    "SegmentError",
    "check_extended_vocab",
    "encode",
    "end_token_ids",
    "load_image_text_lora",
    "render",
    "resolve_lora_regex",
    "resolve_token_indices",
    "sha256_file",
    "templater",
    "tokenizer_of",
]

# Tokens that close an assistant turn besides the tokenizer's EOS: SmolVLM
# (Idefics3) and the ChatML templates (Qwen).
END_OF_TURN_TOKENS = ("<end_of_utterance>", "<|im_end|>")


def end_token_ids(tokenizer: Any) -> list[int]:
    """Token ids that close an assistant turn, for this tokenizer."""
    ids = []
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids.append(tokenizer.eos_token_id)
    unk = getattr(tokenizer, "unk_token_id", None)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    for tok in END_OF_TURN_TOKENS if convert is not None else ():
        tid = convert(tok)
        if isinstance(tid, int) and tid >= 0 and tid != unk and tid not in ids:
            ids.append(tid)
    return ids


def tokenizer_of(processor: Any) -> Any:
    """The processor's tokenizer; a tokenizer passed as the processor (a
    text-only collate) is its own."""
    tokenizer = getattr(processor, "tokenizer", None)
    return processor if tokenizer is None else tokenizer


def templater(processor: Any) -> Any:
    """What holds the chat template: Idefics3 keeps it on the processor;
    Qwen3.5's processor has none and the template lives on its tokenizer."""
    return processor if getattr(processor, "chat_template", None) else tokenizer_of(processor)


def user_turn(prompt: str, n_images: int = 0) -> dict:
    """The user message: `n_images` image placeholders, then the prompt."""
    content = [{"type": "image"} for _ in range(n_images)]
    content.append({"type": "text", "text": prompt})
    return {"role": "user", "content": content}


def render(prompt: str, segments: list[dict], processor: Any, n_images: int = 0) -> list[dict]:
    """The chat-templated text of one row, as segments.

    `[prompt and generation prompt (no loss), reply spans..., rest of the
    template (loss)]`. When every reply span has loss the reply is one span,
    whatever the template does to it. Otherwise the template must write the
    reply verbatim after the generation prompt (whitespace between them is
    allowed and goes with the first span), or the spans could not be placed.
    """
    if not isinstance(prompt, str):
        raise SegmentError(f"the prompt must be a string, got {type(prompt).__name__}")
    segments = check_segments(segments)
    if not any(s["loss"] and s["text"] for s in segments):
        raise SegmentError("no span of the reply carries loss: the model writes none of it")
    completion = "".join(s["text"] for s in segments)
    t = templater(processor)
    chat = [user_turn(prompt, n_images)]
    prompt_text = t.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    chat.append({"role": "assistant", "content": [{"type": "text", "text": completion}]})
    text = t.apply_chat_template(chat, tokenize=False)
    if not text.startswith(prompt_text):
        raise SegmentError("the chat template's reply does not begin with its generation prompt")
    head = {"text": prompt_text, "loss": False}
    if all(s["loss"] for s in segments):
        return [head, {"text": text[len(prompt_text):], "loss": True}]
    at = text.find(completion, len(prompt_text))
    if at < 0 or text[len(prompt_text):at].strip():
        raise SegmentError(
            "the chat template does not place the completion verbatim after the generation prompt")
    lead = text[len(prompt_text):at]
    parts = [head]
    for n, seg in enumerate(segments):
        parts.append({"text": (lead if n == 0 else "") + seg["text"], "loss": seg["loss"]})
    parts.append({"text": text[at + len(completion):], "loss": True})
    return parts


def _encode(prompt: str, segments: list[dict], processor: Any, n_images: int):
    """(text, n_prompt, full_ids, ids, labels): `full_ids` before the cut at
    the end of the turn, `ids`/`labels` after it."""
    parts = render(prompt, segments, processor, n_images)
    tokenizer = tokenizer_of(processor)
    cut = len(parts[0]["text"])
    full_ids, labels, at = encode_segments_at(parts, tokenizer, cuts=[cut])
    n_prompt = at[cut]
    ends = set(end_token_ids(tokenizer))
    stop = next((i for i in range(n_prompt, len(full_ids)) if full_ids[i] in ends), None)
    ids = full_ids if stop is None else full_ids[: stop + 1]
    labels = labels[: len(ids)]
    if all(x == IGNORE_INDEX for x in labels[n_prompt:]):
        raise SegmentError("no token carries loss")
    return "".join(p["text"] for p in parts), n_prompt, full_ids, ids, labels


def encode(prompt: str, row_or_segments: Any, processor: Any,
           n_images: int = 0) -> tuple[list[int], list[int], list[int]]:
    """`(prompt_ids, ids, labels)` for one row, without image expansion.

    `row_or_segments` is the reply's segment list, or a row (its `segments`,
    else its `completion` as one span with loss). Labels are -100 over the
    prompt and over every `loss: false` span; `ids` end after the first
    end-of-turn token after the prompt.
    """
    if isinstance(row_or_segments, dict):
        segments = row_segments(row_or_segments)
    else:
        segments = row_or_segments
    _, n_prompt, _, ids, labels = _encode(prompt, segments, processor, n_images)
    return ids[:n_prompt], ids, labels


LONG_ROW_POLICIES = ("drop_row", "drop_batch", "error")


class _Row:
    __slots__ = ("text", "n_prompt", "full_ids", "ids", "labels", "images")

    def __init__(self, text, n_prompt, full_ids, ids, labels, images):
        self.text, self.n_prompt, self.full_ids = text, n_prompt, full_ids
        self.ids, self.labels, self.images = ids, labels, images


class ImageTextChat:
    """The `image_text_chat` collate: rows to a model-ready batch of tensors.

    `input_ids`, `attention_mask` and `labels` (right-padded, -100 over the
    prompt, over `loss: false` spans and over padding), plus the processor's
    pixel inputs when the rows have images. A batch either has images in
    every row or in none. A tokenizer may stand in for the processor (a
    text-only collate, which needs no image stack); rows with images are then
    refused.

    A row longer than `seq_len` tokens (after image expansion) is handled by
    `long_rows`: `drop_row` leaves it out of its batch (the image-text
    trainer's rule), `drop_batch` drops the whole batch (KnightLM's joint
    loops' rule), `error` fails. A batch left with no row is returned as None
    (see the trainer's `skip_none_batches`).

    A module-level class whose state is the processor and its settings, so a
    DataLoader worker can pickle it.
    """

    def __init__(self, processor: Any, seq_len: int, prompt_field: str = "prompt",
                 completion_field: str = "completion", segments_field: str = "segments",
                 images_field: str = "images", image_root: str | None = None,
                 long_rows: str = "drop_row") -> None:
        if seq_len < 2:
            raise ValueError(f"seq_len must be at least 2, got {seq_len}")
        if long_rows not in LONG_ROW_POLICIES:
            raise ValueError(f"long_rows must be one of {LONG_ROW_POLICIES}, got {long_rows!r}")
        tokenizer = tokenizer_of(processor)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is None:
            raise ValueError("the tokenizer has neither a pad nor an EOS token to pad with")
        self.processor = processor
        self.pad_id = int(pad_id)
        self.seq_len = int(seq_len)
        self.prompt_field = prompt_field
        self.completion_field = completion_field
        self.segments_field = segments_field
        self.images_field = images_field
        self.image_root = image_root
        self.long_rows = long_rows

    # -- one row ------------------------------------------------------------

    def image_paths(self, row: dict) -> list[Path]:
        """The row's images as paths; a relative path needs `image_root`."""
        names = row.get(self.images_field) or []
        if isinstance(names, str) or not isinstance(names, list):
            raise ValueError(f"{self.images_field!r} must be a list of paths, got {names!r:.80}")
        out = []
        for name in names:
            path = Path(name)
            if not path.is_absolute():
                if not self.image_root:
                    raise ValueError(
                        f"image {name!r} is a relative path and the collate has no image_root")
                path = Path(self.image_root) / path
            out.append(path)
        return out

    def encode_row(self, row: Any) -> _Row:
        if not isinstance(row, dict):
            raise SegmentError(f"a row must be an object, got {type(row).__name__}")
        prompt = row.get(self.prompt_field)
        if not isinstance(prompt, str):
            raise SegmentError(f"the row has no string {self.prompt_field!r}; keys {sorted(row)}")
        segments = row_segments(row, self.completion_field, self.segments_field)
        images = self.image_paths(row)
        if images and tokenizer_of(self.processor) is self.processor:
            raise ValueError("the row has images but the collate is text-only "
                             "(a tokenizer, not a processor)")
        text, n_prompt, full_ids, ids, labels = _encode(prompt, segments, self.processor, len(images))
        return _Row(text, n_prompt, full_ids, ids, labels, images)

    def _fits(self, lengths: list[int]) -> list[bool]:
        fits = [n <= self.seq_len for n in lengths]
        if not all(fits):
            if self.long_rows == "error":
                raise ValueError(
                    f"a row of {max(lengths)} tokens is longer than seq_len {self.seq_len}")
            if self.long_rows == "drop_batch":
                return [False] * len(fits)
        return fits

    # -- a batch ------------------------------------------------------------

    def __call__(self, rows: Iterable[Any]):
        rows = [self.encode_row(r) for r in rows]
        if not rows:
            return None
        with_images = [bool(r.images) for r in rows]
        if any(with_images) and not all(with_images):
            raise ValueError("a batch mixes rows with and without images; the processor "
                             "cannot batch them (keep image and text-only rows apart)")
        if any(with_images):
            return self._image_batch(rows)
        fits = self._fits([len(r.ids) for r in rows])
        kept = [r for r, ok in zip(rows, fits, strict=True) if ok]
        if not kept:
            return None
        import torch
        cols = pad_examples([(r.ids, r.labels) for r in kept], self.pad_id)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in cols.items()}

    def _load_images(self, rows: list[_Row]):
        from PIL import Image

        out = []
        for row in rows:
            images = []
            for path in row.images:
                with Image.open(path) as img:
                    images.append(img.convert("RGB"))
            out.append(images)
        return out

    def _image_batch(self, rows: list[_Row]):
        import torch

        out = self._process(rows)
        fits = self._fits([len(ids) for ids, _, _ in out[1]])
        kept = [r for r, ok in zip(rows, fits, strict=True) if ok]
        if not kept:
            return None
        if len(kept) < len(rows):
            # The pixel inputs are laid out per model (a batch axis, or
            # patches of every image concatenated); only the processor can
            # lay them out for fewer rows.
            out = self._process(kept)
        encoding, aligned = out
        width = max(len(ids) for ids, _, _ in aligned)
        batch = {}
        per_token = {k: v for k, v in encoding.items()
                     if k not in ("input_ids", "attention_mask", "labels")
                     and hasattr(v, "shape") and tuple(v.shape) == tuple(encoding["input_ids"].shape)}
        cols = pad_examples([(ids, labels) for ids, labels, _ in aligned], self.pad_id)
        for key, value in cols.items():
            batch[key] = torch.tensor(value, dtype=torch.long)
        for key, value in per_token.items():
            col = torch.zeros((len(aligned), width), dtype=value.dtype)
            for i, (ids, _, real) in enumerate(aligned):
                col[i, : len(ids)] = value[i][real][: len(ids)]
            batch[key] = col
        for key, value in encoding.items():
            if key not in batch and key not in ("input_ids", "attention_mask", "labels"):
                batch[key] = value
        return batch

    def _process(self, rows: list[_Row]):
        """The processor's encoding of `rows` and, per row, (ids, labels,
        positions of its real tokens), with the reply's labels carried over
        from the text-only encoding."""
        encoding = self.processor(text=[r.text for r in rows], images=self._load_images(rows),
                                  return_tensors="pt", padding=True, add_special_tokens=False)
        aligned = []
        for i, row in enumerate(rows):
            real = encoding["attention_mask"][i].nonzero().flatten()
            tokens = encoding["input_ids"][i][real].tolist()
            reply = row.full_ids[row.n_prompt:]
            if len(tokens) < len(reply) or (reply and tokens[-len(reply):] != reply):
                raise SegmentError(
                    "the processor's tokens of the reply differ from the tokenizer's; "
                    "the reply's labels cannot be carried over")
            n_prompt = len(tokens) - len(reply)
            n = n_prompt + len(row.ids) - row.n_prompt
            labels = [IGNORE_INDEX] * n_prompt + row.labels[row.n_prompt:]
            aligned.append((tokens[:n], labels, real[:n]))
        return encoding, aligned


# ---------------------------------------------------------------------------
# The LoRA model (`hf_image_text_lora`)
# ---------------------------------------------------------------------------

# LoRA targets by model_type, as the image-text trainer
# (`hf_image_text_train._LORA_REGEX`) has them. SmolVLM (Idefics3): q/v of the
# text decoder. Qwen3.5 (Gated-DeltaNet hybrid): q/v on the full-attention
# layers and the fused q/k/v input projection of the linear-attention layers.
# The vision tower is never a target.
LORA_TARGET_REGEX = {
    "idefics3": r"model\.text_model\.layers\.\d+\.self_attn\.[qv]_proj",
    "smolvlm": r"model\.text_model\.layers\.\d+\.self_attn\.[qv]_proj",
    "qwen3_5": (r"model\.language_model\.layers\.\d+\."
                r"(self_attn\.[qv]_proj|linear_attn\.in_proj_qkv)"),
}

# Modules whose rows `trainable_token_indices` may name. `lm_head` is only
# valid on an untied head (a tied head shares the embedding's rows).
TOKEN_TARGETS = ("embed_tokens", "lm_head")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_lora_regex(regex: str | None, model_type: str, module_names: list[str]) -> str:
    """An explicit regex wins; else the default of the architecture; else
    refuse. A regex that matches no module is refused too: LoRA would train
    nothing."""
    if not regex:
        regex = LORA_TARGET_REGEX.get(model_type)
    if not regex:
        raise ValueError(
            f"no default LoRA target for model_type {model_type!r}; set lora_target_regex")
    pat = re.compile(regex)
    if not any(pat.fullmatch(n) for n in module_names):
        raise ValueError(f"lora_target_regex {regex!r} matches no module")
    return regex


def resolve_token_indices(spec: Any) -> dict[str, list[int]] | None:
    """`{module: [ids] | {"start", "end"}}` as sorted id lists; None when
    unset. Anything malformed is refused."""
    if not spec:
        return None
    if not isinstance(spec, dict):
        raise ValueError(f"trainable_token_indices must be an object, got {spec!r:.80}")
    out: dict[str, list[int]] = {}
    for name, rows in spec.items():
        if name not in TOKEN_TARGETS:
            raise ValueError(f"trainable_token_indices key {name!r} must be one of {TOKEN_TARGETS}")
        if isinstance(rows, dict):
            ids = list(range(int(rows["start"]), int(rows["end"])))
        else:
            ids = sorted({int(i) for i in rows})
        if not ids or ids[0] < 0:
            raise ValueError(f"trainable_token_indices[{name!r}] is empty or negative")
        out[name] = ids
    return out


def check_extended_vocab(model: Any, tokenizer: Any, indices: dict[str, list[int]]) -> None:
    """The base snapshot must already be the extended one: the tokenizer and
    both matrices have the same number of rows, every named row exists, and
    an `lm_head` entry needs an untied head. Nothing is resized here: the new
    rows' initial values belong to whatever built the snapshot, and a silent
    resize would train arbitrary rows."""
    embed = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    rows = embed.shape[0]
    if len(tokenizer) != rows:
        raise ValueError(
            f"tokenizer has {len(tokenizer)} entries but embed_tokens has {rows} rows: "
            "the base snapshot is not the extended one")
    if head.shape[0] != rows:
        raise ValueError(f"lm_head has {head.shape[0]} rows, embed_tokens {rows}")
    for name, ids in indices.items():
        if ids[-1] >= rows:
            raise ValueError(f"trainable_token_indices[{name!r}] names row {ids[-1]} >= {rows}")
    if "lm_head" in indices and head.data_ptr() == embed.data_ptr():
        raise ValueError("trainable_token_indices names lm_head but the head is tied to embed_tokens")


_DTYPES = ("float32", "float16", "bfloat16")


def _auto_model_class():
    try:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText
    except ImportError:  # transformers before AutoModelForImageTextToText
        from transformers import AutoModelForVision2Seq
        return AutoModelForVision2Seq


def _dtype_kwarg() -> str:
    """`dtype` from transformers 4.56 on; `torch_dtype` before."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


def load_image_text_lora(base_model: str, *, base_sha256: str | None = None,
                         dtype: str = "bfloat16", lora_rank: int = 8, lora_alpha: int = 16,
                         lora_dropout: float = 0.0, lora_target_regex: str | None = None,
                         modules_to_save: Iterable[str] = (),
                         trainable_token_indices: Any = None,
                         attn_implementation: str | None = None):
    """A peft LoRA over the `AutoModelForImageTextToText` at `base_model`.

    A local directory is read with `local_files_only`, so nothing is
    downloaded. `base_sha256` pins its `model.safetensors`. Trainable: the
    LoRA matrices on `lora_target_regex` (default: the architecture's
    `LORA_TARGET_REGEX`), plus, when set, whole copies of `modules_to_save`
    (a head) and the rows `trainable_token_indices` names in `embed_tokens`
    and `lm_head` (an extended vocabulary). Everything else is frozen.
    """
    import peft
    import torch

    if dtype not in _DTYPES:
        raise ValueError(f"dtype must be one of {_DTYPES}, got {dtype!r}")
    local = Path(base_model).is_dir()
    if base_sha256:
        weights = Path(base_model) / "model.safetensors"
        if not weights.is_file():
            raise ValueError(
                f"base_sha256 is set but {weights} is not a file; it pins a local "
                "single-file snapshot")
        got = sha256_file(weights)
        if got != base_sha256:
            raise ValueError(f"base weights sha256 {got} != expected {base_sha256}")
    kwargs: dict[str, Any] = {_dtype_kwarg(): getattr(torch, dtype)}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    model = _auto_model_class().from_pretrained(base_model, local_files_only=local, **kwargs)
    names = [n for n, _ in model.named_modules()]
    regex = resolve_lora_regex(lora_target_regex, model.config.model_type, names)
    extra: dict[str, Any] = {}
    indices = resolve_token_indices(trainable_token_indices)
    if indices:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=local)
        check_extended_vocab(model, tokenizer, indices)
        extra["trainable_token_indices"] = indices
    heads = list(modules_to_save or ())
    for head in heads:
        if not any(n == head or n.endswith("." + head) for n in names):
            raise ValueError(f"modules_to_save names {head!r}, which is no module of the model")
    if heads:
        extra["modules_to_save"] = heads
    config = peft.LoraConfig(r=int(lora_rank), lora_alpha=int(lora_alpha),
                             lora_dropout=float(lora_dropout), target_modules=regex,
                             bias="none", **extra)
    return peft.get_peft_model(model, config)
