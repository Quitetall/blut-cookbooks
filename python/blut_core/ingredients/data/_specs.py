"""Generic data ingredient specs.

Provides dataset loaders for common formats: HuggingFace datasets and
CSV/JSONL files, and `image_text_chat`, the collate that turns chat rows into
an image-text model's batch. Domain cookbooks override with their own data
loaders (e.g. LamQuant's LMA loader).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from blut_core.registry import register_ingredient
from blut_core.spec import IngredientSpec


# ---- HuggingFace dataset ------------------------------------------------
@dataclass(frozen=True)
class HfDataConfig:
    path: str                       # HF dataset name or local path
    split: str = "train"
    subset: Optional[str] = None    # dataset config/subset name
    streaming: bool = False
    max_samples: Optional[int] = None
    text_field: str = "text"
    label_field: Optional[str] = None


def _build_hf_data(cfg: HfDataConfig):
    """Return a ``datasets.Dataset`` or ``datasets.IterableDataset``."""
    from datasets import load_dataset
    ds = load_dataset(
        cfg.path,
        name=cfg.subset,
        split=cfg.split,
        streaming=cfg.streaming,
    )
    if cfg.max_samples is not None:
        ds = ds.select(range(min(cfg.max_samples, len(ds))))
    return ds


@register_ingredient
def _hf_data():
    return IngredientSpec(
        name="huggingface", kind="data", config_cls=HfDataConfig,
        cache_relevant=True,
        build=_build_hf_data,
        requires=("pkg:datasets",),
    )


# ---- CSV / JSONL file ---------------------------------------------------
@dataclass(frozen=True)
class CsvJsonlConfig:
    path: str
    format: str = "auto"            # "csv", "json", "jsonl", or "auto"
    text_field: str = "text"
    label_field: Optional[str] = None
    max_samples: Optional[int] = None
    split: str = "train"


def _build_csv_jsonl(cfg: CsvJsonlConfig):
    """Return a ``datasets.Dataset`` from a local CSV/JSONL file."""
    from datasets import load_dataset
    fmt = cfg.format
    if fmt == "auto":
        if cfg.path.endswith(".csv"):
            fmt = "csv"
        elif cfg.path.endswith(".jsonl") or cfg.path.endswith(".json"):
            fmt = "json"
        else:
            fmt = "json"  # default
    ds = load_dataset(fmt, data_files=cfg.path, split=cfg.split)
    if cfg.max_samples is not None:
        ds = ds.select(range(min(cfg.max_samples, len(ds))))
    return ds


@register_ingredient
def _csv_jsonl_data():
    return IngredientSpec(
        name="csv_jsonl", kind="data", config_cls=CsvJsonlConfig,
        cache_relevant=True,
        build=_build_csv_jsonl,
        requires=("pkg:datasets",),
    )


# ---- Image-text chat collate (see blut_core.image_text) -------------------
@dataclass(frozen=True)
class ImageTextChatConfig:
    processor: str                  # processor snapshot (the base model's directory) or hub id
    seq_len: int = 2048             # longer rows (after image expansion) follow long_rows
    prompt_field: str = "prompt"
    completion_field: str = "completion"
    segments_field: str = "segments"   # [{"text", "loss"}]: loss only on loss:true spans
    images_field: str = "images"       # optional list of image paths per row
    image_root: Optional[str] = None   # base of relative image paths
    long_rows: str = "drop_row"        # "drop_row", "drop_batch" or "error"
    text_only: bool = False            # load the tokenizer alone: no image stack, no image rows

    def __post_init__(self):
        from blut_core.image_text import LONG_ROW_POLICIES
        if not isinstance(self.seq_len, int) or self.seq_len < 2:
            raise ValueError(f"seq_len must be an integer of at least 2, got {self.seq_len!r}")
        if self.long_rows not in LONG_ROW_POLICIES:
            raise ValueError(
                f"long_rows must be one of {LONG_ROW_POLICIES}, got {self.long_rows!r}")


def _build_image_text_chat(cfg: ImageTextChatConfig):
    """Return the collate (`blut_core.image_text.ImageTextChat`): rows in,
    `input_ids`/`attention_mask`/`labels` (and pixel inputs) out, the loss
    only on the reply's `loss: true` spans."""
    from pathlib import Path

    from transformers import AutoProcessor, AutoTokenizer

    from blut_core.image_text import ImageTextChat
    # The tokenizer alone needs no image processor (and so no PIL or
    # torchvision); it carries the chat template of a text-only run.
    loader = AutoTokenizer if cfg.text_only else AutoProcessor
    processor = loader.from_pretrained(
        cfg.processor, local_files_only=Path(cfg.processor).is_dir())
    return ImageTextChat(
        processor, cfg.seq_len, prompt_field=cfg.prompt_field,
        completion_field=cfg.completion_field, segments_field=cfg.segments_field,
        images_field=cfg.images_field, image_root=cfg.image_root, long_rows=cfg.long_rows)


@register_ingredient
def _image_text_chat_data():
    return IngredientSpec(
        name="image_text_chat", kind="data", config_cls=ImageTextChatConfig,
        cache_relevant=True,
        build=_build_image_text_chat,
        requires=("pkg:transformers",),
    )
