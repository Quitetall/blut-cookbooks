"""Where the model is inside a checkpoint directory.

Three layouts reach the evaluators:

- ``hf``: ``<ckpt>/hf`` holds a HuggingFace model. The generic trainer saves
  one there, beside its bare ``model.pt``;
- ``root``: ``<ckpt>/config.json``. The HF backend's trainers
  (``hf_sft_train``, ``hf_dpo_train``, ``sft_train``) call
  ``trainer.save_model(<ckpt>)``, which writes a full model at the root;
- ``adapter``: ``<ckpt>/adapter_config.json``. The same trainers with LoRA
  save only the adapter; its config names the base model, which peft loads
  first.

The evaluator looked for ``hf/`` alone, so it refused every checkpoint the HF
backend wrote: ``eval_loss`` and ``evaluate_held_out`` could not measure an
``hf_sft_train`` model.

Importing this module needs neither torch nor transformers; only
:func:`load_causal_lm` does.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

HF = "hf"
ROOT = "root"
ADAPTER = "adapter"

TOKENIZER_FILES = (
    "added_tokens.json",
    "merges.txt",
    "special_tokens_map.json",
    "spiece.model",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
)
"""The files a HuggingFace tokenizer is saved as; the digest covers these."""


@dataclass(frozen=True)
class CheckpointLayout:
    """A checkpoint's layout and where its parts are."""

    kind: str
    """``hf``, ``root`` or ``adapter``."""
    model_dir: Path
    """The directory ``from_pretrained`` loads: the model, or the adapter."""
    base_model: Optional[str] = None
    """For an adapter: the model it adapts, a hub id or a path."""

    @property
    def tokenizer_source(self) -> str:
        """Where the tokenizer is: the model directory when it holds one, else
        the base model an adapter names."""
        if has_tokenizer(self.model_dir) or self.base_model is None:
            return str(self.model_dir)
        return self.base_model


def has_tokenizer(directory: Path) -> bool:
    return any((Path(directory) / name).is_file() for name in TOKENIZER_FILES)


def detect(checkpoint: Path) -> CheckpointLayout:
    """The layout of `checkpoint`, tried in order ``hf``, ``root``, ``adapter``.

    Raises FileNotFoundError naming all three when none matches.
    """
    checkpoint = Path(checkpoint)
    hf_dir = checkpoint / "hf"
    if hf_dir.is_dir():
        return CheckpointLayout(HF, hf_dir)
    if (checkpoint / "config.json").is_file():
        return CheckpointLayout(ROOT, checkpoint)
    adapter_config = checkpoint / "adapter_config.json"
    if adapter_config.is_file():
        with open(adapter_config) as f:
            config = json.load(f)
        base = config.get("base_model_name_or_path")
        if not base:
            raise ValueError(
                f"{adapter_config} names no base_model_name_or_path; "
                "an adapter cannot be loaded without the model it adapts")
        return CheckpointLayout(ADAPTER, checkpoint, base_model=str(base))
    raise FileNotFoundError(
        f"no evaluable model in {checkpoint}: expected {hf_dir} (a HuggingFace "
        "model), config.json (a model saved at the root) or adapter_config.json "
        "(a peft adapter)")


def load_causal_lm(layout: CheckpointLayout):
    """The model of `layout`. An adapter is loaded onto its base and merged, so
    the evaluator scores the same weights a merged checkpoint would hold."""
    from transformers import AutoModelForCausalLM

    if layout.kind != ADAPTER:
        return AutoModelForCausalLM.from_pretrained(str(layout.model_dir))
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(layout.base_model)
    return PeftModel.from_pretrained(base, str(layout.model_dir)).merge_and_unload()


def lm_eval_model_args(layout: CheckpointLayout) -> dict:
    """lm-eval's ``hf`` model arguments for `layout`: ``pretrained`` (and
    ``peft`` for an adapter, which lm-eval loads onto ``pretrained``), and
    ``tokenizer`` where the tokenizer is not beside the weights."""
    if layout.kind == ADAPTER:
        args = {"pretrained": layout.base_model, "peft": str(layout.model_dir)}
    else:
        args = {"pretrained": str(layout.model_dir)}
    if layout.tokenizer_source != args["pretrained"]:
        args["tokenizer"] = layout.tokenizer_source
    return args


def tokenizer_sha256(source) -> Optional[str]:
    """SHA-256 over the tokenizer files in directory `source`, or None when
    `source` is not a local directory or holds none.

    Each present file of :data:`TOKENIZER_FILES` contributes, in name order,
    its name, a NUL, its byte length as 8 little-endian bytes, and its bytes.
    """
    directory = Path(str(source))
    if not directory.is_dir():
        return None
    digest = hashlib.sha256()
    found = False
    for name in TOKENIZER_FILES:
        path = directory / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        digest.update(name.encode("utf-8") + b"\0" + len(data).to_bytes(8, "little"))
        digest.update(data)
        found = True
    return digest.hexdigest() if found else None


def tokenizer_comparability(source) -> dict:
    """The comparability entry for a tokenizer: ``tokenizer.sha256`` from its
    files, or ``tokenizer.source`` (a hub id) when there are none locally."""
    sha = tokenizer_sha256(source)
    if sha is not None:
        return {"tokenizer.sha256": sha}
    return {"tokenizer.source": str(source)}
