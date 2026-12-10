"""Generic checkpoint ingredient specs.

Provides atomic save, durable resume, and best-K checkpoint management.
These are extracted from LamQuant's checkpoint ingredients — they have zero
domain knowledge and work for any ML training task.

Also the exporters `train_model`'s `export` names (`save_adapter`,
`merge_lora`, `python`): see the section at the end.
"""
from __future__ import annotations

import atexit
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from blut_core.registry import register_ingredient
from blut_core.spec import IngredientSpec


# ---- atomic_save --------------------------------------------------------
_SAVE_EXECUTOR: Optional[ThreadPoolExecutor] = None
_SAVE_LOCK = threading.Lock()


def _ensure_save_executor() -> ThreadPoolExecutor:
    global _SAVE_EXECUTOR
    with _SAVE_LOCK:
        if _SAVE_EXECUTOR is None:
            _SAVE_EXECUTOR = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="ckpt-atomic")
            atexit.register(_SAVE_EXECUTOR.shutdown, wait=True)
    return _SAVE_EXECUTOR


def _state_dict_to_cpu(sd):
    out = {}
    for k, v in sd.items():
        out[k] = v.detach().to("cpu", copy=True) if hasattr(v, "detach") else v
    return out


def _atomic_torch_save(payload: dict, path: str) -> None:
    """torch.save to a temp file in the same dir, then atomic rename."""
    import torch
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _async_save(payload: dict, path: str):
    return _ensure_save_executor().submit(_atomic_torch_save, payload, path)


@dataclass(frozen=True)
class AtomicSaveConfig:
    async_: bool = False
    state_dict_to_cpu: bool = False


def _build_atomic_save(cfg: AtomicSaveConfig):
    """Return ``save(payload: dict, path: str) -> None``."""
    def save(payload: dict, path: str) -> None:
        if cfg.state_dict_to_cpu and isinstance(payload, dict) \
                and "state_dict" in payload:
            payload = dict(payload)
            payload["state_dict"] = _state_dict_to_cpu(payload["state_dict"])
        if cfg.async_:
            _async_save(payload, path)
        else:
            _atomic_torch_save(payload, path)
    return save


@register_ingredient
def _atomic_save_spec():
    return IngredientSpec(
        name="atomic_save", kind="checkpoint", config_cls=AtomicSaveConfig,
        cache_relevant=False,
        build=_build_atomic_save,
    )


# ---- durable_resume -----------------------------------------------------
@dataclass(frozen=True)
class DurableResumeConfig:
    pass


def _build_durable_resume(cfg: DurableResumeConfig, *, resume_dir,
                          run_id="", resume_key=""):
    """Return a DurableResume or None when resume_dir is falsy."""
    # Import from the blut engine's durable_resume module if available,
    # otherwise provide a minimal implementation.
    try:
        from blut.durable_resume import DurableResume
        return DurableResume(resume_dir, run_id, resume_key) if resume_dir else None
    except ImportError:
        # Minimal fallback: just return the resume_dir path for the trainer to handle
        return resume_dir if resume_dir else None


@register_ingredient
def _durable_resume_spec():
    return IngredientSpec(
        name="durable_resume", kind="checkpoint",
        config_cls=DurableResumeConfig,
        cache_relevant=False,
        build=_build_durable_resume,
    )


# ---- best_k (keep top-K checkpoints by metric) -------------------------
@dataclass(frozen=True)
class BestKConfig:
    k: int = 3
    metric: str = "val_loss"
    mode: str = "min"           # "min" or "max"


def _build_best_k(cfg: BestKConfig):
    """Return a BestKTracker that keeps top-K checkpoints by metric."""
    import heapq

    class BestKTracker:
        def __init__(self, k, metric, mode):
            self.k = k
            self.metric = metric
            self.mode = mode
            self.heap = []  # min-heap of (score, path)
            self._sign = 1 if mode == "min" else -1

        def update(self, metrics: dict, save_fn, payload: dict, path: str):
            score = metrics.get(self.metric)
            if score is None:
                return
            # Save if we have room or if this is better than the worst
            if len(self.heap) < self.k:
                save_fn(payload, path)
                heapq.heappush(self.heap, (self._sign * score, path))
            elif self._sign * score < self.heap[0][0]:
                # Better than the worst — evict worst, save this
                _, old_path = heapq.heappushpop(
                    self.heap, (self._sign * score, path))
                if os.path.exists(old_path):
                    os.remove(old_path)
                save_fn(payload, path)

        def best_path(self):
            if not self.heap:
                return None
            return max(self.heap, key=lambda x: x[0])[1]

    return BestKTracker(cfg.k, cfg.metric, cfg.mode)


@register_ingredient
def _best_k_spec():
    return IngredientSpec(
        name="best_k", kind="checkpoint", config_cls=BestKConfig,
        cache_relevant=False,
        build=_build_best_k,
    )


# ---- exporters ------------------------------------------------------------
#
# What `train_model`'s `export` names: after training, rank 0 calls the built
# exporter once as `export(model, export_dir, summary)`. `model` is the trained
# model, unwrapped from DDP; `export_dir` is `<output_dir>/export`, created
# empty; `summary` is a plain dict (`step`, `optimizer_steps`, `micro_step`,
# `epochs`, `final_loss`, `trainable_only`). The exporter writes files into
# `export_dir` and nothing else; the stage hashes the whole output directory.
# An exception fails the run. Only these checkpoint-kind names are exporters.
EXPORTERS = frozenset({"save_adapter", "merge_lora", "python"})


def _require(model, attr: str, exporter: str, what: str):
    if not callable(getattr(model, attr, None)):
        raise TypeError(
            f"export {exporter} needs {what}; {type(model).__name__} has no {attr}()")


@dataclass(frozen=True)
class SaveAdapterConfig:
    safe_serialization: bool = True


def _build_save_adapter(cfg: SaveAdapterConfig):
    """Return an exporter that writes a peft model's adapter
    (`adapter_config.json` and the adapter weights) with `save_pretrained`."""
    def export(model, export_dir, summary):
        if getattr(model, "peft_config", None) is None:
            raise TypeError(
                f"export save_adapter needs a peft model; {type(model).__name__} has "
                "no adapter (peft_config)")
        _require(model, "save_pretrained", "save_adapter", "a peft model")
        model.save_pretrained(str(export_dir), safe_serialization=cfg.safe_serialization)
    return export


@register_ingredient
def _save_adapter_spec():
    return IngredientSpec(
        name="save_adapter", kind="checkpoint", config_cls=SaveAdapterConfig,
        build=_build_save_adapter,
    )


@dataclass(frozen=True)
class MergeLoraConfig:
    # peft checks the merged weights for NaN and refuses to write them.
    safe_merge: bool = True
    safe_serialization: bool = True


def _build_merge_lora(cfg: MergeLoraConfig):
    """Return an exporter that merges a peft LoRA into its base
    (`merge_and_unload`) and writes the merged model with `save_pretrained`:
    a standalone model that loads without peft. The merge changes the trained
    model in place, which is why the trainer exports last."""
    def export(model, export_dir, summary):
        _require(model, "merge_and_unload", "merge_lora", "a peft LoRA model")
        merged = model.merge_and_unload(safe_merge=cfg.safe_merge)
        _require(merged, "save_pretrained", "merge_lora", "a merged model that saves itself")
        merged.save_pretrained(str(export_dir), safe_serialization=cfg.safe_serialization)
    return export


@register_ingredient
def _merge_lora_spec():
    return IngredientSpec(
        name="merge_lora", kind="checkpoint", config_cls=MergeLoraConfig,
        build=_build_merge_lora,
    )


def _build_python_export(cfg):
    from blut_core.custom import build_from_target
    return build_from_target(cfg.target, cfg.kwargs, "export")


@register_ingredient
def _python_export_spec():
    from blut_core.custom import PythonTargetConfig
    return IngredientSpec(
        name="python", kind="checkpoint", config_cls=PythonTargetConfig,
        build=_build_python_export,
    )
