#!/usr/bin/env python3
"""HF Trainer runner — BLUT's bundled Python wrapper.

Invoked as:

    python hf_trainer_runner.py <job_spec.json>

The job JSON conforms to the `HfTrainerJob` struct in
`src/backends/hf_trainer/runner.rs`. This script dispatches to
`transformers.Trainer` (task == "sft" / "distill") or
`trl.DPOTrainer` (task == "dpo") and emits one JSON line per
status event on stdout. Stderr is free-form.

Wire schema (matches `runner::StatusLine`):
  {"kind":"step","step":int,"total":int,"loss":float,"lr":float,"vram_mb":int}
  {"kind":"eval","step":int,"eval_loss":float}
  {"kind":"diverged","step":int,"total":int,"metric":str,"value":"nan"|"inf"|"-inf"}
  {"kind":"saved","path":str}
  {"kind":"done","checkpoint_dir":str,"final_loss":float}
  {"kind":"failed","error":str}
  {"kind":"metrics","step":int,"values":{str:float,...}}
  image_text adds optional step fields `grad_norm`, `tokens_per_second`, and
  {"kind":"resumed","step":int,"path":str}.

A `metrics` line carries every finite number one HF log event holds (loss,
grad_norm, epoch, eval_* and the rest), one line per event. The Rust runner
forwards it to the engine as a raw stage step, which `blut results` folds and
`blut logs` skips. Reporting goes over this wire and not through
`blut_sdk.track`: blut_sdk is AGPL and this wrapper ships in an Apache-2.0
crate. `report_to` stays empty.

Auto-managed venv contract: this script only imports packages
listed in `runner::REQUIRED_PKGS`. New dep = bump
`VENV_VERSION` in `venv.rs` so stale envs get rebuilt.
"""

from __future__ import annotations

import json
import math
import numbers
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional


def _is_local_leader() -> bool:
    """True on the one process per node that reports status.

    Under torchrun every rank runs this script and shares the node's stdout,
    which the Rust runner parses as the status stream. Unguarded, N ranks
    interleaved N copies of every step and done line. The leader is LOCAL rank
    0, not global rank 0: each node's runner reads only its own node's stdout,
    and a node with no reporting process would never see a done line and would
    fail its stage.
    """
    return os.environ.get("LOCAL_RANK", "0") == "0"


def _vram_mb() -> int:
    """GPU memory this process holds, in MiB; 0 when it is not on a GPU.

    The measure the lamu trainer reports (`torch.cuda.memory_allocated`). Reads
    torch only if training already imported it, so loading this module never
    pulls in the training stack.
    """
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.memory_allocated() / (1024 * 1024))


class _LogLines:
    """The status lines one HF log event reports. Kept free of transformers so
    the mapping is testable without a training stack."""

    def __init__(self) -> None:
        self.last_loss: Optional[float] = None
        self.total: int = 0

    def lines(self, logs: Optional[Dict[str, Any]], step: int) -> List[Dict[str, Any]]:
        """An evaluation log (one with ``eval_loss``) is an ``eval`` line. Any
        other log is a ``step`` line carrying the latest training loss and,
        from a training log, the learning rate; a log that has neither (the
        end-of-run summary) leaves them null."""
        logs = logs or {}
        for metric in ("loss", "eval_loss"):
            if metric in logs and not math.isfinite(float(logs[metric])):
                # JSON has no NaN. A line naming it reaches the engine's
                # divergence check; `json.dumps` would write a bare NaN, which
                # the runner cannot parse and drops.
                return [{"kind": "diverged", "step": step, "total": self.total,
                         "metric": metric, "value": str(float(logs[metric]))}]
        out: List[Dict[str, Any]] = []
        if "eval_loss" in logs:
            out.append({"kind": "eval", "step": step, "eval_loss": float(logs["eval_loss"])})
            if "loss" not in logs:
                return out
        if "loss" in logs:
            self.last_loss = float(logs["loss"])
        out.append({
            "kind": "step",
            "step": step,
            "total": self.total,
            "loss": self.last_loss,
            "lr": float(logs["learning_rate"]) if "learning_rate" in logs else None,
            "vram_mb": _vram_mb(),
        })
        return out


def metrics_line(logs: Optional[Dict[str, Any]], step: int) -> Optional[Dict[str, Any]]:
    """The ``metrics`` line for one HF log event: its finite numeric values by
    name, or None when it holds none. A value that is not finite is left out
    (JSON has no NaN); a non-finite loss still reaches the engine as the
    ``diverged`` line ``_LogLines`` writes. ``step`` and ``total`` are the
    line's coordinates, never values."""
    values: Dict[str, float] = {}
    for key, value in (logs or {}).items():
        if key in ("step", "total") or isinstance(value, bool):
            continue
        if not isinstance(value, numbers.Real):
            continue
        number = float(value)
        if math.isfinite(number):
            values[str(key)] = number
    if not values:
        return None
    return {"kind": "metrics", "step": step, "values": values}


def emit(line: Dict[str, Any]) -> None:
    """Write one status JSON line to stdout and flush.

    Progress and completion come from the node's leader only. A failure is
    written by whichever rank hit it, since that rank may be the only one that
    knows why the job died.
    """
    if line.get("kind") != "failed" and not _is_local_leader():
        return
    sys.stdout.write(json.dumps(line, default=str) + "\n")
    sys.stdout.flush()


def _bf16_supported() -> bool:
    """Whether this machine can train in bf16.

    Both trainers hard-coded `bf16=True`, which transformers rejects outright
    on a GPU without bf16 (T4, V100) and on CPU. A job spec's `extra` can
    still force either value.
    """
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def _distributed_defaults(spec: Dict[str, Any]) -> Dict[str, Any]:
    """TrainingArguments that a multi-node job needs.

    BLUT hands each node's stage its own output directory, with no shared
    filesystem assumed. transformers saves on global rank 0 only by default,
    which would leave every other node's stage pointing at an empty directory.
    """
    if int(spec.get("nnodes", 1)) > 1:
        return {"save_on_each_node": True}
    return {}


def fail(msg: str) -> None:
    emit({"kind": "failed", "error": msg})
    sys.exit(1)


def load_spec(spec_path: Path) -> Dict[str, Any]:
    if not spec_path.exists():
        fail(f"job spec not found: {spec_path}")
    try:
        return json.loads(spec_path.read_text())
    except json.JSONDecodeError as exc:
        fail(f"parse job spec: {exc}")
        return {}  # unreachable


def run_sft(spec: Dict[str, Any]) -> None:
    """SFT via `transformers.Trainer`."""
    from datasets import load_dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    base_model = spec["base_model"]
    train_path = spec["train_dataset_path"]
    eval_path = spec.get("eval_dataset_path")
    output_dir = spec["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: Dict[str, Any] = {}
    peft = spec.get("peft")
    if peft and peft.get("method") == "qlora":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype="bfloat16",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)

    if peft and peft.get("method") in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if peft["method"] == "qlora":
            model = prepare_model_for_kbit_training(model)
        lc = LoraConfig(
            r=int(peft["rank"]),
            lora_alpha=int(peft["alpha"]),
            target_modules="all-linear",
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lc)

    def fmt(example: Dict[str, Any]) -> Dict[str, Any]:
        # Accept HF chat-template-style {"messages": [...]} or
        # plain {"text": "..."}.
        if "messages" in example:
            chat = tokenizer.apply_chat_template(
                example["messages"], tokenize=False, add_generation_prompt=False
            )
            return {"text": chat}
        return {"text": example.get("text", "")}

    def tok(example: Dict[str, Any]) -> Dict[str, Any]:
        out = tokenizer(
            example["text"],
            truncation=True,
            max_length=int(spec["seq_len"]),
            padding=False,
        )
        out["labels"] = out["input_ids"].copy()
        return out

    train_ds = load_dataset("json", data_files=str(train_path), split="train")
    train_ds = train_ds.map(fmt).map(tok, remove_columns=train_ds.column_names)
    eval_ds = None
    if eval_path:
        eval_ds = load_dataset("json", data_files=str(eval_path), split="train")
        eval_ds = eval_ds.map(fmt).map(tok, remove_columns=eval_ds.column_names)

    ta_kwargs: Dict[str, Any] = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=int(spec["batch_size"]),
        gradient_accumulation_steps=int(spec["grad_accum"]),
        num_train_epochs=int(spec["epochs"]),
        learning_rate=float(spec["lr"]),
        seed=int(spec["seed"]),
        logging_steps=10,
        save_strategy="epoch",
        report_to=[],
        bf16=_bf16_supported(),
        **_distributed_defaults(spec),
    )
    ta_kwargs.update(spec.get("extra") or {})
    if eval_ds is not None:
        ta_kwargs.setdefault("eval_strategy", "epoch")

    targs = TrainingArguments(**ta_kwargs)

    class Emitter(TrainerCallback):
        def __init__(self) -> None:
            self.log_lines = _LogLines()

        def on_train_begin(self, args, state, control, **kwargs):
            self.log_lines.total = int(state.max_steps or 0)

        def on_log(self, args, state, control, logs=None, **kwargs):
            step = int(state.global_step or 0)
            metrics = metrics_line(logs, step)
            if metrics is not None:
                emit(metrics)
            for line in self.log_lines.lines(logs, step):
                emit(line)

        def on_save(self, args, state, control, **kwargs):
            emit(
                {
                    "kind": "saved",
                    "path": str(Path(args.output_dir) / f"checkpoint-{state.global_step}"),
                }
            )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        callbacks=[Emitter()],
    )
    train_out = trainer.train()
    trainer.save_model(str(output_dir))
    # `training_loss` is None when no train step ran (cache hit /
    # zero-epoch sanity run). Don't choke on that — emit a Done
    # line with final_loss=None and let the recipe decide.
    final_loss = (
        float(train_out.training_loss)
        if train_out.training_loss is not None
        else None
    )
    emit(
        {
            "kind": "done",
            "checkpoint_dir": str(output_dir),
            "final_loss": final_loss,
        }
    )


def run_dpo(spec: Dict[str, Any]) -> None:
    """DPO via `trl.DPOTrainer`."""
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import DPOConfig, DPOTrainer

    dpo = spec.get("dpo") or {}
    base_model = spec["base_model"]
    prefs_path = dpo.get("preferences_path") or spec["train_dataset_path"]
    output_dir = spec["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model)

    train_ds = load_dataset("json", data_files=str(prefs_path), split="train")
    # Expected schema: {"prompt": str, "chosen": str, "rejected": str}.

    cfg = DPOConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=int(spec["batch_size"]),
        gradient_accumulation_steps=int(spec["grad_accum"]),
        num_train_epochs=int(spec["epochs"]),
        learning_rate=float(spec["lr"]),
        seed=int(spec["seed"]),
        beta=float(dpo.get("beta", 0.1)),
        logging_steps=10,
        save_strategy="epoch",
        report_to=[],
        bf16=_bf16_supported(),
        **_distributed_defaults(spec),
    )

    # DPO progress fan-out — same Step/Eval/Saved schema as SFT so the
    # Rust runner can consume both paths identically.
    class DpoEmitter(TrainerCallback):
        def __init__(self) -> None:
            self.log_lines = _LogLines()

        def on_train_begin(self, args, state, control, **kwargs):
            self.log_lines.total = int(state.max_steps or 0)

        def on_log(self, args, state, control, logs=None, **kwargs):
            step = int(state.global_step or 0)
            metrics = metrics_line(logs, step)
            if metrics is not None:
                emit(metrics)
            for line in self.log_lines.lines(logs, step):
                emit(line)

        def on_save(self, args, state, control, **kwargs):
            emit(
                {
                    "kind": "saved",
                    "path": str(
                        Path(args.output_dir) / f"checkpoint-{state.global_step}"
                    ),
                }
            )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=cfg,
        train_dataset=train_ds,
        tokenizer=tokenizer,
        callbacks=[DpoEmitter()],
    )
    out = trainer.train()
    trainer.save_model(str(output_dir))
    final_loss = (
        float(out.training_loss) if out.training_loss is not None else None
    )
    emit(
        {
            "kind": "done",
            "checkpoint_dir": str(output_dir),
            "final_loss": final_loss,
        }
    )


def main() -> int:
    if len(sys.argv) != 2:
        fail("usage: hf_trainer_runner.py <job_spec.json>")
    spec = load_spec(Path(sys.argv[1]))
    task = spec.get("task", "sft")
    arch = spec.get("arch") or "causal_lm"

    try:
        if arch not in ("causal_lm", "image_text"):
            fail(f"unknown arch: {arch}")
        if arch == "image_text":
            # Own module, own venv profile (transformers 5.x). The causal_lm
            # paths below are untouched.
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import hf_image_text_train

            if task == "sft":
                hf_image_text_train.run(spec, emit)
            elif task == "merge":
                hf_image_text_train.run_merge(spec, emit)
            else:
                fail(f"task {task!r} is not supported for arch image_text")
        elif task in ("sft", "distill"):
            run_sft(spec)
        elif task == "dpo":
            run_dpo(spec)
        else:
            fail(f"unknown task: {task}")
    except Exception as exc:
        emit({"kind": "failed", "error": f"{type(exc).__name__}: {exc}"})
        sys.stderr.write(traceback.format_exc())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
