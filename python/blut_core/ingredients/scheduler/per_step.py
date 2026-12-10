"""A learning-rate schedule that advances once per optimizer step.

The other schedulers here advance once per epoch: the trainer calls
`step(epoch)` before each epoch trains. Language-model fine-tuning schedules by
optimizer step instead (warm up over the first few percent of steps, then
decay), and a run of one or two epochs has no room for an epoch-level warmup.

`PerStepScheduler` is built before the trainer knows how many steps the run
has, so it is built unbound. The trainer calls `bind(total_steps)` once the
data loader exists; that creates the underlying `LambdaLR` and registers a
post-step hook on the optimizer. The schedule then advances exactly when the
optimizer steps, so a step function that accumulates gradients over several
batches, or skips a step, moves it the right number of times.

The schedules match `transformers.get_scheduler` of the same names, step for
step, so a trainer ported from it keeps its learning-rate curve.
"""
from __future__ import annotations

import math

SCHEDULES = ("linear", "cosine", "constant", "constant_with_warmup")


def lr_lambda(schedule: str, warmup: int, total: int):
    """The multiplier of the peak LR at optimizer step `s` (0 before the first)."""
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {', '.join(SCHEDULES)}; got {schedule!r}")

    def warm(s):
        return s / max(1, warmup)

    if schedule == "constant":
        return lambda s: 1.0
    if schedule == "constant_with_warmup":
        return lambda s: warm(s) if s < warmup else 1.0
    if schedule == "linear":
        return lambda s: (warm(s) if s < warmup
                          else max(0.0, (total - s) / max(1, total - warmup)))

    def cosine(s):
        if s < warmup:
            return warm(s)
        progress = (s - warmup) / max(1, total - warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return cosine


class PerStepScheduler:
    """Unbound until `bind`; then a `LambdaLR` stepped by the optimizer."""

    interval = "step"

    def __init__(self, optimizer, schedule: str, warmup_ratio: float,
                 warmup_steps, total_steps):
        if schedule not in SCHEDULES:
            raise ValueError(
                f"schedule must be one of {', '.join(SCHEDULES)}; got {schedule!r}")
        if warmup_steps is not None and warmup_ratio:
            raise ValueError("set warmup_steps or warmup_ratio, not both")
        if not 0.0 <= warmup_ratio <= 1.0:
            raise ValueError(f"warmup_ratio must be within [0, 1]; got {warmup_ratio}")
        if warmup_steps is not None and warmup_steps < 0:
            raise ValueError(f"warmup_steps must not be negative; got {warmup_steps}")
        if total_steps is not None and total_steps < 1:
            raise ValueError(f"total_steps must be at least 1; got {total_steps}")
        self.optimizer = optimizer
        self.schedule = schedule
        self.warmup_ratio = warmup_ratio
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self._inner = None
        self._hook = None

    @property
    def bound(self) -> bool:
        return self._inner is not None

    def bind(self, total_steps: int) -> None:
        """Fix the run length and start the schedule at step 0.

        A `total_steps` given in the config wins over the trainer's count.
        """
        import torch

        if self._inner is not None:
            raise RuntimeError("this scheduler is already bound")
        total = self.total_steps if self.total_steps is not None else int(total_steps)
        if total < 1:
            raise ValueError(f"a per-step schedule needs at least one step; got {total}")
        warmup = (self.warmup_steps if self.warmup_steps is not None
                  else math.ceil(self.warmup_ratio * total))
        self.total_steps, self.warmup_steps = total, warmup
        inner = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda(self.schedule, warmup, total))
        self._inner = inner
        self._hook = self.optimizer.register_step_post_hook(
            lambda _opt, _args, _kwargs: inner.step())

    def _require_bound(self):
        if self._inner is None:
            raise RuntimeError(
                "a per-step scheduler must be bound to the run's step count first "
                "(the trainer calls bind once the data loader exists)")
        return self._inner

    def step(self, epoch=None):
        """Not called by the trainer: the optimizer's hook advances the schedule."""
        raise RuntimeError(
            "a per-step scheduler advances when the optimizer steps; do not step it")

    @property
    def steps_taken(self) -> int:
        return int(self._require_bound().last_epoch)

    def get_last_lr(self):
        return self._require_bound().get_last_lr()

    def state_dict(self):
        # LambdaLR stores a plain function's slot as None: the lambda is
        # rebuilt from the config on resume, never pickled.
        return self._require_bound().state_dict()

    def load_state_dict(self, state):
        self._require_bound().load_state_dict(state)
