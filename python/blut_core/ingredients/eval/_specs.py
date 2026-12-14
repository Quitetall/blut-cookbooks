"""Generic evaluation ingredient specs.

Provides common evaluation metrics: loss-based eval, accuracy and perplexity.
Domain cookbooks override with domain-specific evaluation (e.g. LamQuant's
joint codec eval with Pearson-R, PRD, spectral metrics).

Each ingredient returns its legacy flat metrics, as before. When the evaluator
passes an :class:`ItemSink` as ``items=``, it also reports what it measured
item by item, and the evaluator writes those as ``items.jsonl`` and the
report's scorecard block (``blut_core.eval_items``):

- ``accuracy``: per-row correctness. One label per row gives a 0/1 score per
  row (``mean``); token labels give each row the fraction of its tokens
  predicted, weighted by their count (``weighted_mean``);
- ``perplexity``: each row's mean token NLL, weighted by the tokens it
  predicts, as metric ``nll`` (``weighted_mean``). ``perplexity`` itself is
  ``exp(mean NLL)``, not a mean of anything, so it is ``opaque``, with no
  item scores;
- ``loss_eval``: its ``loss`` averages per-batch means, which is not a mean
  of item scores either, so it is ``opaque``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from blut_core import eval_items
from blut_core.registry import register_ingredient
from blut_core.spec import IngredientSpec


# ---- Item sink ------------------------------------------------------------
class ItemSink:
    """Collects an eval ingredient's per-item scores.

    An ingredient reports scores by EXAMPLE index: the position of the example
    in the order the dataloader yields them (the evaluator never shuffles).
    The sink maps examples to dataset rows, which are the items:

    - without `token_rows`, example ``i`` is row ``i``;
    - with `token_rows` (causal-LM rows packed into blocks), token ``j`` of
      example ``i`` belongs to row ``token_rows[i][j]``, and a row's score is
      the mean over its tokens, weighted by their count.

    `n_rows` is the number of dataset rows. Sums run in float64.
    """

    def __init__(self, n_rows: int, token_rows: Optional[Sequence[Sequence[int]]] = None):
        self.n_rows = int(n_rows)
        self.token_rows = token_rows
        self._sums: dict = {}
        self._counts: dict = {}
        self._kinds: dict = {}
        self._labels: dict = {}
        self._opaque: dict = {}
        self._derived: dict = {}

    # -- reporting ----------------------------------------------------------
    def _declare(self, metric: str, aggregate: str, higher_is_better, unit):
        import torch

        known = self._kinds.get(metric)
        if known is not None and known != aggregate:
            raise ValueError(f"{metric} is reported both as {known} and as {aggregate}")
        if known is None:
            if metric in self._opaque or metric in self._derived:
                raise ValueError(f"{metric} is already reported as opaque")
            self._kinds[metric] = aggregate
            self._labels[metric] = (higher_is_better, unit)
            self._sums[metric] = torch.zeros(self.n_rows, dtype=torch.float64)
            self._counts[metric] = torch.zeros(self.n_rows, dtype=torch.int64)

    def add_rows(self, metric: str, start: int, values, mask=None, *,
                 higher_is_better: Optional[bool] = None, unit: Optional[str] = None):
        """One score per example, for examples ``start .. start + len(values)``;
        `mask` (bool, same length) leaves an example out. Each example is a row,
        so this needs rows that were not packed."""
        import torch

        if self.token_rows is not None:
            raise ValueError(f"{metric}: packed examples are not rows; report tokens")
        self._declare(metric, eval_items.MEAN, higher_is_better, unit)
        values = torch.as_tensor(values).detach().reshape(-1).to("cpu", torch.float64)
        rows = torch.arange(start, start + values.numel())
        if mask is not None:
            keep = torch.as_tensor(mask).detach().reshape(-1).to("cpu", torch.bool)
            rows, values = rows[keep], values[keep]
        self._check_rows(metric, rows)
        if bool((self._counts[metric][rows] > 0).any()):
            raise ValueError(f"{metric}: a row was scored twice")
        self._sums[metric].index_add_(0, rows, values)
        self._counts[metric].index_add_(0, rows, torch.ones_like(rows))

    def add_tokens(self, metric: str, start: int, values, mask, *, shift: int = 0,
                   higher_is_better: Optional[bool] = None, unit: Optional[str] = None):
        """Per-position scores ``values[b, j]`` of examples ``start + b``,
        where `mask` is True. Position ``j`` scores token ``j + shift`` of its
        example (``shift=1`` for next-token predictions). A row's item score is
        the mean of its tokens' scores, and its weight their count."""
        import torch

        self._declare(metric, eval_items.WEIGHTED_MEAN, higher_is_better, unit)
        values = torch.as_tensor(values).detach().to("cpu", torch.float64)
        mask = torch.as_tensor(mask).detach().to("cpu", torch.bool)
        if values.dim() != 2 or values.shape != mask.shape:
            raise ValueError(f"{metric}: values {tuple(values.shape)} and mask "
                             f"{tuple(mask.shape)} must be the same (batch, position) shape")
        batch, width = values.shape
        if self.token_rows is None:
            rows = torch.arange(start, start + batch).unsqueeze(1).expand(batch, width)
        else:
            if start + batch > len(self.token_rows):
                raise ValueError(f"{metric}: example {start + batch - 1} is past the "
                                 f"{len(self.token_rows)} examples")
            rows = torch.full((batch, width), -1, dtype=torch.int64)
            for b in range(batch):
                owners = self.token_rows[start + b][shift:shift + width]
                rows[b, :len(owners)] = torch.as_tensor(owners, dtype=torch.int64)
        rows = rows[mask]
        self._check_rows(metric, rows)
        self._sums[metric].index_add_(0, rows, values[mask])
        self._counts[metric].index_add_(0, rows, torch.ones_like(rows))

    def _check_rows(self, metric, rows):
        if rows.numel() and (int(rows.min()) < 0 or int(rows.max()) >= self.n_rows):
            raise ValueError(f"{metric}: a score falls outside the {self.n_rows} rows")

    def add_opaque(self, metric: str, value: float, n: int, *,
                   higher_is_better: Optional[bool] = None, unit: Optional[str] = None):
        """A metric that is not a mean of item scores; it gets no item column."""
        if metric in self._kinds or metric in self._derived:
            raise ValueError(f"{metric} is already reported")
        self._opaque[metric] = (float(value), int(n), higher_is_better, unit)

    def derive(self, metric: str, source: str, fn: Callable[[float], float], *,
               higher_is_better: Optional[bool] = None, unit: Optional[str] = None):
        """An opaque metric computed from `source`'s value, such as perplexity
        from mean NLL. It takes `source`'s ``n``."""
        if metric in self._kinds or metric in self._opaque:
            raise ValueError(f"{metric} is already reported")
        self._derived[metric] = (source, fn, higher_is_better, unit)

    # -- reading ------------------------------------------------------------
    @property
    def empty(self) -> bool:
        return not (self._kinds or self._opaque or self._derived)

    @property
    def item_metrics(self) -> list:
        return sorted(self._kinds)

    def items(self, ids: Sequence[str]) -> list:
        """One :class:`eval_items.Item` per row that any metric scored. `ids`
        is each row's id. Rows nothing scored (for example the tail a packer
        dropped) are not items."""
        if len(ids) != self.n_rows:
            raise ValueError(f"{len(ids)} ids for {self.n_rows} rows")
        weight = None
        for metric, kind in sorted(self._kinds.items()):
            if kind != eval_items.WEIGHTED_MEAN:
                continue
            counts = self._counts[metric]
            if weight is None:
                weight = counts
            elif not bool((weight == counts).all()):
                raise ValueError(
                    f"{metric} weights its rows differently from another weighted "
                    "metric; an item has one weight")
        out = []
        for row in range(self.n_rows):
            scores = {}
            for metric in self._kinds:
                count = int(self._counts[metric][row])
                scores[metric] = float(self._sums[metric][row]) / count if count else None
            if all(v is None for v in scores.values()):
                continue
            out.append(eval_items.Item(
                id=ids[row], scores=scores,
                weight=float(weight[row]) if weight is not None else None))
        return out

    def metrics(self, items: Sequence) -> dict:
        """The block's metrics: each item metric computed from `items` (sorted,
        as written), then the opaque ones."""
        block = {}
        for metric, kind in self._kinds.items():
            hib, unit = self._labels[metric]
            block[metric] = eval_items.from_items(
                metric, items, kind, higher_is_better=hib, unit=unit)
        for metric, (value, n, hib, unit) in self._opaque.items():
            block[metric] = eval_items.opaque(value, n, higher_is_better=hib, unit=unit)
        for metric, (source, fn, hib, unit) in self._derived.items():
            base = block.get(source)
            if base is None:
                raise ValueError(f"{metric} derives from {source}, which nothing reported")
            if base.get("status") == "measured":
                try:
                    value = fn(base["value"])
                except OverflowError:
                    value = math.inf
                block[metric] = eval_items.opaque(value, base["n"], higher_is_better=hib, unit=unit)
            else:
                block[metric] = {"status": base["status"], "n": base["n"],
                                 "aggregate": eval_items.OPAQUE}
                if hib is not None:
                    block[metric]["higher_is_better"] = hib
        return block


# ---- Loss eval ----------------------------------------------------------
def _to_device(batch, device):
    """Move a tensor, or the tensors in a dict batch, to `device`."""
    if isinstance(batch, dict):
        return {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    return batch.to(device) if hasattr(batch, "to") else batch


def _batch_len(batch) -> int:
    """How many examples `batch` holds: the leading size of its first tensor."""
    if isinstance(batch, dict):
        for value in batch.values():
            if hasattr(value, "shape") and len(value.shape):
                return int(value.shape[0])
        return 0
    if isinstance(batch, (list, tuple)):
        if batch and hasattr(batch[0], "shape") and len(batch[0].shape):
            return int(batch[0].shape[0])
        return len(batch)
    return int(batch.shape[0]) if hasattr(batch, "shape") and len(batch.shape) else 0


@dataclass(frozen=True)
class LossEvalConfig:
    reduction: str = "mean"


def _build_loss_eval(cfg: LossEvalConfig):
    """Return an evaluator that computes loss on a dataset."""
    import torch

    from blut_core.ingredients.step._specs import _forward

    def evaluate(model, dataloader, device="cpu", loss_fn=None, items=None, **kwargs):
        """Mean per-batch loss.

        Scores with `loss_fn` — the evaluator passes the loss training used.
        Without one, a model that computes its own loss (a HuggingFace model
        given `labels`) is scored by that. `loss_fn` used to be a required
        positional argument the evaluator never supplied, so this ingredient
        had never run.

        The value is a mean of batch means, not of item scores, so it reaches
        the scorecard as an opaque ``loss``.
        """
        model.eval()
        total = None
        n_batches = 0
        n_examples = 0
        with torch.no_grad():
            for batch in dataloader:
                n_examples += _batch_len(batch)
                batch = _to_device(batch, device)
                output = _forward(model, batch)
                if loss_fn is not None:
                    loss = loss_fn(output, batch)
                elif getattr(output, "loss", None) is not None:
                    loss = output.loss
                else:
                    raise ValueError(
                        "loss_eval needs a loss: pass the training loss "
                        "ingredient, or use a model that returns its own")
                loss = loss.detach()
                total = loss if total is None else total + loss
                n_batches += 1
        if n_batches == 0:
            raise ValueError("loss_eval: the dataset yielded no batches")
        value = total.item() / n_batches
        if items is not None:
            items.add_opaque("loss", value, n_examples, higher_is_better=False)
        return {"loss": value}

    return evaluate


@register_ingredient
def _loss_eval():
    return IngredientSpec(
        name="loss_eval", kind="eval", config_cls=LossEvalConfig,
        cache_relevant=False,
        build=_build_loss_eval,
    )


# ---- Accuracy -----------------------------------------------------------
@dataclass(frozen=True)
class AccuracyConfig:
    top_k: tuple = (1,)         # e.g. (1, 5) for top-1 and top-5
    ignore_index: int = -100


def _build_accuracy(cfg: AccuracyConfig):
    """Return an evaluator that computes top-K accuracy."""
    import torch

    from blut_core.lm_data import is_causal_lm

    def evaluate(model, dataloader, device="cpu", items=None, **kwargs):
        model.eval()
        causal = is_causal_lm(model)
        correct = {k: 0 for k in cfg.top_k}
        total = 0
        start = 0
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, dict):
                    inputs = batch.get("input_ids", batch.get("input"))
                    labels = batch.get("labels", batch.get("target"))
                    if inputs is not None:
                        inputs = inputs.to(device)
                    if labels is not None:
                        labels = labels.to(device)
                else:
                    inputs, labels = batch
                    inputs, labels = inputs.to(device), labels.to(device)
                logits = model(inputs)
                # A HuggingFace model returns an output object; the scores
                # are its `.logits`.
                logits = getattr(logits, "logits", logits)
                shift = 0
                if causal:
                    # Position t predicts token t + 1. Comparing unshifted
                    # logits with labels scored every prediction against the
                    # token it was conditioned on.
                    logits = logits[:, :-1, :]
                    labels = labels[:, 1:]
                    shift = 1
                mask = labels != cfg.ignore_index
                for k in cfg.top_k:
                    topk = logits.topk(k, dim=-1).indices
                    hit = (topk == labels.unsqueeze(-1)).any(-1) & mask
                    correct[k] += hit.sum().item()
                    if items is None:
                        continue
                    name = f"top{k}_acc"
                    if hit.dim() == 2:   # (B, T): token labels
                        items.add_tokens(name, start, hit.float(), mask, shift=shift,
                                         higher_is_better=True)
                    else:                # (B,): one label per row
                        items.add_rows(name, start, hit.float(), mask,
                                       higher_is_better=True)
                total += int(mask.sum().item())
                start += labels.size(0)
        return {f"top{k}_acc": correct[k] / max(total, 1) for k in cfg.top_k}

    return evaluate


@register_ingredient
def _accuracy():
    return IngredientSpec(
        name="accuracy", kind="eval", config_cls=AccuracyConfig,
        cache_relevant=False,
        build=_build_accuracy,
    )


# ---- Perplexity ---------------------------------------------------------
@dataclass(frozen=True)
class PerplexityConfig:
    pass


def _build_perplexity(cfg: PerplexityConfig):
    """Return an evaluator that computes perplexity."""
    import torch

    def evaluate(model, dataloader, device="cpu", items=None, **kwargs):
        model.eval()
        total_loss = 0.0
        n_tokens = 0
        start = 0
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, dict):
                    input_ids = batch.get("input_ids")
                    labels = batch.get("labels", input_ids)
                    if input_ids is not None:
                        input_ids = input_ids.to(device)
                    if labels is not None:
                        labels = labels.to(device)
                else:
                    input_ids, labels = batch
                    input_ids, labels = input_ids.to(device), labels.to(device)
                logits = model(input_ids)
                logits = getattr(logits, "logits", logits)
                # Position t predicts token t + 1: every position but the
                # first is predicted, except where the label is ignored. The
                # mean over exactly those tokens is the per-token NLL.
                logits = logits[:, :-1, :]
                targets = labels[:, 1:]
                nll = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                    ignore_index=-100, reduction="none").view(targets.shape)
                mask = targets != -100
                total_loss += nll[mask].double().sum().item()
                n_tokens += int(mask.sum().item())
                if items is not None:
                    items.add_tokens("nll", start, nll, mask, shift=1,
                                     higher_is_better=False, unit="nats")
                start += targets.size(0)
        if n_tokens == 0:
            raise ValueError("perplexity: no predicted tokens in the dataset")
        avg_loss = total_loss / n_tokens
        if items is not None:
            items.derive("perplexity", "nll", math.exp, higher_is_better=False)
        return {"perplexity": math.exp(avg_loss), "loss": avg_loss}

    return evaluate


@register_ingredient
def _perplexity():
    return IngredientSpec(
        name="perplexity", kind="eval", config_cls=PerplexityConfig,
        cache_relevant=False,
        build=_build_perplexity,
    )
