"""Per-group learning-rate multipliers for the optimizer ingredients.

Every optimizer ingredient's config takes ``param_groups``, a list of rules::

    "param_groups": [
        {"match": "head.", "lr_mult": 10.0},
        {"match": ".*\\.bias$", "lr_mult": 1.0, "weight_decay": 0.0},
    ]

- ``match`` is tested against each name from ``named_parameters()``. A plain
  dotted name (letters, digits, ``_`` and ``.`` only) is a literal prefix, so
  ``head.`` takes ``head.weight`` but not ``head_proj.weight``. Anything else
  is a regular expression matched from the start of the name (``re.match``;
  end it with ``$`` to anchor the end too).
- The first rule that matches a parameter takes it. Parameters no rule takes
  go to the default group, which trains at the base ``lr`` and comes last.
- Parameters with ``requires_grad=False`` go in no group.
- A rule's group trains at ``lr * lr_mult``. ``initial_lr`` is set to the same
  value, so a LambdaLR-style scheduler (``transformers.get_scheduler`` among
  them) scales every group by the same factor and the ratios hold at every
  step. Each group also carries its ``lr_mult``.
- ``weight_decay`` (optional) overrides the optimizer's for that group.
- A rule that takes no trainable parameter is an error, unless the rule sets
  ``allow_empty: true``; an empty group is left out.

With no rules an optimizer builds exactly the groups it built before.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

_PLAIN_PREFIX = re.compile(r"[A-Za-z0-9_.]+")
_RULE_KEYS = ("match", "lr_mult", "weight_decay", "allow_empty")


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return value


@dataclass(frozen=True)
class ParamGroupRule:
    """One ``param_groups`` rule, validated when it is built."""

    match: str
    lr_mult: float
    weight_decay: float | None = None
    allow_empty: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.match, str) or not self.match:
            raise ValueError(f"match must be a non-empty string, got {self.match!r}")
        lr_mult = _number(self.lr_mult, "lr_mult")
        if lr_mult <= 0.0:
            raise ValueError(f"lr_mult must be positive, got {lr_mult}")
        object.__setattr__(self, "lr_mult", lr_mult)
        if self.weight_decay is not None:
            wd = _number(self.weight_decay, "weight_decay")
            if wd < 0.0:
                raise ValueError(f"weight_decay must not be negative, got {wd}")
            object.__setattr__(self, "weight_decay", wd)
        if not isinstance(self.allow_empty, bool):
            raise ValueError(
                f"allow_empty must be true or false, got {self.allow_empty!r}")
        if _PLAIN_PREFIX.fullmatch(self.match):
            regex = None
        else:
            try:
                regex = re.compile(self.match)
            except re.error as e:
                raise ValueError(
                    f"match {self.match!r} is not a valid regular expression: "
                    f"{e}") from None
        object.__setattr__(self, "_regex", regex)

    def matches(self, name: str) -> bool:
        if self._regex is None:
            return name.startswith(self.match)
        return self._regex.match(name) is not None


def parse_rules(raw: Any) -> tuple[ParamGroupRule, ...]:
    """Validate a config's ``param_groups`` value into rules (fail-closed)."""
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes, dict)) or not isinstance(raw, (list, tuple)):
        raise ValueError(
            "param_groups must be a list of {match, lr_mult, weight_decay?, "
            f"allow_empty?}} rules, got {type(raw).__name__}")
    rules = []
    for i, item in enumerate(raw):
        if isinstance(item, ParamGroupRule):
            rules.append(item)
            continue
        if not isinstance(item, dict):
            raise ValueError(
                f"param_groups[{i}] must be a mapping, got {type(item).__name__}")
        unknown = sorted(set(item) - set(_RULE_KEYS))
        if unknown:
            raise ValueError(
                f"param_groups[{i}] has unknown keys {unknown}; "
                f"expected {list(_RULE_KEYS)}")
        missing = [k for k in ("match", "lr_mult") if k not in item]
        if missing:
            raise ValueError(f"param_groups[{i}] is missing {missing}")
        try:
            rules.append(ParamGroupRule(**item))
        except ValueError as e:
            raise ValueError(f"param_groups[{i}]: {e}") from None
    return tuple(rules)


class RuledConfig:
    """Mixin for an optimizer config dataclass with a ``param_groups`` field:
    validates the rules when the config is built."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "param_groups", parse_rules(self.param_groups))


def route(named: Iterable, rules: tuple[ParamGroupRule, ...]):
    """Split the trainable parameters of ``named`` (``(name, Parameter)`` pairs)
    by ``rules``: returns ``(per-rule parameter lists, default list)``, each in
    ``named`` order. A rule that takes nothing raises unless ``allow_empty``."""
    taken = [[] for _ in rules]
    default = []
    frozen = [0] * len(rules)
    shadowed = [0] * len(rules)
    trainable_names = []
    seen = set()
    for name, param in named:
        if id(param) in seen:
            continue
        seen.add(id(param))
        hits = [i for i, rule in enumerate(rules) if rule.matches(name)]
        if not param.requires_grad:
            for i in hits:
                frozen[i] += 1
            continue
        trainable_names.append(name)
        if not hits:
            default.append(param)
            continue
        taken[hits[0]].append(param)
        for i in hits[1:]:
            shadowed[i] += 1
    for i, rule in enumerate(rules):
        if taken[i] or rule.allow_empty:
            continue
        why = []
        if frozen[i]:
            why.append(f"{frozen[i]} of its matches are frozen (requires_grad=False)")
        if shadowed[i]:
            why.append(f"{shadowed[i]} of its matches went to an earlier rule "
                       "(the first match wins)")
        sample = ", ".join(trainable_names[:5]) or "none"
        raise ValueError(
            f"param_groups[{i}] (match {rule.match!r}) takes no trainable parameter"
            + (f": {'; '.join(why)}" if why else "")
            + f". Trainable names start: {sample}. "
            "Set allow_empty: true if an empty group is expected.")
    return taken, default


def scaled_group(params: list, base_lr: float, lr_mult: float,
                 weight_decay: float | None = None, **extra) -> dict:
    """One optimizer group at ``base_lr * lr_mult``, with ``initial_lr`` to match."""
    lr = base_lr * lr_mult
    group = {"params": params, "lr": lr, "initial_lr": lr, "lr_mult": lr_mult}
    if weight_decay is not None:
        group["weight_decay"] = weight_decay
    group.update(extra)
    return group


def ruled_groups(named: Iterable, cfg) -> list[dict]:
    """The groups of a single-rule-set optimizer (AdamW, SGD, Adam8bit, SOAP):
    one group per non-empty rule in rule order, then the default group. With no
    rules, the one group of every trainable parameter that it has always been."""
    named = list(named)
    if not cfg.param_groups:
        return [{"params": [q for _n, q in named if q.requires_grad]}]
    taken, default = route(named, cfg.param_groups)
    groups = [scaled_group(params, cfg.lr, rule.lr_mult, rule.weight_decay)
              for rule, params in zip(cfg.param_groups, taken) if params]
    if default:
        groups.append(scaled_group(default, cfg.lr, 1.0))
    return groups


def refuse_prebuilt(groups: list[dict], cfg) -> None:
    """Fail closed when ``cfg`` has rules but the groups were not built from them
    (``build_ingredient(..., param_groups=<pre-built>)`` skips the routing)."""
    if cfg.param_groups and not any("lr_mult" in g for g in groups):
        raise ValueError(
            "this optimizer config sets param_groups rules, but it was given "
            "pre-built parameter groups that bypass them; pass named_params")
