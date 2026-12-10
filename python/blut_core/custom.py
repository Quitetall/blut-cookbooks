"""User code inside the generic trainer: the `python` ingredients and `collate`.

A training run whose model, loss or step is not a stock ingredient names its
own Python callable as `"package.module:attribute"`:

    {"kind": "loss", "name": "python",
     "config": {"target": "myproj.losses:make_loss", "kwargs": {"weight": 0.5}}}

The target is a *factory*: it is called once with `kwargs` and returns the
object the trainer uses (a module for `model`, `loss_fn(output, batch)` for
`loss`, `step_fn(model, optimizer, loss_fn, batch)` for `step`). A top-level
`"collate": "myproj.data:collate"` replaces the DataLoader's collate for a
model that is not a HuggingFace causal LM; it must be a module-level function
so DataLoader workers can pickle it.

Code identity. A cached result is only reusable when the code that made it is
unchanged, so the `train_model` stage puts user code on the path only from the
directories it hashes (`code_dirs`) and folds that hash into its arguments.
`check_inside` closes the other side: a target that resolves to a file
outside those directories (an installed package, a stray checkout earlier on
`sys.path`) is refused, because the hash would not cover it.
"""
from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass, field
from pathlib import Path


def resolve(target: str):
    """Import `"package.module:attribute"` and return the attribute.

    Only the colon form is accepted: a dotted path is ambiguous between a
    module and an attribute, and a guess here would import the wrong thing.
    """
    if not isinstance(target, str) or target.count(":") != 1:
        raise ValueError(
            f"target must look like 'package.module:attribute', got {target!r}")
    module_name, attr = target.split(":")
    if not module_name or not attr:
        raise ValueError(
            f"target must look like 'package.module:attribute', got {target!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise ImportError(
            f"cannot import {module_name!r} for target {target!r}: {e}; is its "
            "directory listed in the stage's code_dirs?") from e
    obj = module
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise AttributeError(
                f"{module_name!r} has no attribute {attr!r} (target {target!r})"
            ) from None
    return obj


def source_file(obj) -> Path | None:
    """The file that defines `obj`, or None for a builtin."""
    try:
        path = inspect.getsourcefile(obj) or inspect.getfile(obj)
    except TypeError:
        return None
    return Path(path).resolve()


def check_inside(target: str, obj, code_dirs) -> None:
    """Refuse `obj` unless it is defined under one of `code_dirs`."""
    path = source_file(obj)
    roots = [Path(d).resolve() for d in code_dirs]
    if path is not None and any(path.is_relative_to(r) for r in roots):
        return
    where = str(path) if path is not None else "no source file"
    raise ValueError(
        f"target {target!r} is defined in {where}, outside the hashed code_dirs "
        f"{[str(r) for r in roots]}; the stage's cache key would not cover it")


def build_from_target(target: str, kwargs, role: str):
    """Call the factory `target` with `kwargs`; the result must be callable."""
    factory = resolve(target)
    if not callable(factory):
        raise TypeError(f"{role} target {target!r} is not callable")
    built = factory(**(kwargs or {}))
    if not callable(built):
        raise TypeError(
            f"{role} target {target!r} returned {type(built).__name__}, which is "
            "not callable; the factory must return the "
            f"{role} itself")
    return built


def custom_targets(config: dict) -> list[str]:
    """Every user target a trainer config names: `python` ingredients, collate."""
    out = []
    for kind in ("model", "loss", "step"):
        ing = config.get(kind) or {}
        if ing.get("name") == "python":
            out.append((ing.get("config") or {}).get("target"))
    if config.get("collate"):
        out.append(config["collate"])
    return out


def check_config_targets(config: dict) -> None:
    """With `code_dirs` set, every user target must live under them."""
    code_dirs = config.get("code_dirs") or []
    if not code_dirs:
        return
    for target in custom_targets(config):
        check_inside(target, resolve(target), code_dirs)


@dataclass(frozen=True)
class PythonTargetConfig:
    """Config of every `python` ingredient: the factory and its arguments."""
    target: str
    kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.kwargs, dict):
            raise ValueError(f"kwargs must be an object, got {type(self.kwargs).__name__}")
