"""checkpoint — corruption-safe torch checkpoint I/O + a resume payload contract
(ADR 0044 P7, "durability"; the single most important reliability gap).

- ``save(payload, path)`` — free-space preflight → write to a unique tmp in the
  same dir → ``fsync`` → atomic ``os.replace`` → write a sidecar ``<path>.sha256``.
  A mid-write kill leaves the PRIOR checkpoint intact, never a truncated file
  (the failure mode that silently corrupts on a disk-full ``torch.save``).
  Optional ``keep_last_n`` rotation of ``<stem>_ep*.pt`` siblings.
- ``load(path, validate=True)`` — verify the sidecar SHA (or, absent a sidecar,
  a dry ``torch.load`` of the bytes) BEFORE returning → a corrupt/truncated
  checkpoint raises ``CheckpointError``, never silent garbage.
- ``validate_payload(payload, required)`` — assert the resume contract keys are
  present so a resume fails fast at SAVE, not 3 epochs into a relaunch (prior
  bites: optimizer-state, QAT-alpha). Default contract = the training-resume set.
- ``trainable_payload(model)`` / ``load_trainable(model, payload)`` — the
  trainable-only form of a model's weights (see below).

Trainable-only checkpoints. A model that trains an adapter or a head on a large
frozen base does not need the base in every checkpoint: the model factory
rebuilds it. ``trainable_payload`` keeps every parameter with
``requires_grad`` and every buffer (running statistics change in train mode
even in a frozen module), and records the frozen parameters by name, shape and
dtype, with a SHA-256 over that list (the frozen-base fingerprint).
``load_trainable`` refuses a model whose frozen parameters differ from the
recorded ones, or whose trainable set differs from the saved one, before it
loads anything.

torch is lazy-imported (only on save/load), so importing ``blut_core`` stays cheap.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

__all__ = [
    "save", "load", "validate_payload", "RESUME_CONTRACT", "CheckpointError",
    "TRAINABLE_ONLY_KEYS", "split_trainable", "frozen_fingerprint", "trainable_payload",
    "load_trainable",
]

# ADR 0044 P7 resume payload contract. A trainer that wants resumability MUST
# put these in the checkpoint; validate_payload(strict=True) enforces it.
RESUME_CONTRACT = (
    "model", "optimizer", "lr_scheduler", "rng_state", "step",
)


class CheckpointError(RuntimeError):
    """A checkpoint is missing, corrupt, or violates the resume contract."""


# ---- trainable-only weights ---------------------------------------------

# What a trainable-only payload carries beside its "model" entry.
TRAINABLE_ONLY_KEYS = ("trainable_only", "frozen_fingerprint", "frozen_manifest")


def split_trainable(model) -> Tuple[Dict[str, Any], List[list]]:
    """``(kept, frozen)`` over ``model.state_dict()``.

    ``kept`` maps every key that is not a frozen parameter (a parameter with
    ``requires_grad``, a buffer, a module's extra state) to its detached
    value. ``frozen`` lists each frozen parameter as ``[name, shape, dtype]``,
    in state-dict order."""
    import torch  # lazy
    kept: Dict[str, Any] = {}
    frozen: List[list] = []
    for name, value in model.state_dict(keep_vars=True).items():
        if isinstance(value, torch.nn.Parameter) and not value.requires_grad:
            frozen.append([name, [int(d) for d in value.shape],
                           str(value.dtype).replace("torch.", "")])
        else:
            kept[name] = value.detach() if torch.is_tensor(value) else value
    return kept, frozen


def frozen_fingerprint(frozen: List[list]) -> str:
    """SHA-256 over the canonical JSON of a frozen-parameter list."""
    canon = json.dumps(frozen, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def trainable_payload(model) -> Dict[str, Any]:
    """The trainable-only form of ``model``'s weights:
    ``{"model": <kept state>, "trainable_only": True, "frozen_fingerprint",
    "frozen_manifest"}``. Raises ``CheckpointError`` when no parameter
    trains, since there would be nothing to checkpoint."""
    kept, frozen = split_trainable(model)
    if not any(p.requires_grad for p in model.parameters()):
        raise CheckpointError(
            "trainable_only: the model has no parameter with requires_grad, so a "
            "trainable-only checkpoint would hold no weights")
    return {
        "model": kept,
        "trainable_only": True,
        "frozen_fingerprint": frozen_fingerprint(frozen),
        "frozen_manifest": frozen,
    }


def _manifest_diff(saved: List[list], now: List[list], limit: int = 5) -> str:
    """The first differences between two frozen-parameter lists, for a refusal."""
    old = {str(e[0]): (list(e[1]), str(e[2])) for e in saved}
    new = {str(e[0]): (list(e[1]), str(e[2])) for e in now}
    lines = []
    for name in old:
        if name not in new:
            lines.append(f"{name} is no longer a frozen parameter")
        elif old[name] != new[name]:
            (s0, d0), (s1, d1) = old[name], new[name]
            lines.append(f"{name} was {d0}{s0}, is {d1}{s1}")
    for name in new:
        if name not in old:
            lines.append(f"{name} is a frozen parameter the checkpoint does not record")
    more = f" (and {len(lines) - limit} more)" if len(lines) > limit else ""
    if not lines:
        return "the frozen parameters are in a different order"
    return "; ".join(lines[:limit]) + more


def load_trainable(model, payload: Dict[str, Any], where: str = "the checkpoint") -> None:
    """Load a ``trainable_payload`` into ``model``, which must already hold
    the frozen base (the model factory builds it).

    Refused with ``CheckpointError``, before any weight is loaded, when the
    payload is not trainable-only, when ``model``'s frozen parameters differ in
    name, shape or dtype from the ones the payload was trained with, or when
    the payload lacks a trainable key ``model`` has or holds one it lacks."""
    if not isinstance(payload, dict) or payload.get("trainable_only") is not True:
        raise CheckpointError(f"{where} is not a trainable-only checkpoint")
    missing = [k for k in ("model",) + TRAINABLE_ONLY_KEYS if k not in payload]
    if missing:
        raise CheckpointError(f"{where} is missing {missing}")
    kept, frozen = split_trainable(model)
    if frozen_fingerprint(frozen) != payload["frozen_fingerprint"]:
        raise CheckpointError(
            f"{where} was trained on a different frozen base: "
            f"{_manifest_diff(payload['frozen_manifest'], frozen)}. Load the base it "
            "was trained on, or train from the start")
    state = payload["model"]
    absent = [k for k in kept if k not in state]
    extra = [k for k in state if k not in kept]
    if absent or extra:
        parts = []
        if absent:
            parts.append(f"it lacks trainable keys {absent[:5]}"
                         + (f" (and {len(absent) - 5} more)" if len(absent) > 5 else ""))
        if extra:
            parts.append(f"it holds keys the model does not train {extra[:5]}"
                         + (f" (and {len(extra) - 5} more)" if len(extra) > 5 else ""))
        raise CheckpointError(f"{where} does not match the model's trainable set: "
                              + "; ".join(parts))
    result = model.load_state_dict(state, strict=False)
    # Every key was checked above; what strict=False leaves out is the frozen base.
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise CheckpointError(f"{where}: the model did not take keys {unexpected[:5]}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_payload(payload: Dict[str, Any], required: Iterable[str] = RESUME_CONTRACT,
                     *, strict: bool = True) -> list:
    """Return the list of missing contract keys. ``strict`` → raise on any missing.
    Use before save so a resume can't silently lack optimizer/RNG/step."""
    if not isinstance(payload, dict):
        raise CheckpointError(f"payload must be a dict, got {type(payload).__name__}")
    missing = [k for k in required if k not in payload]
    if missing and strict:
        raise CheckpointError(
            f"checkpoint payload missing resume-contract keys {missing}; "
            f"present: {sorted(payload)}")
    return missing


def _free_bytes(directory: Path) -> int:
    return shutil.disk_usage(directory).free


def save(payload: Dict[str, Any], path, *, contract: Optional[Iterable[str]] = None,
         keep_last_n: Optional[int] = None, min_free_mb: int = 256) -> Path:
    """Atomically save ``payload`` to ``path`` with a sidecar SHA.

    ``contract`` (default None = skip) → validate_payload(strict) first.
    ``keep_last_n`` → after writing, keep only the newest N ``<stem>_ep*.pt``.
    Raises ``CheckpointError`` on insufficient free space or a contract miss."""
    import torch  # lazy
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if contract is not None:
        validate_payload(payload, contract, strict=True)

    # Free-space preflight: a disk-full torch.save silently yields garbage.
    if _free_bytes(path.parent) < min_free_mb * (1 << 20):
        raise CheckpointError(
            f"insufficient free space in {path.parent} (<{min_free_mb} MiB) — refusing to save")

    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + ".",
                                    suffix=path.suffix + ".tmp")
    tmp = Path(tmp_name)
    try:
        os.close(fd)  # torch.save writes by path
        torch.save(payload, tmp)
        # r+b, not rb: Windows flushes (FlushFileBuffers) only through a
        # handle with write access, and fails a read-only one with EBADF.
        with tmp.open("r+b") as f:
            os.fsync(f.fileno())
        sha = _sha256(tmp)
        os.replace(tmp, path)
        # Sidecar: write to a tmp, fsync, then atomic rename — write_text() left
        # the SHA in the page cache (no fsync), and a non-atomic overwrite could
        # leave a .sha256 pointing at the PREVIOUS checkpoint after a crash.
        sha_path = path.with_suffix(path.suffix + ".sha256")
        sha_tmp = sha_path.with_suffix(sha_path.suffix + ".tmp")
        payload_bytes = (sha + "\n").encode("utf-8")
        try:
            sfd = os.open(str(sha_tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                n = os.write(sfd, payload_bytes)
                if n != len(payload_bytes):  # never short on a local FS at this size
                    raise OSError(f"short sidecar write: {n}/{len(payload_bytes)}")
                os.fsync(sfd)
            finally:
                os.close(sfd)
            os.replace(sha_tmp, sha_path)
        except Exception:
            try:
                sha_tmp.unlink()
            except OSError:
                pass
            raise
    except Exception:
        try:
            tmp.unlink()
        except Exception:
            pass
        raise

    if keep_last_n is not None and keep_last_n > 0:
        _rotate(path, keep_last_n)
    return path


def _rotate(path: Path, keep_last_n: int) -> None:
    # Rotates the EPOCH-SNAPSHOT siblings `{stem}_ep<N>{suffix}` (the trainer
    # convention, e.g. snn_4state_best_ep10.pt), keeping the newest N. It does
    # NOT touch the base `{stem}{suffix}` (the canonical/best checkpoint) — that
    # is intentional: you keep best + the last N epoch snapshots.
    sibs = sorted(path.parent.glob(f"{path.stem}_ep*{path.suffix}"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for old in sibs[keep_last_n:]:
        for victim in (old, old.with_suffix(old.suffix + ".sha256")):
            try:
                victim.unlink()
            except OSError:
                pass


def load(path, *, validate: bool = True, map_location: Any = "cpu",
         require_sidecar: bool = False) -> Dict[str, Any]:
    """Load a checkpoint, verifying integrity first. Raises ``CheckpointError``
    on a missing/corrupt file rather than returning silent garbage.

    ``require_sidecar`` refuses a checkpoint whose ``.sha256`` sidecar is
    missing instead of loading it unverified. A resume that can fall back to an
    older checkpoint should set it: the sidecar is written after the rename, so
    a crash between the two leaves a file nothing has verified."""
    import torch  # lazy
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"no checkpoint: {path}")
    if validate:
        sidecar = path.with_suffix(path.suffix + ".sha256")
        if not sidecar.exists() and require_sidecar:
            raise CheckpointError(f"no .sha256 sidecar for {path}; integrity unverified")
        if sidecar.exists():
            want = sidecar.read_text().strip()
            got = _sha256(path)
            if got != want:
                raise CheckpointError(
                    f"checkpoint SHA mismatch for {path}: sidecar {want[:12]}… got {got[:12]}…")
        else:
            # No sidecar → integrity is UNVERIFIED (e.g. a crash between the
            # checkpoint rename and the sidecar write; the sidecar is not part
            # of the atomic unit). Surface it; don't silently accept-as-clean.
            import sys as _sys
            _sys.stderr.write(
                f"[checkpoint] WARNING: no .sha256 sidecar for {path}; integrity unverified\n")
    try:
        # NOT weights_only=True: the resume payload carries optimizer/LR/RNG/
        # scheduler objects (not plain tensors), which weights_only rejects.
        # Trust model: checkpoints are own-produced under the job dir, not loaded
        # from untrusted sources — the sidecar SHA guards corruption, not supply chain.
        return torch.load(path, map_location=map_location)
    except Exception as e:
        raise CheckpointError(f"failed to load {path}: {type(e).__name__}: {e}") from e
