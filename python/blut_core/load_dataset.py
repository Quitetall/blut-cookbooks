"""Datasets as JSONL: materialize a HuggingFace split as deterministic JSONL,
and read a JSONL file lazily (`LazyJsonl`) for the generic trainer."""

from __future__ import annotations

import argparse
import json
import operator
import os
import tempfile
from array import array
from pathlib import Path


class LazyJsonl:
    """A JSONL file as a map-style dataset that reads a row when it is asked
    for, instead of holding every row in memory.

    Opening the file indexes it once: the byte offset of every non-blank line,
    without parsing, so memory holds two integers per row. `dataset[i]` seeks
    to row `i` and parses that line, so samplers that shuffle by index (and the
    trainer's resumable sampler) work unchanged. The rows, their order and
    their values are those an eager read of the same file gives.

    Every process reads through its own file handle, so DataLoader workers do
    not share a file position. The file must not change while it is read: a
    handle that finds a different size or modification time than the index
    saw is refused. A line that is not JSON fails when it is read, naming the
    file and the line.
    """

    def __init__(self, path):
        self.path = Path(path)
        offsets, lines = array("q"), array("q")
        with open(self.path, "rb") as f:
            stat = os.fstat(f.fileno())
            pos = 0
            for lineno, raw in enumerate(f, 1):
                if raw.strip():
                    offsets.append(pos)
                    lines.append(lineno)
                pos += len(raw)
        self._offsets = offsets
        self._lines = lines
        self._identity = (stat.st_size, stat.st_mtime_ns)
        self._handle = None
        self._pid = None

    def __len__(self) -> int:
        return len(self._offsets)

    def __getitem__(self, index):
        i = operator.index(index)
        n = len(self._offsets)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"row {index} of {n} in {self.path}")
        f = self._file()
        f.seek(self._offsets[i])
        raw = f.readline()
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f"{self.path}:{self._lines[i]}: not valid JSON: {e}") from e

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def _file(self):
        pid = os.getpid()
        if self._handle is None or self._pid != pid:
            # A forked worker gets a handle of its own: one shared with the
            # parent would share its file position too.
            handle = open(self.path, "rb")
            stat = os.fstat(handle.fileno())
            if (stat.st_size, stat.st_mtime_ns) != self._identity:
                handle.close()
                raise RuntimeError(
                    f"{self.path} changed after it was indexed; its row offsets no "
                    "longer hold")
            self._handle, self._pid = handle, pid
        return self._handle

    def __getstate__(self):
        # A pickled copy (a spawned worker) opens its own handle.
        state = dict(self.__dict__)
        state["_handle"] = None
        state["_pid"] = None
        return state

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle is not None and self._pid == os.getpid():
            handle.close()


def materialize(
    name: str,
    split: str,
    output: Path,
    *,
    subset: str | None = None,
    max_samples: int | None = None,
) -> int:
    from datasets import load_dataset

    dataset = load_dataset(name, subset, split=split)
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(dir=output.parent, prefix=output.name + ".", suffix=".tmp")
    temporary = Path(temporary_name)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in dataset:
                handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True))
                handle.write("\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    if count == 0:
        output.unlink(missing_ok=True)
        raise ValueError(f"dataset {name!r} split {split!r} is empty")
    return count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--subset")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    materialize(
        args.name,
        args.split,
        args.output,
        subset=args.subset,
        max_samples=args.max_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
