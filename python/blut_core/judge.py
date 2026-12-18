"""Score a checkpoint's answers with a judge model.

Usage (the ``eval_judge`` stage runs it in the HF venv, ``BLUT_HF_VENV``):

    python -m blut_core.judge --config judge_config.json --output eval_report.json [--api-key-stdin]

Two steps:

1. **Generation.** The checkpoint (any layout :mod:`blut_core.checkpoint_layout`
   knows) answers each prompt greedily, after the seed is fixed. Prompts are
   ``prompts`` from the config, or else the first ``n_samples`` rows of the
   dataset: a row's ``prompt`` string, or its ``messages`` up to the last
   assistant turn.
2. **Scoring.** Each prompt and answer is put into the rubric and sent to an
   OpenAI-compatible server, ``POST {judge_endpoint}/v1/chat/completions``
   with temperature 0, through the standard library's ``urllib``. A request
   that times out, or gets a 429 or a 5xx, is retried a bounded number of
   times; a run whose judge cannot be reached fails. The judge's reply must
   hold ``SCORE: <n>`` with ``n`` a whole number from 1 to 10. The last such
   line counts, and ``n`` is normalised to ``(n - 1) / 9``. A reply without
   one is a parse failure: it scores :data:`FAILURE_SCORE` (0) and is counted
   in ``parse_failures``. No item is ever ``null``.

The report holds ``mean_score``, ``parse_failures`` and ``n_samples``, and the
scorecard block (``"blut.scorecard"``) with ``items.jsonl`` beside it:
``mean_score`` and ``parse_failure_rate`` are ``mean`` metrics over the items.
``responses.jsonl`` beside the report keeps every prompt, answer and judge
reply. Comparability records the judge model asked for, the endpoint's host,
the rubric's SHA-256 and the model id the judge reported.

The API key: ``api_key_env`` names an environment variable, and only the name
is ever written. With ``--api-key-stdin`` the key is the first line of stdin
(how the stage passes it, so it never lands in a unit's environment);
otherwise it is read from the named variable. It goes only into the
``Authorization`` header of the request to the judge, never onto a redirect.
The stage refuses a variable not named ``BLUT_JUDGE_*`` and a key over plain
http to a host that is not loopback.

A judge is not deterministic, even at temperature 0: the stage declares it so.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

sys.path.insert(0, str(Path(__file__).parent.parent))

from blut_core import checkpoint_layout, eval_items  # noqa: E402

FAILURE_SCORE = 0.0
"""What an item scores when the judge's reply holds no valid ``SCORE:``."""

SCORE_MIN = 1
SCORE_MAX = 10

SCORE_RE = re.compile(r"SCORE:\s*(\d+(?:\.\d+)?)")

RESPONSES_FILE = "responses.jsonl"

DEFAULT_TIMEOUT_SECS = 120.0
DEFAULT_RETRIES = 3
RETRY_BACKOFF_SECS = 1.0
"""The wait before retry ``k`` (from 0) is ``RETRY_BACKOFF_SECS * 2**k``."""

DEFAULT_RUBRIC = """\
You are grading an AI assistant's answer to a user's request.

[Request]
{prompt}

[Answer]
{response}

Rate the answer's helpfulness, correctness and clarity on a scale of 1 to 10,
where 1 is useless or wrong and 10 is excellent. Explain briefly, then end with
one line of the form:
SCORE: <a whole number from 1 to 10>
"""

PLACEHOLDERS = ("{prompt}", "{response}")


class JudgeError(RuntimeError):
    """The judge could not be reached, or refused the request."""


# ---- scores -------------------------------------------------------------------

def parse_score(text: Optional[str]) -> Optional[int]:
    """The score in the judge's `text`: the last ``SCORE: <n>``, when ``n`` is a
    whole number from 1 to 10. None otherwise."""
    if not isinstance(text, str):
        return None
    matches = SCORE_RE.findall(text)
    if not matches:
        return None
    raw = matches[-1]
    if "." in raw:
        whole, _, frac = raw.partition(".")
        if frac.strip("0"):
            return None
        raw = whole
    score = int(raw)
    return score if SCORE_MIN <= score <= SCORE_MAX else None


def normalise(score: int) -> float:
    """A 1..10 score as 0..1."""
    return (score - SCORE_MIN) / (SCORE_MAX - SCORE_MIN)


# ---- the rubric -----------------------------------------------------------------

def check_rubric(rubric: str) -> str:
    if not isinstance(rubric, str) or not rubric.strip():
        raise ValueError("the rubric is empty")
    missing = [p for p in PLACEHOLDERS if p not in rubric]
    if missing:
        raise ValueError(f"the rubric has no {', '.join(missing)} placeholder")
    return rubric


def fill_rubric(rubric: str, prompt: str, response: str) -> str:
    """`rubric` with ``{prompt}`` and ``{response}`` replaced. Plain replacement,
    not ``str.format``: answers hold braces."""
    marker = "\0response\0"
    return rubric.replace("{response}", marker).replace("{prompt}", prompt).replace(
        marker, response)


def rubric_sha256(rubric: str) -> str:
    return eval_items.sha256_hex(rubric.encode("utf-8"))


# ---- the endpoint ----------------------------------------------------------------

def chat_url(endpoint: str) -> str:
    """``{endpoint}/v1/chat/completions``, after checking `endpoint` is an
    http(s) URL without credentials, query or fragment."""
    parts = urllib.parse.urlsplit(endpoint or "")
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"judge_endpoint {endpoint!r} is not an http(s) URL")
    if parts.username is not None or parts.password is not None:
        raise ValueError("judge_endpoint must not hold credentials; name an api_key_env instead")
    if parts.query or parts.fragment:
        raise ValueError("judge_endpoint must not have a query or fragment")
    return endpoint.rstrip("/") + "/v1/chat/completions"


def endpoint_host(endpoint: str) -> str:
    """The endpoint's host, with its port when it names one."""
    parts = urllib.parse.urlsplit(endpoint)
    host = parts.hostname or ""
    return f"{host}:{parts.port}" if parts.port is not None else host


def _retryable_status(code: int) -> bool:
    return code == 429 or code >= 500


@dataclass
class JudgeReply:
    text: str
    model: Optional[str]


def call_judge(url: str, model: str, content: str, *, api_key: Optional[str],
               seed: int, timeout: float = DEFAULT_TIMEOUT_SECS,
               retries: int = DEFAULT_RETRIES,
               sleep: Callable[[float], None] = time.sleep) -> JudgeReply:
    """One chat completion: `content` as the user's message, temperature 0.

    A timeout, a connection failure, a 429 or a 5xx is retried up to `retries`
    times; any other HTTP error, or the last failure, raises JudgeError. The
    error never holds the key. A reply that is not the expected JSON has empty
    text, which then fails to parse as a score.
    """
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "seed": seed,
        "stream": False,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    last = "no attempt"
    for attempt in range(retries + 1):
        if attempt:
            sleep(RETRY_BACKOFF_SECS * 2 ** (attempt - 1))
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        if api_key:
            # Unredirected: urllib copies ordinary headers onto a redirect,
            # which would hand the key to whatever host (or plain-http URL)
            # the judge redirects to.
            request.add_unredirected_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:  # noqa: S310
                raw = resp.read()
        except urllib.error.HTTPError as error:
            code = error.code
            error.close()
            if not _retryable_status(code):
                raise JudgeError(f"the judge at {url} answered HTTP {code}") from None
            last = f"HTTP {code}"
            continue
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as error:
            reason = getattr(error, "reason", error)
            last = f"{type(reason).__name__}: {reason}"
            continue
        return _reply(raw)
    raise JudgeError(f"the judge at {url} failed {retries + 1} times; last: {last}")


def _reply(raw: bytes) -> JudgeReply:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JudgeReply("", None)
    if not isinstance(data, dict):
        return JudgeReply("", None)
    model = data.get("model") if isinstance(data.get("model"), str) else None
    text = ""
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            text = message["content"]
    return JudgeReply(text, model)


# ---- prompts ---------------------------------------------------------------------

@dataclass
class Prompt:
    id: str
    messages: list
    """Chat messages ending with the user's turn."""

    @property
    def text(self) -> str:
        """The prompt as the judge sees it: a lone user message as is, a
        conversation as ``role: content`` lines."""
        if len(self.messages) == 1:
            return self.messages[0]["content"]
        return "\n\n".join(f"{m['role']}: {m['content']}" for m in self.messages)


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _unique(bases: Sequence[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for base in bases:
        k = seen.get(base, 0) + 1
        seen[base] = k
        out.append(base if k == 1 else f"{base}#{k}")
    return out


def prompt_ids(prompts: Sequence[str]) -> list[str]:
    """Ids of explicit prompts, as if they were the rows of a JSON array:
    ``row:<sha256(json.dumps(prompt))[:16]>`` (CONTRACT.md's row rule)."""
    return _unique(["row:" + eval_items.sha256_hex(_canonical(p))[:16] for p in prompts])


def row_messages(row, index: int) -> list:
    """The chat a dataset row asks for: ``prompt`` as one user message, or
    ``messages`` up to (not including) the last assistant turn."""
    if isinstance(row, dict) and isinstance(row.get("prompt"), str) and row["prompt"].strip():
        return [{"role": "user", "content": row["prompt"]}]
    if isinstance(row, dict) and isinstance(row.get("messages"), list):
        messages = [m for m in row["messages"] if isinstance(m, dict)]
        last_assistant = max((i for i, m in enumerate(messages)
                              if m.get("role") == "assistant"), default=None)
        if last_assistant is not None:
            messages = messages[:last_assistant]
        messages = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                    for m in messages]
        if messages and messages[-1]["role"] != "assistant":
            return messages
    raise ValueError(
        f"dataset row {index} has no prompt: expected a \"prompt\" string or "
        "\"messages\" with a turn before the last assistant answer")


def read_prompts(config: dict) -> tuple[list[Prompt], dict]:
    """The prompts to answer and their comparability entries."""
    explicit = config.get("prompts") or []
    if explicit:
        if not all(isinstance(p, str) and p.strip() for p in explicit):
            raise ValueError("every prompt must be a non-empty string")
        ids = prompt_ids(explicit)
        prompts = [Prompt(i, [{"role": "user", "content": p}]) for i, p in zip(ids, explicit)]
        digest = eval_items.sha256_hex(b"".join(_canonical(p) + b"\n" for p in explicit))
        return prompts, {"prompts.sha256": digest}
    path = Path(config["dataset_path"])
    n = int(config.get("n_samples") or 0)
    if n <= 0:
        raise ValueError("n_samples must be at least 1 when no prompts are given")
    ids = eval_items.row_ids(path)[:n]
    rows = []
    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)[:n]
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if len(rows) == n:
                    break
                if line.strip():
                    rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"{path} has no rows")
    prompts = [Prompt(i, row_messages(row, k)) for k, (i, row) in enumerate(zip(ids, rows))]
    digest = eval_items.sha256_hex(path.read_bytes())
    return prompts, {"dataset.sha256": digest, "judge.n_samples": str(len(prompts))}


# ---- generation --------------------------------------------------------------------

def resolve_device(requested: str) -> str:
    import torch
    if requested != "cpu" and not torch.cuda.is_available():
        print(f"[judge] {requested} requested but CUDA is unavailable; using cpu", flush=True)
        return "cpu"
    return requested


def render_prompt(tokenizer, messages: list) -> str:
    """The text the model continues: the tokenizer's chat template with the
    generation prompt, or the messages' contents when it has none."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True)
    return "\n\n".join(m["content"] for m in messages) + "\n"


def generate_responses(config: dict, prompts: Sequence[Prompt]) -> tuple[list[str], dict]:
    """Greedy answers of the checkpoint to `prompts`, and their comparability
    entries. The seed is fixed first (``transformers.set_seed``)."""
    import torch
    import transformers

    seed = int(config.get("seed", 0))
    transformers.set_seed(seed)
    layout = checkpoint_layout.detect(Path(config["checkpoint_path"]))
    tokenizer = transformers.AutoTokenizer.from_pretrained(layout.tokenizer_source)
    model = checkpoint_layout.load_causal_lm(layout)
    device = resolve_device(config.get("device") or "cuda")
    model = model.to(device)
    model.eval()
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    max_new_tokens = int(config.get("max_new_tokens", 256))
    print(f"[judge] {layout.kind} layout; answering {len(prompts)} prompts on {device}",
          flush=True)
    responses = []
    with torch.no_grad():
        for prompt in prompts:
            text = render_prompt(tokenizer, prompt.messages)
            enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=pad)
            new = out[0, enc["input_ids"].shape[1]:]
            responses.append(tokenizer.decode(new, skip_special_tokens=True))
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    comparability = {
        "generation.decoding": "greedy",
        "generation.max_new_tokens": str(max_new_tokens),
        "generation.seed": str(seed),
    }
    comparability.update(checkpoint_layout.tokenizer_comparability(layout.tokenizer_source))
    return responses, comparability


Generate = Callable[[dict, Sequence[Prompt]], tuple]


# ---- the run --------------------------------------------------------------------------

def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def run(config: dict, report_dir: Path, *, api_key: Optional[str],
        generate: Generate = generate_responses,
        sleep: Callable[[float], None] = time.sleep) -> dict:
    """Answer, judge, and return the report, having written ``items.jsonl``
    and ``responses.jsonl`` into `report_dir`."""
    report_dir = Path(report_dir)
    judge_model = config.get("judge_model") or ""
    if not judge_model.strip():
        raise ValueError("judge_model is empty")
    url = chat_url(config.get("judge_endpoint") or "")
    rubric = check_rubric(config.get("rubric") or DEFAULT_RUBRIC)
    seed = int(config.get("seed", 0))
    timeout = float(config.get("timeout_secs") or DEFAULT_TIMEOUT_SECS)
    retries = int(config.get("max_retries", DEFAULT_RETRIES))
    if timeout <= 0 or retries < 0:
        raise ValueError("timeout_secs must be positive and max_retries at least 0")

    prompts, comparability = read_prompts(config)
    responses, generation = generate(config, prompts)
    if len(responses) != len(prompts):
        raise RuntimeError(f"{len(responses)} answers for {len(prompts)} prompts")
    comparability.update(generation)

    items = []
    records = []
    failures = 0
    reported_models = set()
    for prompt, response in zip(prompts, responses):
        content = fill_rubric(rubric, prompt.text, response)
        reply = call_judge(url, judge_model, content, api_key=api_key, seed=seed,
                           timeout=timeout, retries=retries, sleep=sleep)
        if reply.model:
            reported_models.add(reply.model)
        raw = parse_score(reply.text)
        failed = raw is None
        failures += failed
        score = FAILURE_SCORE if failed else normalise(raw)
        items.append(eval_items.Item(id=prompt.id, scores={
            "mean_score": score, "parse_failure_rate": 1.0 if failed else 0.0}))
        records.append({"id": prompt.id, "prompt": prompt.messages, "response": response,
                        "judge_reply": reply.text, "judge_score": raw, "score": score,
                        "parse_failed": failed})
        print(f"[judge] {prompt.id}: {'parse failure' if failed else raw}", flush=True)

    items, items_entry = eval_items.write_items(report_dir, items)
    records.sort(key=lambda r: r["id"].encode("utf-8"))
    _write_atomic(report_dir / RESPONSES_FILE, "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        for r in records).encode("utf-8"))

    comparability.update({
        "judge.model": judge_model,
        "judge.endpoint_host": endpoint_host(config["judge_endpoint"]),
        "judge.rubric_sha256": rubric_sha256(rubric),
        "judge.reported_model": ",".join(sorted(reported_models)) or "unknown",
        "judge.temperature": "0",
        "judge.score_scale": f"{SCORE_MIN}-{SCORE_MAX}",
        "judge.failure_score": str(FAILURE_SCORE),
    })
    metrics = {
        "mean_score": eval_items.from_items("mean_score", items, eval_items.MEAN,
                                            higher_is_better=True),
        "parse_failure_rate": eval_items.from_items("parse_failure_rate", items,
                                                    eval_items.MEAN, higher_is_better=False),
    }
    block = eval_items.build_block(metrics, items_entry, comparability,
                                   item_metrics=("mean_score", "parse_failure_rate"))
    return {
        "mean_score": metrics["mean_score"]["value"],
        "parse_failures": failures,
        "n_samples": len(items),
        "judge_model": judge_model,
        eval_items.SCORECARD_KEY: block,
    }


def read_api_key(config: dict, *, from_stdin: bool, stdin=None) -> Optional[str]:
    """The key, or None when no ``api_key_env`` is named. Raises naming the
    variable (never the value) when it is named but empty or unset."""
    name = config.get("api_key_env")
    if not name:
        return None
    if from_stdin:
        key = (stdin or sys.stdin).readline().rstrip("\r\n")
    else:
        key = os.environ.get(name, "")
    if not key:
        raise ValueError(f"api_key_env names {name}, which is unset or empty")
    return key


def main(argv=None, *, generate: Generate = generate_responses) -> int:
    parser = argparse.ArgumentParser(description="BLUT judge-model evaluator")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--api-key-stdin", action="store_true",
                        help="read the key named by api_key_env from stdin's first line")
    args = parser.parse_args(argv)
    with open(args.config) as f:
        config = json.load(f)
    api_key = read_api_key(config, from_stdin=args.api_key_stdin)
    output = Path(args.output)
    report = run(config, output.parent, api_key=api_key, generate=generate)
    _write_atomic(output, (json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
                           + "\n").encode("utf-8"))
    print(f"[judge] {report['parse_failures']} parse failures in {report['n_samples']}; "
          f"report written to {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
