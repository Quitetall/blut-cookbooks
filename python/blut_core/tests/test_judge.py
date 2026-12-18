"""The judge evaluator against a stdlib http.server stub.

The stub plays an OpenAI-compatible server: each request takes the next step
of a script (reply with a text, answer an HTTP status, or stall past the
client's timeout) and records the request. Generation is replaced by canned
answers, except in the last test, which generates with a tiny local model.
"""
import io
import json
import math
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from blut_core import eval_items as E
from blut_core import judge


class Stub:
    """A local OpenAI-compatible chat endpoint following `script`."""

    def __init__(self, script, *, default=("reply", "Fine.\nSCORE: 7"), model="stub-judge-1"):
        self.script = list(script)
        self.default = default
        self.model = model
        self.requests = []
        self.lock = threading.Lock()
        self.release = threading.Event()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.do_POST()

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                with stub.lock:
                    stub.requests.append({"path": self.path, "headers": dict(self.headers),
                                          "body": body})
                    step = stub.script.pop(0) if stub.script else stub.default
                kind, value = step
                if kind == "redirect":
                    self.send_response(302)
                    self.send_header("Location", value)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if kind == "stall":
                    stub.release.wait(value)
                    return
                if kind == "status":
                    self.send_response(value)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = json.dumps({
                    "id": "x", "object": "chat.completion", "model": stub.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": value},
                                 "finish_reason": "stop"}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def endpoint(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


def canned(answers):
    def generate(config, prompts):
        assert len(prompts) == len(answers)
        return list(answers), {"generation.decoding": "canned"}
    return generate


def no_sleep(_secs):
    pass


def _config(endpoint, **extra):
    config = {"judge_model": "judge-large", "judge_endpoint": endpoint,
              "prompts": ["What is 2+2?", "Name a colour.", "Say {hi}."],
              "seed": 0, "max_new_tokens": 8, "timeout_secs": 5, "max_retries": 2}
    config.update(extra)
    return config


def _all_output_bytes(directory: Path) -> bytes:
    return b"".join(p.read_bytes() for p in sorted(Path(directory).rglob("*")) if p.is_file())


# ---- scores and rubric -----------------------------------------------------------------

def test_parse_and_normalise():
    assert judge.parse_score("Good.\nSCORE: 7") == 7
    assert judge.parse_score("SCORE: 3 ... revised SCORE: 9") == 9
    assert judge.parse_score("SCORE:10") == 10
    assert judge.parse_score("SCORE: 7.0") == 7
    for bad in ["", None, "seven", "SCORE: 0", "SCORE: 11", "SCORE: 7.5", "score: 7"]:
        assert judge.parse_score(bad) is None, bad
    assert judge.normalise(1) == 0.0
    assert judge.normalise(10) == 1.0
    assert judge.normalise(7) == pytest.approx(6 / 9)


def test_rubric_is_filled_by_replacement_and_checked():
    filled = judge.fill_rubric("Q={prompt} A={response}", "p {response}", "a {prompt} {x}")
    assert filled == "Q=p {response} A=a {prompt} {x}"
    judge.check_rubric(judge.DEFAULT_RUBRIC)
    with pytest.raises(ValueError, match="placeholder"):
        judge.check_rubric("only {prompt}")


def test_endpoint_checks_and_host():
    assert judge.chat_url("http://h:8000/") == "http://h:8000/v1/chat/completions"
    assert judge.endpoint_host("http://h:8000/base") == "h:8000"
    assert judge.endpoint_host("https://judge.example") == "judge.example"
    for bad in ["ftp://h", "h:8000", "http://u:p@h", "http://h/?k=v"]:
        with pytest.raises(ValueError):
            judge.chat_url(bad)


# ---- against the stub --------------------------------------------------------------------

def test_scores_normalise_and_the_block_follows_the_items(tmp_path):
    with Stub([]) as stub:
        report = judge.run(_config(stub.endpoint), tmp_path, api_key=None,
                           generate=canned(["4", "blue", "hi"]), sleep=no_sleep)
    assert report["mean_score"] == pytest.approx(6 / 9)
    assert report["parse_failures"] == 0
    assert report["n_samples"] == 3
    block = report[E.SCORECARD_KEY]
    assert block["schema"] == E.BLOCK_SCHEMA
    assert block["metrics"]["mean_score"]["aggregate"] == E.MEAN
    assert block["metrics"]["mean_score"]["higher_is_better"] is True
    assert block["metrics"]["parse_failure_rate"]["value"] == 0.0
    items = [json.loads(l) for l in (tmp_path / E.ITEMS_FILE).read_text().splitlines()]
    assert block["items"]["n_items"] == len(items) == 3
    assert all(i["id"].startswith("row:") for i in items)
    assert [i["id"] for i in items] == sorted(i["id"] for i in items)
    mean = math.fsum(i["scores"]["mean_score"] for i in items) / len(items)
    assert abs(block["metrics"]["mean_score"]["value"] - mean) <= 1e-12

    # Every request: the chat path, temperature 0, the judge model, the rubric.
    assert len(stub.requests) == 3
    for request in stub.requests:
        assert request["path"] == "/v1/chat/completions"
        assert request["body"]["temperature"] == 0
        assert request["body"]["model"] == "judge-large"
        assert "Authorization" not in request["headers"]
    assert "Say {hi}." in stub.requests[2]["body"]["messages"][0]["content"]

    comparability = block["comparability"]
    assert comparability["judge.model"] == "judge-large"
    assert comparability["judge.endpoint_host"] == stub.endpoint.removeprefix("http://")
    assert comparability["judge.rubric_sha256"] == judge.rubric_sha256(judge.DEFAULT_RUBRIC)
    assert comparability["judge.reported_model"] == "stub-judge-1"
    assert "prompts.sha256" in comparability

    responses = [json.loads(l) for l in (tmp_path / judge.RESPONSES_FILE).read_text().splitlines()]
    assert [r["id"] for r in responses] == [i["id"] for i in items]
    assert {r["response"] for r in responses} == {"4", "blue", "hi"}
    assert all(r["judge_score"] == 7 for r in responses)


def test_a_parse_failure_scores_zero_and_is_counted(tmp_path):
    script = [("reply", "SCORE: 10"), ("reply", "I cannot grade this."), ("reply", "SCORE: 42")]
    with Stub(script) as stub:
        report = judge.run(_config(stub.endpoint), tmp_path, api_key=None,
                           generate=canned(["a", "b", "c"]), sleep=no_sleep)
    assert report["parse_failures"] == 2
    items = [json.loads(l) for l in (tmp_path / E.ITEMS_FILE).read_text().splitlines()]
    scores = sorted(i["scores"]["mean_score"] for i in items)
    assert scores == [judge.FAILURE_SCORE, judge.FAILURE_SCORE, 1.0]
    assert all(v is not None for i in items for v in i["scores"].values())
    assert report["mean_score"] == pytest.approx(1 / 3)
    rate = report[E.SCORECARD_KEY]["metrics"]["parse_failure_rate"]
    assert rate["value"] == pytest.approx(2 / 3)
    assert rate["higher_is_better"] is False


def test_retries_a_500_and_a_timeout(tmp_path):
    waits = []
    script = [("status", 500), ("stall", 10), ("reply", "SCORE: 4")]
    with Stub(script) as stub:
        reply = judge.call_judge(judge.chat_url(stub.endpoint), "m", "c", api_key=None, seed=0,
                                 timeout=0.5, retries=2, sleep=waits.append)
    assert judge.parse_score(reply.text) == 4
    assert len(stub.requests) == 3
    assert waits == [judge.RETRY_BACKOFF_SECS, judge.RETRY_BACKOFF_SECS * 2]


def test_gives_up_after_the_retries_and_never_retries_a_400(tmp_path):
    with Stub([("stall", 10)] * 2) as stub:
        with pytest.raises(judge.JudgeError, match="failed 2 times"):
            judge.call_judge(judge.chat_url(stub.endpoint), "m", "c", api_key=None, seed=0,
                             timeout=0.3, retries=1, sleep=no_sleep)
    with Stub([("status", 400)]) as stub:
        with pytest.raises(judge.JudgeError, match="HTTP 400"):
            judge.call_judge(judge.chat_url(stub.endpoint), "m", "c", api_key=None, seed=0,
                             retries=3, sleep=no_sleep)
        assert len(stub.requests) == 1
    # A run whose judge cannot answer fails: it never scores the outage.
    with Stub([], default=("status", 503)) as stub:
        with pytest.raises(judge.JudgeError):
            judge.run(_config(stub.endpoint, max_retries=1), tmp_path, api_key=None,
                      generate=canned(["a", "b", "c"]), sleep=no_sleep)
    assert not (tmp_path / E.ITEMS_FILE).exists()


def test_key_is_read_from_the_named_env_and_written_nowhere(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(judge, "RETRY_BACKOFF_SECS", 0.0)
    key = "k" + uuid.uuid4().hex
    var = "BLUT_TEST_JUDGE_KEY_" + uuid.uuid4().hex[:8].upper()
    monkeypatch.setenv(var, key)
    out = tmp_path / "out"
    out.mkdir()
    with Stub([("status", 502)]) as stub:
        config = _config(stub.endpoint, api_key_env=var)
        cfg = tmp_path / "judge_config.json"
        cfg.write_text(json.dumps(config))
        rc = judge.main(["--config", str(cfg), "--output", str(out / "eval_report.json")],
                        generate=canned(["a", "b", "c"]))
    assert rc == 0
    assert {r["headers"]["Authorization"] for r in stub.requests} == {f"Bearer {key}"}
    captured = capsys.readouterr()
    assert key not in captured.out and key not in captured.err
    assert key.encode() not in _all_output_bytes(tmp_path)
    assert var.encode() in cfg.read_bytes()  # the name is written; the value never
    report = json.loads((out / "eval_report.json").read_text())
    assert report["mean_score"] == pytest.approx(6 / 9)


def test_a_redirect_does_not_carry_the_key(tmp_path):
    # urllib follows a 302 from a POST as a GET and copies ordinary headers;
    # the key must stay with the judge that was named.
    key = "k" + uuid.uuid4().hex
    with Stub([]) as elsewhere:
        with Stub([("redirect", elsewhere.endpoint + "/v1/chat/completions")]) as stub:
            reply = judge.call_judge(stub.endpoint + "/v1/chat/completions", "judge-large",
                                     "hi", api_key=key, seed=0, timeout=5, retries=0)
    assert stub.requests[0]["headers"]["Authorization"] == f"Bearer {key}"
    assert len(elsewhere.requests) == 1
    assert "Authorization" not in elsewhere.requests[0]["headers"]
    assert reply.text  # the redirect was followed; only the key stayed behind


def test_key_from_stdin_and_a_named_but_unset_key(monkeypatch):
    config = {"api_key_env": "BLUT_TEST_JUDGE_UNSET_" + uuid.uuid4().hex[:8].upper()}
    assert judge.read_api_key(config, from_stdin=True, stdin=io.StringIO("abc\n")) == "abc"
    with pytest.raises(ValueError, match=config["api_key_env"]):
        judge.read_api_key(config, from_stdin=False)
    with pytest.raises(ValueError):
        judge.read_api_key(config, from_stdin=True, stdin=io.StringIO(""))
    assert judge.read_api_key({}, from_stdin=False) is None


def test_a_judge_error_does_not_hold_the_key(tmp_path):
    key = "k" + uuid.uuid4().hex
    with Stub([("status", 401)]) as stub:
        with pytest.raises(judge.JudgeError) as error:
            judge.call_judge(judge.chat_url(stub.endpoint), "m", "c", api_key=key, seed=0,
                             sleep=no_sleep)
    assert key not in str(error.value) and key not in repr(error.value)


# ---- prompts from a dataset ----------------------------------------------------------------

def test_dataset_prompts_and_row_ids(tmp_path):
    rows = [
        {"prompt": "first?"},
        {"messages": [{"role": "system", "content": "be brief"},
                      {"role": "user", "content": "second?"},
                      {"role": "assistant", "content": "the reference"}]},
        {"messages": [{"role": "user", "content": "third?"}]},
        {"prompt": "not read: past n_samples"},
    ]
    path = tmp_path / "eval.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    prompts, comparability = judge.read_prompts({"dataset_path": str(path), "n_samples": 3})
    assert [p.id for p in prompts] == E.row_ids(path)[:3]
    assert prompts[0].text == "first?"
    assert prompts[1].messages[-1] == {"role": "user", "content": "second?"}
    assert "the reference" not in prompts[1].text
    assert prompts[2].text == "third?"
    assert comparability["judge.n_samples"] == "3"
    assert "dataset.sha256" in comparability

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"text": "no prompt here"}) + "\n")
    with pytest.raises(ValueError, match="row 0 has no prompt"):
        judge.read_prompts({"dataset_path": str(bad), "n_samples": 1})


def test_explicit_prompt_ids_follow_the_json_array_rule(tmp_path):
    prompts = ["a", "b", "a"]
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(prompts))
    assert judge.prompt_ids(prompts) == E.row_ids(path)
    assert judge.prompt_ids(prompts)[2].endswith("#2")


# ---- greedy generation with a tiny local model ---------------------------------------------

def test_generation_is_greedy_and_repeatable(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["alpha", "beta", "gamma", "delta"]
    vocab = {"<unk>": 0, "<eos>": 1}
    vocab.update({w: i + 2 for i, w in enumerate(words)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>")
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        n_layer=1, n_head=2, n_embd=16, vocab_size=8, n_positions=64,
        eos_token_id=1, bos_token_id=1))
    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt)
    tokenizer.save_pretrained(ckpt)

    config = {"checkpoint_path": str(ckpt), "device": "cpu", "seed": 3, "max_new_tokens": 5,
              "prompts": ["alpha beta", "gamma"]}
    prompts, _ = judge.read_prompts(config)
    first, comparability = judge.generate_responses(config, prompts)
    again, _ = judge.generate_responses(config, prompts)
    assert first == again
    assert len(first) == 2
    assert comparability["generation.decoding"] == "greedy"
    assert comparability["generation.seed"] == "3"
    assert "tokenizer.sha256" in comparability
