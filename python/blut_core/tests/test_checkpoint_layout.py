"""Checkpoint layouts, and the evaluator end to end on each.

The evaluator looked for ``<ckpt>/hf`` only, so ``eval_loss`` and
``evaluate_held_out`` refused every checkpoint the HF backend writes: a full
model saved at the root (``trainer.save_model``), or a LoRA adapter.
"""
import json
import math

import pytest

from blut_core import checkpoint_layout as L
from blut_core import eval_items as E


def test_detection_order_and_refusal(tmp_path):
    both = tmp_path / "both"
    (both / "hf").mkdir(parents=True)
    (both / "config.json").write_text("{}")
    assert L.detect(both).kind == L.HF
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "adapter_config.json").write_text('{"base_model_name_or_path": "b"}')
    assert L.detect(root) == L.CheckpointLayout(L.ROOT, root)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"base_model_name_or_path": "org/b"}')
    assert L.detect(adapter) == L.CheckpointLayout(L.ADAPTER, adapter, base_model="org/b")
    assert L.detect(adapter).tokenizer_source == "org/b"
    nothing = tmp_path / "nothing"
    nothing.mkdir()
    (nothing / "model.pt").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        L.detect(nothing)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        L.detect(bad)


def test_tokenizer_digest_covers_the_tokenizer_files_only(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    (a / "tokenizer.json").write_text("{}")
    first = L.tokenizer_sha256(a)
    (a / "model.safetensors").write_bytes(b"weights")
    assert L.tokenizer_sha256(a) == first
    (a / "tokenizer_config.json").write_text("{}")
    assert L.tokenizer_sha256(a) != first
    assert L.tokenizer_sha256(tmp_path / "missing") is None
    assert L.tokenizer_comparability("org/x") == {"tokenizer.source": "org/x"}


# ---- end to end through the evaluator ------------------------------------------

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

WORDS = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta"]


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<unk>": 0, "<eos>": 1}
    vocab.update({w: i + 2 for i, w in enumerate(WORDS)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>")


def _model():
    torch.manual_seed(0)
    return transformers.GPT2LMHeadModel(transformers.GPT2Config(
        n_layer=1, n_head=2, n_embd=16, vocab_size=16, n_positions=32,
        eos_token_id=1, bos_token_id=1))


def _dataset(tmp_path):
    rows = [" ".join(WORDS[(i + j) % 8] for j in range(3 + i % 4)) for i in range(7)]
    path = tmp_path / "eval.jsonl"
    path.write_text("".join(json.dumps({"text": t}) + "\n" for t in rows))
    return path


def _evaluate(tmp_path, ckpt, name="perplexity"):
    from blut_core import evaluator

    out = tmp_path / f"out-{ckpt.name}-{name}"
    out.mkdir()
    config = {"checkpoint_path": str(ckpt), "dataset_path": str(_dataset(tmp_path)),
              "eval": {"kind": "eval", "name": name, "config": {}}, "batch_size": 2,
              "device": "cpu", "text_field": None, "max_seq_len": 8}
    return evaluator.evaluate(config, report_dir=out), out


def _check_nll_report(metrics, out):
    assert math.isfinite(metrics["perplexity"])
    block = metrics[E.SCORECARD_KEY]
    items = [json.loads(line) for line in (out / E.ITEMS_FILE).read_text().splitlines()]
    assert block["items"]["n_items"] == len(items) > 0
    assert all(item["id"].startswith("row:") for item in items)
    weighted = math.fsum(i["weight"] * i["scores"]["nll"] for i in items) / math.fsum(
        i["weight"] for i in items)
    assert abs(block["metrics"]["nll"]["value"] - weighted) <= 1e-12
    assert abs(block["metrics"]["nll"]["value"] - metrics["loss"]) <= 1e-9
    assert block["metrics"]["perplexity"]["aggregate"] == "opaque"
    assert "tokenizer.sha256" in block["comparability"]
    return block


def test_hf_subdir_layout(tmp_path):
    ckpt = tmp_path / "generic"
    _model().save_pretrained(ckpt / "hf")
    _tokenizer().save_pretrained(ckpt / "hf")
    (ckpt / "model.pt").write_bytes(b"")
    metrics, out = _evaluate(tmp_path, ckpt)
    _check_nll_report(metrics, out)


def test_root_layout(tmp_path):
    ckpt = tmp_path / "root"
    _model().save_pretrained(ckpt)
    _tokenizer().save_pretrained(ckpt)
    metrics, out = _evaluate(tmp_path, ckpt)
    block = _check_nll_report(metrics, out)
    # Same weights and rows in another layout: the same measurement.
    other = tmp_path / "again"
    _model().save_pretrained(other / "hf")
    _tokenizer().save_pretrained(other / "hf")
    again, out2 = _evaluate(tmp_path, other)
    assert (out2 / E.ITEMS_FILE).read_bytes() == (out / E.ITEMS_FILE).read_bytes()
    assert again[E.SCORECARD_KEY] == block


def test_adapter_layout(tmp_path):
    peft = pytest.importorskip("peft")
    base = tmp_path / "base"
    _model().save_pretrained(base)
    _tokenizer().save_pretrained(base)
    lora = peft.get_peft_model(
        transformers.AutoModelForCausalLM.from_pretrained(str(base)),
        peft.LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"], init_lora_weights=False))
    adapter = tmp_path / "adapter"
    lora.save_pretrained(adapter)
    _tokenizer().save_pretrained(adapter)
    assert L.detect(adapter).kind == L.ADAPTER
    metrics, out = _evaluate(tmp_path, adapter)
    _check_nll_report(metrics, out)
    # The adapter changes the weights, so it is not the base's measurement.
    base_metrics, _ = _evaluate(tmp_path, base)
    assert base_metrics["loss"] != metrics["loss"]


def test_token_accuracy_end_to_end(tmp_path):
    ckpt = tmp_path / "acc"
    _model().save_pretrained(ckpt)
    _tokenizer().save_pretrained(ckpt)
    metrics, out = _evaluate(tmp_path, ckpt, name="accuracy")
    block = metrics[E.SCORECARD_KEY]
    items = [json.loads(line) for line in (out / E.ITEMS_FILE).read_text().splitlines()]
    weighted = math.fsum(i["weight"] * i["scores"]["top1_acc"] for i in items) / math.fsum(
        i["weight"] for i in items)
    assert abs(block["metrics"]["top1_acc"]["value"] - weighted) <= 1e-12
    assert abs(block["metrics"]["top1_acc"]["value"] - metrics["top1_acc"]) <= 1e-12
