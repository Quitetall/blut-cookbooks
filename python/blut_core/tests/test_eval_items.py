"""The items file and scorecard block writer (blut_core.eval_items).

The engine's docs/SCORECARD.md says a writer is right when it reproduces its
two example files byte for byte; the copies are in tests/contract/ at the
repository root, with their engine commit and digests in CONTRACT.md. A
``mean`` or ``weighted_mean`` value is computed from the items it reports, so
the engine's consistency check holds by construction; ``perplexity`` and
``loss`` are not means of item scores and carry none.
"""
import hashlib
import json
import math
from pathlib import Path

import pytest

from blut_core import eval_items as E

REPO = Path(__file__).resolve().parents[3]
CONTRACT = REPO / "tests" / "contract"
EXAMPLE_BLOCK = CONTRACT / "scorecard_block_v1.example.json"
EXAMPLE_ITEMS = CONTRACT / "items_v1.example.jsonl"


def _example_items():
    return [
        E.Item("doc-00003", {"accuracy": 1, "judge": 1.0, "nll": 1.0}, 2, "b"),
        E.Item("doc-00001", {"accuracy": 0, "judge": None, "nll": 1.25}, 2, "a"),
        E.Item("doc-00000", {"accuracy": True, "judge": 0.75, "nll": 0.5}, 4, "a"),
        E.Item("doc-00002", {"accuracy": 1, "judge": 0.5, "nll": 0.25}, 8, "b"),
    ]


def test_the_writer_reproduces_the_example_files(tmp_path):
    items, entry = E.write_items(tmp_path, _example_items(), cluster_field="document")
    assert (tmp_path / E.ITEMS_FILE).read_bytes() == EXAMPLE_ITEMS.read_bytes()

    nll = E.from_items("nll", items, E.WEIGHTED_MEAN, higher_is_better=False, unit="nats")
    metrics = {
        "accuracy": E.from_items("accuracy", items, E.MEAN, higher_is_better=True),
        "judge": E.from_items("judge", items, E.MEAN, higher_is_better=True),
        "nll": nll,
        "perplexity": E.opaque(math.exp(nll["value"]), 4, higher_is_better=False),
        "toxicity": E.skipped("no judge is configured", E.MEAN),
    }
    block = E.build_block(metrics, entry, {"task_version": "3"},
                          item_metrics=["accuracy", "judge", "nll"])
    assert E.block_bytes(block) == EXAMPLE_BLOCK.read_bytes()


def test_the_example_files_are_the_recorded_copies():
    # CONTRACT.md records these digests; tests/eval_report_v2_contract.rs
    # checks the same two.
    assert hashlib.sha256(EXAMPLE_BLOCK.read_bytes()).hexdigest() == (
        "0d0977894a78f1fabb1ce469145de6a234e9c56a44a4610af8c20978cccc586e")
    assert hashlib.sha256(EXAMPLE_ITEMS.read_bytes()).hexdigest() == (
        "235b8fb954ad2613b20dc67b0060cf99aee7b1d3f0921b15372616f2706c5ec6")


def test_a_null_counts_in_neither_the_value_nor_n():
    judge = E.from_items("judge", E.sort_items(_example_items()), E.MEAN)
    assert judge["n"] == 3 and judge["value"] == 0.75


def test_ids_must_be_unique_and_lines_name_the_same_metrics():
    with pytest.raises(ValueError, match="twice"):
        E.sort_items([E.Item("a", {"m": 1}), E.Item("a", {"m": 0})])
    with pytest.raises(ValueError, match="first item scores"):
        E.sort_items([E.Item("a", {"m": 1}), E.Item("b", {"n": 0})])


def test_items_sort_by_id_in_byte_order():
    items = E.sort_items([E.Item("b", {}), E.Item("B", {}), E.Item("a:10", {}),
                          E.Item("a:9", {})])
    assert [it.id for it in items] == ["B", "a:10", "a:9", "b"]


def test_a_weighted_mean_needs_every_weight():
    with pytest.raises(ValueError, match="no weight"):
        E.from_items("nll", [E.Item("a", {"nll": 1.0})], E.WEIGHTED_MEAN)


def test_a_non_finite_score_is_null_on_its_line_and_non_finite_in_the_block():
    items = [E.Item("a", {"m": float("nan")}), E.Item("b", {"m": 1.0})]
    assert json.loads(E.item_line(items[0]))["scores"] == {"m": None}
    metric = E.from_items("m", items, E.MEAN)
    assert metric["status"] == {"non_finite": {"token": "nan"}} and "value" not in metric
    assert E.opaque(math.inf, 2)["status"] == {"non_finite": {"token": "inf"}}


def test_an_opaque_metric_cannot_have_item_scores():
    with pytest.raises(ValueError, match="opaque"):
        E.build_block({"ppl": E.opaque(2.0, 1)}, {"path": "items.jsonl"},
                      item_metrics=["ppl"])


def test_row_ids_depend_on_the_row_alone(tmp_path):
    a = tmp_path / "a.jsonl"
    a.write_bytes(b'{"text": "x"}\n\n{"text": "y"}\r\n{"text": "x"}\n')
    ids = E.row_ids(a)
    digest = hashlib.sha256(b'{"text": "x"}').hexdigest()[:16]
    assert ids == [f"row:{digest}",
                   "row:" + hashlib.sha256(b'{"text": "y"}').hexdigest()[:16],
                   f"row:{digest}#2"]
    # The same row elsewhere in another file has the same id.
    b = tmp_path / "b.jsonl"
    b.write_bytes(b'{"text": "z"}\n{"text": "x"}\n')
    assert E.row_ids(b)[1] == ids[0]
    arr = tmp_path / "c.json"
    arr.write_text(json.dumps([{"b": 1, "a": "é"}]))
    assert E.row_ids(arr) == [
        "row:" + hashlib.sha256('{"a":"é","b":1}'.encode()).hexdigest()[:16]]


# ---- the ingredients' item sinks ---------------------------------------------

torch = pytest.importorskip("torch")

from blut_core import build_ingredient  # noqa: E402
from blut_core.ingredients.eval._specs import ItemSink  # noqa: E402


def _weighted_mean(items, name):
    pairs = [(it.weight if it.weight is not None else 1.0, it.scores[name])
             for it in items if it.scores[name] is not None]
    return math.fsum(w * s for w, s in pairs) / math.fsum(w for w, _ in pairs)


def _tiny_gpt2():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    return transformers.GPT2LMHeadModel(transformers.GPT2Config(
        n_layer=1, n_head=2, n_embd=16, vocab_size=32, n_positions=16))


def _packed():
    # Three blocks of 6 tokens over four rows; row 3 falls in the dropped tail.
    token_rows = [[0, 0, 0, 1, 1, 1], [1, 1, 2, 2, 2, 2], [2, 2, 2, 2, 2, 2]]
    ids = torch.randint(0, 32, (3, 6), generator=torch.Generator().manual_seed(1))
    batches = [{"input_ids": ids[i:i + 2], "labels": ids[i:i + 2].clone()}
               for i in range(0, 3, 2)]
    return token_rows, batches


def test_perplexity_items_give_the_nll_and_perplexity_is_opaque():
    model = _tiny_gpt2()
    token_rows, batches = _packed()
    sink = ItemSink(4, token_rows)
    legacy = build_ingredient("eval", "perplexity", {})(model, batches, items=sink)
    items = E.sort_items(sink.items([f"row:{i}" for i in range(4)]))
    assert [it.id for it in items] == ["row:0", "row:1", "row:2"]
    # Position j predicts token j + 1: row 0 owns tokens 1, 2 of block 0.
    assert [it.weight for it in items] == [2.0, 4.0, 9.0]
    block = sink.metrics(items)
    nll = block["nll"]
    assert nll["aggregate"] == E.WEIGHTED_MEAN and nll["n"] == 3
    assert abs(nll["value"] - _weighted_mean(items, "nll")) <= 1e-12
    assert abs(nll["value"] - legacy["loss"]) <= 1e-9
    ppl = block["perplexity"]
    assert ppl["aggregate"] == E.OPAQUE and ppl["value"] == math.exp(nll["value"])
    assert sink.item_metrics == ["nll"]
    assert "perplexity" not in items[0].scores


def test_token_accuracy_items_are_weighted_by_predicted_tokens():
    model = _tiny_gpt2()
    token_rows, batches = _packed()
    sink = ItemSink(4, token_rows)
    import blut_core.lm_data as lm_data
    legacy = build_ingredient("eval", "accuracy", {"top_k": (1, 3)})(model, batches, items=sink)
    assert lm_data.is_causal_lm(model)
    items = E.sort_items(sink.items([f"row:{i}" for i in range(4)]))
    block = sink.metrics(items)
    for k in (1, 3):
        name = f"top{k}_acc"
        assert block[name]["aggregate"] == E.WEIGHTED_MEAN
        assert abs(block[name]["value"] - _weighted_mean(items, name)) <= 1e-12
        assert abs(block[name]["value"] - legacy[name]) <= 1e-12


class _Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 3)

    def forward(self, x):
        return self.lin(x)


def test_row_accuracy_is_a_plain_mean_of_zero_one_scores():
    torch.manual_seed(0)
    model = _Classifier()
    x = torch.randn(5, 4)
    y = torch.tensor([0, 1, 2, 1, -100])
    sink = ItemSink(5)
    legacy = build_ingredient("eval", "accuracy", {})(model, [(x[:3], y[:3]), (x[3:], y[3:])],
                                                      items=sink)
    items = E.sort_items(sink.items([f"r{i}" for i in range(5)]))
    # The ignored row is no item.
    assert [it.id for it in items] == ["r0", "r1", "r2", "r3"]
    assert all(it.scores["top1_acc"] in (0.0, 1.0) and it.weight is None for it in items)
    metric = sink.metrics(items)["top1_acc"]
    assert metric["aggregate"] == E.MEAN and metric["n"] == 4
    assert abs(metric["value"] - _weighted_mean(items, "top1_acc")) <= 1e-12
    assert metric["value"] == legacy["top1_acc"]


def test_loss_eval_is_opaque_with_no_items():
    model = _tiny_gpt2()
    ids = torch.randint(0, 32, (4, 8))
    batches = [{"input_ids": ids[i:i + 2], "labels": ids[i:i + 2].clone()} for i in (0, 2)]
    sink = ItemSink(4)
    legacy = build_ingredient("eval", "loss_eval", {})(model, batches, items=sink)
    assert sink.item_metrics == []
    assert sink.items([f"r{i}" for i in range(4)]) == []
    block = sink.metrics([])
    assert block == {"loss": {"status": "measured", "value": legacy["loss"], "n": 4,
                              "aggregate": E.OPAQUE, "higher_is_better": False}}
    full = E.build_block(block, None, {"k": "v"})
    assert "items" not in full
