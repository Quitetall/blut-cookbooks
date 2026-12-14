"""What the evaluators import from the trainer track, pinned.

``blut_core.evaluator`` prepares rows exactly as training does by calling the
trainer's own functions, and the eval ingredients call the standard step's
``_forward``. Those modules belong to the trainer track (CB-1..CB-5), so a
change there could silently change what an eval measures. These tests fail
first instead: a signature or a behaviour the evaluators rely on changed, and
the evaluators must be checked against it.
"""
import inspect

import pytest


def _params(fn):
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]


P = inspect.Parameter


def test_load_dataset_takes_a_config_with_dataset_path(tmp_path):
    from blut_core.trainer import load_dataset

    assert _params(load_dataset) == [("config", P.POSITIONAL_OR_KEYWORD, P.empty)]
    path = tmp_path / "d.jsonl"
    path.write_text('{"text": "a"}\n\n{"text": "b"}\n')
    # Blank lines are skipped: blut_core.eval_items.row_ids skips them too.
    assert load_dataset({"dataset_path": str(path)}) == [{"text": "a"}, {"text": "b"}]


def test_prepare_dataset_signature_and_passthrough():
    from blut_core.trainer import prepare_dataset

    assert _params(prepare_dataset) == [
        ("config", P.POSITIONAL_OR_KEYWORD, P.empty),
        ("rows", P.POSITIONAL_OR_KEYWORD, P.empty),
        ("model", P.POSITIONAL_OR_KEYWORD, P.empty),
    ]
    rows = [{"x": 1}, {"x": 2}]
    dataset, collate, tokenizer = prepare_dataset({}, rows, object())
    # Not a causal LM: one example per row, in order, so example i is row i.
    assert dataset is rows and tokenizer is None
    assert collate([rows[0]]) == [rows[0]]


def test_forward_signature():
    from blut_core.ingredients.step._specs import _forward

    assert _params(_forward) == [
        ("model", P.POSITIONAL_OR_KEYWORD, P.empty),
        ("batch", P.POSITIONAL_OR_KEYWORD, P.empty),
    ]
    assert _forward(lambda batch: ("called", batch), [1]) == ("called", [1])


def test_packing_is_what_the_evaluators_row_map_repeats():
    from blut_core import lm_data

    class Tok:
        eos_token_id = 0

        def __call__(self, texts, add_special_tokens=True):
            assert add_special_tokens is False
            return {"input_ids": [[len(t)] * len(t.split()) for t in texts]}

    rows = [{"text": "a b"}, {"text": " "}, {"other": 1}, {"text": "c d e"}]
    texts = lm_data.texts_from_rows(rows, "text")
    assert texts == ["a b", "c d e"]
    blocks = lm_data.pack_token_blocks(texts, Tok(), 3)
    assert blocks == [[3, 3, 0], [5, 5, 5]]

    from blut_core.evaluator import packed_token_rows
    assert packed_token_rows(rows, Tok(), "text", 3, blocks) == [[0, 0, 0], [3, 3, 3]]
    with pytest.raises(RuntimeError, match="row map"):
        packed_token_rows(rows, Tok(), "text", 3, [[3, 3, 0], [5, 5, 4]])
