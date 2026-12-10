"""Unit tests for blut_core.lm_data: causal-LM packing and per-row segments.

Torch-free by design: a fake tokenizer stands in for a HuggingFace one, so
these run anywhere the package imports.
"""
import pytest

from blut_core.lm_data import (
    IGNORE_INDEX,
    Batcher,
    SegmentEncoder,
    SegmentError,
    check_segments,
    encode_segments,
    loss_runs,
    pack_token_blocks,
    pad_examples,
    row_segments,
    texts_from_rows,
    token_boundaries,
)


class _CharTokenizer:
    """One token per character, code point as id; EOS is 0."""

    eos_token_id = 0

    def __call__(self, texts, add_special_tokens=True):
        assert add_special_tokens is False, "packing must not add BOS/EOS per text"
        return {"input_ids": [[ord(c) for c in t] for t in texts]}


# --- texts_from_rows -----------------------------------------------------------

def test_texts_from_rows_drops_blank_and_non_text_rows():
    rows = [{"text": "ab"}, {"text": "   "}, {"text": ""}, {"other": "x"},
            {"text": 5}, "not a dict", {"text": "cd"}]
    assert texts_from_rows(rows, "text") == ["ab", "cd"]


def test_texts_from_rows_raises_when_nothing_is_text():
    # Training a causal LM on zero tokens is the silent success lm_data
    # exists to prevent: it must be an error, not an empty list.
    with pytest.raises(ValueError, match="text_field"):
        texts_from_rows([{"text": ""}, {"body": "x"}], "text")


def test_texts_from_rows_reads_the_named_field():
    assert texts_from_rows([{"body": "hi"}], "body") == ["hi"]


# --- pack_token_blocks ---------------------------------------------------------

def test_pack_joins_texts_with_eos_and_cuts_full_blocks():
    blocks = pack_token_blocks(["ab", "cd"], _CharTokenizer(), block_size=3)
    # stream: a b EOS c d EOS -> two full blocks of 3
    assert blocks == [[97, 98, 0], [99, 100, 0]]


def test_pack_drops_the_trailing_partial_block():
    blocks = pack_token_blocks(["abcd"], _CharTokenizer(), block_size=2)
    # stream: a b c d EOS (5 tokens) -> two full blocks, lone EOS dropped
    assert blocks == [[97, 98], [99, 100]]
    assert all(len(b) == 2 for b in blocks)


def test_pack_keeps_a_corpus_shorter_than_one_block():
    assert pack_token_blocks(["ab"], _CharTokenizer(), block_size=64) == [[97, 98, 0]]


def test_pack_rejects_a_block_too_small_to_predict_from():
    with pytest.raises(ValueError, match="block_size"):
        pack_token_blocks(["abc"], _CharTokenizer(), block_size=1)


def test_pack_rejects_a_corpus_with_nothing_to_predict():
    class _Empty(_CharTokenizer):
        eos_token_id = None

        def __call__(self, texts, add_special_tokens=True):
            return {"input_ids": [[] for _ in texts]}

    with pytest.raises(ValueError, match="at least two"):
        pack_token_blocks(["x"], _Empty(), block_size=4)


# --- segments ------------------------------------------------------------------

X = IGNORE_INDEX


class _MergingTokenizer(_CharTokenizer):
    """Character tokens, except that "ab" is one token (id 500): a boundary
    between its a and b falls inside a token."""

    def __call__(self, texts, add_special_tokens=True):
        assert add_special_tokens is False
        out = []
        for t in texts:
            ids, i = [], 0
            while i < len(t):
                if t.startswith("ab", i):
                    ids.append(500)
                    i += 2
                else:
                    ids.append(ord(t[i]))
                    i += 1
            out.append(ids)
        return {"input_ids": out}


class _EncodeOnly:
    """A tokenizer with `encode` and no `__call__` (KnightLM's test fakes)."""

    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(c) for c in text]


def seg(text, loss):
    return {"text": text, "loss": loss}


def test_encode_segments_masks_exactly_the_loss_false_spans():
    ids, labels = encode_segments([seg("ab", True), seg("cd", False), seg("e", True)], _CharTokenizer())
    assert ids == [97, 98, 99, 100, 101]
    assert labels == [97, 98, X, X, 101]


def test_the_text_is_tokenized_once_as_a_whole():
    # "a" + "b" as two spans with loss still tokenize as the one token "ab".
    ids, labels = encode_segments([seg("a", True), seg("b", True), seg("c", False)],
                                  _MergingTokenizer())
    assert ids == [500, 99]
    assert labels == [500, X]


def test_a_flag_change_inside_a_token_is_refused():
    with pytest.raises(SegmentError, match="inside a token"):
        encode_segments([seg("xa", True), seg("bc", False)], _MergingTokenizer())


def test_a_row_without_a_loss_token_is_refused():
    with pytest.raises(SegmentError, match="no token carries loss"):
        encode_segments([seg("ab", False), seg("", True)], _CharTokenizer())


def test_loss_runs_merge_neighbours_with_the_same_flag():
    runs = loss_runs([seg("ab", True), seg("c", True), seg("de", False), seg("", False), seg("f", True)])
    assert runs == [(3, True), (5, False), (6, True)]


def test_token_boundaries_name_the_token_index_of_each_cut():
    ids, at = token_boundaries("xabc", [1, 3], _MergingTokenizer())
    assert ids == [120, 500, 99]
    assert at == {0: 0, 1: 1, 3: 2, 4: 3}
    with pytest.raises(SegmentError, match="character 2"):
        token_boundaries("xabc", [2], _MergingTokenizer())


def test_an_encode_only_tokenizer_works_too():
    ids, labels = encode_segments([seg("ab", False), seg("c", True)], _EncodeOnly())
    assert (ids, labels) == ([97, 98, 99], [X, X, 99])


@pytest.mark.parametrize("bad", [
    None, [], "text", [{"text": "a"}], [{"text": "a", "loss": "false"}],
    [{"text": 3, "loss": True}], ["a"],
])
def test_malformed_segments_are_refused(bad):
    with pytest.raises(SegmentError):
        check_segments(bad)


def test_row_segments_reads_segments_or_the_completion():
    spans = [seg("call", True), seg("result", False)]
    assert row_segments({"segments": spans, "completion": "callresult"}) == spans
    assert row_segments({"segments": spans}) == spans
    assert row_segments({"completion": "hi"}) == [seg("hi", True)]
    assert row_segments({"reply": [seg("a", True)]}, segments_field="reply") == [seg("a", True)]


def test_row_segments_refuses_a_reply_whose_copies_disagree():
    with pytest.raises(SegmentError, match="do not join"):
        row_segments({"segments": [seg("call", True)], "completion": "other"})
    with pytest.raises(SegmentError, match="neither"):
        row_segments({"prompt": "p"})


def test_segment_encoder_masks_the_prompt_and_appends_eos_with_loss():
    encode = SegmentEncoder(_CharTokenizer())
    ids, labels = encode({"prompt": "p", "segments": [seg("a", True), seg("r", False), seg("b", True)]})
    assert ids == [112, 97, 114, 98, 0]
    assert labels == [X, 97, X, 98, 0]
    assert SegmentEncoder(_CharTokenizer(), eos=False)({"completion": "a"}) == ([97], [97])


def test_pad_examples_pads_right_with_ignored_labels():
    cols = pad_examples([([1, 2, 3], [X, 2, 3]), ([4], [4])], pad_id=9)
    assert cols == {
        "input_ids": [[1, 2, 3], [4, 9, 9]],
        "attention_mask": [[1, 1, 1], [1, 0, 0]],
        "labels": [[X, 2, 3], [4, X, X]],
    }
    with pytest.raises(ValueError, match="labels"):
        pad_examples([([1, 2], [1])], pad_id=0)


def _row(n, masked=0):
    """A row of `n` loss characters followed by `masked` result characters."""
    return {"segments": [seg("a" * n, True), seg("r" * masked, False)]}


def test_batcher_keeps_each_rows_segments_and_drops_long_rows():
    rows = [_row(2, 1), _row(9), _row(3), _row(1, 2), _row(2), _row(4)]
    batcher = Batcher(rows, SegmentEncoder(_CharTokenizer(), eos=False), batch_size=2, seq_len=4)
    first = batcher.next_batch()
    assert first == [([97, 97, 114], [97, 97, X]), ([97, 97, 97], [97, 97, 97])]
    assert (batcher.rows_read, batcher.dropped_long) == (3, 1)  # the 9-token row was read and dropped
    second = batcher.next_batch()
    assert second == [([97, 114, 114], [97, X, X]), ([97, 97], [97, 97])]
    # One row left: a short tail is not a batch.
    assert batcher.next_batch() is None
    assert (batcher.rows_read, batcher.dropped_long) == (6, 1)


def test_batcher_iterates_full_batches_and_validates_its_settings():
    rows = [_row(1) for _ in range(5)]
    batches = list(Batcher(rows, SegmentEncoder(_CharTokenizer(), eos=False), batch_size=2, seq_len=8))
    assert [len(b) for b in batches] == [2, 2]
    with pytest.raises(ValueError, match="batch_size"):
        Batcher(rows, SegmentEncoder(_CharTokenizer()), batch_size=0, seq_len=8)
    with pytest.raises(ValueError, match="seq_len"):
        Batcher(rows, SegmentEncoder(_CharTokenizer()), batch_size=1, seq_len=1)
