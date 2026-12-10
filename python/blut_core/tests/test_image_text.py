"""Image-text batches and the image-text LoRA (blut_core.image_text).

The encoding tests are torch-free: a fake processor (characters as tokens, a
two-line chat template, as in KnightLM's tests) stands in for a HuggingFace
one. Two references pin the encoding: the image-text trainer's own
`hf_image_text_data` (rows without masked spans) and KnightLM's
`model/train/segments.encode`, copied below (rows with them).

The model tests build a tiny random Idefics3 (the SmolVLM architecture) and a
byte-level BPE tokenizer in memory, save them to a temporary snapshot and load
them back, so nothing is downloaded. They skip with a message without torch
and transformers; the LoRA tests also need peft, the image tests PIL and the
Idefics3 image processor.
"""
import json
import re
import sys
import textwrap
from pathlib import Path

import pytest

from blut_core import build_ingredient
from blut_core.image_text import ImageTextChat, SegmentError, encode, render
from blut_core.lm_data import IGNORE_INDEX as X

_HF_PY = Path(__file__).resolve().parents[3] / "src/backends/hf_trainer/python"
sys.path.insert(0, str(_HF_PY))
import hf_image_text_data as hf_data  # noqa: E402

# --- fake processor (KnightLM model/serve/test_head.py) ------------------------

IMAGE, EOS, PAD = 319, 318, 317


class FakeTokenizer:
    """Characters as tokens; `<image>` and `<eos>` are one token each."""

    eos_token_id, pad_token_id = EOS, PAD

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for marker, token in (("<image>", IMAGE), ("<eos>", EOS)):
                if text.startswith(marker, i):
                    ids.append(token)
                    i += len(marker)
                    break
            else:
                ids.append(ord(text[i]) if ord(text[i]) < 256 else 63)
                i += 1
        return ids

    def convert_tokens_to_ids(self, token):
        return EOS if token == "<end_of_utterance>" else -1


class FakeProcessor:
    """User turns `<u>...</u>`, assistant turns `<a>...<eos>`."""

    chat_template = True
    tokenizer = FakeTokenizer()

    def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=False):
        out = ""
        for message in chat:
            text = "".join("<image>" if c["type"] == "image" else c["text"] for c in message["content"])
            out += f"<u>{text}</u>" if message["role"] == "user" else f"<a>{text}<eos>"
        return out + ("<a>" if add_generation_prompt else "")


class SpacedProcessor(FakeProcessor):
    """The SmolVLM template writes `Assistant: <reply>`: one space between
    the generation prompt and the reply."""

    def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=False):
        text = super().apply_chat_template(chat, tokenize, add_generation_prompt)
        return text if add_generation_prompt else text.replace("<a>", "<a> ")


class TrailingProcessor(FakeProcessor):
    """Every turn ends with a newline after its end token (SmolVLM's
    `<end_of_utterance>\\n`)."""

    def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=False):
        text = super().apply_chat_template(chat, tokenize, add_generation_prompt)
        return text.replace("</u>", "</u>\n").replace("<eos>", "<eos>\n")


class UpperProcessor(FakeProcessor):
    """A template that rewrites the reply (upper case)."""

    def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=False):
        chat = [dict(m, content=[dict(c, text=c["text"].upper()) if m["role"] == "assistant"
                                  and c["type"] == "text" else c for c in m["content"]])
                for m in chat]
        return super().apply_chat_template(chat, tokenize, add_generation_prompt)


# --- KnightLM's segments.encode (model/train/segments.py at KnightLM 4fbb9e5) ---


def knightlm_encode(prompt, segments, processor, data=hf_data):
    """The reference this module replaces, kept verbatim but for names."""
    completion = "".join(s["text"] for s in segments)
    prompt_ids, ids = data.encode(prompt, completion, processor)
    labels = [X] * len(prompt_ids) + list(ids[len(prompt_ids):])
    if not any(not s["loss"] for s in segments):
        return prompt_ids, ids, labels
    templater = processor if getattr(processor, "chat_template", None) else processor.tokenizer
    tokenizer = processor.tokenizer
    chat = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    prompt_text = templater.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    chat.append({"role": "assistant", "content": [{"type": "text", "text": completion}]})
    text = templater.apply_chat_template(chat, tokenize=False)
    at = text.find(completion, len(prompt_text))
    if not text.startswith(prompt_text) or at < 0 or text[len(prompt_text):at].strip():
        raise ValueError("the chat template does not place the completion verbatim")
    cut = len(prompt_text)
    lead = at - cut

    def boundary(chars):
        part = tokenizer.encode(text[:chars], add_special_tokens=False)
        if ids[: len(part)] != part:
            raise ValueError("a segment boundary falls inside a token")
        return len(part)

    start = boundary(cut)
    assert start == len(prompt_ids)
    for n, seg in enumerate(segments):
        cut += len(seg["text"]) + (lead if n == 0 else 0)
        end = min(boundary(cut), len(ids))
        if not seg["loss"]:
            for i in range(start, end):
                labels[i] = X
        start = end
    if all(x == X for x in labels):
        raise ValueError("no token carries loss")
    return prompt_ids, ids, labels


def seg(text, loss):
    return {"text": text, "loss": loss}


CALL = '<tool_call>{"name":"gives_check","arguments":{"move":"e2e4"}}</tool_call>\n'
RESULT = '<tool_result>{"call":1,"ok":true,"result":{"gives_check":false}}</tool_result>\n'
FINAL = '<tool_call>{"name":"submit_move","arguments":{"move":"e2e4"}}</tool_call>'
READS = [seg(CALL, True), seg(RESULT, False), seg(FINAL, True)]


def chars(text):
    return FakeTokenizer().encode(text)


# --- encoding -------------------------------------------------------------------


def test_label_mask_on_a_hand_built_row():
    prompt_ids, ids, labels = encode("hi", [seg("ab", True), seg("cd", False), seg("e", True)],
                                     FakeProcessor())
    assert prompt_ids == chars("<u>hi</u><a>")
    assert ids == prompt_ids + chars("abcde") + [EOS]
    assert labels == [X] * 12 + [97, 98, X, X, 101, EOS]


def test_the_space_after_the_generation_prompt_trains_with_the_first_span():
    prompt_ids, ids, labels = encode("play", READS, SpacedProcessor())
    n = len(prompt_ids)
    assert ids[n] == ord(" ") and labels[n] == ord(" ")
    masked = [i for i, x in enumerate(labels) if x == X and i >= n]
    first = len(CALL)
    assert masked == list(range(n + 1 + first, n + 1 + first + len(RESULT)))
    assert "".join(chr(ids[i]) for i in masked) == RESULT
    assert (prompt_ids, ids, labels) == knightlm_encode("play", READS, SpacedProcessor())


@pytest.mark.parametrize("processor", [FakeProcessor(), SpacedProcessor(), TrailingProcessor()])
@pytest.mark.parametrize("prompt,completion", [
    ("hi", "ok"), ("what <image> is", "a knight"), ("p", CALL + FINAL), ("long " * 30, "x"),
])
def test_rows_without_masked_spans_equal_the_image_text_trainer(processor, prompt, completion):
    prompt_ids, ids, labels = encode(prompt, {"completion": completion}, processor)
    want_prompt, want_ids = hf_data.encode(prompt, completion, processor)
    assert (prompt_ids, ids) == (want_prompt, want_ids)
    assert labels == hf_data.collate([(want_prompt, want_ids)], PAD)["labels"][0]


@pytest.mark.parametrize("processor", [FakeProcessor(), SpacedProcessor(), TrailingProcessor()])
@pytest.mark.parametrize("segments", [
    READS,
    [seg(CALL, True), seg(RESULT, False), seg(CALL, True), seg(RESULT, False), seg(FINAL, True)],
    [seg("a", True), seg("", False), seg("b", False), seg("c", True)],
    [seg(RESULT, False), seg(FINAL, True)],
])
def test_rows_with_masked_spans_equal_knightlm_segments(processor, segments):
    assert encode("play", segments, processor) == knightlm_encode("play", segments, processor)


def test_template_text_after_the_end_of_turn_is_not_trained():
    prompt_ids, ids, labels = encode("hi", READS, TrailingProcessor())
    assert ids[-1] == EOS and labels[-1] == EOS  # the turn's end is learned ...
    parts = render("hi", READS, TrailingProcessor())
    assert parts[-1] == {"text": "<eos>\n", "loss": True}  # ... the newline after it is cut


def test_render_cuts_the_template_into_prompt_reply_and_end():
    parts = render("hi", READS, SpacedProcessor())
    assert parts == [seg("<u>hi</u><a>", False), seg(" " + CALL, True), seg(RESULT, False),
                     seg(FINAL, True), seg("<eos>", True)]
    assert render("hi", [seg("ok", True)], SpacedProcessor()) == [
        seg("<u>hi</u><a>", False), seg(" ok<eos>", True)]


def test_images_are_placeholders_in_the_prompt_and_carry_no_loss():
    prompt_ids, ids, labels = encode("which piece?", {"completion": "a knight"}, FakeProcessor(),
                                     n_images=2)
    assert prompt_ids[:5] == chars("<u>") + [IMAGE, IMAGE]
    assert all(x == X for x in labels[: len(prompt_ids)])


def test_a_span_boundary_inside_a_token_is_refused():
    with pytest.raises(SegmentError, match="inside a token"):
        encode("p", [seg("see <ima", True), seg("ge> here", False)], FakeProcessor())
    with pytest.raises(ValueError, match="inside a token"):  # the reference refuses it too
        knightlm_encode("p", [seg("see <ima", True), seg("ge> here", False)], FakeProcessor())


def test_a_template_that_rewrites_the_reply_is_refused_only_when_spans_are_masked():
    _, ids, labels = encode("p", {"completion": "ok"}, UpperProcessor())
    assert ids[-3:] == chars("OK") + [EOS] and labels[-3:] == ids[-3:]
    with pytest.raises(SegmentError, match="verbatim"):
        encode("p", [seg("ok", True), seg("result", False)], UpperProcessor())


def test_rows_that_cannot_teach_anything_or_disagree_are_refused():
    with pytest.raises(SegmentError, match="no span of the reply carries loss"):
        encode("p", [seg("result", False), seg("", True)], FakeProcessor())
    with pytest.raises(SegmentError, match="do not join"):
        encode("p", {"completion": "other", "segments": READS}, FakeProcessor())
    with pytest.raises(SegmentError, match="boolean"):
        encode("p", [{"text": "a", "loss": "yes"}], FakeProcessor())


# --- the collate ------------------------------------------------------------------


def rows(*specs):
    """Rows of (prompt, segments) pairs."""
    return [{"prompt": p, "segments": s, "completion": "".join(x["text"] for x in s)} for p, s in specs]


def test_the_collate_pads_and_masks_each_row_by_its_own_segments():
    torch = pytest.importorskip("torch")
    chat = ImageTextChat(FakeProcessor(), seq_len=4096)
    batch_rows = rows(("one", READS), ("two", [seg("ok", True)]))
    batch = chat(batch_rows)
    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert all(v.dtype == torch.long for v in batch.values())
    for i, row in enumerate(batch_rows):
        _, ids, labels = encode(row["prompt"], row, FakeProcessor())
        n = len(ids)
        assert batch["input_ids"][i, :n].tolist() == ids
        assert batch["labels"][i, :n].tolist() == labels
        assert batch["attention_mask"][i].sum() == n
        assert set(batch["labels"][i, n:].tolist()) <= {X}
        assert set(batch["input_ids"][i, n:].tolist()) <= {PAD}


def test_long_rows_follow_the_policy():
    pytest.importorskip("torch")
    short, long = ("s", [seg("ok", True)]), ("l", [seg("x" * 50, True)])
    n_short = len(encode("s", [seg("ok", True)], FakeProcessor())[1])
    drop_row = ImageTextChat(FakeProcessor(), seq_len=n_short)
    assert drop_row(rows(short, long, short))["input_ids"].shape[0] == 2
    assert drop_row(rows(long)) is None  # nothing left: the trainer's skip_none_batches counts it
    assert ImageTextChat(FakeProcessor(), seq_len=n_short, long_rows="drop_batch")(rows(short, long)) is None
    with pytest.raises(ValueError, match="longer than seq_len"):
        ImageTextChat(FakeProcessor(), seq_len=n_short, long_rows="error")(rows(short, long))
    with pytest.raises(ValueError, match="long_rows"):
        ImageTextChat(FakeProcessor(), seq_len=8, long_rows="truncate")


def test_image_rows_are_refused_when_they_cannot_be_processed(tmp_path):
    chat = ImageTextChat(FakeProcessor(), seq_len=4096)
    text_row = rows(("p", [seg("ok", True)]))[0]
    with pytest.raises(ValueError, match="relative path"):
        chat([dict(text_row, images=["a.png"])])
    with pytest.raises(ValueError, match="mixes"):
        chat([dict(text_row, images=[str(tmp_path / "a.png")]), text_row])
    with pytest.raises(ValueError, match="text-only"):
        ImageTextChat(FakeTokenizer(), seq_len=64)([dict(text_row, images=[str(tmp_path / "a.png")])])


# --- a tiny Idefics3, saved and loaded offline ----------------------------------

SPECIAL = ["<|im_start|>", "<end_of_utterance>", "<fake_token_around_image>", "<image>",
           "<global-img>", "<pad>"]
TEMPLATE = (
    "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}"
    "{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}"
    "{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}"
    "{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}"
    "<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}")
HIDDEN, LAYERS, KV = 32, 2, 16
CORPUS = ["User: which piece stands on e4? Assistant: a white knight",
          "the quick brown fox jumps over the lazy dog", "<tool_call> submit_move e2e4 </tool_call>"]


def tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(CORPUS * 4, trainers.BpeTrainer(
        vocab_size=320, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<end_of_utterance>", pad_token="<pad>",
        additional_special_tokens=["<fake_token_around_image>", "<image>", "<global-img>"])
    fast.chat_template = TEMPLATE
    return fast


def tiny_model(tokenizer, seed=0):
    import torch
    from transformers import Idefics3Config, Idefics3ForConditionalGeneration

    torch.manual_seed(seed)
    vocab = len(tokenizer)
    cfg = Idefics3Config(
        vocab_size=vocab, scale_factor=2, image_token_id=tokenizer.convert_tokens_to_ids("<image>"),
        text_config=dict(model_type="llama", vocab_size=vocab, hidden_size=HIDDEN, intermediate_size=64,
                         num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=512),
        vision_config=dict(model_type="idefics3_vision", hidden_size=32, intermediate_size=64,
                           num_hidden_layers=1, num_attention_heads=2, image_size=32, patch_size=8))
    return Idefics3ForConditionalGeneration(cfg).eval()


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    """A text-only snapshot: tiny Idefics3 weights, tokenizer and template."""
    pytest.importorskip("torch", reason="torch is not installed")
    pytest.importorskip("transformers", reason="transformers is not installed")
    pytest.importorskip("tokenizers", reason="tokenizers is not installed")
    path = tmp_path_factory.mktemp("tiny-idefics3")
    tokenizer = tiny_tokenizer()
    tiny_model(tokenizer).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def image_snapshot(tmp_path_factory):
    """The same model with a full Idefics3 processor (needs PIL and the
    Idefics3 image processor)."""
    pytest.importorskip("torch", reason="torch is not installed")
    pytest.importorskip("transformers", reason="transformers is not installed")
    pytest.importorskip("PIL", reason="PIL is not installed")
    try:
        from transformers import Idefics3ImageProcessor, Idefics3Processor
        image_processor = Idefics3ImageProcessor(
            size={"longest_edge": 32}, max_image_size={"longest_edge": 32}, do_image_splitting=False)
    except Exception as e:  # the image processor needs an image backend
        pytest.skip(f"no Idefics3 image processor here: {type(e).__name__}: {e}")
    path = tmp_path_factory.mktemp("tiny-idefics3-images")
    tokenizer = tiny_tokenizer()
    processor = Idefics3Processor(image_processor=image_processor, tokenizer=tokenizer,
                                  image_seq_len=4, chat_template=TEMPLATE)
    tiny_model(tokenizer).save_pretrained(path)
    processor.save_pretrained(path)
    return path


def chat_rows():
    return [
        {"prompt": "which piece stands on e4?", "completion": "a white knight"},
        {"prompt": "play", "segments": [seg("<tool_call> gives_check e2e4 </tool_call>\n", True),
                                        seg("false\n", False),
                                        seg("<tool_call> submit_move e2e4 </tool_call>", True)]},
        {"prompt": "the quick brown fox", "completion": "jumps over the lazy dog"},
        {"prompt": "which piece?", "completion": "the knight"},
    ]


def test_the_data_ingredient_builds_the_collate_from_a_snapshot(snapshot):
    from transformers import AutoTokenizer

    chat = build_ingredient("data", "image_text_chat",
                            {"processor": str(snapshot), "seq_len": 256, "text_only": True})
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    batch = chat(chat_rows())
    for i, row in enumerate(chat_rows()):
        _, ids, labels = encode(row["prompt"], row, tokenizer)
        assert batch["input_ids"][i, : len(ids)].tolist() == ids
        assert batch["labels"][i, : len(ids)].tolist() == labels
    # Row 1: the tool result carries no loss, the calls and the turn's end do.
    trained = tokenizer.decode([t for t in batch["labels"][1].tolist() if t != X])
    assert "false" not in trained and "gives_check" in trained and "submit_move" in trained
    assert trained.endswith("<end_of_utterance>")
    with pytest.raises(ValueError, match="long_rows"):
        build_ingredient("data", "image_text_chat", {"processor": str(snapshot), "long_rows": "cut"})


def test_image_rows_expand_in_the_prompt_and_keep_the_replys_labels(image_snapshot, tmp_path):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText

    for i, colour in enumerate([(200, 20, 20), (20, 200, 20)]):
        Image.new("RGB", (40, 30), colour).save(tmp_path / f"board{i}.png")
    chat = build_ingredient("data", "image_text_chat", {
        "processor": str(image_snapshot), "seq_len": 256, "image_root": str(tmp_path)})
    image_rows = [dict(r, images=[f"board{i % 2}.png"]) for i, r in enumerate(chat_rows())]
    batch = chat(image_rows)
    assert batch["pixel_values"].shape[0] == len(image_rows)
    image_id = chat.processor.tokenizer.convert_tokens_to_ids("<image>")
    for i, row in enumerate(image_rows):
        _, ids, labels = encode(row["prompt"], row, chat.processor, n_images=1)
        n = int(batch["attention_mask"][i].sum())
        got_ids, got_labels = batch["input_ids"][i, :n].tolist(), batch["labels"][i, :n].tolist()
        assert got_ids.count(image_id) == 4  # image_seq_len tokens for the one image
        reply = len(ids) - len(encode(row["prompt"], row, chat.processor, n_images=1)[0])
        assert got_labels[-reply:] == labels[-reply:]  # the reply's labels, carried over
        assert set(got_labels[:-reply]) == {X}  # the prompt, image tokens included
    model = AutoModelForImageTextToText.from_pretrained(image_snapshot, local_files_only=True,
                                                        dtype=torch.float32)
    assert torch.isfinite(model(**batch).loss)
    # A row too long for seq_len is left out, with its pixels.
    longest = int(batch["attention_mask"].sum(dim=1).max())
    short = ImageTextChat(chat.processor, seq_len=longest - 1, image_root=str(tmp_path))
    kept = short(image_rows)
    assert kept["pixel_values"].shape[0] == kept["input_ids"].shape[0] < len(image_rows)


# --- the LoRA model ingredient -------------------------------------------------------


def lora(snapshot, **cfg):
    pytest.importorskip("peft", reason="peft is not installed")
    return build_ingredient("model", "hf_image_text_lora",
                            {"base_model": str(snapshot), "dtype": "float32", "lora_rank": 4,
                             "lora_alpha": 8, **cfg})


def test_lora_parameters_are_the_only_trainable_ones(snapshot):
    from blut_core.lm_data import is_causal_lm

    model = lora(snapshot)
    trainable = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable), sorted(trainable)
    assert all(re.search(r"text_model\.layers\.\d+\.self_attn\.[qv]_proj", n) for n in trainable)
    # q_proj (hidden -> hidden) and v_proj (hidden -> kv) per layer, A and B.
    assert sum(trainable.values()) == LAYERS * 4 * ((HIDDEN + HIDDEN) + (HIDDEN + KV))
    assert is_causal_lm(model), "the stock steps must call a LoRA model with keyword inputs"


def test_a_named_head_trains_beside_the_lora(snapshot):
    model = lora(snapshot, modules_to_save=["lm_head"])
    trainable = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
    heads = {n: k for n, k in trainable.items() if "lora_" not in n}
    assert heads and all("lm_head" in n for n in heads)
    vocab = model.get_output_embeddings().weight.shape[0] if hasattr(model, "get_output_embeddings") else None
    assert sum(heads.values()) == vocab * HIDDEN


def test_the_lora_model_refuses_what_it_cannot_honour(snapshot):
    from blut_core.image_text import sha256_file

    with pytest.raises(ValueError, match="sha256"):
        lora(snapshot, base_sha256="0" * 64)
    assert lora(snapshot, base_sha256=sha256_file(snapshot / "model.safetensors")) is not None
    with pytest.raises(ValueError, match="matches no module"):
        lora(snapshot, lora_target_regex=r"model\.nothing\.here")
    with pytest.raises(ValueError, match="no module of the model"):
        lora(snapshot, modules_to_save=["policy_head"])
    with pytest.raises(ValueError, match="dtype"):
        lora(snapshot, dtype="int8")
    with pytest.raises(ValueError, match="modules_to_save"):
        lora(snapshot, modules_to_save="lm_head")
    with pytest.raises(ValueError, match="trainable_token_indices"):
        lora(snapshot, trainable_token_indices={"model.embed_tokens": [1]})


def test_trainable_token_indices_train_only_the_named_rows(snapshot):
    from transformers import AutoTokenizer

    rows = len(AutoTokenizer.from_pretrained(snapshot, local_files_only=True))
    new = [rows - 3, rows - 2, rows - 1]
    model = lora(snapshot, trainable_token_indices={"embed_tokens": new})
    extra = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n}
    assert sum(extra.values()) == len(new) * HIDDEN, extra
    with pytest.raises(ValueError, match=">="):
        lora(snapshot, trainable_token_indices={"embed_tokens": [rows]})


# --- three steps through the generic trainer -------------------------------------------

USER_CODE = '''
from blut_core import build_ingredient

SNAPSHOT = {snapshot!r}
_chat = None


def collate(rows):
    global _chat
    if _chat is None:
        _chat = build_ingredient("data", "image_text_chat",
                                 {{"processor": SNAPSHOT, "seq_len": 256, "text_only": True}})
    return _chat(rows)


def full_model():
    """No LoRA: the whole tiny model trains (runs without peft)."""
    import torch
    from transformers import AutoModelForImageTextToText
    return AutoModelForImageTextToText.from_pretrained(SNAPSHOT, local_files_only=True,
                                                       dtype=torch.float32)


def token_step():
    """A step that reports its token count beside the loss."""
    def step_fn(model, optimizer, loss_fn, batch):
        optimizer.zero_grad()
        loss = loss_fn(model(**batch), batch)
        loss.backward()
        optimizer.step()
        return {{"loss": loss, "lm_tokens": int(batch["labels"].ne(-100).sum())}}
    return step_fn
'''


@pytest.fixture
def user_code(tmp_path, snapshot, monkeypatch):
    code = tmp_path / "code"
    pkg = code / "itpkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "data.py").write_text(textwrap.dedent(USER_CODE.format(snapshot=str(snapshot))))
    monkeypatch.syspath_prepend(str(code))
    yield code
    for name in [m for m in sys.modules if m.startswith("itpkg")]:
        del sys.modules[name]


def train_config(tmp_path, code, model, step=None, lr=1e-2):
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in chat_rows()))
    return {
        "dataset_path": str(data),
        "output_dir": str(tmp_path / "out"),
        "model": model,
        "loss": {"kind": "loss", "name": "causal_lm", "config": {}},
        "step": step or {"kind": "step", "name": "standard", "config": {}},
        "optimizer": {"kind": "optimizer", "name": "adamw", "config": {"lr": lr}},
        "scheduler": {"kind": "scheduler", "name": "constant", "config": {"warmup_epochs": 0}},
        "collate": "itpkg.data:collate",
        "code_dirs": [str(code)],
        "epochs": 3,
        "batch_size": len(chat_rows()),
        "log_every_steps": 1,
        "shuffle": False,
        "device": "cpu",
        "seed": 0,
    }


def step_losses(out):
    return [float(m.group(1)) for m in re.finditer(r"^\[trainer\] step \d+/3 loss=([0-9.]+)", out, re.M)]


def test_three_lora_steps_lower_the_loss_and_move_only_the_lora(tmp_path, user_code, snapshot, capsys):
    pytest.importorskip("peft", reason="peft is not installed")
    import torch

    import blut_core.trainer as trainer

    config = train_config(tmp_path, user_code, {
        "kind": "model", "name": "hf_image_text_lora",
        "config": {"base_model": str(snapshot), "dtype": "float32", "lora_rank": 8, "lora_alpha": 16}})
    ingredients = trainer.build_all_ingredients(config)
    model = ingredients["model"]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    trainer.train_loop(config, ingredients, trainer.load_dataset(config))
    losses = step_losses(capsys.readouterr().out)
    assert len(losses) == 3 and losses[0] > losses[1] > losses[2], losses
    moved = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert moved and all("lora_" in n for n in moved), sorted(moved)
    assert (tmp_path / "out" / "hf" / "adapter_config.json").is_file(), "the adapter was not saved"


def test_three_full_steps_with_metrics_run_without_peft(tmp_path, user_code, capsys):
    import blut_core.trainer as trainer

    config = train_config(
        tmp_path, user_code,
        {"kind": "model", "name": "python", "config": {"target": "itpkg.data:full_model"}},
        step={"kind": "step", "name": "python", "config": {"target": "itpkg.data:token_step"}},
        lr=1e-3)
    trainer.train_loop(config, trainer.build_all_ingredients(config), trainer.load_dataset(config))
    out = capsys.readouterr().out
    losses = step_losses(out)
    assert len(losses) == 3 and losses[0] > losses[1] > losses[2], losses
    assert re.search(r"^\[trainer\] step 1/3 loss=\S+ lm_tokens=\d+", out, re.M), out
