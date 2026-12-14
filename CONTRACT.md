# Contract

What the cookbooks in this repository promise the BLUT engine and the people
who read their output.

## Eval reports: scorecard block and items

The engine owns the formats: `blut.scorecard-block/v1` and `blut.items/v1`,
in the engine's `docs/SCORECARD.md`. This section holds only what the engine
must not: how this repository's evaluators name their metrics and items.

### The examples

`tests/contract/` holds the engine's two example files, copied verbatim from
the engine repository (Quitetall/blut) at commit
`328c81e3992724b32e7bfe80299368a68cfe271b` (EX-FND):

| File | SHA-256 |
|---|---|
| `scorecard_block_v1.example.json` | `0d0977894a78f1fabb1ce469145de6a234e9c56a44a4610af8c20978cccc586e` |
| `items_v1.example.jsonl` | `235b8fb954ad2613b20dc67b0060cf99aee7b1d3f0921b15372616f2706c5ec6` |

The writer, `python/blut_core/eval_items.py`, reproduces both byte for byte
(`python/blut_core/tests/test_eval_items.py`). `tests/eval_report_v2_contract.rs`
checks the digests and the block's required keys and types at the
`serde_json::Value` level. Deserializing into the engine's typed
`ScorecardBlock` waits until the cookbooks pin an engine release that has it.

### Where the block is

A report puts the block under `"blut.scorecard"`, beside its flat metrics,
which keep their names (`loss`, `perplexity`, `top1_acc`, `tasks.<task>.acc`,
…). The items file is `items.jsonl` in the report's directory. A `mean` or
`weighted_mean` value is computed from the items it reports, never beside them.
The Rust stages pass both files through, after checking the block's keys and
types and the items file's SHA-256 and line count.

### The generic evaluators

`eval_loss`, `evaluate_model`, `evaluate_held_out` and
`evaluate_loaded_dataset` (`python/blut_core/evaluator.py`):

- **Item ids** are dataset rows: `row:<sha256(line)[:16]>`, the first 16 hex
  digits of the SHA-256 of the row's line.
  - JSONL: the line's bytes without its `\n` or `\r\n`. Blank lines are not
    rows, as the loader skips them.
  - A JSON array: the row as
    `json.dumps(row, sort_keys=True, separators=(',', ':'), ensure_ascii=False)`
    in UTF-8.
  - A line that occurs again gets `#2`, `#3`, … in file order.

  An id depends on the row alone, so the same rows give the same ids for any
  model. A row that no metric scored is no item: a row without text, or one
  whose tokens all fell in the tail the packer drops.
- **Packed causal-LM rows.** Training packs rows into blocks of `max_seq_len`
  tokens. Each token belongs to the row it came from, and the EOS after a row
  belongs to that row. A row's item score is the mean over the tokens of that
  row that the model predicts (every position of a block but the first), and
  its `weight` is their count.
- **Metrics:**

  | Ingredient | Metric | Aggregate | Item score |
  |---|---|---|---|
  | `accuracy` | `top<k>_acc` | `mean` with one label per row | 0 or 1 |
  | `accuracy` | `top<k>_acc` | `weighted_mean` with token labels | the row's fraction of tokens predicted, weighted by their count |
  | `perplexity` | `nll` (nats) | `weighted_mean` | the row's mean token NLL, weighted by its predicted tokens |
  | `perplexity` | `perplexity` | `opaque` | none: `exp(nll)` is not a mean |
  | `loss_eval` | `loss` | `opaque` | none: a mean of batch means |

- **Comparability:**
  - `eval.ingredient` (`<kind>:<name>`);
  - `eval.config` (the ingredient's config as canonical JSON);
  - `dataset.sha256` (the dataset file's bytes);
  - `eval.loss`, when a loss was passed;
  - for packed causal-LM rows, `tokenizer.sha256`, `data.text_field` and
    `data.max_seq_len`.

  The tokenizer digest covers the tokenizer files in the tokenizer's
  directory. A tokenizer with no local files (a hub id) is recorded as
  `tokenizer.source` instead.

### lm-evaluation-harness

`eval_lm_harness` (`python/blut_core/lm_harness.py`, lm-eval 0.4.13):

- **Metric names** are `<task>.<metric>`. lm-eval keys a result
  `<metric>,<filter>`: the filter `none` is dropped (`acc,none` is
  `<task>.acc`), and any other filter is written `@<filter>`
  (`exact_match,strict-match` is `<task>.exact_match@strict-match`). The
  report's `tasks` map uses the same rule without the task prefix.
- **Item ids** are `<task>:<doc_id>`, one per document lm-eval scored. Every
  line scores all of the report's item metrics, with `null` for the metrics of
  other tasks.
- **Aggregate.** A metric is `mean` when every per-sample value lm-eval logged
  is a number and their mean is lm-eval's reported value (within 1e-9,
  relative above 1). Anything else is `opaque`: the reported value with no
  item scores. That covers `word_perplexity` and `bits_per_byte`, whose samples
  are pairs lm-eval aggregates as a ratio of sums, and corpus-level scores. A
  group (a task with no samples of its own) stays in `tasks` and has no block
  metric.
- **`higher_is_better`** is lm-eval's own, from its `higher_is_better` map.
  `stderr` is lm-eval's when it is a number.
- **Comparability:**
  - `lm_eval.version`;
  - `lm_eval.task_version.<task>`;
  - `lm_eval.num_fewshot.<task>`;
  - `lm_eval.limit` (`none` when unset);
  - `lm_eval.apply_chat_template` (`true` or `false`);
  - `tokenizer.sha256`, or `tokenizer.source`, as above.
- **Seeds:** `random_seed=0`, `numpy_random_seed=1234`,
  `torch_random_seed=1234` and `fewshot_random_seed=1234`, always passed.
