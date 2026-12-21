# BLUT Cookbooks

Reusable cookbooks for the [BLUT](https://github.com/Quitetall/blut) ML
orchestrator: concrete stages, training backends, recipes, and the Python
runtime they launch.

| Crate | Binary | What it holds |
|---|---|---|
| `blut-cookbook-standard` | `blut-standard` | Generic-LLM stages (materialize, filter, split, SFT/DPO training, LoRA merge, GGUF conversion, evaluation, the adapters that put a dataset behind the engine's checks) and the `hf_trainer` and `lamu` training backends |
| `blut-cookbook-core` | `blut-core` | Generic ML recipes — `train_from_dataset`, `finetune_pretrained`, `eval_only` — built from swappable Python ingredients |
| `blut-cookbook-sampling` | `blut-sampling` | Which rows a run sees: seeded mixtures by ratio or count, train/eval splits that keep groups whole, stratified samples, each with a report of what it took from where |

`python/blut_core` is the Python runtime both crates launch: the ingredient
registry (models, optimizers, schedulers, losses, training steps), the generic
trainer, and the run context, metric log, and checkpoint contract. Install it,
or put this repository's `python` directory on `PYTHONPATH`.

The engine comes from crates.io (`blut = "=0.3.0-alpha.2"`); this repository
builds with no sibling checkouts. LamQuant may add untracked local Cargo
overrides for editable development.

## Build and test

```sh
cargo test --workspace --all-targets --locked
PYTHONPATH=python python -m pytest -q python
```

CI runs both, plus `rustfmt`, `clippy -D warnings`, `cargo-deny` (advisories,
licenses, sources), and a compile check on the declared minimum Rust
version, 1.100.

## Train a model

`train_from_dataset` loads a HuggingFace dataset, splits it, trains, and
evaluates. For a HuggingFace causal LM, text rows are tokenized with the
model's own tokenizer and packed into fixed-length blocks; use the `causal_lm`
loss.

```sh
blut-core recipe run train_from_dataset --args '{
  "hf_name": "Salesforce/wikitext", "subset": "wikitext-2-raw-v1", "max_samples": 2000,
  "model":     {"kind": "model", "name": "from_pretrained",
                "config": {"model_name": "HuggingFaceTB/SmolLM2-135M"}},
  "optimizer": {"kind": "optimizer", "name": "adamw", "config": {"lr": 1e-4}},
  "scheduler": {"kind": "scheduler", "name": "constant", "config": {}},
  "loss":      {"kind": "loss", "name": "causal_lm", "config": {}},
  "epochs": 1, "batch_size": 8, "max_seq_len": 256
}'
```

`blut-core recipe show train_from_dataset` prints the full argument schema.

The `constant`, `cosine`, `linear` and `wsd` schedulers set each epoch's learning
rate before that epoch trains. Their warmup is in epochs and starts with the
first one: `constant` defaults to `warmup_epochs: 5`, so the run above, at one
epoch, trains at a fifth of the optimizer's `lr`. Set `"warmup_epochs": 0` for
none.

`per_step` schedules by optimizer step instead: `linear`, `cosine`, `constant`
or `constant_with_warmup`, with the same curves as `transformers.get_scheduler`.

```json
{"kind": "scheduler", "name": "per_step",
 "config": {"schedule": "cosine", "warmup_ratio": 0.03}}
```

It advances when the optimizer steps, so a step that accumulates gradients
moves it once per update, and a resumed run continues from the step it stopped
at. Its length defaults to the run's optimizer steps, which the trainer counts
once the data loader exists:

- one per batch, by default;
- one per window with `grad_accum` (an epoch's last, shorter window counts as
  one), so `ceil(batches per epoch / grad_accum)` per epoch;
- one per `accumulation_steps` batches with the `gradient_accumulation` step;
- capped by `max_steps`.

A custom step that accumulates on its own should set `total_steps`; a run that
ends with the schedule at a different step prints a warning.

## Optimizer steps, EMA and output options

`train_model` and `train_model_on_split` take these options in their stage
arguments. They are not in the `train_from_dataset` recipe's schema (`recipe
show` lists only that recipe's own arguments), so they are set in a plan file
with `blut-core plan run <file>`, and `blut-core plan check <file>` refuses an
unknown argument before anything runs. A run that sets none of them has the
arguments, cache key and checkpoint fingerprint it had before they existed.

```json
{
  "name": "sft_accum",
  "nodes": [
    {"stage": "load_dataset", "args": {"path": "data/train.jsonl"}},
    {"stage": "train_model", "args": {
      "model":     {"kind": "model", "name": "from_pretrained",
                    "config": {"model_name": "HuggingFaceTB/SmolLM2-135M"}},
      "optimizer": {"kind": "optimizer", "name": "adamw", "config": {"lr": 1e-4}},
      "scheduler": {"kind": "scheduler", "name": "per_step",
                    "config": {"schedule": "cosine", "warmup_ratio": 0.03}},
      "loss":      {"kind": "loss", "name": "causal_lm", "config": {}},
      "step":      {"kind": "step", "name": "token_weighted",
                    "config": {"max_grad_norm": 1.0}},
      "ema":       {"kind": "ema", "name": "exponential", "config": {"decay": 0.999}},
      "epochs": 3, "batch_size": 8, "max_seq_len": 256,
      "grad_accum": 4, "max_steps": 500,
      "min_vram_mib": 20000
    }}
  ],
  "edges": [[0, 1]]
}
```

| Argument | Meaning |
|---|---|
| `grad_accum` | Accumulate gradients over this many batches per optimizer step. Each batch's loss is divided by its window's length (an epoch's last, shorter window by its own), the optimizer steps once per window, and steps, checkpoints, `max_steps` and the schedulers then count windows. Needs a step that takes a window: `standard`, `token_weighted`, or a `python` step that declares one. The `mixed_precision` and `gradient_accumulation` steps accumulate or scale on their own and are refused with it. Under DDP every micro-batch but a window's last skips the gradient all-reduce |
| `max_steps` | Stop after this many steps: optimizer steps (windows) with `grad_accum`, batches without it. Asking for more than the epochs hold is refused. With the `gradient_accumulation` step it is refused too; use `grad_accum` with the `standard` step. A per-step scheduler is sized to it. Unset: every epoch runs to its end |
| `ema` | An `ema` ingredient (`exponential` with a `decay`, or `model_average`), updated after every optimizer step that really ran, and written to `ema.pt` beside `model.pt`. A buffer the average does not carry (running statistics) is taken from the trained model |

Both the `standard` and the `token_weighted` step clip the gradient, and with
`grad_accum` the clip runs once per window, on the window's whole gradient.
`standard` takes `max_grad_norm` (default 1.0, off at 0) and `grad_clip_value`.
`token_weighted` weights each micro-batch's loss by its loss tokens, the
labels in `labels_key` (default `labels`; a dotted key reaches into a nested
batch) that are not `ignore_index` (default -100): the window loss is
`sum(loss_i * n_i) / N`, the arithmetic of the HuggingFace image-text loop. It
clips by `max_grad_norm` and, unlike `standard`, raises on a non-finite norm
(`error_if_nonfinite`, default true). A window with no loss tokens is
refused.

The output and resource options:

| Argument | Meaning |
|---|---|
| `trainable_only` | Write only the trainable state into the mid-stage checkpoints and `model.pt`: every parameter with `requires_grad` (with its optimizer state, in a checkpoint) and every buffer. The frozen parameters are recorded by name, shape and dtype, and a resume refuses a model whose frozen base differs or whose trainable set differs from the checkpoint's. For an adapter or head on a large frozen base: the model ingredient rebuilds the base. Refused with `ema` and with distributed FSDP |
| `export` | After training, export the model into `checkpoint/export/` with a `checkpoint` ingredient: `save_adapter` (a peft model's adapter), `merge_lora` (the LoRA merged into its base and saved as a standalone model), or `python` (a factory in `code_dirs` returning `export(model, export_dir, summary)`). Rank 0 runs it once, after `model.pt` and `hf/` are written; a failed export fails the stage. Refused with distributed FSDP, and a `python` export needs `code_dirs` |
| `min_vram_mib` | Free VRAM, in MiB, that each GPU granted to the stage must have. It goes into the stage's GPU request, where the engine's admission reads it; the trainer never sees it. At least 1, and refused on a `cpu` run. Unset: any device |

```json
{"model":  {"kind": "model", "name": "lora_adapter",
            "config": {"base_model": "HuggingFaceTB/SmolLM2-135M", "r": 8}},
 "trainable_only": true,
 "export": {"kind": "checkpoint", "name": "save_adapter", "config": {}}}
```

(Those three keys go in the `train_model` arguments beside the optimizer,
scheduler, loss and `epochs` of the plan above.)

## Guarding a dataset

The engine's `check_jsonl` (row-count bounds) and `assert` (a scalar
predicate) stages stop a plan before bad data reaches training. They take the
engine's `checks.jsonl` artifact, and the data stages here emit
`dataset.jsonl`, so a guard sits between `to_checks_jsonl` and
`from_checks_jsonl`:

```text
load_dataset → to_checks_jsonl → check_jsonl → from_checks_jsonl → split_train_eval
```

Neither adapter copies the file. `from_checks_jsonl` hands on the row count the
guard enforced (non-blank lines, as `load_dataset` counts them), so the
consumer gets the dataset it would have had without the guard. Put the guard
on the path to the consumer, as here: a guard on a side branch does not stop
the consumer.

`crates/blut-cookbook-core/examples/guarded_dataset.json` is this plan as a
declared recipe. Set its dataset path and row bounds, then:

```sh
blut-core recipe declare crates/blut-cookbook-core/examples/guarded_dataset.json --run
blut-core results <job> --checks
```

With `on_breach: "block"` (the default) a breach fails the guard and nothing
after it runs; `"warn"` records the breach and continues. `check_jsonl` checks
only the row count, so a malformed row that keeps the count in bounds passes.
`assert` compares the `actual` value written in its arguments; nothing feeds
it a measured one. Compiled recipes of either backend can use the same stages.

## Sampling a dataset

`blut-cookbook-sampling` has three stages. Each is seeded, copies the rows it
keeps byte for byte, and writes a JSON report beside its output.

- `mix_datasets` draws from several JSONL datasets, given as registered names or
  paths. Give every source `rows`, or every source a `weight` plus `total_rows`;
  with weights and no total, it takes the largest mixture the sources can fill
  without repeating a row. A source asked for more rows than it holds is
  refused unless `upsample` is set. `mix.json` records each source's path,
  sha256, rows available and rows taken. When every source names a `licence`,
  `metadata.json` holds the `{"sources": [...]}` declaration BLUT's dataset
  registry reads, so the mixture can be registered with its licences.
- `group_split` splits train from eval so that rows sharing a value in any of
  `keys` land on the same side, then checks that no value is on both.
  `split.json` reports the largest group: if one group holds most of the rows,
  a key joins too much and the split cannot reach its target.
- `sample_rows` takes `rows` or a `fraction` without repeats, optionally keeping
  each value of `stratify_by` at its share.

```sh
blut-sampling recipe run mix_and_split --args '{
  "mix": {"seed": 1, "total_rows": 100000, "sources": [
    {"id": "games",  "registered_name": "games-2026-09", "weight": 0.5, "licence": "CC0-1.0"},
    {"id": "rules",  "path": "/data/rules.jsonl",        "weight": 0.3, "licence": "CC0-1.0"},
    {"id": "book",   "path": "/data/book.jsonl",         "weight": 0.2, "licence": "LicenseRef-public-domain-us"}]},
  "split": {"keys": ["game_id", "position"], "eval_ratio": 0.05, "seed": 1}
}'
```

`mix_datasets` takes no input artifact, so its cache key is its arguments: a
file changed in place under the same path is not noticed by a cached run. A
registered source is checked against its registered sha256 whenever the stage
runs; give a path source `expect_sha256` to put its bytes in the key.

## Distributed training

Set `nproc_per_node` for several GPUs on one machine. Set `nnodes` as well to
span machines; every node then needs the rendezvous in its environment:

| Variable | Meaning |
|---|---|
| `MASTER_ADDR` | Address of the rank-0 node — required |
| `NODE_RANK` | This node's index, `0` to `nnodes - 1` — required |
| `MASTER_PORT` | Rendezvous port; defaults to `29500` |

For a manual launch, run the same recipe on every node with its own
`NODE_RANK`. A missing `MASTER_ADDR` or `NODE_RANK` fails the stage immediately
rather than leaving each node waiting at a rendezvous of its own.

With `--launcher slurm`, run the recipe once, from a host that can submit jobs.
Each training stage becomes one `srun` step with `--nodes=<nnodes>`, one task per
node, and `--gpus-per-node=<nproc_per_node>` unless `device` is `cpu`. Every
node takes its rank from `SLURM_NODEID` and the coordinator from the first host
in the allocation (or `MASTER_ADDR`, if set). The step is named
`blut-<job>-<node>`, the name the engine records with the BLUT job, so
`blut-core cancel` can stop it and `plan resume` can see it after the process
that submitted it is gone. `BLUT_SLURM_PARTITION`, `_MEM`,
`_CPUS`, `_TIME` and `_GPUS` pass through. A `BLUT_SLURM_NODES` or
`_NTASKS_PER_NODE` that contradicts the stage is an error. The job directory
must be on a filesystem every node can read. This holds for `train_model`,
`hf_sft_train`, `hf_dpo_train`, and the lamu backend's `sft_train`. Other
launchers are refused by the training stages rather than run locally.

`parallel_strategy` selects `ddp` (replicate the model, the default) or `fsdp`
(FSDP2: shard parameters, gradients, and optimizer state). The `hf_sft_train`
and `hf_dpo_train` stages take the same `nproc_per_node` and `nnodes`.

## Following a training stage

`blut-core logs <job>` prints a training stage's progress and `blut-core jobs`
its latest step and loss, read from the updates the stage forwards in the
engine's trainer format. `vram` is the GPU memory the trainer's process holds
after the step (0 off the GPU), not its peak. The step records the trainer
writes as `BLUT_METRIC` lines also carry `vram_peak_mb`,
from `torch.cuda.max_memory_reserved()` (the most the process has reserved so
far); on the CPU the field is absent. No value a trainer did not measure is
filled in.

- `train_model` and `train_model_on_split` forward each step logged by
  `log_every_steps` (its loss, the optimizer's learning rate), each checkpoint
  save, every epoch as `… epoch E/N loss=<mean>`, and, as the final loss, the
  last epoch's mean loss. Without `log_every_steps` there are no step lines.
  The trainer writes these to stdout as `BLUT_STATUS <json>` lines, which the
  stage forwards and keeps off the terminal; the `[trainer]` lines are
  unchanged.
- `sft_train`, `hf_sft_train` and `hf_dpo_train` forward each step, save, and
  the final loss. The HF stages also forward each evaluation HF logs, as
  `eval @<step>  loss=<eval_loss>`. An HF log with no loss or learning rate
  (the end-of-run summary) appears as `… step N/M`, and a run that trained no
  step reports no final loss.

A step whose loss is not a finite number, or whose learning rate cannot be
read, appears as `… step N/M` as well. A non-finite loss from `train_model`, or
from the HF stages, also carries the string `"nan"`, `"inf"` or `"-inf"` on the
forwarded update. That is how the engine recognizes a diverged run: `blut hpo`
kills such a trial, and so does any plan under `BLUT_EXECUTOR=parallel` with
`BLUT_KILL_ON_NAN=1`. It is seen when a loss is logged: at `log_every_steps`,
otherwise at the end of the epoch.

The checkpoint these stages produce records the final loss the trainer
reported, or none when it reported none (a run that trained no step).

## Evaluation suites

Every evaluation stage scores a checkpoint in any of three layouts: `hf/` (the
generic trainer's), a model saved at the checkpoint's root, or a LoRA adapter,
which is loaded onto the base model its `adapter_config.json` names. The HF
backend's trainers write the last two.

| Stage | Measures | Scorecard metrics |
|---|---|---|
| `eval_loss` | per-token NLL of the eval rows, packed as training packs them | `nll` (`weighted_mean`), `perplexity` (`opaque`) |
| `evaluate_model`, `evaluate_held_out`, `evaluate_loaded_dataset` | the `eval` ingredient you name | `accuracy`: `top<k>_acc`; `perplexity`: as above; `loss_eval`: `loss` (`opaque`) |
| `eval_lm_harness` | EleutherAI lm-evaluation-harness tasks | `<task>.<metric>`, `mean` or `opaque` |

Each report keeps its flat metrics (`loss`, `perplexity`, `tasks.<task>.acc`,
…) and adds a scorecard block under `"blut.scorecard"`, with `items.jsonl`
beside it: one score per test item, so an experiment can compare two checkpoints
item by item. An item of the generic evaluators is a dataset row
(`row:<digest of its line>`); an item of `eval_lm_harness` is
`<task>:<doc_id>`. The naming rules are in [CONTRACT.md](CONTRACT.md).

`eval_lm_harness` runs in its own venv, built on first use at
`~/.local/share/blut/lm-eval-venv` (`BLUT_LM_EVAL_VENV` moves it) with
`lm-eval[hf]==0.4.13`, and needs the network the first time a task's data is
fetched:

```json
{"tasks": ["hellaswag", "arc_easy"], "num_fewshot": 0, "limit": 200,
 "batch_size": 8, "device": "cuda", "apply_chat_template": false}
```

`limit` caps the documents per task; unset scores them all. lm-eval's seeds
are fixed, and the block's comparability map records the lm-eval version, each
task's version and few-shot count, `limit`, `apply_chat_template` and the
tokenizer, so two reports are compared only when they measured the same thing.

## Your own model, loss or step

A run whose model, loss or training step is not a stock ingredient names its
own Python: a `python` ingredient calls a factory `"package.module:attribute"`
with `kwargs` and trains with what it returns. A model factory returns an
`nn.Module` (optimizers train only parameters with `requires_grad`, so a frozen
base and a trainable adapter or head is the factory's choice); a loss factory
returns `loss_fn(output, batch)`; a step factory returns
`step_fn(model, optimizer, loss_fn, batch) -> loss` and owns forward, backward,
clipping and `optimizer.step()`. `collate` names a function that turns a list
of raw dataset rows into a batch; a dict of tensors is moved to the device.

```json
{
  "model": {"kind": "model", "name": "python",
            "config": {"target": "myproj.heads:build", "kwargs": {"rank": 8}}},
  "loss":  {"kind": "loss", "name": "python",
            "config": {"target": "myproj.losses:joint", "kwargs": {"head_weight": 0.5}}},
  "collate": "myproj.data:collate",
  "code_dirs": ["/path/to/myproj-checkout"],
  "code_sha256": "…"
}
```

The code comes only from `code_dirs`, which go first on the trainer's
`PYTHONPATH`, and the stage refuses to start unless `code_sha256` is the hash
those directories have now (the refusal prints it). The hash is an argument,
so it is part of the cache key: an edit to the code is a new run, never a
stale cached checkpoint. The trainer also refuses a target that resolves to a
file outside `code_dirs`, which the hash would not cover. Python caches and
dot-entries (`.git`) are left out of the hash, and the trainer runs with
`PYTHONDONTWRITEBYTECODE=1`. Checkpoints and resume work as for any other run.

## Trainer contract v2

What `blut_core.trainer` guarantees a project that runs its own training loop
through the `python` ingredients above:

- **Seeded before the build.** The trainer seeds Python's `random`, numpy (when
  installed) and torch from `seed` before it builds any ingredient, so a model
  factory that draws fresh weights (a new head, a projector) starts from the
  same weights on every run with the same seed.
- **Nested batches reach the device.** Every tensor in a batch is moved,
  however it is nested in dicts, lists, tuples (named tuples keep their type)
  and dataclasses. An `nn.Module` inside a batch is left where it is.
- **A step may return metrics.** `step_fn` returns its loss, or
  `{"loss": loss, **metrics}` with each metric a number or a one-element
  tensor. Only `loss` is the step's loss (the epoch loss, `done`, divergence
  checks). The metrics go on the step's `BLUT_METRIC` line, as epoch means on
  the epoch line, and into the labels `blut logs` shows (`step 5/20
  head_loss=0.4100 head_top1=0.6250`, `epoch 1/3 loss=… head_loss=…`). Names
  the trainer writes itself (`step`, `epoch`, `loss`, `lr`, `n_batches`,
  `rank`, `skipped_batches`, `vram_peak_mb`, `kind`, `phase`) are refused.

| Argument | Meaning |
|---|---|
| `shuffle` | `false` draws batches in the dataset's order every epoch, for a run compared step by step with another loop. Default `true`: a fresh seeded order each epoch |
| `skip_none_batches` | Skip a batch that `collate` returns as `None` (rows it cannot use, such as rows too long for the model) and report the count at the end of each epoch (`skipped_batches`). A skipped batch is not a step, so a run that skips ends below the step total, which counts every batch. Unset, such a batch fails the run. Needs `collate` |
| `dataset_lazy` | Index the JSONL dataset by line offset and read a row when a batch needs it, instead of reading the whole file into memory. JSONL only; a line that is not JSON fails when it is read |

Each is a boolean and, left unset, is not part of the stage's arguments, so
the cache key of a run that sets none of them is what it was before they
existed. Under DDP the ranks skip a `None` batch together, and step metrics
are averaged over the ranks. A resumed epoch keeps its skip count and its
metric sums.

## Resuming an interrupted training stage

With BLUT 0.2.0-alpha.2 or later, `train_model` and `train_model_on_split`
checkpoint during training and resume from the newest checkpoint when the stage
runs again: after a retry, after `blut-core plan resume <job>`, or when a Slurm
batch job that ran the recipe is requeued and runs it again. The engine keys the
checkpoint directory by the stage's arguments and inputs, so a changed config or
dataset starts from step 0. See the engine's `CONTRACT.md` §8.

Which command can resume a job depends on how it was launched (measured with
`blut-core` 0.3.0-alpha.2):

- A job from `recipe run` resumes with `plan resume <job>`.
- A job from `plan run <file>` records its plan, and `plan resume <job>`
  runs that plan again in the same job directory, refusing it when the code
  identity changed or a node that must not run twice already ran.
- A job from `recipe declare <file> --run` records no plan, and `plan resume`
  refuses it ("launched from a plan file ... Launch the file again"). Launch
  the file again: the stage's arguments and inputs are the same, so it takes
  the same checkpoint slot and resumes from the newest checkpoint.

| Argument | Meaning |
|---|---|
| `checkpoint_every_steps` | Checkpoint every N steps |
| `checkpoint_every_secs` | Otherwise every N seconds (default 600) |
| `log_every_steps` | Print and report the loss every N steps |
| `train_attempts` | Attempts for the training stage, the first included (default 1) |

A resumed run continues the step count, the data order, the optimizer and RNG
state, and the loss, so it ends with the weights an uninterrupted run would
have. The trainer keeps the two newest checkpoints and skips one that is
partial, corrupt, or written for another config or world size. Under DDP only
rank 0 reads and writes checkpoints; the directory (`$BLUT_CHECKPOINTS_DIR`,
default beside the jobs directory) must be on rank 0's node. FSDP runs do not
checkpoint mid-stage and restart from step 0.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.
