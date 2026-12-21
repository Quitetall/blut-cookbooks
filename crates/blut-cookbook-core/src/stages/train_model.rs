//! Stage — `train_model`.
//!
//! Generic training stage that invokes the ingredient-based trainer
//! (`blut_core.trainer`). Takes a `DatasetJsonl` input, writes an
//! ingredient config JSON, shells out to the Python trainer, and
//! returns an `HfCheckpoint`. The trainer's `BLUT_STATUS` stdout lines are
//! forwarded to the engine as the stage's progress (`blut_backends::progress`).
//!
//! Nondeterministic (training is stochastic).

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use blut::artifacts::{DatasetJsonl, DatasetSplit, HfCheckpoint};
use blut::framework::artifact::ContentHash;
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{Stage, StageContext};
use blut::protocol::StatusUpdate;

use super::shared::IngredientCfg;
use blut::config::launcher::LaunchTarget;
use blut_backends::distributed::training_argv_named;

pub struct TrainModel;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Args {
    /// Model ingredient (e.g. {"kind": "model", "name": "from_pretrained", "config": {...}}).
    pub model: IngredientCfg,
    /// Optimizer ingredient.
    pub optimizer: IngredientCfg,
    /// Scheduler ingredient.
    pub scheduler: IngredientCfg,
    /// Loss ingredient.
    pub loss: IngredientCfg,
    /// Training step ingredient (default: "standard").
    #[serde(default = "default_step")]
    pub step: IngredientCfg,
    /// Number of training epochs.
    pub epochs: u32,
    /// Batch size per GPU.
    #[serde(default = "default_batch_size")]
    pub batch_size: u32,
    /// Random seed.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Device to train on.
    #[serde(default = "default_device")]
    pub device: String,
    /// Not read by the trainer: LoRA rank is set in the `lora_adapter` model
    /// ingredient's own config. Kept so existing arguments still deserialize
    /// and cache keys do not move; setting it is rejected rather than
    /// silently ignored.
    #[serde(default)]
    pub lora_rank: Option<u32>,
    /// Causal-LM training: the dataset column holding the text. The trainer
    /// reads `"text"` when unset. Only consulted for a HuggingFace model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_field: Option<String>,
    /// Causal-LM training: tokens per packed training block. The trainer uses
    /// 512 when unset. Only consulted for a HuggingFace model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seq_len: Option<u32>,
    /// Number of GPUs for DDP. 1 = single-GPU (default). >1 = torchrun DDP.
    #[serde(default = "default_nproc")]
    pub nproc_per_node: u32,
    /// Number of DDP nodes (for multi-node). Default 1.
    #[serde(default = "default_nnodes")]
    pub nnodes: u32,
    /// Multi-GPU parallel strategy: `Ddp` (default, replicate) or `Fsdp`
    /// (FSDP2 fully_shard — shard params/grads/optimizer state, ZeRO-3).
    /// Only meaningful when nproc_per_node > 1. A typed enum so a typo is
    /// rejected at deserialize time, not at the Python boundary.
    #[serde(default)]
    pub parallel_strategy: ParallelStrategy,
    /// Mid-stage checkpoint cadence in steps. When the engine gives the stage
    /// a checkpoint slot, the trainer saves every this many steps; unset, it
    /// saves every `checkpoint_every_secs` seconds instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_every_steps: Option<u32>,
    /// Mid-stage checkpoint cadence in seconds when `checkpoint_every_steps` is
    /// unset. The trainer uses 600 when both are unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_every_secs: Option<u32>,
    /// Print and emit the training loss every this many steps (`[trainer]
    /// step N/T loss=…`, a `BLUT_METRIC` `step` line, and a step update the
    /// stage forwards to `blut logs` and `blut jobs`). Unset: epoch lines
    /// only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_every_steps: Option<u32>,
    /// Directories put first on the trainer's `PYTHONPATH`, holding the
    /// project code that `python` ingredients and `collate` name. Their
    /// contents are hashed: see `code_sha256`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub code_dirs: Vec<std::path::PathBuf>,
    /// The hash of `code_dirs`, as [`code_dirs_sha256`] computes it. Required
    /// with `code_dirs`, and checked before the trainer starts: being an
    /// argument, it is part of the cache key, so an edit to the user's code
    /// is a new key instead of a stale cached checkpoint. A mismatch is
    /// refused with the hash the directories have now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_sha256: Option<String>,
    /// `"package.module:function"` in `code_dirs` that collates a batch of
    /// raw dataset rows. Unset: HuggingFace causal LMs get packed token
    /// blocks and every other model the rows as a list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collate: Option<String>,
    /// Draw each epoch's batches in a fresh random order (`true`, what the
    /// trainer does when unset) or in the dataset's order (`false`), for a
    /// run compared step by step with another training loop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shuffle: Option<bool>,
    /// Skip a batch that `collate` returns as `None` (rows it cannot use,
    /// such as rows too long for the model), count it, and report the count
    /// at the end of the epoch. Unset or `false`, such a batch fails the run.
    /// Needs `collate`: the stock collates never return `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_none_batches: Option<bool>,
    /// Index the JSONL dataset by line offset and read each row when a batch
    /// needs it, instead of reading every row into memory first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_lazy: Option<bool>,
    /// Stop after this many steps: optimizer steps (windows) with
    /// `grad_accum`, batches without it. The run may not ask for more steps
    /// than its epochs hold, and a per-step scheduler is sized to it. Unset:
    /// every epoch runs to its end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u64>,
    /// Accumulate gradients over this many batches per optimizer step. Each
    /// batch's loss is divided by its window's length (an epoch's last,
    /// shorter window by its own), and the optimizer steps once per window;
    /// steps, checkpoints and schedulers then count windows. Needs a step
    /// that takes a window: `standard`, `token_weighted`, or a `python` step
    /// that declares one. Unset: one optimizer step per batch, as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grad_accum: Option<u32>,
    /// An exponential moving average of the weights (an `ema` ingredient,
    /// e.g. `{"kind": "ema", "name": "exponential", "config": {"decay":
    /// 0.999}}`), updated after every optimizer step and written to
    /// `ema.pt` beside `model.pt`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ema: Option<IngredientCfg>,
    /// Write only the trainable state into the mid-stage checkpoints and
    /// `model.pt`: every parameter with `requires_grad` (with its optimizer
    /// state, in a checkpoint) and every buffer. The frozen parameters are
    /// recorded by name, shape and dtype, and a resume refuses a model whose
    /// frozen base differs from that record or whose trainable set differs
    /// from the checkpoint's. For an adapter or head on a large frozen base:
    /// the model ingredient rebuilds the base, and the checkpoints are the
    /// adapter's size. Not with `ema` or distributed FSDP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainable_only: Option<bool>,
    /// After training, export the trained model into `checkpoint/export/`
    /// with a checkpoint exporter: `save_adapter` (a peft model's adapter),
    /// `merge_lora` (the LoRA merged into its base, saved as a standalone
    /// model), or `python` (a factory in `code_dirs` returning
    /// `export(model, export_dir, summary)`). Rank 0 runs it once, after
    /// `model.pt` and `hf/` are written; a failed export fails the stage. Not
    /// with distributed FSDP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export: Option<IngredientCfg>,
    /// Minimum free VRAM, in MiB, that each GPU granted to the stage must
    /// have. It goes into the stage's GPU request (`Stage::gpu_request` and
    /// the resource envelope), where the engine's admission reads it; the
    /// trainer never sees it. Unset: any device.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_vram_mib: Option<u64>,
}

/// The output options (`trainable_only`, `export`), as `train_config.json`
/// entries. Only the ones that are set are written, so a run that sets
/// neither keeps its config and its checkpoint fingerprint.
fn output_options(args: &Args) -> Vec<(&'static str, serde_json::Value)> {
    let mut out = Vec::new();
    if let Some(on) = args.trainable_only {
        out.push(("trainable_only", on.into()));
    }
    if let Some(export) = &args.export {
        out.push((
            "export",
            serde_json::to_value(export).expect("an IngredientCfg serializes"),
        ));
    }
    out
}

/// This stage's GPU ask: `count` whole devices, each with at least
/// `min_vram_mib` free when the arguments set it.
fn gpu_request_for(count: u32, args: &Args) -> blut::broker::gpu::GpuRequest {
    blut::broker::gpu::GpuRequest {
        count,
        min_vram_mib: args.min_vram_mib.unwrap_or(0),
        ..Default::default()
    }
}

/// The optimizer-step options (`max_steps`, `grad_accum`, `ema`), as
/// `train_config.json` entries. Like the contract v2 options, only the ones
/// that are set are written, so a run that sets none keeps its config and its
/// checkpoint fingerprint.
fn step_options(args: &Args) -> Vec<(&'static str, serde_json::Value)> {
    let mut out = Vec::new();
    if let Some(n) = args.max_steps {
        out.push(("max_steps", n.into()));
    }
    if let Some(n) = args.grad_accum {
        out.push(("grad_accum", n.into()));
    }
    if let Some(ema) = &args.ema {
        out.push((
            "ema",
            serde_json::to_value(ema).expect("an IngredientCfg serializes"),
        ));
    }
    out
}

/// The trainer contract v2 options, as `train_config.json` keys. Only the
/// options that are set are written, so the config of a run that sets none
/// (and with it the checkpoint fingerprint the trainer derives from it) is
/// what it was before they existed.
fn contract_v2_options(args: &Args) -> Vec<(&'static str, bool)> {
    [
        ("shuffle", args.shuffle),
        ("skip_none_batches", args.skip_none_batches),
        ("dataset_lazy", args.dataset_lazy),
    ]
    .into_iter()
    .filter_map(|(key, value)| value.map(|v| (key, v)))
    .collect()
}

/// Everything checked before the trainer starts: the user code (see
/// [`check_user_code`]) and options that would do nothing.
fn check_args(args: &Args) -> Result<(), StageError> {
    check_user_code(args)?;
    if args.skip_none_batches == Some(true) && args.collate.is_none() {
        return Err(StageError::BadInput(
            "skip_none_batches needs a collate target: only a user collate \
             returns a None batch, so without one it would skip nothing"
                .into(),
        ));
    }
    check_step_options(args)?;
    check_output_options(args)
}

/// Refuse output and resource options that cannot run or would do nothing:
/// `trainable_only` beside an `ema` or under distributed FSDP, an `export`
/// that is not a checkpoint exporter or runs under distributed FSDP, and a
/// `min_vram_mib` of zero or on a CPU run.
fn check_output_options(args: &Args) -> Result<(), StageError> {
    let fsdp = !wants_checkpoint_slot(args);
    if args.trainable_only == Some(true) {
        if args.ema.is_some() {
            return Err(StageError::BadInput(
                "trainable_only does not cover an ema's averaged copy of the model, \
                 which would be checkpointed whole; drop one of them"
                    .into(),
            ));
        }
        if fsdp {
            return Err(StageError::BadInput(
                "trainable_only is not supported with distributed FSDP, which writes \
                 no mid-stage checkpoint and gathers model.pt whole"
                    .into(),
            ));
        }
    }
    if let Some(export) = &args.export {
        if export.kind != "checkpoint" {
            return Err(StageError::BadInput(format!(
                "export must be a checkpoint exporter (kind \"checkpoint\": \
                 save_adapter, merge_lora or python), got kind {:?}",
                export.kind
            )));
        }
        if fsdp {
            return Err(StageError::BadInput(
                "export is not supported with distributed FSDP: the exporter would \
                 see sharded parameters"
                    .into(),
            ));
        }
    }
    match args.min_vram_mib {
        Some(0) => Err(StageError::BadInput(
            "min_vram_mib must be at least 1; leave it unset for any device".into(),
        )),
        Some(_) if args.device == "cpu" => Err(StageError::BadInput(
            "min_vram_mib is set but the stage trains on the cpu".into(),
        )),
        _ => Ok(()),
    }
}

/// Refuse optimizer-step options that cannot run: a zero `max_steps` or
/// `grad_accum`, `grad_accum` beside a step that accumulates on its own, an
/// `ema` that is not an `ema` ingredient. The trainer checks the rest (the
/// step's window form, `max_steps` against the epochs) once it has the data.
fn check_step_options(args: &Args) -> Result<(), StageError> {
    if args.max_steps == Some(0) {
        return Err(StageError::BadInput("max_steps must be at least 1".into()));
    }
    if args.grad_accum == Some(0) {
        return Err(StageError::BadInput("grad_accum must be at least 1".into()));
    }
    if args.grad_accum.is_some() && args.step.name == "gradient_accumulation" {
        return Err(StageError::BadInput(
            "grad_accum and the gradient_accumulation step both accumulate \
             gradients; use grad_accum with the standard step"
                .into(),
        ));
    }
    if let Some(ema) = &args.ema
        && ema.kind != "ema"
    {
        return Err(StageError::BadInput(format!(
            "ema must be an ema ingredient (kind \"ema\"), got kind {:?}",
            ema.kind
        )));
    }
    Ok(())
}

/// Whether these arguments run user code: a `python` model, loss or step
/// ingredient, a `custom_module` model (which imports `module_path` from the
/// user's code), a `python` export, or a `collate` target.
fn uses_user_code(args: &Args) -> bool {
    [&args.model, &args.loss, &args.step]
        .iter()
        .any(|ing| ing.name == "python")
        || args.model.name == "custom_module"
        || args.export.as_ref().is_some_and(|ing| ing.name == "python")
        || args.collate.is_some()
}

/// The content hash of the code directories, in order: every file's path
/// relative to its directory and its bytes, except Python's caches (which
/// importing the code writes) and dot-entries such as `.git`.
pub fn code_dirs_sha256(dirs: &[std::path::PathBuf]) -> std::io::Result<String> {
    fn walk(
        root: &std::path::Path,
        cur: &std::path::Path,
        out: &mut Vec<(String, std::path::PathBuf)>,
    ) -> std::io::Result<()> {
        for entry in std::fs::read_dir(cur)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with('.') || name == "__pycache__" || name.ends_with(".pyc") {
                continue;
            }
            let path = entry.path();
            if std::fs::metadata(&path)?.is_dir() {
                walk(root, &path, out)?;
            } else {
                let rel = path.strip_prefix(root).unwrap_or(&path);
                out.push((rel.to_string_lossy().replace('\\', "/"), path));
            }
        }
        Ok(())
    }
    let mut manifest = String::new();
    for (i, dir) in dirs.iter().enumerate() {
        let mut files = Vec::new();
        walk(dir, dir, &mut files)?;
        files.sort();
        for (rel, path) in files {
            let hash = ContentHash::of_bytes(&std::fs::read(&path)?);
            manifest.push_str(&format!("{i}\0{rel}\0{}\n", hash.to_hex()));
        }
    }
    Ok(ContentHash::of_bytes(manifest.as_bytes()).to_hex())
}

/// Refuse user code that the cache key would not cover: `python`
/// ingredients or `collate` without `code_dirs`, `code_dirs` without
/// `code_sha256`, or a hash the directories no longer have.
fn check_user_code(args: &Args) -> Result<(), StageError> {
    if uses_user_code(args) && args.code_dirs.is_empty() {
        return Err(StageError::BadInput(
            "a python ingredient, a custom_module model or collate needs \
             code_dirs: the directories holding that code, which the stage hashes into its cache key"
                .into(),
        ));
    }
    if args.code_dirs.is_empty() {
        if args.code_sha256.is_some() {
            return Err(StageError::BadInput(
                "code_sha256 is set but code_dirs is empty".into(),
            ));
        }
        return Ok(());
    }
    for dir in &args.code_dirs {
        if !dir.is_dir() {
            return Err(StageError::BadInput(format!(
                "code_dirs entry is not a directory: {}",
                dir.display()
            )));
        }
    }
    let actual = code_dirs_sha256(&args.code_dirs).map_err(|source| StageError::Io {
        path: args.code_dirs[0].clone(),
        source,
    })?;
    match &args.code_sha256 {
        None => Err(StageError::BadInput(format!(
            "code_dirs needs code_sha256, the hash that keys the cache; \
             the directories hash to {actual}"
        ))),
        Some(want) if *want != actual => Err(StageError::BadInput(format!(
            "code_sha256 {want} does not match code_dirs, which hash to {actual}; \
             the code changed since the arguments were written"
        ))),
        Some(_) => Ok(()),
    }
}

/// Multi-GPU parallel strategy. `Ddp` (default) replicates the model per rank;
/// `Fsdp` (FSDP2 fully_shard) shards params/grads/optimizer state (ZeRO-3).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum ParallelStrategy {
    #[default]
    Ddp,
    Fsdp,
}

/// Whether a training run with these arguments uses a checkpoint slot.
fn wants_checkpoint_slot(args: &Args) -> bool {
    let distributed = args.nproc_per_node.max(1) * args.nnodes.max(1) > 1;
    !(distributed && args.parallel_strategy == ParallelStrategy::Fsdp)
}

impl ParallelStrategy {
    /// Serde `skip_serializing_if` for the default strategy.
    pub fn is_ddp(&self) -> bool {
        *self == ParallelStrategy::Ddp
    }
}

fn default_nproc() -> u32 {
    1
}
fn default_nnodes() -> u32 {
    1
}

fn default_step() -> IngredientCfg {
    IngredientCfg {
        kind: "step".into(),
        name: "standard".into(),
        config: serde_json::Value::Object(Default::default()),
    }
}
fn default_batch_size() -> u32 {
    32
}
fn default_seed() -> u64 {
    42
}
fn default_device() -> String {
    "cuda".to_string()
}

#[async_trait]
impl Stage for TrainModel {
    const NAME: &'static str = "train_model";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const DETERMINISTIC: bool = false;
    type Input = DatasetJsonl;
    type Output = HfCheckpoint;
    type Args = Args;

    /// DDP: hold N GPU permits when nproc_per_node > 1.
    fn gpu_permits(&self, args: &Args) -> u32 {
        args.nproc_per_node.max(1)
    }

    /// The permits as whole devices, each with `min_vram_mib` free when set.
    /// The resource envelope is composed from this.
    fn gpu_request(&self, args: &Args) -> blut::broker::gpu::GpuRequest {
        gpu_request_for(self.gpu_permits(args), args)
    }

    /// A mid-stage checkpoint slot, so an interrupted run resumes from its
    /// last checkpoint. Not for distributed FSDP, whose sharded state the
    /// trainer does not checkpoint mid-stage.
    fn checkpoint_slot(&self, args: &Args) -> bool {
        wants_checkpoint_slot(args)
    }

    /// DDP: scale memory reservation by nproc.
    fn memory_gib_for(&self, args: &Args) -> u32 {
        4 * args.nproc_per_node.max(1)
    }

    /// User code is checked before the stage waits for a GPU.
    async fn preflight(&self, args: &Args) -> Result<(), StageError> {
        check_args(args)
    }

    async fn run(
        &self,
        ctx: &StageContext,
        input: DatasetJsonl,
        args: &Args,
    ) -> Result<HfCheckpoint, StageError> {
        train(ctx, input, args, Self::NAME).await
    }
}

/// One training stage's run, its progress attributed to `stage_name`.
async fn train(
    ctx: &StageContext,
    input: DatasetJsonl,
    args: &Args,
    stage_name: &'static str,
) -> Result<HfCheckpoint, StageError> {
    // Validate inputs
    if args.epochs == 0 {
        return Err(StageError::BadInput("epochs must be > 0".into()));
    }
    if args.batch_size == 0 {
        return Err(StageError::BadInput("batch_size must be > 0".into()));
    }
    if args.lora_rank.is_some() {
        return Err(StageError::BadInput(
            "lora_rank is not read by the trainer; set the rank in the \
             lora_adapter model ingredient's config instead"
                .into(),
        ));
    }
    check_args(args)?;
    if !input.path.exists() {
        return Err(StageError::BadInput(format!(
            "dataset not found: {}",
            input.path.display()
        )));
    }

    let output_dir = ctx.stage_dir.join("checkpoint");
    std::fs::create_dir_all(&output_dir).map_err(|source| StageError::Io {
        path: output_dir.clone(),
        source,
    })?;

    // Write ingredient config JSON
    let config = trainer_config(&input.path, &output_dir, args);
    let config_path = ctx.stage_dir.join("train_config.json");
    std::fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).map_err(
        |source| StageError::Io {
            path: config_path.clone(),
            source,
        },
    )?;

    let TrainerLaunch { cmdline, env } = trainer_command(ctx, args, &config_path)?;

    // The trainer marks its progress `BLUT_STATUS <update>` on stdout; those
    // lines go to the engine as this stage's progress (what `blut logs` and
    // `blut jobs` read), every other line to the terminal as before. The
    // final loss it reports is the checkpoint's.
    let forwarder = blut_backends::progress::Forwarder::new(ctx, stage_name);
    let reported_loss = std::sync::Arc::new(std::sync::Mutex::new(None::<f32>));
    let on_line = {
        let reported_loss = reported_loss.clone();
        move |line: &str| {
            if let Some(StatusUpdate::Done { final_loss, .. }) = forwarder.relay_line(line) {
                *reported_loss.lock().unwrap_or_else(|p| p.into_inner()) = Some(final_loss);
            }
        }
    };
    // Contained (memory cap, peak, tree kill on cancel or timeout); see local_stage.
    let status = blut_backends::local_stage::run_reading_stdout(
        ctx,
        ctx.launch_target,
        "blut-train_model",
        &cmdline,
        Some(&ctx.stage_dir),
        &env,
        on_line,
    )
    .await
    .map_err(|e| match e {
        StageError::Backend(e) => {
            StageError::Backend(anyhow::anyhow!("failed to run blut_core.trainer: {e}"))
        }
        other => other,
    })?;

    if !status.success() {
        return Err(StageError::Backend(anyhow::anyhow!(
            "blut_core.trainer exited with {status}"
        )));
    }

    // Verify output exists
    if !output_dir.exists()
        || output_dir
            .read_dir()
            .map_or(true, |mut d| d.next().is_none())
    {
        return Err(StageError::Backend(anyhow::anyhow!(
            "trainer did not produce checkpoint in {}",
            output_dir.display()
        )));
    }

    let content_hash = ContentHash::hash_dir(&output_dir)
        .map_err(|e| StageError::Backend(anyhow::anyhow!("hash error: {e}")))?;

    Ok(HfCheckpoint {
        path: output_dir,
        base_model: args.model.name.clone(),
        method_tag: "full".into(),
        content_hash,
        final_loss: *reported_loss.lock().unwrap_or_else(|p| p.into_inner()),
    })
}

/// The `train_config.json` the trainer reads for one run.
fn trainer_config(
    dataset: &std::path::Path,
    output_dir: &std::path::Path,
    args: &Args,
) -> serde_json::Value {
    let mut config = serde_json::json!({
        "dataset_path": dataset,
        "output_dir": output_dir,
        "model": args.model,
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "loss": args.loss,
        "step": args.step,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": args.device,
        "lora_rank": args.lora_rank,
        "parallel_strategy": args.parallel_strategy,
        "text_field": args.text_field,
        "max_seq_len": args.max_seq_len,
        "checkpoint_every_steps": args.checkpoint_every_steps,
        "checkpoint_every_secs": args.checkpoint_every_secs,
        "log_every_steps": args.log_every_steps,
        "code_dirs": args.code_dirs,
        "collate": args.collate,
    });
    for (key, value) in contract_v2_options(args) {
        config[key] = value.into();
    }
    for (key, value) in step_options(args) {
        config[key] = value;
    }
    for (key, value) in output_options(args) {
        config[key] = value;
    }
    config
}

/// The trainer process for one attempt, as a command line and its extra
/// environment, so it can run contained (see `local_stage`).
struct TrainerLaunch {
    cmdline: Vec<String>,
    env: Vec<(String, String)>,
}

/// The trainer process for one attempt: where `--launcher` placed it, with
/// the device pin and the checkpoint slot's environment.
fn trainer_command(
    ctx: &StageContext,
    args: &Args,
    config_path: &std::path::Path,
) -> Result<TrainerLaunch, StageError> {
    // Invoke the generic trainer where `--launcher` placed it: locally
    // (via torchrun when distributed) or as a Slurm step.
    let nproc = args.nproc_per_node.max(1);
    let nnodes = args.nnodes.max(1);
    let inner = [
        "-m",
        "blut_core.trainer",
        "--config",
        config_path.to_str().unwrap(),
    ]
    .map(String::from);
    let python = blut_backends::local_stage::python();
    let (program, argv) = training_argv_named(
        ctx.launch_target,
        &python,
        nproc,
        nnodes,
        args.device != "cpu",
        &inner,
        &ctx.slurm_job_name(),
    )
    .map_err(|e| StageError::Backend(anyhow::anyhow!(e)))?;
    let mut cmdline = vec![program];
    cmdline.extend(argv);

    // Pin only when this node runs a single process. With several local
    // ranks torchrun assigns devices through LOCAL_RANK and a pin would
    // collapse every rank onto one card. One rank per node (the usual
    // multi-node shape) still pins: LOCAL_RANK is 0 there, so device 0
    // must be the card the scheduler actually granted.
    // Under Slurm the allocation assigns devices, so only a local run pins.
    let mut env = Vec::new();
    if nproc <= 1
        && ctx.launch_target == LaunchTarget::Local
        && let Some(dev) = ctx.device_index
    {
        env.push(("CUDA_VISIBLE_DEVICES".to_string(), dev.to_string()));
    }
    // The checkpoint slot (engine CONTRACT.md §8): where to checkpoint and
    // whether to resume. `srun` and `torchrun` hand it to every rank.
    if let Some(slot) = &ctx.checkpoint {
        env.extend(slot.env_vars().into_iter().map(|(k, v)| (k.to_string(), v)));
    }
    // User code first on the path, ahead of anything installed under the
    // same name; the trainer refuses a target that resolves outside it.
    if !args.code_dirs.is_empty() {
        let existing = std::env::var_os("PYTHONPATH");
        let paths = args
            .code_dirs
            .iter()
            .cloned()
            .chain(existing.iter().flat_map(std::env::split_paths));
        let joined = std::env::join_paths(paths)
            .map_err(|e| StageError::BadInput(format!("code_dirs: {e}")))?;
        env.push(("PYTHONPATH".into(), joined.to_string_lossy().into_owned()));
        // Importing the code must not write caches into the hashed tree.
        env.push(("PYTHONDONTWRITEBYTECODE".into(), "1".into()));
    }
    Ok(TrainerLaunch { cmdline, env })
}

/// `train_model` over the train half of a `DatasetSplit`.
///
/// Exists so a recipe can fork a split into this training edge and a
/// `take_eval` edge, then merge the checkpoint with the held-out rows. The
/// linear alternative — `take_train` then `train_model` — drops the eval half
/// on the floor, which left `train_from_dataset` with nothing held out to
/// evaluate on and let it quietly evaluate on its own training split instead.
pub struct TrainModelOnSplit;

#[async_trait]
impl Stage for TrainModelOnSplit {
    const NAME: &'static str = "train_model_on_split";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const DETERMINISTIC: bool = false;
    type Input = DatasetSplit;
    type Output = HfCheckpoint;
    type Args = Args;

    fn gpu_permits(&self, args: &Args) -> u32 {
        TrainModel.gpu_permits(args)
    }

    fn gpu_request(&self, args: &Args) -> blut::broker::gpu::GpuRequest {
        TrainModel.gpu_request(args)
    }

    fn checkpoint_slot(&self, args: &Args) -> bool {
        wants_checkpoint_slot(args)
    }

    fn memory_gib_for(&self, args: &Args) -> u32 {
        TrainModel.memory_gib_for(args)
    }

    async fn preflight(&self, args: &Args) -> Result<(), StageError> {
        check_args(args)
    }

    async fn run(
        &self,
        ctx: &StageContext,
        input: DatasetSplit,
        args: &Args,
    ) -> Result<HfCheckpoint, StageError> {
        if input.train.n_examples <= 0 {
            return Err(StageError::BadInput(format!(
                "train_model_on_split: train half has {} examples",
                input.train.n_examples
            )));
        }
        train(ctx, input.train, args, Self::NAME).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `lora_rank` used to be accepted and then ignored: the trainer never
    /// read it. A knob that silently does nothing must be refused, and before
    /// any Python is spawned.
    #[tokio::test]
    async fn lora_rank_is_refused_not_ignored() {
        let td = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(td.path().join("stage")).unwrap();
        let ctx = StageContext::for_test(td.path().to_path_buf(), td.path().join("stage"));
        let data = td.path().join("train.jsonl");
        std::fs::write(&data, r#"{"text":"hi"}"#).unwrap();
        let input = DatasetJsonl {
            path: data,
            content_hash: ContentHash::of_bytes(b"x"),
            n_examples: 1,
        };
        let mut args: Args = serde_json::from_value(serde_json::json!({
            "model": {"kind": "model", "name": "from_pretrained", "config": {}},
            "optimizer": {"kind": "optimizer", "name": "adamw", "config": {}},
            "scheduler": {"kind": "scheduler", "name": "constant", "config": {}},
            "loss": {"kind": "loss", "name": "causal_lm", "config": {}},
            "epochs": 1,
        }))
        .unwrap();
        args.lora_rank = Some(16);
        let r = TrainModel.run(&ctx, input, &args).await;
        assert!(
            matches!(&r, Err(StageError::BadInput(m)) if m.contains("lora_adapter")),
            "got {r:?}"
        );
    }

    fn minimal_args() -> Args {
        serde_json::from_value(serde_json::json!({
            "model": {"kind": "model", "name": "from_pretrained", "config": {}},
            "optimizer": {"kind": "optimizer", "name": "adamw", "config": {}},
            "scheduler": {"kind": "scheduler", "name": "constant", "config": {}},
            "loss": {"kind": "loss", "name": "causal_lm", "config": {}},
            "epochs": 1,
        }))
        .unwrap()
    }

    /// The cadence fields are new. Left unset they must not appear in the
    /// serialized arguments, which are part of the stage's cache key: an
    /// existing run keeps its identity.
    #[test]
    fn unset_checkpoint_fields_leave_the_arguments_unchanged() {
        let v = serde_json::to_value(minimal_args()).unwrap();
        for key in [
            "checkpoint_every_steps",
            "checkpoint_every_secs",
            "log_every_steps",
            "code_dirs",
            "code_sha256",
            "collate",
            "shuffle",
            "skip_none_batches",
            "dataset_lazy",
            "max_steps",
            "grad_accum",
            "ema",
            "trainable_only",
            "export",
            "min_vram_mib",
        ] {
            assert!(v.get(key).is_none(), "{key} serialized while unset");
        }
    }

    /// `min_vram_mib` reaches the stage's GPU request and, through it, the
    /// resource envelope the engine admits on, for both training stages and
    /// for every permit of a DDP run. Unset, the request is the default one.
    #[test]
    fn min_vram_mib_reaches_the_gpu_request_and_the_envelope() {
        let unset = minimal_args();
        for (request, envelope) in [
            (
                TrainModel.gpu_request(&unset),
                TrainModel.resource_envelope(&unset),
            ),
            (
                TrainModelOnSplit.gpu_request(&unset),
                TrainModelOnSplit.resource_envelope(&unset),
            ),
        ] {
            assert_eq!(request, blut::broker::gpu::GpuRequest::default());
            assert_eq!(envelope.gpu, request);
        }

        let mut args = minimal_args();
        args.min_vram_mib = Some(12_288);
        args.nproc_per_node = 2;
        for (request, envelope) in [
            (
                TrainModel.gpu_request(&args),
                TrainModel.resource_envelope(&args),
            ),
            (
                TrainModelOnSplit.gpu_request(&args),
                TrainModelOnSplit.resource_envelope(&args),
            ),
        ] {
            assert_eq!(request.min_vram_mib, 12_288);
            assert_eq!(request.count, 2);
            assert!(request.exclusive);
            assert_eq!(envelope.gpu, request);
            assert_eq!(envelope.gpu.min_vram_mib, 12_288);
        }

        // The erased stage the engine calls reads it from the plan's JSON.
        let json = serde_json::to_value(&args).unwrap();
        assert_eq!(json["min_vram_mib"], 12_288);
        let erased: &dyn blut::framework::stage::StageDyn = &TrainModel;
        assert_eq!(erased.gpu_request(&json).min_vram_mib, 12_288);
        assert_eq!(erased.resource_envelope(&json).gpu.min_vram_mib, 12_288);
    }

    /// The output options round-trip when set and reach `train_config.json`
    /// only then; `min_vram_mib` never does, since it is the engine's.
    #[test]
    fn output_options_reach_the_trainer_only_when_set() {
        let dataset = std::path::Path::new("/data/train.jsonl");
        let out = std::path::Path::new("/stage/checkpoint");
        let unset = trainer_config(dataset, out, &minimal_args());
        for key in ["trainable_only", "export", "min_vram_mib"] {
            assert!(unset.get(key).is_none(), "{key} written while unset");
        }

        let mut args = minimal_args();
        args.trainable_only = Some(true);
        args.export = Some(IngredientCfg {
            kind: "checkpoint".into(),
            name: "save_adapter".into(),
            config: serde_json::json!({}),
        });
        args.min_vram_mib = Some(10_240);
        let json = serde_json::to_value(&args).unwrap();
        assert_eq!(json["trainable_only"], true);
        assert_eq!(json["export"]["name"], "save_adapter");
        let back: Args = serde_json::from_value(json).unwrap();
        assert_eq!(back.trainable_only, Some(true));
        assert_eq!(back.min_vram_mib, Some(10_240));
        assert_eq!(
            back.export.as_ref().map(|e| e.name.as_str()),
            Some("save_adapter")
        );

        let config = trainer_config(dataset, out, &args);
        assert_eq!(config["trainable_only"], true);
        assert_eq!(
            config["export"],
            serde_json::json!({"kind": "checkpoint", "name": "save_adapter", "config": {}})
        );
        assert!(config.get("min_vram_mib").is_none());
    }

    /// Output and resource options that cannot run, or would do nothing, are
    /// refused before the stage waits for a GPU.
    #[tokio::test]
    async fn unrunnable_output_options_are_refused() {
        let refused = |args: Args, needle: &'static str| async move {
            for r in [
                TrainModel.preflight(&args).await,
                TrainModelOnSplit.preflight(&args).await,
            ] {
                assert!(
                    matches!(&r, Err(StageError::BadInput(m)) if m.contains(needle)),
                    "expected {needle:?}, got {r:?}"
                );
            }
        };
        let exporter = |name: &str| IngredientCfg {
            kind: "checkpoint".into(),
            name: name.into(),
            config: serde_json::json!({}),
        };
        let fsdp = |mut a: Args| {
            a.nproc_per_node = 2;
            a.parallel_strategy = ParallelStrategy::Fsdp;
            a
        };

        let mut a = minimal_args();
        a.trainable_only = Some(true);
        a.ema = Some(IngredientCfg {
            kind: "ema".into(),
            name: "exponential".into(),
            config: serde_json::json!({}),
        });
        refused(a, "does not cover an ema").await;
        let mut a = fsdp(minimal_args());
        a.trainable_only = Some(true);
        refused(a, "trainable_only is not supported with distributed FSDP").await;
        let mut a = minimal_args();
        a.export = Some(IngredientCfg {
            kind: "model".into(),
            name: "save_adapter".into(),
            config: serde_json::json!({}),
        });
        refused(a, "export must be a checkpoint exporter").await;
        let mut a = fsdp(minimal_args());
        a.export = Some(exporter("merge_lora"));
        refused(a, "export is not supported with distributed FSDP").await;
        let mut a = minimal_args();
        a.min_vram_mib = Some(0);
        refused(a, "min_vram_mib must be at least 1").await;
        let mut a = minimal_args();
        a.min_vram_mib = Some(4096);
        a.device = "cpu".into();
        refused(a, "trains on the cpu").await;
        // A python export is user code: it needs code_dirs.
        let mut a = minimal_args();
        a.export = Some(exporter("python"));
        refused(a, "needs code_dirs").await;

        let mut ok = minimal_args();
        ok.trainable_only = Some(true);
        ok.export = Some(exporter("merge_lora"));
        ok.min_vram_mib = Some(4096);
        TrainModel.preflight(&ok).await.unwrap();
        TrainModelOnSplit.preflight(&ok).await.unwrap();
        // FSDP itself stays allowed without them.
        TrainModel.preflight(&fsdp(minimal_args())).await.unwrap();
    }

    /// The optimizer-step options round-trip when set and reach
    /// `train_config.json` only then (the unset key list is pinned by
    /// `contract_v2_options_reach_the_trainer_only_when_set`).
    #[test]
    fn step_options_reach_the_trainer_only_when_set() {
        let dataset = std::path::Path::new("/data/train.jsonl");
        let out = std::path::Path::new("/stage/checkpoint");
        let unset = trainer_config(dataset, out, &minimal_args());
        for key in ["max_steps", "grad_accum", "ema"] {
            assert!(unset.get(key).is_none(), "{key} written while unset");
        }

        let mut args = minimal_args();
        args.max_steps = Some(200);
        args.grad_accum = Some(8);
        args.ema = Some(IngredientCfg {
            kind: "ema".into(),
            name: "exponential".into(),
            config: serde_json::json!({"decay": 0.999}),
        });
        let json = serde_json::to_value(&args).unwrap();
        assert_eq!(json["max_steps"], 200);
        assert_eq!(json["grad_accum"], 8);
        assert_eq!(json["ema"]["name"], "exponential");
        let back: Args = serde_json::from_value(json).unwrap();
        assert_eq!((back.max_steps, back.grad_accum), (Some(200), Some(8)));
        assert_eq!(
            back.ema.as_ref().map(|e| e.name.as_str()),
            Some("exponential")
        );

        let config = trainer_config(dataset, out, &args);
        assert_eq!(config["max_steps"], 200);
        assert_eq!(config["grad_accum"], 8);
        assert_eq!(
            config["ema"],
            serde_json::json!({"kind": "ema", "name": "exponential", "config": {"decay": 0.999}})
        );
    }

    /// Options that cannot run are refused before the stage waits for a GPU.
    #[tokio::test]
    async fn unrunnable_step_options_are_refused() {
        let refused = |args: Args, needle: &'static str| async move {
            for r in [
                TrainModel.preflight(&args).await,
                TrainModelOnSplit.preflight(&args).await,
            ] {
                assert!(
                    matches!(&r, Err(StageError::BadInput(m)) if m.contains(needle)),
                    "expected {needle:?}, got {r:?}"
                );
            }
        };
        let mut a = minimal_args();
        a.max_steps = Some(0);
        refused(a, "max_steps must be at least 1").await;
        let mut a = minimal_args();
        a.grad_accum = Some(0);
        refused(a, "grad_accum must be at least 1").await;
        let mut a = minimal_args();
        a.grad_accum = Some(4);
        a.step.name = "gradient_accumulation".into();
        refused(a, "both accumulate").await;
        let mut a = minimal_args();
        a.ema = Some(IngredientCfg {
            kind: "scheduler".into(),
            name: "exponential".into(),
            config: serde_json::json!({}),
        });
        refused(a, "ema must be an ema ingredient").await;

        let mut ok = minimal_args();
        ok.max_steps = Some(1);
        ok.grad_accum = Some(1);
        TrainModel.preflight(&ok).await.unwrap();
    }

    /// The trainer contract v2 options round-trip when set, either way, and
    /// reach `train_config.json` only then: a run that sets none keeps the
    /// config (and the checkpoint fingerprint) it had before they existed.
    #[test]
    fn contract_v2_options_reach_the_trainer_only_when_set() {
        let dataset = std::path::Path::new("/data/train.jsonl");
        let out = std::path::Path::new("/stage/checkpoint");
        let unset = trainer_config(dataset, out, &minimal_args());
        let mut unset_keys: Vec<&String> = unset.as_object().unwrap().keys().collect();
        unset_keys.sort();
        assert_eq!(
            unset_keys,
            [
                "batch_size",
                "checkpoint_every_secs",
                "checkpoint_every_steps",
                "code_dirs",
                "collate",
                "dataset_path",
                "device",
                "epochs",
                "log_every_steps",
                "lora_rank",
                "loss",
                "max_seq_len",
                "model",
                "optimizer",
                "output_dir",
                "parallel_strategy",
                "scheduler",
                "seed",
                "step",
                "text_field",
            ],
            "the keys a run without the options has always written"
        );

        for value in [true, false] {
            let mut args = minimal_args();
            args.shuffle = Some(value);
            args.skip_none_batches = Some(value);
            args.dataset_lazy = Some(value);
            args.collate = Some("pkg.data:collate".into());
            let json = serde_json::to_value(&args).unwrap();
            for key in ["shuffle", "skip_none_batches", "dataset_lazy"] {
                assert_eq!(json[key], value, "{key} serialized");
            }
            let back: Args = serde_json::from_value(json).unwrap();
            assert_eq!(
                (back.shuffle, back.skip_none_batches, back.dataset_lazy),
                (Some(value), Some(value), Some(value))
            );
            let config = trainer_config(dataset, out, &args);
            for key in ["shuffle", "skip_none_batches", "dataset_lazy"] {
                assert_eq!(config[key], value, "{key} in the trainer config");
            }
        }
    }

    /// A typo'd value is refused when the arguments are read, not at the
    /// Python boundary.
    #[test]
    fn contract_v2_options_are_booleans() {
        let mut json = serde_json::to_value(minimal_args()).unwrap();
        json["shuffle"] = "false".into();
        assert!(serde_json::from_value::<Args>(json).is_err());
    }

    /// Without a user collate nothing returns a None batch, so the option
    /// would do nothing; it is refused before the stage waits for a GPU.
    #[tokio::test]
    async fn skip_none_batches_without_a_collate_is_refused() {
        let mut args = minimal_args();
        args.skip_none_batches = Some(true);
        for r in [
            TrainModel.preflight(&args).await,
            TrainModelOnSplit.preflight(&args).await,
        ] {
            assert!(
                matches!(&r, Err(StageError::BadInput(m)) if m.contains("needs a collate")),
                "got {r:?}"
            );
        }
        args.skip_none_batches = Some(false);
        TrainModel.preflight(&args).await.unwrap();

        let code = user_code();
        let sha = code_dirs_sha256(&[code.path().to_path_buf()]).unwrap();
        let mut args = python_loss_args(code.path(), Some(sha));
        args.collate = Some("pkg.losses:make_loss".into());
        args.skip_none_batches = Some(true);
        TrainModel.preflight(&args).await.unwrap();
    }

    #[test]
    fn training_opts_into_a_checkpoint_slot_except_distributed_fsdp() {
        let mut a = minimal_args();
        assert!(TrainModel.checkpoint_slot(&a));
        assert!(TrainModelOnSplit.checkpoint_slot(&a));
        a.nnodes = 2;
        assert!(TrainModel.checkpoint_slot(&a), "multi-node DDP checkpoints");
        a.parallel_strategy = ParallelStrategy::Fsdp;
        assert!(!TrainModel.checkpoint_slot(&a));
        assert!(!TrainModelOnSplit.checkpoint_slot(&a));
    }

    /// The slot reaches the trainer process as the contract's environment.
    #[test]
    fn the_slot_reaches_the_trainer_environment() {
        let td = tempfile::tempdir().unwrap();
        let mut ctx = StageContext::for_test(td.path().to_path_buf(), td.path().join("stage"));
        let mut args = minimal_args();
        args.device = "cpu".into();
        let config = td.path().join("train_config.json");
        let env_of = |ctx: &StageContext| -> Vec<(String, String)> {
            let launch = trainer_command(ctx, &args, &config).unwrap();
            let mut env: Vec<_> = launch
                .env
                .into_iter()
                .filter(|(k, _)| k.starts_with("BLUT_"))
                .collect();
            env.sort();
            env
        };
        assert!(env_of(&ctx).is_empty(), "no slot, no contract variables");
        let slot = td.path().join("slot");
        ctx.checkpoint = Some(blut::framework::stage_checkpoint::CheckpointSlot::new(
            slot.clone(),
            true,
            "job-1",
            "job-1/inv/2",
        ));
        let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
        assert_eq!(
            env_of(&ctx),
            vec![
                pair("BLUT_ATTEMPT_ID", "job-1/inv/2"),
                pair("BLUT_CHECKPOINT_DIR", slot.to_str().unwrap()),
                pair("BLUT_RESUME", "1"),
                pair("BLUT_RUN_ID", "job-1"),
            ]
        );
    }

    /// Under `--launcher slurm` the step carries the name the engine records
    /// with the BLUT job, so `blut cancel` can stop a Slurm job that outlived
    /// the process that started it.
    #[test]
    fn a_slurm_step_is_named_after_the_job_and_node() {
        let td = tempfile::tempdir().unwrap();
        let job_dir = td.path().join("20261029-120000-1");
        let mut ctx = StageContext::for_test(job_dir.clone(), job_dir.join("stage"));
        ctx.launch_target = LaunchTarget::Slurm;
        ctx.node_idx = 2;
        let mut args = minimal_args();
        args.device = "cpu".into();
        let launch = trainer_command(&ctx, &args, &td.path().join("c.json")).unwrap();
        assert_eq!(launch.cmdline[0], "srun");
        assert!(
            launch
                .cmdline
                .contains(&"--job-name=blut-20261029-120000-1-2".to_string()),
            "{:?}",
            launch.cmdline
        );
    }

    /// Arguments as existing plans, recipes and tests write them, each with
    /// the canonical JSON the engine keys its cache on, recorded at 869885d,
    /// before the trainer contract v2 fields existed. A new field that
    /// serialized while unset would move every one of these keys.
    const EXISTING_ARGS: &[(&str, &str)] = &[
        (
            r#"{"model":{"kind":"model","name":"from_pretrained","config":{}},
                "optimizer":{"kind":"optimizer","name":"adamw","config":{}},
                "scheduler":{"kind":"scheduler","name":"constant","config":{}},
                "loss":{"kind":"loss","name":"causal_lm","config":{}},
                "epochs":1}"#,
            r#"{"batch_size":32,"device":"cuda","epochs":1,"lora_rank":null,"loss":{"config":{},"kind":"loss","name":"causal_lm"},"model":{"config":{},"kind":"model","name":"from_pretrained"},"nnodes":1,"nproc_per_node":1,"optimizer":{"config":{},"kind":"optimizer","name":"adamw"},"parallel_strategy":"ddp","scheduler":{"config":{},"kind":"scheduler","name":"constant"},"seed":42,"step":{"config":{},"kind":"step","name":"standard"}}"#,
        ),
        (
            r#"{"model":{"kind":"model","name":"from_pretrained","config":{}},
                "optimizer":{"kind":"optimizer","name":"adamw","config":{}},
                "scheduler":{"kind":"scheduler","name":"constant","config":{}},
                "loss":{"kind":"loss","name":"causal_lm","config":{}},
                "epochs":1,"device":"cpu","log_every_steps":1}"#,
            r#"{"batch_size":32,"device":"cpu","epochs":1,"log_every_steps":1,"lora_rank":null,"loss":{"config":{},"kind":"loss","name":"causal_lm"},"model":{"config":{},"kind":"model","name":"from_pretrained"},"nnodes":1,"nproc_per_node":1,"optimizer":{"config":{},"kind":"optimizer","name":"adamw"},"parallel_strategy":"ddp","scheduler":{"config":{},"kind":"scheduler","name":"constant"},"seed":42,"step":{"config":{},"kind":"step","name":"standard"}}"#,
        ),
        (
            r#"{"model":{"kind":"model","name":"custom_module","config":{}},
                "optimizer":{"kind":"optimizer","name":"adamw","config":{}},
                "scheduler":{"kind":"scheduler","name":"constant","config":{}},
                "loss":{"kind":"loss","name":"mse","config":{}},
                "epochs":1,"device":"cpu","log_every_steps":1}"#,
            r#"{"batch_size":32,"device":"cpu","epochs":1,"log_every_steps":1,"lora_rank":null,"loss":{"config":{},"kind":"loss","name":"mse"},"model":{"config":{},"kind":"model","name":"custom_module"},"nnodes":1,"nproc_per_node":1,"optimizer":{"config":{},"kind":"optimizer","name":"adamw"},"parallel_strategy":"ddp","scheduler":{"config":{},"kind":"scheduler","name":"constant"},"seed":42,"step":{"config":{},"kind":"step","name":"standard"}}"#,
        ),
        (
            r#"{"model":{"kind":"model","name":"from_pretrained","config":{}},
                "optimizer":{"kind":"optimizer","name":"adamw","config":{}},
                "scheduler":{"kind":"scheduler","name":"constant","config":{}},
                "loss":{"kind":"loss","name":"cross_entropy","config":{}},
                "epochs":1,"nproc_per_node":2,"parallel_strategy":"fsdp"}"#,
            r#"{"batch_size":32,"device":"cuda","epochs":1,"lora_rank":null,"loss":{"config":{},"kind":"loss","name":"cross_entropy"},"model":{"config":{},"kind":"model","name":"from_pretrained"},"nnodes":1,"nproc_per_node":2,"optimizer":{"config":{},"kind":"optimizer","name":"adamw"},"parallel_strategy":"fsdp","scheduler":{"config":{},"kind":"scheduler","name":"constant"},"seed":42,"step":{"config":{},"kind":"step","name":"standard"}}"#,
        ),
        (
            r#"{"model":{"kind":"model","name":"python",
                         "config":{"target":"proj.heads:build","kwargs":{"rank":8}}},
                "optimizer":{"kind":"optimizer","name":"adamw","config":{"lr":0.0002}},
                "scheduler":{"kind":"scheduler","name":"cosine","config":{"total_epochs":3}},
                "loss":{"kind":"loss","name":"python","config":{"target":"proj.losses:joint"}},
                "step":{"kind":"step","name":"gradient_accumulation","config":{"accum_steps":4}},
                "epochs":3,"batch_size":8,"seed":7,"device":"cuda","nproc_per_node":2,
                "nnodes":2,"text_field":"body","max_seq_len":1024,
                "checkpoint_every_steps":50,"checkpoint_every_secs":300,
                "log_every_steps":10,"code_dirs":["/src/proj"],
                "code_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "collate":"proj.data:collate"}"#,
            r#"{"batch_size":8,"checkpoint_every_secs":300,"checkpoint_every_steps":50,"code_dirs":["/src/proj"],"code_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","collate":"proj.data:collate","device":"cuda","epochs":3,"log_every_steps":10,"lora_rank":null,"loss":{"config":{"target":"proj.losses:joint"},"kind":"loss","name":"python"},"max_seq_len":1024,"model":{"config":{"kwargs":{"rank":8},"target":"proj.heads:build"},"kind":"model","name":"python"},"nnodes":2,"nproc_per_node":2,"optimizer":{"config":{"lr":0.0002},"kind":"optimizer","name":"adamw"},"parallel_strategy":"ddp","scheduler":{"config":{"total_epochs":3},"kind":"scheduler","name":"cosine"},"seed":7,"step":{"config":{"accum_steps":4},"kind":"step","name":"gradient_accumulation"},"text_field":"body"}"#,
        ),
    ];

    #[test]
    fn existing_arguments_keep_their_canonical_bytes() {
        for (i, (input, golden)) in EXISTING_ARGS.iter().enumerate() {
            let args: Args = serde_json::from_str(input).unwrap();
            let value = serde_json::to_value(&args).unwrap();
            let canon = blut::framework::CacheHandle::canonical_json_bytes(&value);
            let canon = String::from_utf8(canon).unwrap();
            assert_eq!(canon, *golden, "fixture {i}'s canonical arguments moved");
            let back: Args = serde_json::from_value(value.clone()).unwrap();
            assert_eq!(
                serde_json::to_value(&back).unwrap(),
                value,
                "fixture {i} does not round-trip"
            );
        }
    }

    #[test]
    fn args_schema_is_valid() {
        let schema = schemars::schema_for!(Args);
        assert!(schema.schema.object.is_some());
    }

    #[test]
    fn parallel_strategy_defaults_to_ddp() {
        // Omitted in JSON → "ddp" (back-compat: existing specs are unchanged).
        let json = serde_json::json!({
            "model": {"kind": "model", "name": "from_pretrained", "config": {}},
            "optimizer": {"kind": "optimizer", "name": "adamw", "config": {}},
            "scheduler": {"kind": "scheduler", "name": "constant", "config": {}},
            "loss": {"kind": "loss", "name": "cross_entropy", "config": {}},
            "epochs": 1,
        });
        let args: Args = serde_json::from_value(json).unwrap();
        assert_eq!(args.parallel_strategy, ParallelStrategy::Ddp);
        assert_eq!(args.nproc_per_node, 1);
    }

    #[test]
    fn parallel_strategy_fsdp_roundtrips() {
        let json = serde_json::json!({
            "model": {"kind": "model", "name": "from_pretrained", "config": {}},
            "optimizer": {"kind": "optimizer", "name": "adamw", "config": {}},
            "scheduler": {"kind": "scheduler", "name": "constant", "config": {}},
            "loss": {"kind": "loss", "name": "cross_entropy", "config": {}},
            "epochs": 1,
            "nproc_per_node": 2,
            "parallel_strategy": "fsdp",
        });
        let args: Args = serde_json::from_value(json).unwrap();
        assert_eq!(args.parallel_strategy, ParallelStrategy::Fsdp);
        assert_eq!(args.nproc_per_node, 2);
    }

    #[test]
    fn parallel_strategy_rejects_unknown() {
        // A typo is caught by serde at deserialize, not deferred to Python.
        let bad: Result<ParallelStrategy, _> = serde_json::from_value(serde_json::json!("zero3"));
        assert!(bad.is_err());
    }

    #[test]
    fn ingredient_cfg_serde_roundtrip() {
        let cfg = IngredientCfg {
            kind: "optimizer".into(),
            name: "adamw".into(),
            config: serde_json::json!({"lr": 1e-3}),
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let back: IngredientCfg = serde_json::from_str(&json).unwrap();
        assert_eq!(back.kind, "optimizer");
        assert_eq!(back.name, "adamw");
    }

    /// A project package on disk, the way `code_dirs` points at one.
    fn user_code() -> tempfile::TempDir {
        let td = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(td.path().join("pkg")).unwrap();
        std::fs::write(td.path().join("pkg/__init__.py"), "").unwrap();
        std::fs::write(
            td.path().join("pkg/losses.py"),
            "def make_loss():\n    return lambda out, batch: out.sum()\n",
        )
        .unwrap();
        td
    }

    fn python_loss_args(code: &std::path::Path, sha: Option<String>) -> Args {
        let mut args = minimal_args();
        args.loss = IngredientCfg {
            kind: "loss".into(),
            name: "python".into(),
            config: serde_json::json!({"target": "pkg.losses:make_loss"}),
        };
        args.code_dirs = vec![code.to_path_buf()];
        args.code_sha256 = sha;
        args
    }

    #[tokio::test]
    async fn matching_code_hash_passes_preflight() {
        let code = user_code();
        let sha = code_dirs_sha256(&[code.path().to_path_buf()]).unwrap();
        let args = python_loss_args(code.path(), Some(sha));
        TrainModel.preflight(&args).await.unwrap();
        TrainModelOnSplit.preflight(&args).await.unwrap();
    }

    #[tokio::test]
    async fn a_python_ingredient_without_code_dirs_is_refused() {
        let code = user_code();
        let mut args = python_loss_args(code.path(), None);
        args.code_dirs.clear();
        let r = TrainModel.preflight(&args).await;
        assert!(
            matches!(&r, Err(StageError::BadInput(m)) if m.contains("needs code_dirs")),
            "got {r:?}"
        );
        let mut args = minimal_args();
        args.collate = Some("pkg.data:collate".into());
        assert!(TrainModel.preflight(&args).await.is_err(), "collate alone");
    }

    #[tokio::test]
    async fn code_dirs_without_a_hash_are_refused_with_the_hash() {
        let code = user_code();
        let sha = code_dirs_sha256(&[code.path().to_path_buf()]).unwrap();
        let r = TrainModel
            .preflight(&python_loss_args(code.path(), None))
            .await;
        assert!(
            matches!(&r, Err(StageError::BadInput(m)) if m.contains(&sha)),
            "got {r:?}"
        );
    }

    /// The point of the hash: an edit to the user's code after the
    /// arguments were written is refused, not trained under the old key.
    #[tokio::test]
    async fn an_edit_to_the_code_is_refused() {
        let code = user_code();
        let sha = code_dirs_sha256(&[code.path().to_path_buf()]).unwrap();
        std::fs::write(
            code.path().join("pkg/losses.py"),
            "def make_loss():\n    return lambda out, batch: 2 * out.sum()\n",
        )
        .unwrap();
        let r = TrainModel
            .preflight(&python_loss_args(code.path(), Some(sha)))
            .await;
        assert!(
            matches!(&r, Err(StageError::BadInput(m)) if m.contains("does not match")),
            "got {r:?}"
        );
    }

    #[test]
    fn the_hash_ignores_python_caches_and_dot_entries_but_not_new_files() {
        let code = user_code();
        let dirs = [code.path().to_path_buf()];
        let before = code_dirs_sha256(&dirs).unwrap();
        std::fs::create_dir_all(code.path().join("pkg/__pycache__")).unwrap();
        std::fs::write(code.path().join("pkg/__pycache__/losses.pyc"), "x").unwrap();
        std::fs::write(code.path().join("pkg/stale.pyc"), "x").unwrap();
        std::fs::create_dir_all(code.path().join(".git")).unwrap();
        std::fs::write(code.path().join(".git/HEAD"), "x").unwrap();
        assert_eq!(code_dirs_sha256(&dirs).unwrap(), before);
        std::fs::write(code.path().join("pkg/extra.py"), "").unwrap();
        assert_ne!(code_dirs_sha256(&dirs).unwrap(), before);
    }

    /// Issue #17: a `custom_module` model imports the user's code, so it is
    /// refused without `code_dirs`, like a `python` ingredient.
    fn custom_module_args(code: &std::path::Path, sha: Option<String>) -> Args {
        let mut args = minimal_args();
        args.model = IngredientCfg {
            kind: "model".into(),
            name: "custom_module".into(),
            config: serde_json::json!({"module_path": "pkg.losses.Net"}),
        };
        args.code_dirs = vec![code.to_path_buf()];
        args.code_sha256 = sha;
        args
    }

    #[tokio::test]
    async fn a_custom_module_without_code_dirs_is_refused() {
        let code = user_code();
        let mut args = custom_module_args(code.path(), None);
        args.code_dirs.clear();
        for r in [
            TrainModel.preflight(&args).await,
            TrainModelOnSplit.preflight(&args).await,
        ] {
            assert!(
                matches!(&r, Err(StageError::BadInput(m))
                    if m.contains("needs code_dirs") && m.contains("custom_module")),
                "got {r:?}"
            );
        }
    }

    /// Edit the module, keep the arguments: the old arguments are refused,
    /// and the arguments that match the edited code have a different cache
    /// key (the canonical bytes the engine keys on).
    #[tokio::test]
    async fn editing_a_custom_module_changes_the_cache_key() {
        let canon = |a: &Args| {
            blut::framework::CacheHandle::canonical_json_bytes(&serde_json::to_value(a).unwrap())
        };
        let code = user_code();
        let sha1 = code_dirs_sha256(&[code.path().to_path_buf()]).unwrap();
        let before = custom_module_args(code.path(), Some(sha1));
        TrainModel.preflight(&before).await.unwrap();

        std::fs::write(
            code.path().join("pkg/losses.py"),
            "import torch\n\nclass Net(torch.nn.Module):\n    pass\n",
        )
        .unwrap();
        let r = TrainModel.preflight(&before).await;
        assert!(
            matches!(&r, Err(StageError::BadInput(m)) if m.contains("does not match")),
            "same arguments after the edit: {r:?}"
        );
        let sha2 = code_dirs_sha256(&[code.path().to_path_buf()]).unwrap();
        let after = custom_module_args(code.path(), Some(sha2));
        TrainModel.preflight(&after).await.unwrap();
        assert_ne!(
            canon(&before),
            canon(&after),
            "the edit must change the key"
        );
    }

    /// Runs without a `custom_module` keep their canonical bytes: a
    /// `from_pretrained` run with no code_dirs serializes exactly as it did
    /// before this check existed.
    #[test]
    fn runs_without_custom_module_keep_their_canonical_arguments() {
        let canon = blut::framework::CacheHandle::canonical_json_bytes(
            &serde_json::to_value(minimal_args()).unwrap(),
        );
        assert_eq!(
            String::from_utf8(canon).unwrap(),
            r#"{"batch_size":32,"device":"cuda","epochs":1,"lora_rank":null,"loss":{"config":{},"kind":"loss","name":"causal_lm"},"model":{"config":{},"kind":"model","name":"from_pretrained"},"nnodes":1,"nproc_per_node":1,"optimizer":{"config":{},"kind":"optimizer","name":"adamw"},"parallel_strategy":"ddp","scheduler":{"config":{},"kind":"scheduler","name":"constant"},"seed":42,"step":{"config":{},"kind":"step","name":"standard"}}"#
        );
    }

    /// `tests/contained_e2e/windows.py` recomputes this hash in Python; both
    /// must agree on this tree.
    #[test]
    fn the_hash_matches_the_python_reimplementation() {
        let td = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(td.path().join("pkg")).unwrap();
        std::fs::create_dir_all(td.path().join(".git")).unwrap();
        std::fs::write(td.path().join("pkg/a.py"), "x").unwrap();
        std::fs::write(td.path().join("b.py"), "y").unwrap();
        std::fs::write(td.path().join(".git/c"), "z").unwrap();
        assert_eq!(
            code_dirs_sha256(&[td.path().to_path_buf()]).unwrap(),
            "5083887214013b95d04a200da30ac4e1fb8d3fc3d0e9c82707dff07504878e1c"
        );
    }

    #[test]
    fn code_sha256_without_code_dirs_is_refused() {
        let mut args = minimal_args();
        args.code_sha256 = Some("abc".into());
        assert!(check_user_code(&args).is_err());
    }

    #[test]
    fn code_dirs_lead_the_trainer_path_and_reach_its_config() {
        let td = tempfile::tempdir().unwrap();
        let ctx = StageContext::for_test(td.path().to_path_buf(), td.path().join("stage"));
        let code = user_code();
        let args = python_loss_args(code.path(), None);
        let launch = trainer_command(&ctx, &args, &td.path().join("c.json")).unwrap();
        let path = launch
            .env
            .iter()
            .find(|(k, _)| k == "PYTHONPATH")
            .map(|(_, v)| v.clone())
            .expect("PYTHONPATH set");
        let first = std::env::split_paths(&path).next().unwrap();
        assert_eq!(first, code.path());
        assert!(
            launch
                .env
                .iter()
                .any(|(k, v)| k == "PYTHONDONTWRITEBYTECODE" && v == "1")
        );
        let none = trainer_command(&ctx, &minimal_args(), &td.path().join("c.json")).unwrap();
        assert!(none.env.iter().all(|(k, _)| k != "PYTHONPATH"));
    }
}
