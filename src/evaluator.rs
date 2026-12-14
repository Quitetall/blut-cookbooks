//! Run the `blut_core.evaluator` Python module over a checkpoint and a
//! dataset, and read its report back as an `EvalReport`.
//!
//! Shared by the standard cookbook's `eval_loss` stage and the core
//! cookbook's evaluation stages, which each carried — or lacked — their own
//! copy of this subprocess plumbing.
//!
//! A report may hold a scorecard block under `"blut.scorecard"`, with an
//! items file beside it (CONTRACT.md, "Eval reports"). The Python writes both;
//! [`read_report`] checks them and passes them through.

use std::path::Path;

use blut::artifacts::EvalReport;
use blut::config::launcher::LaunchTarget;
use blut::framework::artifact::ContentHash;
use blut::framework::error::StageError;
use blut::framework::stage::StageContext;

/// One evaluation: which checkpoint, on which rows, measured how.
#[derive(Clone, Debug)]
pub struct EvalRequest<'a> {
    /// Directory the trainer wrote: `hf/` (a HuggingFace model) and `model.pt`.
    pub checkpoint_path: &'a Path,
    /// JSONL rows to evaluate on.
    pub dataset_path: &'a Path,
    /// The eval ingredient, as `{"kind": "eval", "name": ..., "config": {...}}`.
    pub eval: serde_json::Value,
    /// The loss ingredient training used, for eval ingredients that score with
    /// it (`loss_eval`). `None` lets the evaluator pick the model's own loss.
    pub loss: Option<serde_json::Value>,
    pub batch_size: u32,
    /// `"cuda"` or `"cpu"`. The evaluator runs on the CPU when CUDA is absent.
    pub device: &'a str,
    /// Causal-LM packing, as for training. `None` uses the evaluator's
    /// defaults (`"text"`, 512).
    pub text_field: Option<&'a str>,
    pub max_seq_len: Option<u32>,
}

/// Run the evaluator in `ctx.stage_dir` and return its report.
///
/// `evaluator` names the report's producer (the `EvalReport::evaluator`
/// field). Every failure is a stage error: a report is only returned when the
/// evaluator exited cleanly and wrote one.
pub async fn run_evaluator(
    ctx: &StageContext,
    req: &EvalRequest<'_>,
    evaluator: &str,
) -> Result<EvalReport, StageError> {
    if !req.checkpoint_path.exists() {
        return Err(StageError::BadInput(format!(
            "checkpoint not found: {}",
            req.checkpoint_path.display()
        )));
    }
    if !req.dataset_path.is_file() {
        return Err(StageError::BadInput(format!(
            "dataset not found: {}",
            req.dataset_path.display()
        )));
    }
    let config = serde_json::json!({
        "checkpoint_path": req.checkpoint_path,
        "dataset_path": req.dataset_path,
        "eval": req.eval,
        "loss": req.loss,
        "batch_size": req.batch_size,
        "device": req.device,
        "text_field": req.text_field,
        "max_seq_len": req.max_seq_len,
    });
    let config_path = ctx.stage_dir.join("eval_config.json");
    let config_json = serde_json::to_string_pretty(&config)
        .map_err(|error| StageError::Backend(anyhow::anyhow!("serialize eval config: {error}")))?;
    std::fs::write(&config_path, config_json).map_err(|source| StageError::Io {
        path: config_path.clone(),
        source,
    })?;

    let output_path = ctx.stage_dir.join("eval_report.json");
    let cmdline = vec![
        crate::local_stage::python(),
        "-m".to_string(),
        "blut_core.evaluator".to_string(),
        "--config".to_string(),
        config_path.display().to_string(),
        "--output".to_string(),
        output_path.display().to_string(),
    ];
    // Contained (memory cap, peak, tree kill on cancel or timeout); see local_stage.
    let status = crate::local_stage::run(
        ctx,
        LaunchTarget::Local,
        "blut-evaluator",
        &cmdline,
        Some(&ctx.stage_dir),
        &[],
    )
    .await
    .map_err(|e| match e {
        StageError::Backend(error) => StageError::Backend(anyhow::anyhow!(
            "failed to run blut_core.evaluator: {error}"
        )),
        other => other,
    })?;
    if !status.success() {
        return Err(StageError::Backend(anyhow::anyhow!(
            "blut_core.evaluator exited with {status}"
        )));
    }

    read_report(&output_path, evaluator)
}

/// Read the report an evaluator process wrote at `path` as an `EvalReport`.
///
/// A report with a scorecard block is checked first: the block's keys and
/// types ([`check_scorecard_block`]), and its items file beside the report
/// (its SHA-256 and line count). The block and the items pass through
/// unchanged; this only refuses a report the engine would refuse later, with
/// the evaluator still named.
pub fn read_report(path: &Path, evaluator: &str) -> Result<EvalReport, StageError> {
    let report_json = std::fs::read_to_string(path).map_err(|source| StageError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let metrics: serde_json::Value = serde_json::from_str(&report_json).map_err(|error| {
        StageError::Backend(anyhow::anyhow!("failed to parse eval report: {error}"))
    })?;
    let report_dir = path.parent().unwrap_or(Path::new("."));
    check_report_items(report_dir, &metrics).map_err(|error| {
        StageError::Backend(anyhow::anyhow!(
            "{evaluator} wrote a bad scorecard block in {}: {error}",
            path.display()
        ))
    })?;
    let content_hash = ContentHash::hash_file(path).map_err(|source| StageError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(EvalReport {
        path: path.to_path_buf(),
        evaluator: evaluator.into(),
        metrics,
        content_hash,
    })
}

// ── the scorecard block (CONTRACT.md, "Eval reports") ─────────────────

/// Where an eval report holds its scorecard block.
pub const SCORECARD_KEY: &str = "blut.scorecard";
/// The block's `schema`.
pub const BLOCK_SCHEMA: &str = "blut.scorecard-block/v1";
/// The items file's `format`.
pub const ITEMS_FORMAT: &str = "blut.items/v1";

/// Check the keys and types of a scorecard block, as the engine's
/// docs/SCORECARD.md lays them out.
///
/// A `serde_json::Value` check: typed deserialization into the engine's
/// `ScorecardBlock` waits until the cookbooks pin an engine that has it.
pub fn check_scorecard_block(block: &serde_json::Value) -> Result<(), String> {
    let block = block.as_object().ok_or("the block is not an object")?;
    match block.get("schema").and_then(|v| v.as_str()) {
        Some(BLOCK_SCHEMA) => {}
        other => return Err(format!("schema is {other:?}, not {BLOCK_SCHEMA:?}")),
    }
    let metrics = block
        .get("metrics")
        .and_then(|v| v.as_object())
        .ok_or("metrics is not an object")?;
    for (name, metric) in metrics {
        check_metric(metric).map_err(|e| format!("metric '{name}': {e}"))?;
    }
    if let Some(items) = block.get("items") {
        let items = items.as_object().ok_or("items is not an object")?;
        for key in ["path", "sha256", "format", "ids_sha256"] {
            if !items.get(key).is_some_and(|v| v.is_string()) {
                return Err(format!("items.{key} is not a string"));
            }
        }
        if items["format"] != ITEMS_FORMAT {
            return Err(format!(
                "items.format is {}, not {ITEMS_FORMAT}",
                items["format"]
            ));
        }
        for key in ["sha256", "ids_sha256"] {
            if !is_sha256_hex(items[key].as_str().unwrap_or_default()) {
                return Err(format!("items.{key} is not a SHA-256 in lowercase hex"));
            }
        }
        if !items.get("n_items").is_some_and(|v| v.is_u64()) {
            return Err("items.n_items is not a whole number".into());
        }
        if items.get("cluster_field").is_some_and(|v| !v.is_string()) {
            return Err("items.cluster_field is not a string".into());
        }
    }
    if let Some(comparability) = block.get("comparability") {
        let comparability = comparability
            .as_object()
            .ok_or("comparability is not an object")?;
        if let Some((key, _)) = comparability.iter().find(|(_, v)| !v.is_string()) {
            return Err(format!("comparability.{key} is not a string"));
        }
    }
    Ok(())
}

fn check_metric(metric: &serde_json::Value) -> Result<(), String> {
    let metric = metric.as_object().ok_or("not an object")?;
    let measured = match metric.get("status") {
        Some(serde_json::Value::String(s)) if s == "measured" => true,
        Some(serde_json::Value::String(s)) if s == "missing" => false,
        Some(serde_json::Value::Object(o)) if o.len() == 1 => {
            let (kind, body) = o.iter().next().expect("one entry");
            let field = match kind.as_str() {
                "non_finite" => "token",
                "skipped" => "reason",
                other => return Err(format!("unknown status '{other}'")),
            };
            if !body.get(field).is_some_and(|v| v.is_string()) {
                return Err(format!("status {kind} has no {field}"));
            }
            false
        }
        other => return Err(format!("status {other:?} is not a known status")),
    };
    match metric.get("value") {
        Some(v) if v.is_number() => {}
        Some(v) if !v.is_null() => return Err(format!("value {v} is not a number")),
        _ if measured => return Err("it is measured but has no value".into()),
        _ => {}
    }
    if !metric.get("n").is_some_and(|v| v.is_u64()) {
        return Err("n is not a whole number".into());
    }
    match metric.get("aggregate").and_then(|v| v.as_str()) {
        Some("mean" | "weighted_mean" | "opaque") => {}
        other => {
            return Err(format!(
                "aggregate {other:?} is not mean, weighted_mean or opaque"
            ));
        }
    }
    if metric.get("stderr").is_some_and(|v| !v.is_number()) {
        return Err("stderr is not a number".into());
    }
    if metric
        .get("higher_is_better")
        .is_some_and(|v| !v.is_boolean())
    {
        return Err("higher_is_better is not a boolean".into());
    }
    if metric.get("unit").is_some_and(|v| !v.is_string()) {
        return Err("unit is not a string".into());
    }
    Ok(())
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Check the scorecard block of report `metrics`, if it has one, and the
/// items file it names inside `report_dir`: present, with the SHA-256 and
/// the number of lines the block records.
pub fn check_report_items(report_dir: &Path, metrics: &serde_json::Value) -> Result<(), String> {
    let Some(block) = metrics.get(SCORECARD_KEY) else {
        return Ok(());
    };
    check_scorecard_block(block)?;
    let Some(items) = block.get("items") else {
        return Ok(());
    };
    let relative = Path::new(items["path"].as_str().unwrap_or_default());
    if relative.as_os_str().is_empty()
        || !relative
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
    {
        return Err(format!(
            "items.path {} is not a path inside the report's folder",
            relative.display()
        ));
    }
    let file = report_dir.join(relative);
    let bytes = std::fs::read(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
    let sha = ContentHash::of_bytes(&bytes).to_hex();
    if sha != items["sha256"].as_str().unwrap_or_default() {
        return Err(format!(
            "{} has SHA-256 {sha}, but the block says {}",
            file.display(),
            items["sha256"]
        ));
    }
    let lines = bytes.iter().filter(|&&b| b == b'\n').count() as u64;
    if Some(lines) != items["n_items"].as_u64() || bytes.last().is_some_and(|&b| b != b'\n') {
        return Err(format!(
            "{} has {lines} newline-ended lines, but the block says {}",
            file.display(),
            items["n_items"]
        ));
    }
    Ok(())
}

/// Environment that lets a Python outside the cookbook's own environment
/// import `blut_core`: `PYTHONPATH` with the `python/` directory of this
/// source tree (or `$BLUT_CORE_PYTHONPATH`) in front. Empty when neither is
/// there; the interpreter then needs `blut-core` installed.
pub fn blut_core_pythonpath() -> Vec<(String, String)> {
    let dir = std::env::var("BLUT_CORE_PYTHONPATH")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            let built_from = Path::new(env!("CARGO_MANIFEST_DIR")).join("python");
            built_from
                .join("blut_core")
                .join("lm_harness.py")
                .is_file()
                .then_some(built_from)
        });
    let Some(dir) = dir else {
        return Vec::new();
    };
    let mut value = dir.display().to_string();
    if let Ok(existing) = std::env::var("PYTHONPATH")
        && !existing.is_empty()
    {
        value = format!("{value}{}{existing}", if cfg!(windows) { ";" } else { ":" });
    }
    vec![("PYTHONPATH".to_string(), value)]
}
