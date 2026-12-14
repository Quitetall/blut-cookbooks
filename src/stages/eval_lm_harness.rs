//! Stage 14 — `eval_lm_harness`.
//!
//! Runs EleutherAI lm-evaluation-harness on a checkpoint, item by item. Input
//! is a checkpoint, output is an `EvalReport` with:
//!
//! - `tasks.<task>.<metric>`: lm-eval's own numbers (`acc`, `acc_stderr`, and
//!   `<metric>@<filter>` for a filter other than `none`), which
//!   `merge_reports` reads;
//! - `n_samples.<task>`: how many documents each task scored;
//! - `"blut.scorecard"`: the scorecard block, with `items.jsonl` beside the
//!   report. An item is `<task>:<doc_id>`, a metric `<task>.<metric>`
//!   (CONTRACT.md, "Eval reports").
//!
//! The work is `python -m blut_core.lm_harness` in its own venv
//! (`LM_EVAL_PROFILE`, `$BLUT_LM_EVAL_VENV`), which calls
//! `lm_eval.simple_evaluate(model="hf", log_samples=True)` with fixed seeds.
//! The checkpoint may be any layout `blut_core.checkpoint_layout` knows:
//! `hf/`, a model at the root, or a peft adapter (loaded onto its base).
//! Resources are `[Gpu, Network]`: the harness downloads benchmark datasets
//! on first use.
//!
//! The stage reports no per-step progress: the engine's forwarder for that is
//! not public in the pinned release.
//!
//! It used to return a score derived from the checkpoint's content hash,
//! then (schema 2) to refuse to run. Schema 3 measures.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use blut::artifacts::{DatasetJsonl, EvalReport, HfCheckpoint};
use blut::config::launcher::LaunchTarget;
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{Stage, StageContext};

use crate::backends::hf_trainer::venv::{LM_EVAL_PROFILE, ensure_venv_profile};

pub struct EvalLmHarness;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Args {
    /// lm-eval task names, such as `hellaswag` or `arc_easy`.
    pub tasks: Vec<String>,
    #[serde(default = "default_num_fewshot")]
    pub num_fewshot: u32,
    /// Score at most this many documents per task (lm-eval's `limit`). Unset
    /// scores every document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u64>,
    /// lm-eval's batch size. Unset keeps lm-eval's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<u32>,
    /// `cuda`, `cuda:N` or `cpu`.
    #[serde(default = "default_device")]
    pub device: String,
    /// Format prompts with the tokenizer's chat template.
    #[serde(default)]
    pub apply_chat_template: bool,
    /// The weights' dtype for lm-eval's `hf` model (`bfloat16`, …). Unset
    /// keeps lm-eval's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
}
fn default_num_fewshot() -> u32 {
    0
}
fn default_device() -> String {
    "cuda".into()
}

impl Args {
    /// The default arguments for `tasks`.
    pub fn for_tasks(tasks: Vec<String>) -> Self {
        Args {
            tasks,
            num_fewshot: default_num_fewshot(),
            limit: None,
            batch_size: None,
            device: default_device(),
            apply_chat_template: false,
            dtype: None,
        }
    }

    fn validate(&self) -> Result<(), StageError> {
        if self.tasks.is_empty() {
            return Err(StageError::BadInput(
                "eval_lm_harness: tasks list must be non-empty".into(),
            ));
        }
        if let Some(task) = self
            .tasks
            .iter()
            .find(|t| t.trim().is_empty() || t.contains(','))
        {
            return Err(StageError::BadInput(format!(
                "eval_lm_harness: task {task:?} is not one task name"
            )));
        }
        if self.limit == Some(0) {
            return Err(StageError::BadInput(
                "eval_lm_harness: limit must be at least 1 (unset scores every document)".into(),
            ));
        }
        if self.batch_size == Some(0) {
            return Err(StageError::BadInput(
                "eval_lm_harness: batch_size must be at least 1".into(),
            ));
        }
        Ok(())
    }
}

/// The config `blut_core.lm_harness` reads.
fn harness_config(checkpoint: &std::path::Path, args: &Args) -> serde_json::Value {
    serde_json::json!({
        "checkpoint_path": checkpoint,
        "tasks": args.tasks,
        "num_fewshot": args.num_fewshot,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "device": args.device,
        "apply_chat_template": args.apply_chat_template,
        "dtype": args.dtype,
    })
}

#[async_trait]
impl Stage for EvalLmHarness {
    const NAME: &'static str = "eval_lm_harness";
    // 3: runs lm-eval (schema 2 refused to run; schema 1 invented scores).
    const SCHEMA: u32 = 3;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu, Resource::Network];
    // Tuple input: shares the (HfCheckpoint, DatasetJsonl) shape
    // with `eval_loss` + `eval_judge` so the `eval_suite` recipe
    // can fork3 from a single materialization. lm-eval brings its own
    // benchmark data, so the dataset half is unused.
    type Input = (HfCheckpoint, DatasetJsonl);
    type Output = EvalReport;
    type Args = Args;

    async fn run(
        &self,
        ctx: &StageContext,
        input: Self::Input,
        args: &Args,
    ) -> Result<EvalReport, StageError> {
        let (ckpt, _dataset) = input;
        args.validate()?;
        if !ckpt.path.exists() {
            return Err(StageError::BadInput(format!(
                "checkpoint not found: {}",
                ckpt.path.display()
            )));
        }
        let python = tokio::task::spawn_blocking(|| ensure_venv_profile(&LM_EVAL_PROFILE))
            .await
            .map_err(|e| StageError::Backend(anyhow::anyhow!("lm-eval venv: {e}")))?
            .map_err(|e| StageError::Backend(anyhow::anyhow!("lm-eval venv: {e}")))?;

        let config_path = ctx.stage_dir.join("lm_harness_config.json");
        let body = serde_json::to_vec_pretty(&harness_config(&ckpt.path, args)).map_err(|e| {
            StageError::Backend(anyhow::anyhow!("serialize lm_harness config: {e}"))
        })?;
        std::fs::write(&config_path, body).map_err(|source| StageError::Io {
            path: config_path.clone(),
            source,
        })?;
        let output_path = ctx.stage_dir.join("eval_report.json");
        let cmdline = vec![
            python.display().to_string(),
            "-m".to_string(),
            "blut_core.lm_harness".to_string(),
            "--config".to_string(),
            config_path.display().to_string(),
            "--output".to_string(),
            output_path.display().to_string(),
        ];
        let status = crate::local_stage::run(
            ctx,
            LaunchTarget::Local,
            "blut-lm_harness",
            &cmdline,
            Some(&ctx.stage_dir),
            &crate::evaluator::blut_core_pythonpath(),
        )
        .await
        .map_err(|e| match e {
            StageError::Backend(error) => StageError::Backend(anyhow::anyhow!(
                "failed to run blut_core.lm_harness: {error}"
            )),
            other => other,
        })?;
        if !status.success() {
            return Err(StageError::Backend(anyhow::anyhow!(
                "blut_core.lm_harness exited with {status}"
            )));
        }
        crate::evaluator::read_report(&output_path, Self::NAME)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut::framework::artifact::ContentHash;
    use std::path::PathBuf;

    fn ckpt() -> HfCheckpoint {
        HfCheckpoint {
            path: PathBuf::from("/tmp/ckpt-that-does-not-exist"),
            base_model: "Qwen/Qwen3-7B".into(),
            method_tag: "qlora_merged".into(),
            content_hash: ContentHash::of_bytes(b"ckpt"),
            final_loss: Some(0.4),
        }
    }
    fn ds() -> DatasetJsonl {
        DatasetJsonl {
            path: PathBuf::from("/tmp/x.jsonl"),
            content_hash: ContentHash::of_bytes(b""),
            n_examples: 10,
        }
    }
    fn ctx(td: &std::path::Path) -> StageContext {
        std::fs::create_dir_all(td.join("stage")).unwrap();
        StageContext::for_test(td.to_path_buf(), td.join("stage"))
    }

    #[tokio::test]
    async fn rejects_empty_tasks() {
        let td = tempfile::tempdir().unwrap();
        let r = EvalLmHarness
            .run(&ctx(td.path()), (ckpt(), ds()), &Args::for_tasks(vec![]))
            .await;
        assert!(matches!(r, Err(StageError::BadInput(_))));
    }

    #[tokio::test]
    async fn rejects_bad_arguments_before_building_a_venv() {
        let td = tempfile::tempdir().unwrap();
        let mut zero = Args::for_tasks(vec!["hellaswag".into()]);
        zero.limit = Some(0);
        let two = Args::for_tasks(vec!["hellaswag,arc_easy".into()]);
        let mut batch = Args::for_tasks(vec!["hellaswag".into()]);
        batch.batch_size = Some(0);
        for args in [zero, two, batch] {
            let r = EvalLmHarness
                .run(&ctx(td.path()), (ckpt(), ds()), &args)
                .await;
            assert!(matches!(r, Err(StageError::BadInput(_))), "{args:?}: {r:?}");
        }
    }

    #[tokio::test]
    async fn refuses_a_checkpoint_that_does_not_exist() {
        let td = tempfile::tempdir().unwrap();
        let r = EvalLmHarness
            .run(
                &ctx(td.path()),
                (ckpt(), ds()),
                &Args::for_tasks(vec!["hellaswag".into()]),
            )
            .await;
        assert!(
            matches!(&r, Err(StageError::BadInput(m)) if m.contains("checkpoint not found")),
            "got {r:?}"
        );
    }

    #[test]
    fn old_args_still_parse_and_new_ones_default() {
        let args: Args =
            serde_json::from_value(serde_json::json!({"tasks": ["arc_easy"], "num_fewshot": 5}))
                .unwrap();
        assert_eq!(args.num_fewshot, 5);
        assert_eq!(args.limit, None);
        assert_eq!(args.batch_size, None);
        assert_eq!(args.device, "cuda");
        assert!(!args.apply_chat_template);
        let config = harness_config(std::path::Path::new("/ckpt"), &args);
        assert_eq!(
            config,
            serde_json::json!({
                "checkpoint_path": "/ckpt", "tasks": ["arc_easy"], "num_fewshot": 5,
                "limit": null, "batch_size": null, "device": "cuda",
                "apply_chat_template": false, "dtype": null,
            })
        );
    }

    #[test]
    fn declares_gpu_and_network() {
        assert_eq!(EvalLmHarness::SCHEMA, 3);
        assert!(EvalLmHarness::RESOURCES.contains(&Resource::Gpu));
        assert!(EvalLmHarness::RESOURCES.contains(&Resource::Network));
    }

    /// End to end through the stage with the fake lm_eval of
    /// `python/blut_core/tests/fixtures`: a venv whose `python` puts the fake
    /// on the path, run bare (`BLUT_NO_CONTAIN`) so the test starts no
    /// systemd unit. The report passes through with its scorecard block, and
    /// the items file is checked.
    #[cfg(unix)]
    #[test]
    fn runs_the_harness_and_passes_the_scorecard_through() {
        use std::os::unix::fs::PermissionsExt;
        if std::process::Command::new("python3")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipping: no python3 on PATH");
            return;
        }
        let td = tempfile::tempdir().unwrap();
        let venv = td.path().join("venv");
        std::fs::create_dir_all(venv.join("bin")).unwrap();
        std::fs::write(venv.join(".blut_hf_venv_version"), LM_EVAL_PROFILE.version).unwrap();
        let fake = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("python/blut_core/tests/fixtures/fake_lm_eval");
        let py = venv.join("bin/python");
        std::fs::write(
            &py,
            format!(
                "#!/bin/sh\nPYTHONPATH=\"{}:$PYTHONPATH\" exec python3 \"$@\"\n",
                fake.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
        let checkpoint = td.path().join("ckpt");
        std::fs::create_dir_all(&checkpoint).unwrap();
        std::fs::write(checkpoint.join("config.json"), "{}").unwrap();
        let mut input = ckpt();
        input.path = checkpoint;

        let ctx = ctx(td.path());
        let mut args = Args::for_tasks(vec!["fake_mc".into(), "fake_ppl".into()]);
        args.device = "cpu".into();
        let report = {
            let _guard = crate::TEST_ENV_LOCK.lock().expect("test env lock poisoned");
            let saved: Vec<_> = ["BLUT_LM_EVAL_VENV", "BLUT_NO_CONTAIN"]
                .iter()
                .map(|k| (*k, std::env::var(k).ok()))
                .collect();
            // SAFETY: env-mutating tests hold TEST_ENV_LOCK.
            unsafe {
                std::env::set_var("BLUT_LM_EVAL_VENV", &venv);
                std::env::set_var("BLUT_NO_CONTAIN", "1");
            }
            let report = tokio::runtime::Runtime::new()
                .unwrap()
                .block_on(EvalLmHarness.run(&ctx, (input, ds()), &args));
            for (key, value) in saved {
                match value {
                    Some(v) => unsafe { std::env::set_var(key, v) },
                    None => unsafe { std::env::remove_var(key) },
                }
            }
            report
        };
        let report = report.expect("the stage runs the fake harness");
        assert_eq!(report.evaluator, "eval_lm_harness");
        assert_eq!(report.metrics["tasks"]["fake_mc"]["acc"], 0.75);
        let block = &report.metrics[crate::evaluator::SCORECARD_KEY];
        crate::evaluator::check_scorecard_block(block).unwrap();
        assert_eq!(block["metrics"]["fake_mc.acc"]["aggregate"], "mean");
        assert_eq!(
            block["metrics"]["fake_ppl.word_perplexity"]["aggregate"],
            "opaque"
        );
        assert_eq!(block["items"]["n_items"], 4);
        assert!(ctx.stage_dir.join("items.jsonl").is_file());
    }
}
