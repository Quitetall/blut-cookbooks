//! HF Trainer backend stages.
//!
//! Each stage here drives `HfTrainerRunner` (the subprocess +
//! venv runner) with a task-specific job spec. They mirror the
//! lamu trainer.py stages (`sft_train`, `dpo_train`,
//! `distill_train`) in their typed I/O so recipes can swap
//! backends with minimal change beyond the recipe-level
//! `type Backend` tag.

pub mod hf_dpo_train;
pub mod hf_sft_train;

pub use hf_dpo_train::HfDpoTrain;
pub use hf_sft_train::HfSftTrain;

use blut::framework::stage::StageContext;

use super::StatusLine;

/// The status callback an HF stage hands its runner: each wrapper line goes to
/// the executor as the engine's trainer update
/// ([`StatusLine::status_update`]), through [`crate::progress::Forwarder`].
/// That is the format `blut logs` and `blut jobs` read from a stage's forwarded
/// progress; the `hf_step` and `hf_saved` payloads these stages used to send
/// were in no format they parse, so an HF stage's progress never reached
/// either.
pub(crate) fn forward_status(
    ctx: &StageContext,
    stage_name: &'static str,
) -> Box<dyn Fn(StatusLine) + Send + Sync> {
    let forwarder = crate::progress::Forwarder::new(ctx, stage_name);
    Box::new(move |line: StatusLine| {
        if let StatusLine::Metrics { step, values } = &line {
            forwarder.send_value(metrics_payload(*step, values));
            return;
        }
        let Some(update) = line.status_update() else {
            return;
        };
        match &line {
            // The engine's kill path reads the token beside the update.
            StatusLine::Diverged { metric, value, .. } => {
                forwarder.send_non_finite(&update, metric, value);
            }
            _ => forwarder.send(&update),
        }
    })
}

/// A metrics line's stage-step payload: `step`, then each value at the top
/// level, which is where the engine's metric fold (`blut results`) reads them.
/// It has no `kind`, so `read_status` (`blut logs`, `blut jobs`) passes it by.
/// A value named like the coordinates or the tag is left out, so it cannot
/// replace them.
fn metrics_payload(
    step: u64,
    values: &std::collections::BTreeMap<String, f64>,
) -> serde_json::Value {
    let mut payload = serde_json::Map::new();
    payload.insert("step".into(), step.into());
    for (name, value) in values {
        if matches!(name.as_str(), "step" | "total" | "kind") {
            continue;
        }
        // `from_f64` is None for a value that is not finite: JSON has none.
        if let Some(number) = serde_json::Number::from_f64(*value) {
            payload.insert(name.clone(), number.into());
        }
    }
    serde_json::Value::Object(payload)
}

/// Each HF stage, run against a stub trainer that prints what the wrapper
/// prints, with its events persisted by the engine's own status writer and
/// read back by the engine's own readers: `read_status` (what `blut logs`
/// renders) and `list_jobs` (what `blut jobs` prints). No torch, no GPU: the
/// "venv" is a directory whose `bin/python` is `/bin/sh`.
#[cfg(all(test, unix))]
mod tests {
    use std::future::Future;
    use std::path::{Path, PathBuf};

    use blut::artifacts::{DatasetJsonl, HfCheckpoint, PreferenceJsonl};
    use blut::framework::artifact::ContentHash;
    use blut::framework::error::StageError;
    use blut::framework::stage::{Stage, StageContext};
    use blut::framework::status::{StatusHub, spawn_status_writer_checked};
    use blut::jobs::JobSummary;
    use blut::protocol::StatusUpdate;

    use super::{HfDpoTrain, HfSftTrain};

    const JOB: &str = "20261030-120000-000000001";

    struct EnvGuard(Vec<(&'static str, Option<std::ffi::OsString>)>);

    impl EnvGuard {
        fn set(vars: &[(&'static str, &Path)]) -> Self {
            let saved = vars
                .iter()
                .map(|(k, _)| (*k, std::env::var_os(k)))
                .collect();
            for (k, v) in vars {
                // SAFETY: serialized by crate::TEST_ENV_LOCK, held by the caller.
                unsafe { std::env::set_var(k, v) };
            }
            Self(saved)
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (k, v) in self.0.drain(..) {
                // SAFETY: as in `set`.
                unsafe {
                    match v {
                        Some(v) => std::env::set_var(k, v),
                        None => std::env::remove_var(k),
                    }
                }
            }
        }
    }

    fn executable(path: &Path, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, body).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// What the engine reads back from one stage's run.
    struct Relayed {
        /// `read_status`: every trainer update, as `blut logs` sees them.
        updates: Vec<StatusUpdate>,
        /// The job's row in `blut jobs`.
        summary: JobSummary,
        /// `blut logs`'s rendering.
        log: String,
        /// The checkpoint directory the stub reported.
        ckpt: PathBuf,
        /// The final loss the stage's checkpoint records.
        final_loss: Option<f32>,
        /// The engine's metric fold of the job: what `blut results` reads.
        metrics: Vec<blut::lineage_db::MetricRow>,
    }

    /// Run one stage against the stub, whose `done` line reports `final_loss`
    /// (JSON), and return what the engine reads back.
    async fn relayed<F, Fut>(final_loss: &str, run: F) -> Relayed
    where
        F: FnOnce(StageContext, &Path) -> Fut,
        Fut: Future<Output = Result<HfCheckpoint, StageError>>,
    {
        relayed_with("", final_loss, run).await
    }

    /// [`relayed`], with `extra` (shell lines) printed before the stub's own.
    #[allow(clippy::await_holding_lock)]
    async fn relayed_with<F, Fut>(extra: &str, final_loss: &str, run: F) -> Relayed
    where
        F: FnOnce(StageContext, &Path) -> Fut,
        Fut: Future<Output = Result<HfCheckpoint, StageError>>,
    {
        let _lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let root = td.path();

        // A provisioned "venv" whose interpreter runs the stub as a shell script.
        let venv = root.join("venv");
        std::fs::create_dir_all(venv.join("bin")).unwrap();
        executable(&venv.join("bin/python"), "#!/bin/sh\nexec /bin/sh \"$@\"\n");
        std::fs::write(
            venv.join(".blut_hf_venv_version"),
            crate::backends::hf_trainer::venv::VENV_VERSION,
        )
        .unwrap();

        // The wrapper's stdout for a short run: a log with no loss or learning
        // rate yet, two measured steps, an evaluation, a save, and the end.
        let ckpt = root.join("ckpt");
        std::fs::create_dir_all(&ckpt).unwrap();
        std::fs::write(ckpt.join("adapter_model.safetensors"), b"weights").unwrap();
        let stub = root.join("hf_trainer_runner.sh");
        let c = ckpt.display();
        executable(
            &stub,
            &format!(
                "{extra}echo '{{\"kind\":\"step\",\"step\":1,\"total\":4,\"loss\":null,\"lr\":null,\"vram_mb\":0}}'\n\
                 echo '{{\"kind\":\"step\",\"step\":2,\"total\":4,\"loss\":2.5,\"lr\":0.0002,\"vram_mb\":812}}'\n\
                 echo '{{\"kind\":\"step\",\"step\":4,\"total\":4,\"loss\":1.5,\"lr\":0.0001,\"vram_mb\":812}}'\n\
                 echo '{{\"kind\":\"eval\",\"step\":4,\"eval_loss\":1.9}}'\n\
                 echo '{{\"kind\":\"saved\",\"path\":\"{c}/checkpoint-4\"}}'\n\
                 echo '{{\"kind\":\"done\",\"checkpoint_dir\":\"{c}\",\"final_loss\":{final_loss}}}'\n"
            ),
        );

        let jobs = root.join("jobs");
        let _env = EnvGuard::set(&[
            ("BLUT_HF_VENV", &venv),
            ("BLUT_HF_TRAINER_RUNNER", &stub),
            ("LAMU_TRAIN_JOBS_DIR", &jobs),
        ]);
        let job_dir = blut::paths::job_dir(JOB).unwrap();

        // The engine's status writer, fed the way the executor feeds it.
        let (hub, lifecycle) = StatusHub::new();
        let writer = spawn_status_writer_checked(&hub, lifecycle, &job_dir).unwrap();
        let mut ctx = StageContext::for_test(job_dir.clone(), job_dir.join("stage"));
        ctx.node_idx = 3;
        ctx.status_tx = hub.broadcast_sender();
        std::fs::create_dir_all(&ctx.stage_dir).unwrap();
        let out = run(ctx, root).await.expect("the stage completes");
        assert_eq!(out.path, ckpt);
        drop(hub);
        writer.await.unwrap().expect("status.jsonl written");

        let updates = blut::jobs::read_status(JOB).unwrap();
        let summary = blut::jobs::list_jobs()
            .unwrap()
            .into_iter()
            .find(|j| j.id == JOB)
            .expect("the job is listed");
        let log = blut::jobs::tail_log(JOB, 100).unwrap();
        let metrics = blut::framework::lineage::fold_metrics(JOB).unwrap();
        Relayed {
            updates,
            summary,
            log,
            ckpt,
            final_loss: out.final_loss,
            metrics,
        }
    }

    fn assert_progress_is_visible(run: &Relayed) {
        assert_eq!(
            run.updates,
            [
                StatusUpdate::Heartbeat {
                    phase: Some("step 1/4".into()),
                    vram_mb: Some(0),
                },
                StatusUpdate::Step {
                    step: 2,
                    total: 4,
                    loss: 2.5,
                    lr: 0.0002,
                    vram_mb: 812,
                },
                StatusUpdate::Step {
                    step: 4,
                    total: 4,
                    loss: 1.5,
                    lr: 0.0001,
                    vram_mb: 812,
                },
                StatusUpdate::Eval {
                    step: 4,
                    eval_loss: 1.9,
                },
                StatusUpdate::Saved {
                    path: run.ckpt.join("checkpoint-4"),
                },
                StatusUpdate::Done {
                    final_loss: 1.75,
                    checkpoint_dir: run.ckpt.clone(),
                },
            ]
        );
        // The checkpoint records the final loss the trainer reported.
        assert_eq!(run.final_loss, Some(1.75));
        // `blut jobs`
        assert_eq!(run.summary.last_step, Some(4));
        assert_eq!(run.summary.last_loss, Some(1.5));
        assert_eq!(run.summary.final_loss, Some(1.75));
        // `blut logs`
        let log = &run.log;
        assert!(log.contains("… step 1/4"), "{log}");
        assert!(log.contains("step 4/4  loss=1.5000"), "{log}");
        assert!(log.contains("eval @4  loss=1.9000"), "{log}");
        assert!(log.contains("done  final_loss=1.7500"), "{log}");
    }

    /// A loss HF logged as NaN reaches the engine's divergence check, and
    /// `blut logs` still shows the step.
    #[test]
    fn a_diverged_line_trips_the_engines_check() {
        use blut::framework::control::StepMetrics;
        use blut::framework::status::StageEvent;

        let ctx = StageContext::for_test("/tmp/j".into(), "/tmp/j/s".into());
        let mut rx = ctx.status_tx.subscribe();
        let cb = super::forward_status(&ctx, "hf_sft_train");
        cb(serde_json::from_str(
            r#"{"kind":"diverged","step":6,"total":10,"metric":"loss","value":"nan"}"#,
        )
        .unwrap());
        let StageEvent::StageStep { update, .. } = rx.try_recv().unwrap() else {
            panic!("expected a StageStep");
        };
        let metrics = StepMetrics {
            node_idx: 0,
            stage_name: "hf_sft_train",
            update: &update,
        };
        assert!(metrics.has_non_finite(), "{update}");
        assert_eq!(
            serde_json::from_value::<StatusUpdate>(update).unwrap(),
            StatusUpdate::Heartbeat {
                phase: Some("step 6/10 loss=nan".into()),
                vram_mb: None,
            }
        );
    }

    #[tokio::test]
    async fn hf_sft_progress_reaches_blut_log_and_blut_jobs() {
        let run = relayed("1.75", sft_stage).await;
        assert_progress_is_visible(&run);
    }

    /// HF's metrics lines reach the engine's metric fold (`blut results`)
    /// with their values at the top level, and change nothing `blut logs` or
    /// `blut jobs` shows.
    #[tokio::test]
    async fn hf_metrics_lines_are_folded_and_leave_the_log_unchanged() {
        let plain = relayed("1.75", sft_stage).await;
        let run = relayed_with(
            "echo '{\"kind\":\"metrics\",\"step\":2,\"values\":{\"loss\":2.5,\"grad_norm\":0.75,\"epoch\":0.5}}'\n\
             echo '{\"kind\":\"metrics\",\"step\":4,\"values\":{\"eval_loss\":1.9,\"eval_runtime\":0.25}}'\n",
            "1.75",
            sft_stage,
        )
        .await;
        assert_progress_is_visible(&run);
        let without_ckpt = |r: &Relayed| r.log.replace(&r.ckpt.display().to_string(), "CKPT");
        assert_eq!(
            without_ckpt(&run),
            without_ckpt(&plain),
            "blut logs is unchanged"
        );
        let folded: Vec<_> = run
            .metrics
            .iter()
            .map(|m| (m.node_idx, m.step, m.metric.as_str(), m.value))
            .collect();
        for row in [
            (3, 2, "grad_norm", 0.75),
            (3, 2, "loss", 2.5),
            (3, 4, "eval_loss", 1.9),
            (3, 4, "eval_runtime", 0.25),
            // The latest value of each metric; only the metrics lines carry these.
            (3, -1, "grad_norm", 0.75),
            (3, -1, "eval_runtime", 0.25),
        ] {
            assert!(folded.contains(&row), "{row:?} not in {folded:?}");
        }
        // `epoch` is a coordinate (CONTRACT 1.2 §9), never a folded metric.
        assert!(!folded.iter().any(|r| r.2 == "epoch"), "{folded:?}");
    }

    #[test]
    fn a_metrics_payload_keeps_its_coordinate() {
        let values = [("step".to_string(), 9.0), ("loss".to_string(), 0.5)]
            .into_iter()
            .collect();
        assert_eq!(
            super::metrics_payload(3, &values),
            serde_json::json!({"step": 3, "loss": 0.5})
        );
    }

    /// A run that trained no step has no final loss: the checkpoint records
    /// none, and no `done` reaches `blut jobs`.
    #[tokio::test]
    async fn a_run_with_no_training_loss_records_none() {
        let run = relayed("null", sft_stage).await;
        assert_eq!(run.final_loss, None);
        assert_eq!(run.summary.final_loss, None);
        assert!(
            !run.updates
                .iter()
                .any(|u| matches!(u, StatusUpdate::Done { .. })),
            "{:?}",
            run.updates
        );
    }

    fn sft_stage(
        ctx: StageContext,
        root: &Path,
    ) -> impl Future<Output = Result<HfCheckpoint, StageError>> + use<> {
        let data = root.join("train.jsonl");
        std::fs::write(&data, "{\"text\":\"hello\"}\n").unwrap();
        let input = DatasetJsonl {
            content_hash: ContentHash::hash_file(&data).unwrap(),
            path: data,
            n_examples: 1,
        };
        let args = serde_json::from_value(
            serde_json::json!({"base_model": "org/model", "lr": 1e-4, "epochs": 1}),
        )
        .unwrap();
        async move { HfSftTrain.run(&ctx, input, &args).await }
    }

    #[tokio::test]
    async fn hf_dpo_progress_reaches_blut_log_and_blut_jobs() {
        let run = relayed("1.75", |ctx, root| {
            let data = root.join("prefs.jsonl");
            std::fs::write(&data, "{\"prompt\":\"p\",\"chosen\":\"c\",\"rejected\":\"r\"}\n")
                .unwrap();
            let input = PreferenceJsonl {
                content_hash: ContentHash::hash_file(&data).unwrap(),
                path: data,
                n_pairs: 1,
            };
            let args = serde_json::from_value(
                serde_json::json!({"base_model": "org/model", "beta": 0.1, "lr": 5e-6, "epochs": 1}),
            )
            .unwrap();
            async move { HfDpoTrain.run(&ctx, input, &args).await }
        })
        .await;
        assert_progress_is_visible(&run);
    }
}
