//! Stage 15 — `eval_judge`.
//!
//! Scores a checkpoint's answers with a judge model. Input is
//! `(HfCheckpoint, DatasetJsonl)`; output is an `EvalReport`.
//!
//! The work is `python -m blut_core.judge` in the HF venv (`BLUT_HF_VENV`):
//!
//! 1. The checkpoint (any layout `blut_core.checkpoint_layout` knows) answers
//!    each prompt greedily, with `args.seed` fixed. Prompts are
//!    `args.prompts`, or else the dataset's first `args.n_samples` rows (a
//!    `prompt` string, or `messages` up to the last assistant turn).
//! 2. Each prompt and answer, put into the rubric, goes to an
//!    OpenAI-compatible server: `POST {judge_endpoint}/v1/chat/completions`,
//!    temperature 0, through Python's standard `urllib` (the engine and this
//!    crate gain no HTTP client). Timeouts, 429s and 5xxs are retried
//!    `max_retries` times; a judge that stays unreachable fails the stage.
//! 3. The reply's `SCORE: <1-10>` is normalised to 0..1. A reply without one
//!    scores 0 and is counted in `parse_failures`; no item is ever null.
//!
//! The report holds `mean_score`, `parse_failures` and `n_samples`, and the
//! scorecard block (`"blut.scorecard"`, with `items.jsonl` beside it), whose
//! comparability map records the judge model, the endpoint's host, the
//! rubric's SHA-256 and the model id the judge reported. `responses.jsonl`
//! keeps every prompt, answer and judge reply.
//!
//! **The API key.** `api_key_env` names an environment variable; only the
//! name is ever written (in the stage's args and config). This stage reads the
//! value and hands it to the Python process on stdin, so it never reaches a
//! command line, a config file, or a transient unit's environment.
//!
//! Two rules keep an arm or a recipe from sending someone else's secret to a
//! server it chose (security review 2026-12-14):
//!
//! - `api_key_env` must start with `BLUT_JUDGE_`. Without the prefix an args
//!   file could name `HF_TOKEN` or `AWS_SECRET_ACCESS_KEY` and post it as a
//!   bearer token; with it, only a variable the user exported for a judge can
//!   leave the process.
//! - A key goes over plain `http://` only to a loopback host (`localhost`,
//!   `127.0.0.0/8`, `::1`); any other host needs `https://`, so the key is
//!   never readable on the network. The Python side sends the key as an
//!   unredirected header, so a redirect cannot carry it elsewhere.
//!
//! **Not deterministic.** A judge model's answer can change between calls,
//! even at temperature 0, so the stage declares `DETERMINISTIC = false`. A
//! rerun does not replace a first measurement: the experiment scorer links it
//! to the first scorecard instead (first measurement wins), so a run cannot be
//! repeated until the judge happens to like it.
//!
//! Schema 1 invented a score from the checkpoint's hash; schema 2 refused to
//! run. Schema 3 measures.

use std::path::Path;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use blut::artifacts::{DatasetJsonl, EvalReport, HfCheckpoint};
use blut::config::launcher::LaunchTarget;
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{Stage, StageContext};

use crate::backends::hf_trainer::venv::ensure_venv;

pub struct EvalJudge;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Args {
    /// The model the judge server is asked for (the request's `model`).
    pub judge_model: String,
    #[serde(default)]
    pub prompts: Vec<String>,
    #[serde(default = "default_n_samples")]
    pub n_samples: u32,
    /// Base URL of an OpenAI-compatible server; the stage posts to
    /// `{judge_endpoint}/v1/chat/completions`.
    #[serde(default)]
    pub judge_endpoint: String,
    /// Name of the environment variable that holds the judge's API key; it
    /// must start with `BLUT_JUDGE_`. Only the name is written anywhere. Unset
    /// sends no `Authorization` header. A key needs an `https://` endpoint
    /// unless the host is loopback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// The judge's prompt, with `{prompt}` and `{response}` placeholders. It
    /// must ask for a final `SCORE: <1-10>` line. Unset uses the built-in one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rubric: Option<String>,
    /// The longest answer the checkpoint may generate, in tokens.
    #[serde(default = "default_max_new_tokens")]
    pub max_new_tokens: u32,
    /// The generation seed, also sent to the judge.
    #[serde(default)]
    pub seed: u64,
    /// `cuda`, `cuda:N` or `cpu` for generation.
    #[serde(default = "default_device")]
    pub device: String,
    /// Per-request timeout for the judge.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u32,
    /// How often a judge request that timed out or got a 429 or 5xx is retried.
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
}
fn default_n_samples() -> u32 {
    20
}
fn default_max_new_tokens() -> u32 {
    256
}
fn default_device() -> String {
    "cuda".into()
}
fn default_timeout_secs() -> u32 {
    120
}
fn default_max_retries() -> u32 {
    3
}

impl Args {
    /// The default arguments for `judge_model` at `judge_endpoint`.
    pub fn new(judge_model: impl Into<String>, judge_endpoint: impl Into<String>) -> Self {
        Args {
            judge_model: judge_model.into(),
            prompts: Vec::new(),
            n_samples: default_n_samples(),
            judge_endpoint: judge_endpoint.into(),
            api_key_env: None,
            rubric: None,
            max_new_tokens: default_max_new_tokens(),
            seed: 0,
            device: default_device(),
            timeout_secs: default_timeout_secs(),
            max_retries: default_max_retries(),
        }
    }

    fn validate(&self) -> Result<(), StageError> {
        let bad = |m: String| Err(StageError::BadInput(format!("eval_judge: {m}")));
        if self.judge_model.trim().is_empty() {
            return bad("judge_model is empty".into());
        }
        let endpoint = self.judge_endpoint.trim();
        if endpoint.is_empty() {
            return bad("judge_endpoint is empty: name an OpenAI-compatible server's base URL, such as http://127.0.0.1:8000".into());
        }
        if !(endpoint.starts_with("http://") || endpoint.starts_with("https://")) {
            return bad(format!("judge_endpoint {endpoint:?} is not an http(s) URL"));
        }
        if self.n_samples == 0 && self.prompts.is_empty() {
            return bad("either n_samples > 0 or prompts must be non-empty".into());
        }
        if self.prompts.iter().any(|p| p.trim().is_empty()) {
            return bad("a prompt is empty".into());
        }
        if let Some(name) = &self.api_key_env {
            if !is_env_name(name) {
                return bad(format!(
                    "api_key_env {name:?} is not an environment variable name; it names the variable, it is not the key"
                ));
            }
            if !name.starts_with(JUDGE_KEY_PREFIX) {
                return bad(format!(
                    "api_key_env {name:?} does not start with {JUDGE_KEY_PREFIX}: only a variable exported for a judge may be sent to one. Export the key as {JUDGE_KEY_PREFIX}<NAME> and name that"
                ));
            }
            if !endpoint.starts_with("https://") && !is_loopback_http(endpoint) {
                return bad(format!(
                    "judge_endpoint {endpoint:?} would send the key from {name} over plain http to a host that is not loopback; use https:// (plain http is allowed only for localhost, 127.0.0.0/8 and ::1)"
                ));
            }
        }
        if let Some(rubric) = &self.rubric {
            for placeholder in ["{prompt}", "{response}"] {
                if !rubric.contains(placeholder) {
                    return bad(format!("the rubric has no {placeholder} placeholder"));
                }
            }
        }
        if self.max_new_tokens == 0 {
            return bad("max_new_tokens must be at least 1".into());
        }
        if self.timeout_secs == 0 {
            return bad("timeout_secs must be at least 1".into());
        }
        Ok(())
    }

    /// The key `api_key_env` names, or None when it names none. A named
    /// variable that is unset or empty is an error naming the variable.
    fn api_key(&self) -> Result<Option<String>, StageError> {
        let Some(name) = &self.api_key_env else {
            return Ok(None);
        };
        match std::env::var(name) {
            Ok(key) if !key.is_empty() => Ok(Some(key)),
            _ => Err(StageError::BadInput(format!(
                "eval_judge: api_key_env names {name}, which is unset or empty"
            ))),
        }
    }
}

/// The prefix every `api_key_env` must carry.
const JUDGE_KEY_PREFIX: &str = "BLUT_JUDGE_";

/// True when `endpoint` is an `http://` URL whose host is loopback:
/// `localhost`, an IPv4 address in 127.0.0.0/8, or `[::1]`, with at most a
/// numeric port after it. Anything this cannot read is not loopback, so an
/// odd URL is refused rather than trusted.
fn is_loopback_http(endpoint: &str) -> bool {
    let Some(rest) = endpoint.strip_prefix("http://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    // Userinfo is refused outright: the host to trust must be unambiguous.
    if authority.contains('@') {
        return false;
    }
    let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
        let Some((host, after)) = v6.split_once(']') else {
            return false;
        };
        let port = match after {
            "" => None,
            _ => match after.strip_prefix(':') {
                Some(p) => Some(p),
                None => return false,
            },
        };
        match host.parse::<std::net::Ipv6Addr>() {
            Ok(ip) if ip.is_loopback() => {}
            _ => return false,
        }
        (host, port)
    } else {
        let (host, port) = match authority.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        };
        let loopback = host.eq_ignore_ascii_case("localhost")
            || host
                .parse::<std::net::Ipv4Addr>()
                .is_ok_and(|ip| ip.is_loopback());
        if !loopback {
            return false;
        }
        (host, port)
    };
    !host.is_empty() && port.is_none_or(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

fn is_env_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// The config `blut_core.judge` reads. It holds the key's variable name,
/// never the key.
fn judge_config(checkpoint: &Path, dataset: &Path, args: &Args) -> serde_json::Value {
    serde_json::json!({
        "checkpoint_path": checkpoint,
        "dataset_path": dataset,
        "prompts": args.prompts,
        "n_samples": args.n_samples,
        "judge_model": args.judge_model,
        "judge_endpoint": args.judge_endpoint.trim(),
        "api_key_env": args.api_key_env,
        "rubric": args.rubric,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "device": args.device,
        "timeout_secs": args.timeout_secs,
        "max_retries": args.max_retries,
    })
}

/// Run `inner` contained, as `local_stage::run` does, with `key` written to
/// its stdin (one line) when there is one.
async fn run_with_key(
    ctx: &StageContext,
    unit: &str,
    inner: &[String],
    env: &[(String, String)],
    key: Option<String>,
) -> Result<std::process::ExitStatus, StageError> {
    use tokio::io::AsyncWriteExt;
    let piped = key.is_some();
    let mut child = crate::local_stage::spawn(
        LaunchTarget::Local,
        unit,
        inner,
        Some(&ctx.stage_dir),
        env,
        |c| {
            c.stdin(if piped {
                std::process::Stdio::piped()
            } else {
                std::process::Stdio::null()
            })
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        },
    )
    .await
    .map_err(|e| StageError::Backend(anyhow::anyhow!("{unit}: {e}")))?;
    if let Some(key) = key {
        let mut stdin =
            child.child_mut().stdin.take().ok_or_else(|| {
                StageError::Backend(anyhow::anyhow!("{unit}: stdin pipe missing"))
            })?;
        let mut line = key.into_bytes();
        line.push(b'\n');
        // A process that exits before reading its stdin fails on its own; its
        // exit status says why, so a broken pipe here is not the error.
        let _ = stdin.write_all(&line).await;
        line.fill(0);
        drop(stdin);
    }
    child.pump_stderr(|line| eprintln!("{line}"));
    match crate::local_stage::wait_or_cancel(&mut child, &ctx.cancel)
        .await
        .map_err(|e| StageError::Backend(anyhow::anyhow!("{unit}: {e}")))?
    {
        Some(status) => Ok(status),
        None => Err(StageError::Cancelled),
    }
}

#[async_trait]
impl Stage for EvalJudge {
    const NAME: &'static str = "eval_judge";
    // 3: generates and asks a judge model (schema 2 refused to run; schema 1
    // invented scores).
    const SCHEMA: u32 = 3;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu, Resource::Network];
    // A judge's verdict can change between calls.
    const DETERMINISTIC: bool = false;
    type Input = (HfCheckpoint, DatasetJsonl);
    type Output = EvalReport;
    type Args = Args;

    async fn run(
        &self,
        ctx: &StageContext,
        input: Self::Input,
        args: &Args,
    ) -> Result<EvalReport, StageError> {
        let (ckpt, ds) = input;
        if ds.n_examples < 0 {
            return Err(StageError::BadInput(format!(
                "eval_judge: dataset n_examples {} is negative",
                ds.n_examples
            )));
        }
        args.validate()?;
        if !ckpt.path.exists() {
            return Err(StageError::BadInput(format!(
                "checkpoint not found: {}",
                ckpt.path.display()
            )));
        }
        if args.prompts.is_empty() && !ds.path.is_file() {
            return Err(StageError::BadInput(format!(
                "dataset not found: {}",
                ds.path.display()
            )));
        }
        let key = args.api_key()?;
        let python = tokio::task::spawn_blocking(ensure_venv)
            .await
            .map_err(|e| StageError::Backend(anyhow::anyhow!("HF venv: {e}")))?
            .map_err(|e| StageError::Backend(anyhow::anyhow!("HF venv: {e}")))?;

        let config_path = ctx.stage_dir.join("judge_config.json");
        let body = serde_json::to_vec_pretty(&judge_config(&ckpt.path, &ds.path, args))
            .map_err(|e| StageError::Backend(anyhow::anyhow!("serialize judge config: {e}")))?;
        std::fs::write(&config_path, body).map_err(|source| StageError::Io {
            path: config_path.clone(),
            source,
        })?;
        let output_path = ctx.stage_dir.join("eval_report.json");
        let mut cmdline = vec![
            python.display().to_string(),
            "-m".to_string(),
            "blut_core.judge".to_string(),
            "--config".to_string(),
            config_path.display().to_string(),
            "--output".to_string(),
            output_path.display().to_string(),
        ];
        if key.is_some() {
            cmdline.push("--api-key-stdin".to_string());
        }
        let status = run_with_key(
            ctx,
            "blut-judge",
            &cmdline,
            &crate::evaluator::blut_core_pythonpath(),
            key,
        )
        .await
        .map_err(|e| match e {
            StageError::Backend(error) => {
                StageError::Backend(anyhow::anyhow!("failed to run blut_core.judge: {error}"))
            }
            other => other,
        })?;
        if !status.success() {
            return Err(StageError::Backend(anyhow::anyhow!(
                "blut_core.judge exited with {status}"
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
    fn ds(n: i64) -> DatasetJsonl {
        DatasetJsonl {
            path: PathBuf::from("/tmp/x.jsonl"),
            content_hash: ContentHash::of_bytes(b""),
            n_examples: n,
        }
    }
    fn ctx(td: &std::path::Path) -> StageContext {
        std::fs::create_dir_all(td.join("stage")).unwrap();
        StageContext::for_test(td.to_path_buf(), td.join("stage"))
    }
    fn args() -> Args {
        Args::new("a-judge", "http://127.0.0.1:9")
    }

    /// Runs `f` with `vars` set (None removes), holding the crate's env lock,
    /// and restores them.
    fn with_env<T>(vars: &[(&str, Option<&str>)], f: impl FnOnce() -> T) -> T {
        let _guard = crate::TEST_ENV_LOCK.lock().expect("test env lock poisoned");
        let saved: Vec<_> = vars
            .iter()
            .map(|(k, _)| (k.to_string(), std::env::var(k).ok()))
            .collect();
        for (k, v) in vars {
            // SAFETY: env-mutating tests hold TEST_ENV_LOCK.
            match v {
                Some(v) => unsafe { std::env::set_var(k, v) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        let out = f();
        for (k, v) in saved {
            match v {
                Some(v) => unsafe { std::env::set_var(&k, v) },
                None => unsafe { std::env::remove_var(&k) },
            }
        }
        out
    }

    async fn bad_input(args: &Args) -> String {
        let td = tempfile::tempdir().unwrap();
        match EvalJudge
            .run(&ctx(td.path()), (ckpt(), ds(100)), args)
            .await
        {
            Err(StageError::BadInput(m)) => m,
            other => panic!("expected BadInput, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn rejects_bad_arguments_before_building_a_venv() {
        let mut cases = Vec::new();
        let mut a = args();
        a.judge_model = String::new();
        cases.push((a, "judge_model is empty"));
        let mut a = args();
        a.judge_endpoint = String::new();
        cases.push((a, "judge_endpoint is empty"));
        let mut a = args();
        a.judge_endpoint = "127.0.0.1:8000".into();
        cases.push((a, "not an http(s) URL"));
        let mut a = args();
        a.n_samples = 0;
        cases.push((a, "n_samples"));
        let mut a = args();
        a.api_key_env = Some("sk-not-a-name".into());
        cases.push((a, "not an environment variable name"));
        // Any other variable, such as another service's token, is refused.
        for name in [
            "HF_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "JUDGE_KEY",
            "BLUT_JUDGE",
        ] {
            let mut a = args();
            a.api_key_env = Some(name.into());
            cases.push((a, "does not start with BLUT_JUDGE_"));
        }
        // A key never goes over plain http to a host that is not loopback.
        for endpoint in [
            "http://judge.example",
            "http://judge.example:8000/v1",
            "http://10.0.0.5:8000",
            "http://128.0.0.1",
            "http://127.0.0.1.evil.example",
            "http://localhost.evil.example",
            "http://127.0.0.1@evil.example",
            "http://evil.example#@127.0.0.1",
            "http://[::2]:8000",
            "http://[::1]evil.example",
            "http://127.0.0.1:80x",
        ] {
            let mut a = args();
            a.judge_endpoint = endpoint.into();
            a.api_key_env = Some("BLUT_JUDGE_KEY".into());
            cases.push((a, "over plain http"));
        }
        let mut a = args();
        a.rubric = Some("grade {prompt}".into());
        cases.push((a, "{response}"));
        let mut a = args();
        a.max_new_tokens = 0;
        cases.push((a, "max_new_tokens"));
        for (a, want) in cases {
            let m = bad_input(&a).await;
            assert!(m.contains(want), "{a:?}: {m}");
        }
        // Then the checkpoint.
        assert!(bad_input(&args()).await.contains("checkpoint not found"));
    }

    #[test]
    fn plain_http_is_loopback_only_and_https_or_no_key_is_any_host() {
        for ok in [
            "http://127.0.0.1",
            "http://127.0.0.1:8000",
            "http://127.9.8.7:1/base",
            "http://localhost:8000/",
            "http://LOCALHOST",
            "http://[::1]",
            "http://[::1]:8000/v1",
        ] {
            assert!(is_loopback_http(ok), "{ok}");
        }
        for no in [
            "https://127.0.0.1",
            "http://",
            "http://:8000",
            "http://judge.example",
            "http://[::1",
            "http://127.0.0.1:",
        ] {
            assert!(!is_loopback_http(no), "{no}");
        }
        let mut a = args();
        a.api_key_env = Some("BLUT_JUDGE_KEY".into());
        for endpoint in [
            "https://judge.example",
            "https://10.0.0.5:8443/v1",
            "http://localhost:9",
        ] {
            a.judge_endpoint = endpoint.into();
            assert!(a.validate().is_ok(), "{endpoint}");
        }
        // Without a key nothing secret is sent, so any http(s) host is fine.
        a.api_key_env = None;
        a.judge_endpoint = "http://judge.example:8000".into();
        assert!(a.validate().is_ok());
    }

    #[test]
    fn a_named_but_unset_key_is_refused_by_name() {
        let td = tempfile::tempdir().unwrap();
        let checkpoint = td.path().join("ckpt");
        std::fs::create_dir_all(&checkpoint).unwrap();
        let mut input = ckpt();
        input.path = checkpoint;
        let mut a = args();
        a.prompts = vec!["hi".into()];
        a.api_key_env = Some("BLUT_JUDGE_TEST_UNSET_KEY".into());
        let r = with_env(&[("BLUT_JUDGE_TEST_UNSET_KEY", None)], || {
            tokio::runtime::Runtime::new()
                .unwrap()
                .block_on(EvalJudge.run(&ctx(td.path()), (input, ds(1)), &a))
        });
        assert!(
            matches!(&r, Err(StageError::BadInput(m)) if m.contains("BLUT_JUDGE_TEST_UNSET_KEY") && m.contains("unset")),
            "got {r:?}"
        );
    }

    #[test]
    fn declares_schema_3_non_deterministic_gpu_and_network() {
        const { assert!(!<EvalJudge as Stage>::DETERMINISTIC) };
        assert_eq!(EvalJudge::SCHEMA, 3);
        assert!(EvalJudge::RESOURCES.contains(&Resource::Gpu));
        assert!(EvalJudge::RESOURCES.contains(&Resource::Network));
    }

    #[test]
    fn old_args_parse_and_the_config_holds_the_key_name_only() {
        let a: Args = serde_json::from_value(serde_json::json!({
            "judge_model": "j", "prompts": [], "n_samples": 4
        }))
        .unwrap();
        assert_eq!(a.judge_endpoint, "");
        assert_eq!(a.api_key_env, None);
        assert_eq!(a.max_new_tokens, 256);
        assert_eq!(a.seed, 0);
        assert_eq!(a.device, "cuda");
        assert_eq!((a.timeout_secs, a.max_retries), (120, 3));
        let mut a = Args::new("j", " http://h:8000/ ");
        a.api_key_env = Some("BLUT_JUDGE_KEY".into());
        let config = judge_config(Path::new("/ckpt"), Path::new("/d.jsonl"), &a);
        assert_eq!(config["api_key_env"], "BLUT_JUDGE_KEY");
        assert_eq!(config["judge_endpoint"], "http://h:8000/");
        assert_eq!(config["rubric"], serde_json::Value::Null);
    }

    /// A one-thread OpenAI-compatible stub: answers `replies.len()` requests
    /// in order with those texts and returns each request's `Authorization`
    /// header.
    #[cfg(unix)]
    fn stub_judge(
        replies: Vec<&'static str>,
    ) -> (String, std::thread::JoinHandle<Vec<Option<String>>>) {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut auth = Vec::new();
            for reply in replies {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let (mut length, mut header) = (0usize, None);
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let line = line.trim_end();
                    if line.is_empty() {
                        break;
                    }
                    let (name, value) = line.split_once(':').unwrap_or((line, ""));
                    match name.to_ascii_lowercase().as_str() {
                        "content-length" => length = value.trim().parse().unwrap(),
                        "authorization" => header = Some(value.trim().to_string()),
                        _ => {}
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                auth.push(header);
                let data = serde_json::json!({
                    "model": "stub-judge-1",
                    "choices": [{"message": {"role": "assistant", "content": reply}}],
                })
                .to_string();
                let mut stream = stream;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",
                    data.len()
                )
                .unwrap();
            }
            auth
        });
        (endpoint, handle)
    }

    /// End to end through the stage and `blut_core.judge`, against
    /// [`stub_judge`]. The venv's `python` is a wrapper that runs the real
    /// module with canned answers in place of generation (no torch), bare
    /// (`BLUT_NO_CONTAIN`) so no systemd unit starts. The key reaches the
    /// judge's `Authorization` header over stdin, is in no file of the job
    /// directory, and the report passes the scorecard check.
    #[cfg(unix)]
    #[test]
    fn scores_through_a_judge_and_writes_the_key_nowhere() {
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
        std::fs::write(
            venv.join(".blut_hf_venv_version"),
            crate::backends::hf_trainer::venv::VENV_VERSION,
        )
        .unwrap();
        let key = format!(
            "k{:x}{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        // Drops `-m blut_core.judge`, then runs the module's main with canned
        // answers.
        let runner = "import sys; from blut_core import judge; \
            sys.exit(judge.main(sys.argv[1:], \
            generate=lambda c, p: (['answer'] * len(p), {'generation.decoding': 'canned'})))";
        let py = venv.join("bin/python");
        std::fs::write(
            &py,
            format!("#!/bin/sh\nshift 2\nexec python3 -c \"{runner}\" \"$@\"\n"),
        )
        .unwrap();
        std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
        let checkpoint = td.path().join("ckpt");
        std::fs::create_dir_all(&checkpoint).unwrap();
        let mut input = ckpt();
        input.path = checkpoint;

        let (endpoint, server) = stub_judge(vec!["Good.\nSCORE: 10", "No score here."]);
        let mut a = Args::new("judge-large", endpoint);
        a.prompts = vec!["one?".into(), "two?".into()];
        a.api_key_env = Some("BLUT_JUDGE_TEST_KEY".into());
        a.max_retries = 0;
        a.timeout_secs = 30;

        let ctx = ctx(td.path());
        let venv_s = venv.display().to_string();
        let report = with_env(
            &[
                ("BLUT_HF_VENV", Some(&venv_s)),
                ("BLUT_NO_CONTAIN", Some("1")),
                ("BLUT_JUDGE_TEST_KEY", Some(&key)),
            ],
            || {
                tokio::runtime::Runtime::new()
                    .unwrap()
                    .block_on(EvalJudge.run(&ctx, (input, ds(2)), &a))
            },
        );
        let report = report.expect("the stage runs the judge");
        let auth = server.join().unwrap();
        assert_eq!(auth, vec![Some(format!("Bearer {key}")); 2]);

        assert_eq!(report.evaluator, "eval_judge");
        assert_eq!(report.metrics["mean_score"], 0.5);
        assert_eq!(report.metrics["parse_failures"], 1);
        let block = &report.metrics[crate::evaluator::SCORECARD_KEY];
        crate::evaluator::check_scorecard_block(block).unwrap();
        assert_eq!(block["metrics"]["mean_score"]["aggregate"], "mean");
        assert_eq!(block["metrics"]["mean_score"]["value"], 0.5);
        assert_eq!(block["items"]["n_items"], 2);
        let comparability = &block["comparability"];
        assert_eq!(comparability["judge.model"], "judge-large");
        assert_eq!(comparability["judge.reported_model"], "stub-judge-1");
        assert!(
            comparability["judge.endpoint_host"]
                .as_str()
                .unwrap()
                .starts_with("127.0.0.1:")
        );
        assert!(ctx.stage_dir.join("responses.jsonl").is_file());

        let config = std::fs::read_to_string(ctx.stage_dir.join("judge_config.json")).unwrap();
        assert!(config.contains("BLUT_JUDGE_TEST_KEY"));
        let files = walk(td.path());
        assert!(files.len() >= 5, "{files:?}");
        for entry in files {
            let bytes = std::fs::read(&entry).unwrap();
            assert!(
                !bytes.windows(key.len()).any(|w| w == key.as_bytes()),
                "the key is in {}",
                entry.display()
            );
        }
    }

    #[cfg(unix)]
    fn walk(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                out.extend(walk(&path));
            } else {
                out.push(path);
            }
        }
        out
    }
}
