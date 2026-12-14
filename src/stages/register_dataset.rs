//! Stage 6 — `register_dataset`.
//!
//! Side-effect passthrough: writes the dataset to the local
//! `datasets_db` registry under `args.name` and returns the input
//! unchanged. Lets recipes pin a particular materialized dataset
//! so later runs can reference it by name (e.g. `materialize_registered`
//! with `name: "july_conversations"`).
//!
//! Passthrough output preserves the upstream `DatasetJsonl` — same
//! path, same hash, same n_examples — so downstream cache keys
//! don't change just because someone added a `register_dataset`
//! call to the recipe. The registry write is intentional side
//! effect; if it fails we surface a `Backend` error rather than
//! silently dropping it.
//!
//! Idempotent, so a recipe can be rerun:
//!
//! * the name already registered with the same sha256: `Ok`, no new row;
//! * the name registered with a different sha256: `BadInput` naming both,
//!   because a name pins one exact dataset;
//! * a concurrent run inserting the same name between our read and our insert
//!   (the engine reports its UNIQUE violation as an ordinary error): re-read
//!   the row and decide as above.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use blut::artifacts::DatasetJsonl;
use blut::datasets_db;
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{Stage, StageContext};

pub struct RegisterDataset;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Args {
    pub name: String,
    /// Free-form tag: `"sft"`, `"dpo"`, `"distill"`, etc.
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default)]
    pub metadata: Option<String>,
}

fn default_kind() -> String {
    "sft".into()
}

#[async_trait]
impl Stage for RegisterDataset {
    const NAME: &'static str = "register_dataset";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Disk];
    type Input = DatasetJsonl;
    type Output = DatasetJsonl;
    type Args = Args;

    async fn run(
        &self,
        _ctx: &StageContext,
        input: DatasetJsonl,
        args: &Args,
    ) -> Result<DatasetJsonl, StageError> {
        // R21 + R23: name must be a safe registry identifier.
        if args.name.is_empty() {
            return Err(StageError::BadInput("name must be non-empty".into()));
        }
        if args.name.contains('/') || args.name.contains('\\') {
            return Err(StageError::BadInput(format!(
                "name '{}' must not contain path separators",
                args.name
            )));
        }
        debug_assert!(input.n_examples >= 0, "input n_examples cannot be negative");
        let (name, path) = (args.name.clone(), input.path.clone());
        let (kind, metadata) = (args.kind.clone(), args.metadata.clone());
        tokio::task::spawn_blocking(move || register_idempotent(name, &path, kind, metadata))
            .await
            .map_err(|e| StageError::Backend(anyhow::anyhow!("dataset registry task: {e}")))??;

        Ok(input)
    }
}

fn backend(e: impl std::fmt::Display) -> StageError {
    StageError::Backend(anyhow::anyhow!("{e}"))
}

/// `Ok` when `registered` is the same content as `mine`, else the refusal.
fn same_or_refuse(name: &str, registered: &str, mine: &str) -> Result<(), StageError> {
    if registered == mine {
        Ok(())
    } else {
        Err(StageError::BadInput(format!(
            "dataset '{name}' is registered with sha256 {registered} but this one is {mine}; \
             pick another name or remove the old registration"
        )))
    }
}

/// Register `path` under `name` unless the same content already is.
fn register_idempotent(
    name: String,
    path: &std::path::Path,
    kind: String,
    metadata: Option<String>,
) -> Result<(), StageError> {
    let rec =
        datasets_db::record_from_jsonl(name.clone(), path, kind, metadata).map_err(backend)?;
    let conn = datasets_db::open().map_err(backend)?;
    if let Some(existing) = datasets_db::get_by_name(&conn, &name).map_err(backend)? {
        return same_or_refuse(&name, &existing.sha256, &rec.sha256);
    }
    match datasets_db::add(&conn, &rec) {
        Ok(()) => Ok(()),
        // Lost a race to a concurrent insert of the same name: the winner's
        // row decides. No row means the insert failed for another reason.
        Err(insert_err) => match datasets_db::get_by_name(&conn, &name).map_err(backend)? {
            Some(existing) => same_or_refuse(&name, &existing.sha256, &rec.sha256),
            None => Err(backend(insert_err)),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut::framework::artifact::ContentHash;

    fn ctx(td: &std::path::Path) -> StageContext {
        StageContext::for_test(td.to_path_buf(), td.join("stage"))
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn passthrough_returns_input_unchanged() {
        // Point datasets_db at a tempdir so the test doesn't touch
        // the user's real registry. Smoke test for passthrough +
        // side-effect; full registry semantics are tested in
        // datasets_db's own module.
        let _guard = crate::TEST_ENV_LOCK.lock().expect("test env lock poisoned");
        let previous_registry = std::env::var("LAMU_MEMORY_DB").ok();
        let td = tempfile::tempdir().unwrap();
        unsafe {
            std::env::set_var("LAMU_MEMORY_DB", td.path().join("conversations.db"));
        }
        let p = td.path().join("data.jsonl");
        std::fs::write(&p, r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
        let input = DatasetJsonl {
            path: p.clone(),
            content_hash: ContentHash::of_bytes(b"x"),
            n_examples: 1,
        };
        let args = Args {
            name: "test-dataset-from-register-stage".into(),
            kind: "sft".into(),
            metadata: None,
        };
        let out = RegisterDataset
            .run(&ctx(td.path()), input.clone(), &args)
            .await;
        match previous_registry {
            Some(value) => unsafe { std::env::set_var("LAMU_MEMORY_DB", value) },
            None => unsafe { std::env::remove_var("LAMU_MEMORY_DB") },
        }
        // datasets_db reads LAMU_MEMORY_DB, so the write lands in the
        // tempdir and the stage must succeed.
        let out = out.expect("register_dataset into a scratch registry");
        assert_eq!(out.path, input.path);
        assert_eq!(out.content_hash, input.content_hash);
        assert_eq!(out.n_examples, input.n_examples);
        assert!(td.path().join("conversations.db").exists());
    }
}
