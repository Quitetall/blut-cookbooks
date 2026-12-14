//! `register_checkpoint` — put an `HfCheckpoint` in the model registry.
//!
//! Side-effect passthrough, like `register_dataset`: it registers the
//! checkpoint under `name` in the engine's model registry (ADR 0090) and
//! returns the input unchanged, so adding it to a recipe moves no downstream
//! cache key. It writes the model registry only; the YAML serving registry is
//! `register_model`'s, for GGUF files.
//!
//! The registered sha256 is the checkpoint's identity:
//!
//! * `content_hash` (default): the checkpoint's own content hash, over the
//!   whole directory;
//! * `{file: <path>}`: the sha256 of one file inside the checkpoint directory
//!   (`model.safetensors`), for checkpoints whose other files (logs, optimizer
//!   state) change without the weights changing.
//!
//! With `alias` set it also points `name@alias` at that hash. Governed
//! aliases (`prod`), `champion` and `arm.*` are refused: experiments register
//! through the engine, never through this stage.

use std::path::{Component, Path, PathBuf};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use blut::artifacts::HfCheckpoint;
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{Stage, StageContext};

use super::model_registry_helper::register_in_model_registry;

pub struct RegisterCheckpoint;

/// Which sha256 names the checkpoint in the registry.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Identity {
    /// The checkpoint's content hash, over its whole directory.
    #[default]
    ContentHash,
    /// The sha256 of one file, relative to the checkpoint directory.
    File(PathBuf),
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Args {
    /// Model name in the registry, `[A-Za-z0-9_.-]`.
    pub name: String,
    #[serde(default)]
    pub identity: Identity,
    /// Alias to point at the registered hash (`staging`, `v7`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias: Option<String>,
    /// Registry tenant; the shared tenant when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
}

/// The sha256 hex that `identity` names for `ckpt`.
pub fn identity_hash(ckpt: &HfCheckpoint, identity: &Identity) -> Result<String, StageError> {
    match identity {
        Identity::ContentHash => Ok(ckpt.content_hash.to_hex()),
        Identity::File(rel) => {
            let path = file_in_checkpoint(&ckpt.path, rel)?;
            blut::datasets_db::compute_file_sha256(&path)
                .map_err(|e| StageError::BadInput(format!("identity file {}: {e}", path.display())))
        }
    }
}

/// `rel` joined to the checkpoint directory. It must stay inside it: the
/// identity names a part of this checkpoint, not some other file.
fn file_in_checkpoint(dir: &Path, rel: &Path) -> Result<PathBuf, StageError> {
    let inside =
        !rel.as_os_str().is_empty() && rel.components().all(|c| matches!(c, Component::Normal(_)));
    if !inside {
        return Err(StageError::BadInput(format!(
            "identity file '{}' must be a relative path inside the checkpoint directory",
            rel.display()
        )));
    }
    Ok(dir.join(rel))
}

#[async_trait]
impl Stage for RegisterCheckpoint {
    const NAME: &'static str = "register_checkpoint";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Disk];
    type Input = HfCheckpoint;
    type Output = HfCheckpoint;
    type Args = Args;

    async fn run(
        &self,
        _ctx: &StageContext,
        input: HfCheckpoint,
        args: &Args,
    ) -> Result<HfCheckpoint, StageError> {
        if args.name.is_empty() {
            return Err(StageError::BadInput("name must be non-empty".into()));
        }
        let (ckpt, args_owned) = (input.clone(), args.clone());
        tokio::task::spawn_blocking(move || {
            let hash_hex = identity_hash(&ckpt, &args_owned.identity)?;
            let source = format!(
                "{} ({}, base {})",
                ckpt.path.display(),
                ckpt.method_tag,
                ckpt.base_model
            );
            register_in_model_registry(
                &hash_hex,
                &args_owned.name,
                args_owned.tenant.as_deref(),
                Some(&source),
                args_owned.alias.as_deref(),
            )
        })
        .await
        .map_err(|e| StageError::Backend(anyhow::anyhow!("model registry task: {e}")))??;
        Ok(input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_serializes_as_the_brief_spells_it() {
        assert_eq!(
            serde_json::to_value(Identity::ContentHash).unwrap(),
            serde_json::json!("content_hash")
        );
        assert_eq!(
            serde_json::to_value(Identity::File("model.safetensors".into())).unwrap(),
            serde_json::json!({"file": "model.safetensors"})
        );
        let args: Args = serde_json::from_value(serde_json::json!({"name": "m"})).unwrap();
        assert_eq!(args.identity, Identity::ContentHash);
    }

    #[test]
    fn identity_file_must_stay_inside_the_checkpoint() {
        let dir = Path::new("/ckpt");
        for bad in ["", "/etc/passwd", "../x", "a/../../x", "./x"] {
            assert!(
                file_in_checkpoint(dir, Path::new(bad)).is_err(),
                "{bad:?} was accepted"
            );
        }
        assert_eq!(
            file_in_checkpoint(dir, Path::new("sub/model.safetensors")).unwrap(),
            PathBuf::from("/ckpt/sub/model.safetensors")
        );
    }
}
