//! Stage 12 — `register_model`.
//!
//! Side-effect passthrough: writes a registry entry via
//! `blut::registry::add_entry` and emits the same `GgufModel`
//! it received, with `registered_as` populated. Hash-stable so
//! the output is cacheable (a re-run finds the entry already
//! present and skips).
//!
//! With `model_name` set it also registers the GGUF's content hash in the
//! engine's model registry (ADR 0090) and, with `alias`, points
//! `model_name@alias` at it. The three fields are skipped when unset, so the
//! args JSON, and the cache key, of a recipe that does not use them stays
//! byte-identical to before they existed.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use blut::artifacts::GgufModel;
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{Stage, StageContext};

pub struct RegisterModel;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Args {
    pub name: String,
    /// Free-form notes preserved with the registry entry for audit.
    #[serde(default)]
    pub notes: String,
    /// Architecture tag for the registry. Defaults to "trained".
    #[serde(default = "default_arch")]
    pub arch: String,
    /// Model-registry name to register the GGUF's content hash under.
    /// Unset: only the serving registry is written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    /// Alias to point at the registered hash (`staging`, `v7`). Governed
    /// aliases, `champion` and `arm.*` are refused. Needs `model_name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias: Option<String>,
    /// Model-registry tenant; the shared tenant when unset. Needs
    /// `model_name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            name: String::new(),
            notes: String::new(),
            arch: default_arch(),
            model_name: None,
            alias: None,
            tenant: None,
        }
    }
}

fn default_arch() -> String {
    "trained".into()
}

#[async_trait]
impl Stage for RegisterModel {
    const NAME: &'static str = "register_model";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Disk];
    type Input = GgufModel;
    type Output = GgufModel;
    type Args = Args;

    async fn run(
        &self,
        _ctx: &StageContext,
        input: GgufModel,
        args: &Args,
    ) -> Result<GgufModel, StageError> {
        // R21 + R23: name must be a safe registry identifier.
        // The registry's own validator catches this too but
        // failing here gives a clearer call site.
        if args.name.is_empty() {
            return Err(StageError::BadInput("name must be non-empty".into()));
        }
        if args.name.contains('/') || args.name.contains('\\') {
            return Err(StageError::BadInput(format!(
                "name '{}' must not contain path separators",
                args.name
            )));
        }
        if args.model_name.is_none() && (args.alias.is_some() || args.tenant.is_some()) {
            return Err(StageError::BadInput(
                "alias and tenant name a model-registry entry; set model_name too".into(),
            ));
        }
        // Refuse a reserved alias before the serving registry is written, so a
        // refusal leaves nothing half-registered.
        if let Some(alias) = args.alias.as_deref() {
            let governed_env = std::env::var("BLUT_MODEL_GOVERNED_ALIASES").ok();
            if let Some(reason) =
                super::model_registry_helper::reserved_alias_reason(alias, governed_env.as_deref())
            {
                return Err(StageError::BadInput(reason));
            }
        }
        debug_assert!(
            input.path.exists() || cfg!(test),
            "GgufModel path must exist on disk"
        );
        use blut::registry;
        use blut::registry::{BackendType, Capability, ModelEntry, ModelFormat, ModelStatus};

        let registry_path = blut::config::registry_path();
        let entry = ModelEntry {
            name: args.name.clone(),
            path: input.path.clone(),
            format: ModelFormat::Gguf,
            backend: BackendType::LlamaCpp,
            arch: args.arch.clone(),
            params_b: 0.0,
            quant: input.quant.clone(),
            vram_mb: 0,
            context_max: 0,
            capabilities: vec![Capability::Chat],
            notes: args.notes.clone(),
            status: ModelStatus::default(),
        };
        registry::add_entry(entry, &registry_path, true)
            .map_err(|e| StageError::Backend(anyhow::anyhow!(e)))?;

        if let Some(model_name) = args.model_name.clone() {
            let hash_hex = input.content_hash.to_hex();
            let source = input.path.display().to_string();
            let (alias, tenant) = (args.alias.clone(), args.tenant.clone());
            tokio::task::spawn_blocking(move || {
                super::model_registry_helper::register_in_model_registry(
                    &hash_hex,
                    &model_name,
                    tenant.as_deref(),
                    Some(&source),
                    alias.as_deref(),
                )
            })
            .await
            .map_err(|e| StageError::Backend(anyhow::anyhow!("model registry task: {e}")))??;
        }

        Ok(GgufModel {
            registered_as: Some(args.name.clone()),
            ..input
        })
    }
}
