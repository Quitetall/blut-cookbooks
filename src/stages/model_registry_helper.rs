//! Shared write path into the engine's model registry (ADR 0090).
//!
//! `register_model` and `register_checkpoint` both bind a checkpoint's
//! sha256 to a model name, and optionally move an alias onto it. They do it
//! through [`register_in_model_registry`], which uses only the published
//! `blut::model_registry` API: `register` (idempotent on the same hash, name
//! and tenant) followed by `promote`.
//!
//! A stage may move an ordinary alias (`staging`, `v7`, `latest`). It may not
//! move an alias someone else owns:
//!
//! * a governed alias (`prod`, plus whatever `$BLUT_MODEL_GOVERNED_ALIASES`
//!   adds): those need a passing governance gate, which only
//!   `blut model promote` runs;
//! * `champion` and any `arm.*` alias: the experiment engine owns those.
//!   Experiments register through the engine, never through this stage.
//!
//! The alias is checked before anything is written, so a refused alias leaves
//! no half-registered model behind.

use blut::framework::error::StageError;
use blut::model_registry;

/// The alias the experiment engine points at the current champion.
pub const CHAMPION_ALIAS: &str = "champion";
/// Prefix of the aliases the experiment engine gives its arms.
pub const ARM_ALIAS_PREFIX: &str = "arm.";

/// Why a stage may not move `alias`, or `None` when it may.
///
/// `governed_env` is the raw value of `$BLUT_MODEL_GOVERNED_ALIASES`, a comma
/// list that can only add to the default governed set, never remove `prod`.
pub fn reserved_alias_reason(alias: &str, governed_env: Option<&str>) -> Option<String> {
    let mut governed: Vec<&str> = model_registry::DEFAULT_GOVERNED_ALIASES.to_vec();
    if let Some(raw) = governed_env {
        governed.extend(raw.split(',').map(str::trim).filter(|a| !a.is_empty()));
    }
    if model_registry::is_governed(alias, &governed) {
        return Some(format!(
            "alias '{alias}' is governed; promote it with `blut model promote`, which runs \
             the governance gate"
        ));
    }
    if alias == CHAMPION_ALIAS || alias.starts_with(ARM_ALIAS_PREFIX) {
        return Some(format!(
            "alias '{alias}' belongs to the experiment engine; experiments register their \
             checkpoints themselves"
        ));
    }
    None
}

/// Register `hash_hex` as model `name` in `tenant` and, when `alias` is
/// given, point `name@alias` at it.
///
/// Blocking (SQLite): call it from `spawn_blocking`. `tenant` defaults to the
/// shared tenant. A refused alias is `BadInput`; a registry refusal (malformed
/// hash, the hash already belongs to another model or tenant) is `BadInput`
/// too, since rerunning cannot fix it. Only failing to open the registry is
/// `Backend`.
pub fn register_in_model_registry(
    hash_hex: &str,
    name: &str,
    tenant: Option<&str>,
    source: Option<&str>,
    alias: Option<&str>,
) -> Result<(), StageError> {
    let tenant = tenant.unwrap_or(model_registry::SHARED_TENANT);
    if let Some(alias) = alias {
        let governed_env = std::env::var("BLUT_MODEL_GOVERNED_ALIASES").ok();
        if let Some(reason) = reserved_alias_reason(alias, governed_env.as_deref()) {
            return Err(StageError::BadInput(reason));
        }
    }
    let mut conn = model_registry::open()
        .map_err(|e| StageError::Backend(anyhow::anyhow!("open model registry: {e}")))?;
    let now = now_unix();
    model_registry::register(&conn, hash_hex, name, tenant, source, now)
        .map_err(|e| StageError::BadInput(format!("model registry: {e}")))?;
    if let Some(alias) = alias {
        model_registry::promote(&mut conn, hash_hex, tenant, name, alias, now)
            .map_err(|e| StageError::BadInput(format!("model registry: {e}")))?;
    }
    Ok(())
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::reserved_alias_reason;

    #[test]
    fn ordinary_aliases_are_free() {
        for alias in ["staging", "v7", "latest", "armed", "champions"] {
            assert_eq!(reserved_alias_reason(alias, None), None, "{alias}");
        }
    }

    #[test]
    fn prod_champion_and_arms_are_reserved() {
        for alias in ["prod", "champion", "arm.a", "arm.baseline"] {
            assert!(reserved_alias_reason(alias, None).is_some(), "{alias}");
        }
    }

    #[test]
    fn the_env_adds_governed_aliases_but_cannot_free_prod() {
        let env = Some(" canary , ,staging");
        assert!(reserved_alias_reason("canary", env).is_some());
        assert!(reserved_alias_reason("staging", env).is_some());
        assert!(reserved_alias_reason("prod", env).is_some());
        assert_eq!(reserved_alias_reason("v7", env), None);
    }
}
