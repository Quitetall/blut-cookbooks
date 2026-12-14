//! `register_checkpoint` against a scratch model registry, and the promise
//! that `register_model`'s new fields leave its old args byte-identical.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use blut::artifacts::HfCheckpoint;
use blut::framework::artifact::ContentHash;
use blut::framework::cache::CacheHandle;
use blut::framework::error::StageError;
use blut::framework::stage::{Stage, StageContext};
use blut::model_registry;
use blut_backends::stages::register_checkpoint::{Args, Identity, RegisterCheckpoint};

/// One scratch registry per test binary: tests run on parallel threads and
/// share the process environment, so the variable is set once, before any
/// registry is opened, and every test uses its own model names and hashes.
fn scratch() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = tempfile::tempdir().expect("tempdir").keep();
        // SAFETY: set once under the OnceLock, before any test reads it.
        unsafe {
            std::env::set_var("BLUT_REGISTRY_DB", dir.join("registry.db"));
            std::env::remove_var("BLUT_MODEL_GOVERNED_ALIASES");
        }
        dir
    })
}

/// A checkpoint directory whose weights file holds `tag`.
fn checkpoint(tag: &str) -> HfCheckpoint {
    let dir = scratch().join(format!("ckpt-{tag}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), format!("weights {tag}")).unwrap();
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    HfCheckpoint {
        path: dir.clone(),
        base_model: "base/model".into(),
        method_tag: "lora".into(),
        content_hash: ContentHash::hash_dir(&dir).unwrap(),
        final_loss: Some(0.5),
    }
}

fn ctx() -> StageContext {
    StageContext::for_test(scratch().join("job"), scratch().join("job/stage"))
}

fn args(name: &str, identity: Identity, alias: Option<&str>) -> Args {
    Args {
        name: name.into(),
        identity,
        alias: alias.map(Into::into),
        tenant: None,
    }
}

async fn run(ckpt: &HfCheckpoint, args: &Args) -> Result<HfCheckpoint, StageError> {
    RegisterCheckpoint.run(&ctx(), ckpt.clone(), args).await
}

fn registered_name(hash: &str) -> Option<String> {
    let conn = model_registry::open().unwrap();
    model_registry::get_model(&conn, hash)
        .unwrap()
        .map(|m| m.name)
}

#[tokio::test]
async fn content_hash_identity_registers_the_directory_hash() {
    let ckpt = checkpoint("content");
    let out = run(&ckpt, &args("ckpt-content", Identity::ContentHash, None))
        .await
        .expect("register");
    assert_eq!(out.path, ckpt.path);
    assert_eq!(out.content_hash, ckpt.content_hash);
    assert_eq!(
        registered_name(&ckpt.content_hash.to_hex()).as_deref(),
        Some("ckpt-content")
    );
    // Rerunning is the registry's idempotent no-op.
    run(&ckpt, &args("ckpt-content", Identity::ContentHash, None))
        .await
        .expect("rerun");
}

#[tokio::test]
async fn file_identity_registers_that_file_hash() {
    let ckpt = checkpoint("file");
    let file_hash =
        blut::datasets_db::compute_file_sha256(&ckpt.path.join("model.safetensors")).unwrap();
    assert_ne!(file_hash, ckpt.content_hash.to_hex());
    let identity: Identity = serde_json::from_value(serde_json::json!({
        "file": "model.safetensors"
    }))
    .unwrap();
    run(&ckpt, &args("ckpt-file", identity, None))
        .await
        .expect("register");
    assert_eq!(registered_name(&file_hash).as_deref(), Some("ckpt-file"));
    assert_eq!(registered_name(&ckpt.content_hash.to_hex()), None);
}

#[tokio::test]
async fn file_identity_outside_the_checkpoint_is_refused() {
    let ckpt = checkpoint("escape");
    let err = run(
        &ckpt,
        &args("ckpt-escape", Identity::File("../registry.db".into()), None),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, StageError::BadInput(_)), "{err}");
}

#[tokio::test]
async fn alias_is_promoted_onto_the_hash() {
    let ckpt = checkpoint("alias");
    run(
        &ckpt,
        &args("ckpt-alias", Identity::ContentHash, Some("staging")),
    )
    .await
    .expect("register + promote");
    let conn = model_registry::open().unwrap();
    let pointed = model_registry::resolve_pointer(
        &conn,
        model_registry::SHARED_TENANT,
        "ckpt-alias",
        "staging",
    )
    .unwrap();
    assert_eq!(pointed, Some(ckpt.content_hash.to_hex()));
}

#[tokio::test]
async fn prod_champion_and_arm_aliases_are_refused_before_any_write() {
    for (i, alias) in ["prod", "champion", "arm.a"].into_iter().enumerate() {
        let ckpt = checkpoint(&format!("reserved-{i}"));
        let err = run(
            &ckpt,
            &args(
                &format!("ckpt-reserved-{i}"),
                Identity::ContentHash,
                Some(alias),
            ),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, StageError::BadInput(_)), "{alias}: {err}");
        assert!(err.to_string().contains(alias), "{alias}: {err}");
        assert_eq!(
            registered_name(&ckpt.content_hash.to_hex()),
            None,
            "{alias} left a registration behind"
        );
    }
}

#[test]
fn register_model_old_args_keep_their_canonical_bytes() {
    use blut_backends::stages::register_model::Args as RegisterModelArgs;
    let old_json = serde_json::json!({"name": "m", "notes": "n", "arch": "trained"});
    let parsed: RegisterModelArgs = serde_json::from_value(old_json.clone()).unwrap();
    assert_eq!(parsed.model_name, None);
    assert_eq!(parsed.alias, None);
    assert_eq!(parsed.tenant, None);
    let reserialized = serde_json::to_value(&parsed).unwrap();
    assert_eq!(
        CacheHandle::canonical_json_bytes(&reserialized),
        CacheHandle::canonical_json_bytes(&old_json)
    );
    assert_eq!(
        String::from_utf8(CacheHandle::canonical_json_bytes(&reserialized)).unwrap(),
        r#"{"arch":"trained","name":"m","notes":"n"}"#
    );
    // Set, the new fields do reach the args, so they move the cache key.
    let with_registry = RegisterModelArgs {
        model_name: Some("m".into()),
        ..parsed
    };
    assert_ne!(
        CacheHandle::canonical_json_bytes(&serde_json::to_value(&with_registry).unwrap()),
        CacheHandle::canonical_json_bytes(&old_json)
    );
}
