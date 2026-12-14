//! `register_dataset` is idempotent: the same content under the same name is
//! `Ok` with one row, different content under that name is refused naming
//! both sha256s, and two concurrent runs both succeed.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use blut::artifacts::DatasetJsonl;
use blut::datasets_db;
use blut::framework::artifact::ContentHash;
use blut::framework::error::StageError;
use blut::framework::stage::{Stage, StageContext};
use blut_backends::stages::register_dataset::{Args, RegisterDataset};

/// One scratch datasets registry per test binary (see register_checkpoint.rs):
/// set once, before any registry is opened; each test uses its own names.
fn scratch() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = tempfile::tempdir().expect("tempdir").keep();
        // SAFETY: set once under the OnceLock, before any test reads it.
        unsafe { std::env::set_var("LAMU_MEMORY_DB", dir.join("conversations.db")) };
        dir
    })
}

fn jsonl(file: &str, content: &str) -> DatasetJsonl {
    let path = scratch().join(file);
    std::fs::write(&path, content).unwrap();
    DatasetJsonl {
        path,
        content_hash: ContentHash::of_bytes(content.as_bytes()),
        n_examples: content.lines().count() as i64,
    }
}

fn args(name: &str) -> Args {
    Args {
        name: name.into(),
        kind: "sft".into(),
        metadata: None,
    }
}

fn ctx() -> StageContext {
    StageContext::for_test(scratch().join("job"), scratch().join("job/stage"))
}

fn rows_named(name: &str) -> usize {
    let conn = datasets_db::open().unwrap();
    datasets_db::list(&conn)
        .unwrap()
        .into_iter()
        .filter(|r| r.name == name)
        .count()
}

const ONE: &str = "{\"messages\":[{\"role\":\"user\",\"content\":\"one\"}]}\n";
const TWO: &str = "{\"messages\":[{\"role\":\"user\",\"content\":\"two\"}]}\n";

#[tokio::test]
async fn the_same_file_twice_is_ok_with_one_row() {
    let input = jsonl("same.jsonl", ONE);
    for _ in 0..2 {
        let out = RegisterDataset
            .run(&ctx(), input.clone(), &args("idem-same"))
            .await
            .expect("register");
        assert_eq!(out.path, input.path);
        assert_eq!(out.content_hash, input.content_hash);
    }
    assert_eq!(rows_named("idem-same"), 1);
}

#[tokio::test]
async fn changed_content_under_the_same_name_is_refused_naming_both() {
    let first = jsonl("changed-a.jsonl", ONE);
    RegisterDataset
        .run(&ctx(), first.clone(), &args("idem-changed"))
        .await
        .expect("first registration");
    let second = jsonl("changed-b.jsonl", TWO);
    let err = RegisterDataset
        .run(&ctx(), second.clone(), &args("idem-changed"))
        .await
        .unwrap_err();
    let old_sha = datasets_db::compute_file_sha256(&first.path).unwrap();
    let new_sha = datasets_db::compute_file_sha256(&second.path).unwrap();
    assert_ne!(old_sha, new_sha);
    match err {
        StageError::BadInput(msg) => {
            assert!(msg.contains(&old_sha), "{msg}");
            assert!(msg.contains(&new_sha), "{msg}");
        }
        other => panic!("expected BadInput, got {other}"),
    }
    assert_eq!(rows_named("idem-changed"), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_runs_both_succeed() {
    for round in 0..8 {
        let name = format!("idem-race-{round}");
        let input = jsonl(&format!("race-{round}.jsonl"), ONE);
        let runs: Vec<_> = (0..2)
            .map(|_| {
                let (input, args) = (input.clone(), args(&name));
                tokio::spawn(async move { RegisterDataset.run(&ctx(), input, &args).await })
            })
            .collect();
        for run in runs {
            run.await.unwrap().expect("concurrent register");
        }
        assert_eq!(rows_named(&name), 1);
    }
}
