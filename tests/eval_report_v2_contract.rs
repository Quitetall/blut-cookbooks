//! Eval reports with a scorecard block (CONTRACT.md, "Eval reports").
//!
//! - the engine's two example files are the copies CONTRACT.md records;
//! - the block's required keys and types hold, checked on `serde_json::Value`
//!   until the cookbooks pin an engine with the typed `ScorecardBlock`, and
//!   the check refuses each kind of damage;
//! - an items file must match the digest and line count its block records;
//! - `merge_reports` still yields its legacy summary keys from reports that
//!   carry a block.

use std::path::{Path, PathBuf};

use blut::artifacts::EvalReport;
use blut::framework::artifact::ContentHash;
use blut::framework::stage::{Stage, StageContext};
use blut_backends::evaluator::{
    SCORECARD_KEY, check_report_items, check_scorecard_block, read_report,
};
use serde_json::{Value, json};

const BLOCK_SHA256: &str = "0d0977894a78f1fabb1ce469145de6a234e9c56a44a4610af8c20978cccc586e";
const ITEMS_SHA256: &str = "235b8fb954ad2613b20dc67b0060cf99aee7b1d3f0921b15372616f2706c5ec6";

fn contract(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/contract")
        .join(name)
}

fn example_block() -> Value {
    serde_json::from_slice(&std::fs::read(contract("scorecard_block_v1.example.json")).unwrap())
        .unwrap()
}

#[test]
fn the_copied_examples_have_the_recorded_digests() {
    for (name, sha) in [
        ("scorecard_block_v1.example.json", BLOCK_SHA256),
        ("items_v1.example.jsonl", ITEMS_SHA256),
    ] {
        let bytes = std::fs::read(contract(name)).unwrap();
        assert_eq!(ContentHash::of_bytes(&bytes).to_hex(), sha, "{name}");
    }
    let contract_md =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("CONTRACT.md")).unwrap();
    assert!(contract_md.contains(BLOCK_SHA256) && contract_md.contains(ITEMS_SHA256));
    // The block names the items file by its digest.
    assert_eq!(example_block()["items"]["sha256"], ITEMS_SHA256);
}

#[test]
fn the_example_block_has_the_required_keys() {
    let block = example_block();
    check_scorecard_block(&block).unwrap();
    let metrics = block["metrics"].as_object().unwrap();
    for (name, metric) in metrics {
        for key in ["status", "n", "aggregate"] {
            assert!(metric.get(key).is_some(), "{name} lacks {key}");
        }
    }
    for key in ["path", "sha256", "format", "n_items", "ids_sha256"] {
        assert!(block["items"].get(key).is_some(), "items lacks {key}");
    }
}

#[test]
fn the_block_check_refuses_damage() {
    type Damage = fn(&mut Value);
    let damages: &[(&str, Damage)] = &[
        ("schema", |b| b["schema"] = json!("blut.scorecard-block/v2")),
        ("metrics", |b| b["metrics"] = json!([])),
        ("n", |b| {
            b["metrics"]["accuracy"]
                .as_object_mut()
                .unwrap()
                .remove("n");
        }),
        ("negative n", |b| b["metrics"]["accuracy"]["n"] = json!(-1)),
        ("aggregate", |b| {
            b["metrics"]["accuracy"]["aggregate"] = json!("median")
        }),
        ("status", |b| {
            b["metrics"]["accuracy"]["status"] = json!("ok")
        }),
        ("measured without value", |b| {
            b["metrics"]["accuracy"]
                .as_object_mut()
                .unwrap()
                .remove("value");
        }),
        ("value type", |b| {
            b["metrics"]["accuracy"]["value"] = json!("0.75")
        }),
        ("skipped without reason", |b| {
            b["metrics"]["toxicity"]["status"] = json!({"skipped": {}})
        }),
        ("higher_is_better", |b| {
            b["metrics"]["accuracy"]["higher_is_better"] = json!(1)
        }),
        ("items format", |b| {
            b["items"]["format"] = json!("blut.items/v2")
        }),
        ("items sha256", |b| b["items"]["sha256"] = json!("ABC")),
        ("n_items", |b| b["items"]["n_items"] = json!(4.5)),
        ("comparability", |b| {
            b["comparability"]["task_version"] = json!(3)
        }),
    ];
    for (what, damage) in damages {
        let mut block = example_block();
        damage(&mut block);
        assert!(
            check_scorecard_block(&block).is_err(),
            "{what}: the check let it through"
        );
    }
}

fn report_dir_with_items(items: &[u8]) -> (tempfile::TempDir, Value) {
    let td = tempfile::tempdir().unwrap();
    std::fs::write(td.path().join("items.jsonl"), items).unwrap();
    let report = json!({"loss": 0.5, SCORECARD_KEY: example_block()});
    std::fs::write(
        td.path().join("eval_report.json"),
        serde_json::to_vec(&report).unwrap(),
    )
    .unwrap();
    (td, report)
}

#[test]
fn an_items_file_must_match_its_block() {
    let items = std::fs::read(contract("items_v1.example.jsonl")).unwrap();
    let (td, report) = report_dir_with_items(&items);
    check_report_items(td.path(), &report).unwrap();
    let read = read_report(&td.path().join("eval_report.json"), "eval_loss").unwrap();
    assert_eq!(read.metrics, report, "the block passes through unchanged");

    // One score changed: another digest.
    let tampered = String::from_utf8(items.clone())
        .unwrap()
        .replace("\"nll\":0.5", "\"nll\":0.4");
    let (td, report) = report_dir_with_items(tampered.as_bytes());
    let err = check_report_items(td.path(), &report).unwrap_err();
    assert!(err.contains("SHA-256"), "{err}");
    assert!(read_report(&td.path().join("eval_report.json"), "eval_loss").is_err());

    // Missing, or outside the report's folder.
    let td = tempfile::tempdir().unwrap();
    let report = json!({SCORECARD_KEY: example_block()});
    assert!(check_report_items(td.path(), &report).is_err());
    let mut outside = example_block();
    outside["items"]["path"] = json!("../items.jsonl");
    assert!(check_report_items(td.path(), &json!({SCORECARD_KEY: outside})).is_err());

    // A report without a block is a legacy report, and fine.
    check_report_items(td.path(), &json!({"loss": 0.5})).unwrap();
}

fn report(evaluator: &str, metrics: Value) -> EvalReport {
    EvalReport {
        path: PathBuf::from(format!("/tmp/{evaluator}.json")),
        evaluator: evaluator.into(),
        metrics,
        content_hash: ContentHash::of_bytes(evaluator.as_bytes()),
    }
}

#[tokio::test]
async fn merge_reports_keeps_its_legacy_keys() {
    let td = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(td.path().join("stage")).unwrap();
    let ctx = StageContext::for_test(td.path().to_path_buf(), td.path().join("stage"));
    let loss = report(
        "eval_loss",
        json!({"loss": 0.42, "perplexity": 1.52, "n_examples": 50,
               SCORECARD_KEY: {"schema": "blut.scorecard-block/v1", "metrics": {
                   "nll": {"status": "measured", "value": 0.42, "n": 50,
                           "aggregate": "weighted_mean"},
                   "perplexity": {"status": "measured", "value": 1.52, "n": 50,
                                  "aggregate": "opaque"}}}}),
    );
    let harness = report(
        "eval_lm_harness",
        json!({"tasks": {"hellaswag": {"acc": 0.7, "acc_stderr": 0.01},
                         "arc_easy": {"acc": 0.6, "acc_norm": 0.65}},
               "n_samples": {"hellaswag": 50, "arc_easy": 50},
               SCORECARD_KEY: {"schema": "blut.scorecard-block/v1", "metrics": {
                   "hellaswag.acc": {"status": "measured", "value": 0.7, "n": 50,
                                     "aggregate": "mean"}}}}),
    );
    let judge = report("eval_judge", json!({"mean_score": 0.55}));
    let merged = blut_backends::stages::MergeReports
        .run(&ctx, (loss, harness, judge), &Default::default())
        .await
        .unwrap();
    let summary = &merged.metrics["summary"];
    assert_eq!(summary["eval_loss.loss"], json!(0.42));
    assert_eq!(summary["eval_judge.mean_score"], json!(0.55));
    let mean_acc = summary["eval_lm_harness.mean_acc"].as_f64().unwrap();
    assert!((mean_acc - 0.65).abs() < 1e-12);
    // Each child's report, block included, is under by_evaluator; the merged
    // report has no block of its own.
    assert!(merged.metrics["by_evaluator"]["eval_loss"][SCORECARD_KEY].is_object());
    assert!(merged.metrics.get(SCORECARD_KEY).is_none());
}
