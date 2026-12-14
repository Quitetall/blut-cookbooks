//! The run ledger blut-core writes for a run whose headline metric is not
//! finite, read with the engine's own `Record` type.
//!
//! `python/blut_core/tests/test_run_ledger_annotate.py` writes the same bytes
//! and compares them with this fixture, so a change on either side fails one
//! of the two tests. The engine types `RunEnded.metrics` as numbers: a NaN in
//! it, bare or as a string, would make the line malformed and lose the record.

use blut::run_ledger::{Outcome, Record, RunLedger};

#[test]
fn a_nan_headline_is_absent_and_every_line_reads() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("python/blut_core/tests/fixtures/run_ledger_nonfinite_v1.jsonl");
    let read = RunLedger::at(&fixture).read().expect("read the fixture");
    assert_eq!(read.malformed, 0);
    assert_eq!(read.records.len(), 2, "{:?}", read.records);
    assert!(matches!(read.records[0], Record::RunStarted { .. }));
    let Record::RunEnded {
        outcome, metrics, ..
    } = &read.records[1]
    else {
        panic!("expected run_ended, got {:?}", read.records[1]);
    };
    assert_eq!(*outcome, Outcome::Diverged);
    assert_eq!(
        metrics
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect::<Vec<_>>(),
        [("best_acc", 0.5)]
    );
}
