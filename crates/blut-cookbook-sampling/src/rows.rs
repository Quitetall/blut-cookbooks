//! JSONL rows in and out, the keys stages group them by, and the seeded
//! randomness every stage shares.
//!
//! A row is one non-blank line, copied byte for byte: no stage re-serializes
//! a row it passes through, so the output holds exactly the input's bytes.

use std::io::{BufRead, BufWriter, Write};
use std::path::Path;

use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::Serialize;

use blut::artifacts::DatasetJsonl;
use blut::framework::artifact::ContentHash;
use blut::framework::error::StageError;

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> StageError + '_ {
    move |source| StageError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Every non-blank line of the JSONL file at `path`, in file order.
pub(crate) fn read_rows(path: &Path) -> Result<Vec<String>, StageError> {
    let file = std::fs::File::open(path).map_err(io(path))?;
    let mut rows = Vec::new();
    for line in std::io::BufReader::new(file).lines() {
        let line = line.map_err(io(path))?;
        if !line.trim().is_empty() {
            rows.push(line);
        }
    }
    Ok(rows)
}

/// Write `rows` as JSONL to `path` and describe the file as a dataset.
pub(crate) fn write_dataset<'a>(
    path: &Path,
    rows: impl IntoIterator<Item = &'a str>,
) -> Result<DatasetJsonl, StageError> {
    let file = std::fs::File::create(path).map_err(io(path))?;
    let mut w = BufWriter::new(file);
    let mut n = 0i64;
    for row in rows {
        writeln!(w, "{row}").map_err(io(path))?;
        n += 1;
    }
    w.flush().map_err(io(path))?;
    drop(w);
    Ok(DatasetJsonl {
        path: path.to_path_buf(),
        content_hash: ContentHash::hash_file(path).map_err(io(path))?,
        n_examples: n,
    })
}

/// Write a stage's report as pretty JSON.
pub(crate) fn write_report(path: &Path, report: &impl Serialize) -> Result<(), StageError> {
    let mut bytes = serde_json::to_vec_pretty(report)
        .map_err(|e| StageError::BadInput(format!("report does not serialize: {e}")))?;
    bytes.push(b'\n');
    std::fs::write(path, bytes).map_err(io(path))
}

/// SHA-256 of the file at `path`, lowercase hex.
pub(crate) fn sha256_hex(path: &Path) -> Result<String, StageError> {
    Ok(ContentHash::hash_file(path).map_err(io(path))?.to_hex())
}

/// The value of top-level `field` in `row`, as a comparable key. Strings,
/// numbers and booleans qualify; a row without the field, or with an object,
/// array or null there, is refused: a row nobody can place would otherwise
/// land in a split by accident.
pub(crate) fn key_of(row: &str, field: &str, index: usize) -> Result<String, StageError> {
    let value: serde_json::Value = serde_json::from_str(row)
        .map_err(|e| StageError::BadInput(format!("row {} is not JSON: {e}", index + 1)))?;
    match value.get(field) {
        Some(serde_json::Value::String(s)) => Ok(format!("s:{s}")),
        Some(v @ (serde_json::Value::Number(_) | serde_json::Value::Bool(_))) => {
            Ok(format!("v:{v}"))
        }
        Some(other) => Err(StageError::BadInput(format!(
            "row {}: field '{field}' is {other}, not a string, number or boolean",
            index + 1
        ))),
        None => Err(StageError::BadInput(format!(
            "row {} has no field '{field}'",
            index + 1
        ))),
    }
}

/// A generator seeded by `seed` and `salt`. Salting by a source's id keeps
/// each source's draw the same when another source is added or removed.
pub(crate) fn rng(seed: u64, salt: &str) -> StdRng {
    // FNV-1a: stable across Rust versions and platforms, unlike `Hash`.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in salt.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    StdRng::seed_from_u64(seed ^ h)
}

/// Split `total` into whole counts in proportion to `weights` (each > 0): the
/// floor of each share, then one more to the largest remainders, earlier
/// entries first on a tie. The counts always sum to `total`.
pub(crate) fn apportion(weights: &[f64], total: u64) -> Vec<u64> {
    let sum: f64 = weights.iter().sum();
    let quotas: Vec<f64> = weights.iter().map(|w| w / sum * total as f64).collect();
    let mut counts: Vec<u64> = quotas.iter().map(|q| q.floor() as u64).collect();
    let assigned: u64 = counts.iter().sum();
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| {
        let (fa, fb) = (quotas[a] - quotas[a].floor(), quotas[b] - quotas[b].floor());
        fb.total_cmp(&fa).then(a.cmp(&b))
    });
    for &i in order.iter().take(total.saturating_sub(assigned) as usize) {
        counts[i] += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apportion_sums_to_the_total_and_follows_the_weights() {
        assert_eq!(apportion(&[0.5, 0.3, 0.2], 10), vec![5, 3, 2]);
        assert_eq!(apportion(&[1.0, 1.0, 1.0], 10), vec![4, 3, 3]);
        assert_eq!(apportion(&[2.0, 1.0], 0), vec![0, 0]);
        let counts = apportion(&[0.7, 0.2, 0.1], 1001);
        assert_eq!(counts.iter().sum::<u64>(), 1001);
    }

    #[test]
    fn keys_accept_scalars_and_refuse_the_rest() {
        assert_eq!(key_of(r#"{"g":"a"}"#, "g", 0).unwrap(), "s:a");
        assert_eq!(key_of(r#"{"g":7}"#, "g", 0).unwrap(), "v:7");
        // A string and a number that print alike stay distinct keys.
        assert_ne!(
            key_of(r#"{"g":"7"}"#, "g", 0).unwrap(),
            key_of(r#"{"g":7}"#, "g", 0).unwrap()
        );
        assert!(
            key_of(r#"{"h":1}"#, "g", 2)
                .unwrap_err()
                .to_string()
                .contains("row 3")
        );
        assert!(key_of(r#"{"g":null}"#, "g", 0).is_err());
        assert!(key_of("not json", "g", 0).is_err());
    }

    #[test]
    fn salted_generators_are_stable_and_distinct() {
        use rand::Rng;
        let a: u64 = rng(1, "x").r#gen();
        assert_eq!(a, rng(1, "x").r#gen::<u64>());
        assert_ne!(a, rng(1, "y").r#gen::<u64>());
    }
}
