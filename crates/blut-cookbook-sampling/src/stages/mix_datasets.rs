//! Stage — `mix_datasets`.
//!
//! Draws rows from several JSONL datasets into one mixture, by ratio or by
//! count, from a seed. Each source is a registered dataset (its live bytes
//! must still match the registered sha256) or a path.
//!
//! Sizing, one of:
//! - every source names `rows`: take exactly that many from each;
//! - every source names a `weight`, plus `total_rows`: split the total in
//!   proportion to the weights;
//! - every source names a `weight`, no `total_rows`: the largest mixture the
//!   sources can fill at those proportions without repeating a row.
//!
//! A source asked for more rows than it holds is refused, unless `upsample`
//! is set: then it contributes whole copies of itself plus a seeded sample of
//! the remainder, so every row appears either ⌊k/n⌋ or ⌈k/n⌉ times.
//!
//! Each source draws from a generator seeded by `seed` and its own `id`, so
//! adding a source leaves the others' draws unchanged; the mixture is then
//! shuffled with `seed` unless `shuffle` is false (then the sources follow
//! one another in the order given). Rows are copied byte for byte.
//!
//! Beside `mixed.jsonl` the stage writes `mix.json`: for every source its
//! path, sha256, rows available and rows taken, and its licence when given.
//! When every source names a licence it also writes `metadata.json`, a
//! `{"sources": [...]}` object in the shape BLUT's dataset registry declares
//! sources in, so the mixture can be registered with its licences:
//! `blut dataset ingest add NAME mixed.jsonl --metadata "$(cat metadata.json)"`.
//!
//! The stage takes no input artifact, so its cache key is its arguments: a
//! file changed in place under the same path is not seen by a cached run.
//! Registered sources are checked against their registered sha256 on every
//! run that executes; pass `expect_sha256` for a path source to make its
//! bytes part of the key.

use std::path::PathBuf;

use async_trait::async_trait;
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};

use blut::artifacts::DatasetJsonl;
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{Stage, StageContext};

use crate::rows::{apportion, read_rows, rng, sha256_hex, write_dataset, write_report};

pub struct MixDatasets;

/// One source of the mixture.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MixSource {
    /// Name of the source in the report and its registry declaration; unique
    /// within the mixture.
    pub id: String,
    /// A JSONL file. Exclusive with `registered_name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// A dataset in BLUT's registry. Exclusive with `path`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registered_name: Option<String>,
    /// Refuse the source unless its bytes have this sha256 (lowercase hex).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expect_sha256: Option<String>,
    /// Rows to take. Exclusive with `weight`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<u64>,
    /// Relative share of the mixture (> 0). Exclusive with `rows`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    /// The licence the source's rows are under (an SPDX identifier where one
    /// exists). Recorded in the report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub licence: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Args {
    /// The sources, at least one.
    pub sources: Vec<MixSource>,
    /// Size of a weighted mixture. Omit for the largest one the sources can
    /// fill without repeating a row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_rows: Option<u64>,
    /// Let a source contribute more rows than it holds, by repeating them.
    #[serde(default)]
    pub upsample: bool,
    /// Shuffle the mixture (default). When false, the sources follow one
    /// another in the order given, each in its drawn order.
    #[serde(default = "default_true")]
    pub shuffle: bool,
    pub seed: u64,
}

fn default_true() -> bool {
    true
}

/// What the mixture took from one source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SourceReport {
    pub id: String,
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registered_name: Option<String>,
    pub sha256: String,
    /// Rows the source holds.
    pub available: u64,
    /// Rows the mixture took from it (repeats counted).
    pub rows: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub licence: Option<String>,
}

/// `mix.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MixReport {
    pub seed: u64,
    pub upsample: bool,
    pub shuffle: bool,
    pub rows: u64,
    pub sources: Vec<SourceReport>,
}

/// One entry of `metadata.json`: BLUT's registry declaration of a source.
#[derive(Serialize)]
struct Declared<'a> {
    id: &'a str,
    licence: &'a str,
    sha256: &'a str,
    rows: u64,
}

#[async_trait]
impl Stage for MixDatasets {
    const NAME: &'static str = "mix_datasets";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Disk];
    type Input = ();
    type Output = DatasetJsonl;
    type Args = Args;

    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        args: &Args,
    ) -> Result<DatasetJsonl, StageError> {
        validate(args)?;
        let mut loaded = Vec::with_capacity(args.sources.len());
        for source in &args.sources {
            loaded.push(load(source)?);
        }
        let available: Vec<u64> = loaded
            .iter()
            .map(|(_, _, rows)| rows.len() as u64)
            .collect();
        let counts = plan_counts(args, &available)?;

        let mut picked: Vec<&str> = Vec::with_capacity(counts.iter().sum::<u64>() as usize);
        for ((source, (_, _, rows)), &k) in args.sources.iter().zip(&loaded).zip(&counts) {
            draw(rows, k, &mut rng(args.seed, &source.id), &mut picked);
        }
        if args.shuffle {
            picked.shuffle(&mut rng(args.seed, ""));
        }

        let out = write_dataset(&ctx.stage_dir.join("mixed.jsonl"), picked.iter().copied())?;
        let report = MixReport {
            seed: args.seed,
            upsample: args.upsample,
            shuffle: args.shuffle,
            rows: out.n_examples as u64,
            sources: args
                .sources
                .iter()
                .zip(loaded)
                .zip(&counts)
                .map(|((source, (path, sha256, rows)), &k)| SourceReport {
                    id: source.id.clone(),
                    path,
                    registered_name: source.registered_name.clone(),
                    sha256,
                    available: rows.len() as u64,
                    rows: k,
                    licence: source.licence.clone(),
                })
                .collect(),
        };
        write_report(&ctx.stage_dir.join("mix.json"), &report)?;
        if report.sources.iter().all(|s| s.licence.is_some()) {
            let declared: Vec<Declared> = report
                .sources
                .iter()
                .map(|s| Declared {
                    id: &s.id,
                    licence: s.licence.as_deref().unwrap_or_default(),
                    sha256: &s.sha256,
                    rows: s.rows,
                })
                .collect();
            write_report(
                &ctx.stage_dir.join("metadata.json"),
                &serde_json::json!({ "sources": declared }),
            )?;
        }
        Ok(out)
    }
}

fn bad(msg: impl Into<String>) -> StageError {
    StageError::BadInput(format!("mix_datasets: {}", msg.into()))
}

fn validate(args: &Args) -> Result<(), StageError> {
    if args.sources.is_empty() {
        return Err(bad("name at least one source"));
    }
    let mut ids = std::collections::HashSet::new();
    for s in &args.sources {
        if s.id.is_empty() || !ids.insert(s.id.as_str()) {
            return Err(bad(format!("source id {:?} is empty or repeated", s.id)));
        }
        if s.path.is_some() == s.registered_name.is_some() {
            return Err(bad(format!(
                "source '{}': give exactly one of path / registered_name",
                s.id
            )));
        }
        if s.rows.is_some() == s.weight.is_some() {
            return Err(bad(format!(
                "source '{}': give exactly one of rows / weight",
                s.id
            )));
        }
        if let Some(w) = s.weight
            && !(w.is_finite() && w > 0.0)
        {
            return Err(bad(format!(
                "source '{}': weight must be > 0, got {w}",
                s.id
            )));
        }
        if let Some(l) = &s.licence
            && (l.is_empty() || l.trim() != l)
        {
            return Err(bad(format!(
                "source '{}': licence {l:?} must be non-empty with no surrounding whitespace",
                s.id
            )));
        }
    }
    let weighted = args.sources.iter().filter(|s| s.weight.is_some()).count();
    if weighted != 0 && weighted != args.sources.len() {
        return Err(bad(
            "give every source a weight, or every source a row count, not a mix of both",
        ));
    }
    if weighted == 0 && args.total_rows.is_some() {
        return Err(bad("total_rows applies to weighted sources only"));
    }
    Ok(())
}

/// Read a source: its resolved path, sha256 and rows.
fn load(source: &MixSource) -> Result<(PathBuf, String, Vec<String>), StageError> {
    let (path, registered_sha) = match (&source.path, &source.registered_name) {
        (Some(path), None) => (path.clone(), None),
        (None, Some(name)) => {
            let conn = blut::datasets_db::open()
                .map_err(|e| bad(format!("open the dataset registry: {e}")))?;
            let record = blut::datasets_db::get_by_name(&conn, name)
                .map_err(|e| bad(format!("look up '{name}': {e}")))?
                .ok_or_else(|| {
                    bad(format!(
                        "source '{}': no registered dataset '{name}'",
                        source.id
                    ))
                })?;
            (record.source_path, Some(record.sha256))
        }
        _ => unreachable!("validated: exactly one of path / registered_name"),
    };
    let sha256 = sha256_hex(&path)?;
    for (what, expected) in [
        ("registered", registered_sha.as_deref()),
        ("expected", source.expect_sha256.as_deref()),
    ] {
        if let Some(expected) = expected
            && expected != sha256
        {
            return Err(bad(format!(
                "source '{}': {} has sha256 {sha256}, not the {what} {expected}",
                source.id,
                path.display()
            )));
        }
    }
    let rows = read_rows(&path)?;
    if rows.is_empty() {
        return Err(bad(format!(
            "source '{}' ({}) has no rows",
            source.id,
            path.display()
        )));
    }
    Ok((path, sha256, rows))
}

/// How many rows each source contributes.
fn plan_counts(args: &Args, available: &[u64]) -> Result<Vec<u64>, StageError> {
    let counts = match args.sources[0].weight {
        None => args
            .sources
            .iter()
            .map(|s| s.rows.unwrap_or_default())
            .collect(),
        Some(_) => {
            let weights: Vec<f64> = args
                .sources
                .iter()
                .map(|s| s.weight.unwrap_or_default())
                .collect();
            match args.total_rows {
                Some(total) => apportion(&weights, total),
                None => {
                    if args.upsample {
                        return Err(bad("an upsampled weighted mixture needs total_rows"));
                    }
                    // The largest total whose every share fits its source.
                    // Rounding can overshoot by a row or two; step back until
                    // every count fits.
                    let sum: f64 = weights.iter().sum();
                    let mut total = weights
                        .iter()
                        .zip(available)
                        .map(|(w, &n)| (n as f64 * sum / w).floor() as u64)
                        .min()
                        .unwrap_or_default();
                    loop {
                        let counts = apportion(&weights, total);
                        if total == 0 || counts.iter().zip(available).all(|(k, n)| k <= n) {
                            break counts;
                        }
                        total -= 1;
                    }
                }
            }
        }
    };
    if counts.iter().all(|&k| k == 0) {
        return Err(bad("the mixture would be empty"));
    }
    if !args.upsample {
        for ((source, &k), &n) in args.sources.iter().zip(&counts).zip(available) {
            if k > n {
                return Err(bad(format!(
                    "source '{}' holds {n} rows but the mixture needs {k}; \
                     lower the request or set upsample",
                    source.id
                )));
            }
        }
    }
    Ok(counts)
}

/// Append `k` rows of `rows` to `out`: whole copies first, then a sample of
/// the remainder without repeats.
fn draw<'a>(rows: &'a [String], k: u64, rng: &mut rand::rngs::StdRng, out: &mut Vec<&'a str>) {
    let n = rows.len() as u64;
    let mut order: Vec<usize> = (0..rows.len()).collect();
    for _ in 0..k / n {
        order.shuffle(rng);
        out.extend(order.iter().map(|&i| rows[i].as_str()));
    }
    order.shuffle(rng);
    out.extend(
        order
            .iter()
            .take((k % n) as usize)
            .map(|&i| rows[i].as_str()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &std::path::Path, name: &str, prefix: &str, n: usize) -> PathBuf {
        let p = dir.join(format!("{name}.jsonl"));
        let body: String = (0..n)
            .map(|i| format!("{{\"src\":\"{prefix}\",\"i\":{i}}}\n"))
            .collect();
        std::fs::write(&p, body).unwrap();
        p
    }

    fn source(id: &str, path: &std::path::Path) -> MixSource {
        MixSource {
            id: id.into(),
            path: Some(path.to_path_buf()),
            registered_name: None,
            expect_sha256: None,
            rows: None,
            weight: None,
            licence: None,
        }
    }

    fn ctx(dir: &std::path::Path) -> StageContext {
        let stage = dir.join("stage");
        std::fs::create_dir_all(&stage).unwrap();
        StageContext::for_test(dir.to_path_buf(), stage)
    }

    fn args(sources: Vec<MixSource>) -> Args {
        Args {
            sources,
            total_rows: None,
            upsample: false,
            shuffle: true,
            seed: 7,
        }
    }

    fn origin_counts(path: &std::path::Path) -> std::collections::BTreeMap<String, usize> {
        let mut m = std::collections::BTreeMap::new();
        for row in read_rows(path).unwrap() {
            let v: serde_json::Value = serde_json::from_str(&row).unwrap();
            *m.entry(v["src"].as_str().unwrap().to_string()).or_default() += 1;
        }
        m
    }

    #[tokio::test]
    async fn weights_with_a_total_take_those_shares() {
        let td = tempfile::tempdir().unwrap();
        let (a, b) = (
            write(td.path(), "a", "a", 100),
            write(td.path(), "b", "b", 100),
        );
        let mut sa = source("a", &a);
        sa.weight = Some(3.0);
        let mut sb = source("b", &b);
        sb.weight = Some(1.0);
        let mut args = args(vec![sa, sb]);
        args.total_rows = Some(40);
        let out = MixDatasets.run(&ctx(td.path()), (), &args).await.unwrap();
        assert_eq!(out.n_examples, 40);
        assert_eq!(
            origin_counts(&out.path),
            [("a".into(), 30), ("b".into(), 10)].into()
        );
    }

    #[tokio::test]
    async fn weights_without_a_total_fill_to_the_scarcest_source() {
        let td = tempfile::tempdir().unwrap();
        let (a, b) = (
            write(td.path(), "a", "a", 100),
            write(td.path(), "b", "b", 10),
        );
        let mut sa = source("a", &a);
        sa.weight = Some(1.0);
        let mut sb = source("b", &b);
        sb.weight = Some(1.0);
        let out = MixDatasets
            .run(&ctx(td.path()), (), &args(vec![sa, sb]))
            .await
            .unwrap();
        assert_eq!(
            origin_counts(&out.path),
            [("a".into(), 10), ("b".into(), 10)].into()
        );
    }

    #[tokio::test]
    async fn the_same_seed_gives_the_same_bytes_and_another_differs() {
        let td = tempfile::tempdir().unwrap();
        let (a, b) = (
            write(td.path(), "a", "a", 50),
            write(td.path(), "b", "b", 50),
        );
        let mut sa = source("a", &a);
        sa.rows = Some(20);
        let mut sb = source("b", &b);
        sb.rows = Some(20);
        let args1 = args(vec![sa, sb]);
        let one = MixDatasets.run(&ctx(td.path()), (), &args1).await.unwrap();
        let two = MixDatasets
            .run(&ctx(&td.path().join("2")), (), &args1)
            .await
            .unwrap();
        assert_eq!(one.content_hash, two.content_hash);
        let mut args2 = args1.clone();
        args2.seed = 8;
        let three = MixDatasets
            .run(&ctx(&td.path().join("3")), (), &args2)
            .await
            .unwrap();
        assert_ne!(one.content_hash, three.content_hash);
    }

    #[tokio::test]
    async fn adding_a_source_leaves_the_others_draws_alone() {
        let td = tempfile::tempdir().unwrap();
        let (a, b) = (
            write(td.path(), "a", "a", 50),
            write(td.path(), "b", "b", 50),
        );
        let mut sa = source("a", &a);
        sa.rows = Some(10);
        let mut sb = source("b", &b);
        sb.rows = Some(5);
        let mut solo = args(vec![sa.clone()]);
        solo.shuffle = false;
        let mut both = args(vec![sa, sb]);
        both.shuffle = false;
        let one = MixDatasets.run(&ctx(td.path()), (), &solo).await.unwrap();
        let two = MixDatasets
            .run(&ctx(&td.path().join("2")), (), &both)
            .await
            .unwrap();
        let (one, two) = (read_rows(&one.path).unwrap(), read_rows(&two.path).unwrap());
        assert_eq!(one[..], two[..10]);
    }

    #[tokio::test]
    async fn upsampling_repeats_every_row_evenly_and_is_refused_without_the_flag() {
        let td = tempfile::tempdir().unwrap();
        let a = write(td.path(), "a", "a", 4);
        let mut sa = source("a", &a);
        sa.rows = Some(10);
        let refused = MixDatasets
            .run(&ctx(td.path()), (), &args(vec![sa.clone()]))
            .await;
        assert!(
            refused
                .unwrap_err()
                .to_string()
                .contains("holds 4 rows but the mixture needs 10")
        );

        let mut up = args(vec![sa]);
        up.upsample = true;
        let out = MixDatasets
            .run(&ctx(&td.path().join("2")), (), &up)
            .await
            .unwrap();
        let mut seen = std::collections::BTreeMap::<String, usize>::new();
        for row in read_rows(&out.path).unwrap() {
            *seen.entry(row).or_default() += 1;
        }
        let mut times: Vec<usize> = seen.into_values().collect();
        times.sort_unstable();
        assert_eq!(times, vec![2, 2, 3, 3]);
    }

    #[tokio::test]
    async fn the_report_records_every_source_and_the_declaration_needs_every_licence() {
        let td = tempfile::tempdir().unwrap();
        let (a, b) = (write(td.path(), "a", "a", 5), write(td.path(), "b", "b", 5));
        let mut sa = source("a", &a);
        sa.rows = Some(5);
        sa.licence = Some("CC0-1.0".into());
        let mut sb = source("b", &b);
        sb.rows = Some(2);
        let c = ctx(td.path());
        MixDatasets
            .run(&c, (), &args(vec![sa.clone(), sb.clone()]))
            .await
            .unwrap();
        let report: MixReport =
            serde_json::from_slice(&std::fs::read(c.stage_dir.join("mix.json")).unwrap()).unwrap();
        assert_eq!(report.rows, 7);
        assert_eq!(report.sources[1].available, 5);
        assert_eq!(report.sources[1].rows, 2);
        assert_eq!(report.sources[0].sha256, sha256_hex(&a).unwrap());
        assert!(
            !c.stage_dir.join("metadata.json").exists(),
            "b has no licence"
        );

        sb.licence = Some("MIT".into());
        let c2 = ctx(&td.path().join("2"));
        MixDatasets.run(&c2, (), &args(vec![sa, sb])).await.unwrap();
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(c2.stage_dir.join("metadata.json")).unwrap())
                .unwrap();
        assert_eq!(meta["sources"][1]["licence"], "MIT");
        assert_eq!(meta["sources"][1]["rows"], 2);
        assert_eq!(meta["sources"][0]["sha256"], sha256_hex(&a).unwrap());
    }

    #[tokio::test]
    async fn bad_arguments_are_refused() {
        let td = tempfile::tempdir().unwrap();
        let a = write(td.path(), "a", "a", 5);
        let mut both = source("a", &a);
        both.rows = Some(1);
        both.weight = Some(1.0);
        let mut weighted = source("w", &a);
        weighted.weight = Some(1.0);
        let mut counted = source("c", &a);
        counted.rows = Some(1);
        let mut wrong_hash = counted.clone();
        wrong_hash.expect_sha256 = Some("0".repeat(64));
        for (case, why) in [
            (args(vec![]), "at least one source"),
            (args(vec![both]), "exactly one of rows / weight"),
            (args(vec![weighted, counted.clone()]), "not a mix of both"),
            (args(vec![counted.clone(), counted]), "empty or repeated"),
            (args(vec![wrong_hash]), "not the expected"),
        ] {
            let err = MixDatasets
                .run(&ctx(td.path()), (), &case)
                .await
                .unwrap_err();
            assert!(err.to_string().contains(why), "{why}: {err}");
        }
    }
}
