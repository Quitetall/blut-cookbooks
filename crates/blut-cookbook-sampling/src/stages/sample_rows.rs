//! Stage — `sample_rows`.
//!
//! Takes a seeded sample of a JSONL dataset without repeats: `rows` of them,
//! or a `fraction`. With `stratify_by`, the sample keeps each value of that
//! field at its share of the input (rounded so the counts sum exactly), so a
//! 10% sample of a dataset that is 70% one kind stays 70% that kind. The
//! sample keeps the input's row order.
//!
//! Beside `sample.jsonl` the stage writes `sample.json`: the request, the
//! rows in and out, and per stratum the rows available and taken.

use std::collections::BTreeMap;

use async_trait::async_trait;
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};

use blut::artifacts::DatasetJsonl;
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{Stage, StageContext};

use crate::rows::{apportion, key_of, read_rows, rng, write_dataset, write_report};

pub struct SampleRows;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Args {
    /// Rows to take. Exclusive with `fraction`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<u64>,
    /// Share of the rows to take, in (0, 1]. Exclusive with `rows`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fraction: Option<f64>,
    /// A top-level field whose values keep their shares in the sample.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stratify_by: Option<String>,
    pub seed: u64,
}

/// One stratum in `sample.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StratumReport {
    pub available: u64,
    pub rows: u64,
}

/// `sample.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampleReport {
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stratify_by: Option<String>,
    pub available: u64,
    pub rows: u64,
    /// Keyed by the stratum's value (strings as `s:<text>`, other scalars as
    /// `v:<json>`); empty without `stratify_by`.
    pub strata: BTreeMap<String, StratumReport>,
}

#[async_trait]
impl Stage for SampleRows {
    const NAME: &'static str = "sample_rows";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = DatasetJsonl;
    type Output = DatasetJsonl;
    type Args = Args;

    async fn run(
        &self,
        ctx: &StageContext,
        input: DatasetJsonl,
        args: &Args,
    ) -> Result<DatasetJsonl, StageError> {
        let rows = read_rows(&input.path)?;
        if rows.is_empty() {
            return Err(bad("the input has no rows"));
        }
        let n = rows.len() as u64;
        let k = match (args.rows, args.fraction) {
            (Some(k), None) if k >= 1 && k <= n => k,
            (Some(k), None) => {
                return Err(bad(format!("rows must be in [1, {n}], got {k}")));
            }
            (None, Some(f)) if f > 0.0 && f <= 1.0 => ((n as f64 * f).round() as u64).max(1),
            (None, Some(f)) => return Err(bad(format!("fraction must be in (0, 1], got {f}"))),
            _ => return Err(bad("give exactly one of rows / fraction")),
        };

        // Strata: row indices grouped by value, sorted by value.
        let mut strata: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        match &args.stratify_by {
            None => {
                strata.insert(String::new(), (0..rows.len()).collect());
            }
            Some(field) => {
                for (i, row) in rows.iter().enumerate() {
                    strata.entry(key_of(row, field, i)?).or_default().push(i);
                }
            }
        }
        let sizes: Vec<f64> = strata.values().map(|v| v.len() as f64).collect();
        let counts = apportion(&sizes, k);

        let mut keep = vec![false; rows.len()];
        let mut report = BTreeMap::new();
        for ((value, members), &take) in strata.iter().zip(&counts) {
            let mut members = members.clone();
            members.shuffle(&mut rng(args.seed, value));
            for &i in members.iter().take(take as usize) {
                keep[i] = true;
            }
            if args.stratify_by.is_some() {
                report.insert(
                    value.clone(),
                    StratumReport {
                        available: members.len() as u64,
                        rows: take,
                    },
                );
            }
        }
        let out = write_dataset(
            &ctx.stage_dir.join("sample.jsonl"),
            rows.iter()
                .zip(&keep)
                .filter(|(_, k)| **k)
                .map(|(r, _)| r.as_str()),
        )?;
        write_report(
            &ctx.stage_dir.join("sample.json"),
            &SampleReport {
                seed: args.seed,
                stratify_by: args.stratify_by.clone(),
                available: n,
                rows: out.n_examples as u64,
                strata: report,
            },
        )?;
        Ok(out)
    }
}

fn bad(msg: impl Into<String>) -> StageError {
    StageError::BadInput(format!("sample_rows: {}", msg.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut::framework::artifact::ContentHash;

    fn dataset(dir: &std::path::Path) -> DatasetJsonl {
        // 70 rows of kind "a", 30 of kind "b", interleaved.
        let rows: Vec<String> = (0..100)
            .map(|i| {
                format!(
                    r#"{{"kind":"{}","i":{i}}}"#,
                    if i % 10 < 7 { "a" } else { "b" }
                )
            })
            .collect();
        let p = dir.join("in.jsonl");
        std::fs::write(&p, rows.join("\n")).unwrap();
        DatasetJsonl {
            path: p,
            content_hash: ContentHash::of_bytes(b""),
            n_examples: 100,
        }
    }

    fn ctx(dir: &std::path::Path) -> StageContext {
        let stage = dir.join("stage");
        std::fs::create_dir_all(&stage).unwrap();
        StageContext::for_test(dir.to_path_buf(), stage)
    }

    fn kinds(path: &std::path::Path) -> (usize, usize) {
        let rows = read_rows(path).unwrap();
        let a = rows.iter().filter(|r| r.contains(r#""kind":"a""#)).count();
        (a, rows.len() - a)
    }

    #[tokio::test]
    async fn a_stratified_sample_keeps_each_share() {
        let td = tempfile::tempdir().unwrap();
        let args = Args {
            rows: None,
            fraction: Some(0.1),
            stratify_by: Some("kind".into()),
            seed: 1,
        };
        let out = SampleRows
            .run(&ctx(td.path()), dataset(td.path()), &args)
            .await
            .unwrap();
        assert_eq!(kinds(&out.path), (7, 3));
        let report: SampleReport =
            serde_json::from_slice(&std::fs::read(td.path().join("stage/sample.json")).unwrap())
                .unwrap();
        assert_eq!(
            report.strata["s:b"],
            StratumReport {
                available: 30,
                rows: 3
            }
        );
    }

    #[tokio::test]
    async fn a_plain_sample_is_seeded_ordered_and_without_repeats() {
        let td = tempfile::tempdir().unwrap();
        let args = Args {
            rows: Some(20),
            fraction: None,
            stratify_by: None,
            seed: 1,
        };
        let one = SampleRows
            .run(&ctx(&td.path().join("1")), dataset(td.path()), &args)
            .await
            .unwrap();
        let two = SampleRows
            .run(&ctx(&td.path().join("2")), dataset(td.path()), &args)
            .await
            .unwrap();
        assert_eq!(one.content_hash, two.content_hash);
        let rows = read_rows(&one.path).unwrap();
        assert_eq!(rows.len(), 20);
        let index = |r: &String| {
            serde_json::from_str::<serde_json::Value>(r).unwrap()["i"]
                .as_i64()
                .unwrap()
        };
        assert!(
            rows.windows(2).all(|w| index(&w[0]) < index(&w[1])),
            "ordered, no repeats"
        );
    }

    #[tokio::test]
    async fn bad_requests_are_refused() {
        let td = tempfile::tempdir().unwrap();
        for (rows, fraction, why) in [
            (Some(101), None, "rows must be in [1, 100]"),
            (Some(0), None, "rows must be in"),
            (None, Some(1.5), "fraction must be in (0, 1]"),
            (Some(5), Some(0.5), "exactly one of"),
        ] {
            let args = Args {
                rows,
                fraction,
                stratify_by: None,
                seed: 1,
            };
            let err = SampleRows
                .run(&ctx(td.path()), dataset(td.path()), &args)
                .await
                .unwrap_err();
            assert!(err.to_string().contains(why), "{why}: {err}");
        }
    }
}
