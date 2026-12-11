//! Stage — `group_split`.
//!
//! Splits a JSONL dataset into train and eval so that no group straddles the
//! two: two rows that share a value in ANY of the `keys` fields land on the
//! same side. With `keys: ["game", "position"]`, rows from one game stay
//! together, and so do rows from different games that reach the same
//! position, so an eval position never appears in train.
//!
//! Rows joined through shared values form connected components. The
//! components are shuffled from `seed` and dealt to eval until it holds its
//! target (`eval_rows`, or `eval_ratio` of the rows); a component too large
//! for the room left is passed over for a smaller one. Both sides keep the
//! input's row order. A key field missing from a row, or holding an object,
//! array or null, is refused.
//!
//! After the deal the stage audits the result: every key value is looked up
//! on both sides, and any value found on both fails the stage. Beside the
//! split it writes `split.json`: the keys, the seed, the target, the rows on
//! each side, and the number and largest size of the components. A largest
//! component near the whole dataset means a key joins almost everything (a
//! common opening position, say) and the split cannot reach its target.

use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};

use blut::artifacts::{DatasetJsonl, DatasetSplit};
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{Stage, StageContext};

use crate::rows::{key_of, read_rows, rng, write_dataset, write_report};

pub struct GroupSplit;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Args {
    /// Top-level fields whose shared values keep rows together; at least one.
    pub keys: Vec<String>,
    /// Fraction of rows for eval, in (0, 1). Exclusive with `eval_rows`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_ratio: Option<f64>,
    /// Rows for eval. Exclusive with `eval_ratio`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_rows: Option<u64>,
    pub seed: u64,
}

/// `split.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplitReport {
    pub keys: Vec<String>,
    pub seed: u64,
    pub target_eval_rows: u64,
    pub train_rows: u64,
    pub eval_rows: u64,
    pub components: u64,
    pub largest_component: u64,
}

#[async_trait]
impl Stage for GroupSplit {
    const NAME: &'static str = "group_split";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = DatasetJsonl;
    type Output = DatasetSplit;
    type Args = Args;

    async fn run(
        &self,
        ctx: &StageContext,
        input: DatasetJsonl,
        args: &Args,
    ) -> Result<DatasetSplit, StageError> {
        if args.keys.is_empty() || args.keys.iter().any(String::is_empty) {
            return Err(bad("name at least one key field, none empty"));
        }
        let rows = read_rows(&input.path)?;
        if rows.len() < 2 {
            return Err(bad(format!("need at least 2 rows, got {}", rows.len())));
        }
        let target = match (args.eval_ratio, args.eval_rows) {
            (Some(r), None) if r > 0.0 && r < 1.0 => {
                ((rows.len() as f64 * r).round() as u64).clamp(1, rows.len() as u64 - 1)
            }
            (Some(r), None) => return Err(bad(format!("eval_ratio must be in (0, 1), got {r}"))),
            (None, Some(n)) if n >= 1 && n < rows.len() as u64 => n,
            (None, Some(n)) => {
                return Err(bad(format!(
                    "eval_rows must be in [1, {}), got {n}",
                    rows.len()
                )));
            }
            _ => return Err(bad("give exactly one of eval_ratio / eval_rows")),
        };

        // Each row's key values, and the components they join rows into.
        let mut row_keys: Vec<Vec<String>> = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let mut keys = Vec::with_capacity(args.keys.len());
            for field in &args.keys {
                keys.push(format!("{field}\u{0}{}", key_of(row, field, i)?));
            }
            row_keys.push(keys);
        }
        let mut parent: Vec<usize> = (0..rows.len()).collect();
        let mut first_row: HashMap<&str, usize> = HashMap::new();
        for (i, keys) in row_keys.iter().enumerate() {
            for key in keys {
                match first_row.get(key.as_str()) {
                    Some(&j) => union(&mut parent, i, j),
                    None => {
                        first_row.insert(key, i);
                    }
                }
            }
        }
        let mut members: HashMap<usize, Vec<usize>> = HashMap::new();
        for i in 0..rows.len() {
            let root = find(&mut parent, i);
            members.entry(root).or_default().push(i);
        }
        // Order components by their first row before shuffling, so the deal
        // depends on the seed and the data only.
        let mut components: Vec<Vec<usize>> = members.into_values().collect();
        components.sort_by_key(|c| c[0]);
        let largest = components.iter().map(Vec::len).max().unwrap_or_default() as u64;
        components.shuffle(&mut rng(args.seed, Self::NAME));

        let mut in_eval = vec![false; rows.len()];
        let mut eval_n = 0u64;
        for component in &components {
            if eval_n == target {
                break;
            }
            if eval_n + component.len() as u64 <= target {
                for &i in component {
                    in_eval[i] = true;
                }
                eval_n += component.len() as u64;
            }
        }
        let train_n = rows.len() as u64 - eval_n;
        if eval_n == 0 || train_n == 0 {
            return Err(bad(format!(
                "cannot split {} rows into both sides: the largest of {} components \
                 holds {largest} rows (target eval {target})",
                rows.len(),
                components.len()
            )));
        }

        // Audit: no key value on both sides.
        let eval_keys: HashSet<&str> = row_keys
            .iter()
            .zip(&in_eval)
            .filter(|(_, e)| **e)
            .flat_map(|(k, _)| k.iter().map(String::as_str))
            .collect();
        if let Some(leak) = row_keys
            .iter()
            .zip(&in_eval)
            .filter(|(_, e)| !**e)
            .flat_map(|(k, _)| k.iter())
            .find(|k| eval_keys.contains(k.as_str()))
        {
            let (field, value) = leak.split_once('\u{0}').unwrap_or((leak, ""));
            return Err(bad(format!("leak: {field} {value} is on both sides")));
        }

        let pick = |eval: bool| {
            rows.iter()
                .zip(&in_eval)
                .filter(move |(_, e)| **e == eval)
                .map(|(r, _)| r.as_str())
        };
        let train = write_dataset(&ctx.stage_dir.join("train.jsonl"), pick(false))?;
        let eval = write_dataset(&ctx.stage_dir.join("eval.jsonl"), pick(true))?;
        write_report(
            &ctx.stage_dir.join("split.json"),
            &SplitReport {
                keys: args.keys.clone(),
                seed: args.seed,
                target_eval_rows: target,
                train_rows: train_n,
                eval_rows: eval_n,
                components: components.len() as u64,
                largest_component: largest,
            },
        )?;
        Ok(DatasetSplit { train, eval })
    }
}

fn bad(msg: impl Into<String>) -> StageError {
    StageError::BadInput(format!("group_split: {}", msg.into()))
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra != rb {
        parent[ra.max(rb)] = ra.min(rb);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut::framework::artifact::ContentHash;

    fn dataset(dir: &std::path::Path, rows: &[String]) -> DatasetJsonl {
        let p = dir.join("in.jsonl");
        std::fs::write(&p, rows.join("\n")).unwrap();
        DatasetJsonl {
            path: p,
            content_hash: ContentHash::of_bytes(b""),
            n_examples: rows.len() as i64,
        }
    }

    fn ctx(dir: &std::path::Path) -> StageContext {
        let stage = dir.join("stage");
        std::fs::create_dir_all(&stage).unwrap();
        StageContext::for_test(dir.to_path_buf(), stage)
    }

    fn values(path: &std::path::Path, field: &str) -> HashSet<String> {
        read_rows(path)
            .unwrap()
            .iter()
            .map(|r| serde_json::from_str::<serde_json::Value>(r).unwrap()[field].to_string())
            .collect()
    }

    /// 40 games of 5 rows; position `p{g}` is private to its game except that
    /// games 0-3 all pass through the shared position `common`.
    fn games() -> Vec<String> {
        let mut rows = Vec::new();
        for g in 0..40 {
            for m in 0..5 {
                let pos = if g < 4 && m == 0 {
                    "common".to_string()
                } else {
                    format!("p{g}-{m}")
                };
                rows.push(format!(r#"{{"game":{g},"position":"{pos}","m":{m}}}"#));
            }
        }
        rows
    }

    fn args(keys: &[&str]) -> Args {
        Args {
            keys: keys.iter().map(|k| k.to_string()).collect(),
            eval_ratio: Some(0.2),
            eval_rows: None,
            seed: 3,
        }
    }

    #[tokio::test]
    async fn no_game_or_position_lands_on_both_sides() {
        let td = tempfile::tempdir().unwrap();
        let split = GroupSplit
            .run(
                &ctx(td.path()),
                dataset(td.path(), &games()),
                &args(&["game", "position"]),
            )
            .await
            .unwrap();
        assert_eq!(split.train.n_examples + split.eval.n_examples, 200);
        assert_eq!(split.eval.n_examples, 40);
        for field in ["game", "position"] {
            let (t, e) = (
                values(&split.train.path, field),
                values(&split.eval.path, field),
            );
            assert!(t.is_disjoint(&e), "{field} leaked");
        }
        // Games 0-3 share a position, so they form one component of 20 rows.
        let report: SplitReport =
            serde_json::from_slice(&std::fs::read(td.path().join("stage/split.json")).unwrap())
                .unwrap();
        assert_eq!(report.largest_component, 20);
        assert_eq!(report.components, 37);
    }

    #[tokio::test]
    async fn the_seed_decides_the_split_and_the_rows_keep_their_order() {
        let td = tempfile::tempdir().unwrap();
        let input = dataset(td.path(), &games());
        let a = GroupSplit
            .run(&ctx(&td.path().join("a")), input.clone(), &args(&["game"]))
            .await
            .unwrap();
        let b = GroupSplit
            .run(&ctx(&td.path().join("b")), input.clone(), &args(&["game"]))
            .await
            .unwrap();
        assert_eq!(a.eval.content_hash, b.eval.content_hash);
        let mut other = args(&["game"]);
        other.seed = 4;
        let c = GroupSplit
            .run(&ctx(&td.path().join("c")), input, &other)
            .await
            .unwrap();
        assert_ne!(a.eval.content_hash, c.eval.content_hash);
        let order: Vec<i64> = read_rows(&a.train.path)
            .unwrap()
            .iter()
            .map(|r| {
                serde_json::from_str::<serde_json::Value>(r).unwrap()["game"]
                    .as_i64()
                    .unwrap()
            })
            .collect();
        assert!(order.windows(2).all(|w| w[0] <= w[1]), "input order kept");
    }

    #[tokio::test]
    async fn one_component_holding_everything_is_refused() {
        let td = tempfile::tempdir().unwrap();
        let rows: Vec<String> = (0..10)
            .map(|i| format!(r#"{{"family":"f","i":{i}}}"#))
            .collect();
        let err = GroupSplit
            .run(
                &ctx(td.path()),
                dataset(td.path(), &rows),
                &args(&["family"]),
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("largest of 1 components holds 10 rows"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn rows_without_the_key_and_bad_targets_are_refused() {
        let td = tempfile::tempdir().unwrap();
        let rows = vec![r#"{"game":1}"#.to_string(), r#"{"other":2}"#.to_string()];
        let err = GroupSplit
            .run(&ctx(td.path()), dataset(td.path(), &rows), &args(&["game"]))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("row 2 has no field 'game'"),
            "{err}"
        );

        let input = dataset(td.path(), &games());
        for (ratio, rows_n, why) in [
            (Some(1.0), None, "eval_ratio must be in (0, 1)"),
            (None, Some(200), "eval_rows must be in"),
            (Some(0.2), Some(5), "exactly one of"),
            (None, None, "exactly one of"),
        ] {
            let mut a = args(&["game"]);
            a.eval_ratio = ratio;
            a.eval_rows = rows_n;
            let err = GroupSplit
                .run(&ctx(td.path()), input.clone(), &a)
                .await
                .unwrap_err();
            assert!(err.to_string().contains(why), "{why}: {err}");
        }
    }
}
