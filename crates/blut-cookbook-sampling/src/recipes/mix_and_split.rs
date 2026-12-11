//! Recipe — `mix_and_split`: a seeded mixture, split so no group straddles
//! train and eval.
//!
//!   mix_datasets → group_split

use serde::{Deserialize, Serialize};

use blut::framework::error::RecipeError;
use blut::framework::plan::Plan;
use blut::recipes::recipe::{Recipe, RecipeCategory};

use crate::stages::{GroupSplit, MixDatasets, group_split, mix_datasets};

#[derive(Default)]
pub struct MixAndSplit;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Args {
    /// The mixture ([`crate::stages::mix_datasets`]).
    pub mix: mix_datasets::Args,
    /// The split ([`crate::stages::group_split`]).
    pub split: group_split::Args,
}

impl Recipe for MixAndSplit {
    type Backend = crate::NoTraining;
    const NAME: &'static str = "mix_and_split";
    const DESCRIPTION: &'static str = "Seeded mixture of several JSONL datasets, then a train/eval split that keeps groups whole.";
    const CATEGORY: RecipeCategory = RecipeCategory::DataPrep;
    const OUTPUT_KIND: &'static str = "dataset.split";
    type Args = Args;

    fn compile(&self, args: Args) -> Result<Plan<(), Self::Backend>, RecipeError> {
        let recipe_args = serde_json::to_value(&args)
            .map_err(|e| RecipeError::CompileFailed(format!("serialize args: {e}")))?;
        Ok(Plan::new(Self::NAME, recipe_args)
            .start(MixDatasets, args.mix)
            .then(GroupSplit, args.split)
            .finish())
    }
}

blut::register_recipe!(MixAndSplit);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_to_mix_then_split() {
        let args: Args = serde_json::from_value(serde_json::json!({
            "mix": {"sources": [{"id": "a", "path": "/data/a.jsonl", "weight": 1.0}], "seed": 1},
            "split": {"keys": ["game"], "eval_ratio": 0.1, "seed": 1}
        }))
        .unwrap();
        let plan = MixAndSplit.compile(args).unwrap().into_compiled();
        assert_eq!(plan.n_nodes(), 2);
        assert_eq!(plan.n_edges(), 1);
    }
}
