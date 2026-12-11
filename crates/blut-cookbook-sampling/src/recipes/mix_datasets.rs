//! Recipe — `mix_datasets`: one seeded mixture of several datasets.
//!
//!   mix_datasets
//!
//! The arguments are the stage's (see [`crate::stages::mix_datasets`]).

use blut::framework::error::RecipeError;
use blut::framework::plan::Plan;
use blut::recipes::recipe::{Recipe, RecipeCategory};

use crate::stages::MixDatasets;
use crate::stages::mix_datasets::Args;

#[derive(Default)]
pub struct MixDatasetsRecipe;

impl Recipe for MixDatasetsRecipe {
    type Backend = crate::NoTraining;
    const NAME: &'static str = "mix_datasets";
    const DESCRIPTION: &'static str =
        "Seeded mixture of several JSONL datasets by ratio or count, with a per-source report.";
    const CATEGORY: RecipeCategory = RecipeCategory::DataPrep;
    const OUTPUT_KIND: &'static str = "dataset.jsonl";
    type Args = Args;

    fn compile(&self, args: Args) -> Result<Plan<(), Self::Backend>, RecipeError> {
        let recipe_args = serde_json::to_value(&args)
            .map_err(|e| RecipeError::CompileFailed(format!("serialize args: {e}")))?;
        Ok(Plan::new(Self::NAME, recipe_args)
            .start(MixDatasets, args)
            .finish())
    }
}

blut::register_recipe!(MixDatasetsRecipe);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_to_one_stage() {
        let args: Args = serde_json::from_value(serde_json::json!({
            "sources": [{"id": "a", "path": "/data/a.jsonl", "rows": 10}],
            "seed": 1
        }))
        .unwrap();
        let plan = MixDatasetsRecipe.compile(args).unwrap().into_compiled();
        assert_eq!(plan.n_nodes(), 1);
    }

    #[test]
    fn unknown_fields_are_refused() {
        let err = serde_json::from_value::<Args>(serde_json::json!({
            "sources": [{"id": "a", "path": "/a", "rows": 1, "wieght": 2}],
            "seed": 1
        }))
        .unwrap_err();
        assert!(err.to_string().contains("wieght"), "{err}");
    }
}
