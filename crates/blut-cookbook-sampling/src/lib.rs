//! **blut-cookbook-sampling** — decides which rows a training run sees.
//!
//! Three stages, each seeded and reproducible, each copying the rows it keeps
//! byte for byte and writing a JSON report of what it took from where:
//!
//! - [`MixDatasets`] (`mix_datasets`): a mixture of several datasets by
//!   ratio or count, with each source's sha256, rows and licence recorded;
//! - [`GroupSplit`] (`group_split`): train/eval with no group on both sides,
//!   audited;
//! - [`SampleRows`] (`sample_rows`): a sample by count or fraction, stratified
//!   by a field if asked.
//!
//! Two recipes run them: `mix_datasets` and `mix_and_split`. Domain cookbooks
//! register [`SamplingCookbook`] beside their own and use the stages in their
//! plans.

pub mod recipes;
mod rows;
pub mod stages;

pub use recipes::SAMPLING_RECIPES;
pub use stages::{GroupSplit, MixDatasets, SampleRows};

use std::sync::Arc;

use blut::framework::stage::{ErasedStageCtor, Stage, StageDyn};
use blut::framework::{Cookbook, Registry};
use blut::recipes::recipe::RecipeDef;

/// Executable erased stage constructors, keyed by `Stage::NAME`.
static SAMPLING_STAGES_ERASED: &[(&str, ErasedStageCtor)] = &[
    (<MixDatasets as Stage>::NAME, || {
        Arc::new(MixDatasets) as Arc<dyn StageDyn>
    }),
    (<GroupSplit as Stage>::NAME, || {
        Arc::new(GroupSplit) as Arc<dyn StageDyn>
    }),
    (<SampleRows as Stage>::NAME, || {
        Arc::new(SampleRows) as Arc<dyn StageDyn>
    }),
];

/// The backend the sampling recipes declare: they train nothing, and their
/// stages run under any backend.
pub struct NoTraining;

impl blut::backends::TrainingBackend for NoTraining {
    const ID: &'static str = "none";
    const DESCRIPTION: &'static str = "No training: data preparation only.";
}

/// The sampling cookbook.
pub struct SamplingCookbook;

impl Cookbook for SamplingCookbook {
    /// This build, folded into every stage cache key.
    fn identity(&self) -> Option<blut::framework::code_identity::BuildIdentity> {
        Some(blut::cookbook_identity!())
    }
    fn name(&self) -> &'static str {
        "sampling"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        SAMPLING_RECIPES
    }
    fn default_args(&self, _recipe: &str) -> Option<String> {
        None
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        SAMPLING_STAGES_ERASED
    }
}

/// A [`Registry`] holding the sampling cookbook alone.
pub fn registry() -> Registry {
    let mut r = Registry::new();
    r.register(Box::new(SamplingCookbook));
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cookbook_lists_its_recipes_and_stages() {
        let r = registry();
        assert!(r.find("mix_datasets").is_some());
        assert!(r.find("mix_and_split").is_some());
        assert_eq!(r.all().count(), 2);
        let names: Vec<&str> = SAMPLING_STAGES_ERASED.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, ["mix_datasets", "group_split", "sample_rows"]);
        for (name, ctor) in SAMPLING_STAGES_ERASED {
            assert_eq!(ctor().name(), *name);
        }
    }
}
