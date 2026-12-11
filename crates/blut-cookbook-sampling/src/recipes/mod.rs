//! Sampling recipes: the stages as runnable plans.

pub mod mix_and_split;
pub mod mix_datasets;

use blut::recipes::recipe::RecipeDef;

pub static SAMPLING_RECIPES: &[&RecipeDef] = &[&mix_datasets::DEF, &mix_and_split::DEF];
