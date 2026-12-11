//! The sampling stages. Each reads JSONL rows, copies the ones it keeps byte
//! for byte, and writes a JSON report of what it took from where beside its
//! output.

mod compat_impls;
pub mod group_split;
pub mod mix_datasets;
pub mod sample_rows;

pub use group_split::GroupSplit;
pub use mix_datasets::MixDatasets;
pub use sample_rows::SampleRows;
