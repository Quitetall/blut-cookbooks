//! `Compatible<B>` impls: the sampling stages train nothing, so they run
//! under any backend.

use blut::backends::TrainingBackend;
use blut::framework::compat::Compatible;

use super::{GroupSplit, MixDatasets, SampleRows};

impl<B: TrainingBackend> Compatible<B> for MixDatasets {}
impl<B: TrainingBackend> Compatible<B> for GroupSplit {}
impl<B: TrainingBackend> Compatible<B> for SampleRows {}
