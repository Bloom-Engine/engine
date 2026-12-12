//! What names a backend's query sets and submissions (slice 4): timestamp writes, a compute
//! pass's descriptor, and what `poll` waits for. The three native backends each defined these
//! alike; here they are one definition over each backend's own `QuerySet` and `SubmissionIndex`.
//! Shapes and methods as wgpu-types 29 (under wgpu's MIT/Apache-2.0 licence).

use super::super::{Label, QuerySet, SubmissionIndex};
use std::time::Duration;

/// Where a render pass writes its timestamps.
#[derive(Clone, Debug)]
pub struct RenderPassTimestampWrites<'a> {
    pub query_set: &'a QuerySet,
    pub beginning_of_pass_write_index: Option<u32>,
    pub end_of_pass_write_index: Option<u32>,
}

/// Where a compute pass writes its timestamps.
#[derive(Clone, Debug)]
pub struct ComputePassTimestampWrites<'a> {
    pub query_set: &'a QuerySet,
    pub beginning_of_pass_write_index: Option<u32>,
    pub end_of_pass_write_index: Option<u32>,
}

/// What a compute pass begins with.
#[derive(Clone, Debug, Default)]
pub struct ComputePassDescriptor<'a> {
    pub label: Label<'a>,
    pub timestamp_writes: Option<ComputePassTimestampWrites<'a>>,
}

/// What `Device::poll` does: look once, or wait.
#[derive(Clone, Debug)]
pub enum PollType {
    /// Until the submission is done (all submitted work if `None`), or the timeout passes.
    Wait {
        submission_index: Option<SubmissionIndex>,
        timeout: Option<Duration>,
    },
    /// Look once, without waiting.
    Poll,
}

impl PollType {
    /// Wait for all submitted work, however long it takes.
    pub const fn wait_indefinitely() -> Self {
        Self::Wait {
            submission_index: None,
            timeout: None,
        }
    }

    pub fn is_wait(&self) -> bool {
        matches!(self, Self::Wait { .. })
    }
}
