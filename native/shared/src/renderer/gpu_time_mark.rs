//! GPU time for work that has no pass of its own to carry timestamps (acceleration-structure
//! builds). Under completion shares (`profiler.rs`) a pass is booked the GPU time from the end of
//! the pass that finished before it to its own end, so untimed work lands on whatever timed pass
//! ends next: the ray scene's skinned rebuild once showed as 20 ms of "local_light_shadows".
//! A timed, empty compute pass right after such work ends when the work has, and takes its time.

use crate::gpu;

impl super::Renderer {
    /// An empty compute pass timed under `label`, after work encoded without timestamps.
    pub(super) fn encode_gpu_time_mark(
        &self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
        label: &'static str,
    ) {
        let timestamp_writes = profiler.compute_pass_timestamp_writes(label);
        if timestamp_writes.is_none() {
            return;
        }
        drop(encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes,
        }));
    }
}
