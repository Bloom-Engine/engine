//! The device of the library's GPU tests. Without one a test cannot run, and passing would prove
//! nothing: it says so on a "skip:" line, and with `BLOOM_GPU_TESTS_REQUIRED=1` it fails instead.
//! The vulkan-lavapipe job sets it (scripts/ci-check.sh), so a test that loses its device there
//! fails the job. The same treatment as the Vulkan test rig (`gpu/vulkan/testing.rs`).

/// `BLOOM_GPU_TESTS_REQUIRED=1`: a test without its device fails.
pub(crate) fn required() -> bool {
    std::env::var("BLOOM_GPU_TESTS_REQUIRED").as_deref() == Ok("1")
}

/// A test that cannot run for want of `what`: a "skip:" line, or a failure when required.
pub(crate) fn proved_nothing(what: &str) {
    if required() {
        panic!("{what}, and BLOOM_GPU_TESTS_REQUIRED=1");
    }
    eprintln!("skip: {what}; the test proved nothing");
}

/// What a device helper found: as it is, after `proved_nothing` when it is nothing.
pub(crate) fn found<T>(what: &str, value: Option<T>) -> Option<T> {
    if value.is_none() {
        proved_nothing(what);
    }
    value
}
