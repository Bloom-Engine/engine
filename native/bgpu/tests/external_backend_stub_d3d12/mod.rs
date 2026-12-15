//! The stub external backend over the Direct3D 12 base: as `external_backend_stub`, whose comment
//! says what a stub proves, with `--features external-backend,d3d12-backend`. CI builds it on
//! Windows (scripts/ci-check.sh, shared-tests-backend), so the seam's Direct3D 12 side compiles.

pub mod native {
    // `external::native` in `gpu`: two levels up is `gpu`, where the base is.
    pub use super::super::d3d12::native::*;
}
