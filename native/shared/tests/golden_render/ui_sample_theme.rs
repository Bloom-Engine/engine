//! Last Light control styles shared by the capture and CPU contrast tests.
pub const GOLD: f64 = 0xffd18aff_u32 as f64;
pub const BUTTON: &[(u8, f64)] = &[(2, 52.), (16, 18.), (19, GOLD)];
pub const PRIMARY: &[(u8, f64)] = &[(2, 52.), (16, 18.), (18, GOLD), (17, 0x14223aff_u32 as f64)];
pub const MODAL_ACTION: &[(u8, f64)] =
    &[(2, 52.), (16, 22.), (18, GOLD), (17, 0x000000ff_u32 as f64)];
