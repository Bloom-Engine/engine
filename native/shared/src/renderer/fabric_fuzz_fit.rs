//! The fuzz lobe every fabric has unless it brings its own: three numbers per view angle
//! (fabric_layer.wgsl, fabric_sheen_lobe) for ten roughnesses, 0.1 to 1.0.
//!
//! THIRD-PARTY DATA, Apache License 2.0. `FITS` is derived from `ltc_table_sheen_volume` of
//! "Practical Multiple-Scattering Sheen Using Linearly Transformed Cosines" by Tizian Zeltner,
//! Brent Burley and Matt Jen-Yuan Chiang (https://github.com/tizian/ltc-sheen, commit
//! 92624114a8ffc433389256f79a10332e54ba17f6). MODIFIED: the 32 by 32 table is sampled between its
//! entries at ten roughnesses and eight view cosines and rounded to five decimals, and an entry
//! that reflects under 0.0001 is set to a cosine lobe that reflects nothing. The notice a game
//! must ship with it: THIRD_PARTY_NOTICES.md; the licence: licenses/ltc-sheen/LICENSE.

/// Per roughness 0.1, 0.2 .. 1.0, per view angle at 1 - n.v = 0, 1/7 .. 1: how wide the lobe
/// is, how far it is thrown forward, how much is reflected in all.
#[rustfmt::skip]
const FITS: [[[f32; 3]; 8]; 10] = [
    [
        [1.00000, 0.00000, 0.00000],
        [1.00000, 0.00000, 0.00000],
        [1.00000, 0.00000, 0.00000],
        [1.00000, 0.00000, 0.00000],
        [1.00000, 0.00000, 0.00000],
        [0.07803, -0.01578, 0.00026],
        [0.04817, -0.00401, 0.01058],
        [0.03187, -0.05485, 0.56140],
    ],
    [
        [1.00000, 0.00000, 0.00000],
        [0.30066, -0.03962, 0.00014],
        [0.24484, -0.03968, 0.00032],
        [0.20492, -0.03443, 0.00089],
        [0.17613, -0.02169, 0.00380],
        [0.15033, -0.01132, 0.02524],
        [0.12707, -0.01092, 0.18678],
        [0.06258, -0.18115, 0.68908],
    ],
    [
        [0.42391, 0.00024, 0.00080],
        [0.36465, -0.04443, 0.00172],
        [0.32674, -0.03882, 0.00421],
        [0.30019, -0.02982, 0.01212],
        [0.27901, -0.02213, 0.03890],
        [0.25550, -0.01964, 0.12582],
        [0.20843, -0.03763, 0.34243],
        [0.10070, -0.17484, 0.69855],
    ],
    [
        [0.49314, -0.00002, 0.00489],
        [0.44854, -0.03871, 0.01040],
        [0.41787, -0.03763, 0.02300],
        [0.39411, -0.03395, 0.05181],
        [0.37081, -0.03322, 0.11471],
        [0.33959, -0.04101, 0.23748],
        [0.27598, -0.09832, 0.43564],
        [0.15518, -0.17893, 0.69604],
    ],
    [
        [0.56776, 0.00008, 0.01864],
        [0.53442, -0.03722, 0.03563],
        [0.50846, -0.04159, 0.06525],
        [0.48493, -0.04534, 0.11678],
        [0.45904, -0.05403, 0.20118],
        [0.42149, -0.08254, 0.32911],
        [0.35252, -0.13269, 0.49626],
        [0.22885, -0.17183, 0.69388],
    ],
    [
        [0.64636, 0.00004, 0.05043],
        [0.62380, -0.03779, 0.08200],
        [0.60312, -0.04899, 0.12697],
        [0.58064, -0.06337, 0.19251],
        [0.55296, -0.08157, 0.28263],
        [0.51128, -0.10672, 0.40192],
        [0.44151, -0.14077, 0.54103],
        [0.31317, -0.16003, 0.69573],
    ],
    [
        [0.72233, 0.00005, 0.10413],
        [0.70744, -0.04163, 0.14604],
        [0.69001, -0.05810, 0.19945],
        [0.66909, -0.07257, 0.26893],
        [0.64251, -0.08804, 0.35676],
        [0.60495, -0.10631, 0.46323],
        [0.54197, -0.12971, 0.57844],
        [0.41262, -0.13999, 0.70174],
    ],
    [
        [0.78619, 0.00006, 0.17589],
        [0.77519, -0.03728, 0.22052],
        [0.76251, -0.05210, 0.27551],
        [0.74754, -0.06398, 0.34256],
        [0.72832, -0.07520, 0.42291],
        [0.69901, -0.08728, 0.51510],
        [0.64496, -0.10098, 0.61288],
        [0.52528, -0.10745, 0.71378],
    ],
    [
        [0.83779, -0.00001, 0.25771],
        [0.83095, -0.02369, 0.30017],
        [0.82440, -0.03319, 0.34935],
        [0.81472, -0.04005, 0.40928],
        [0.80077, -0.04563, 0.48085],
        [0.77859, -0.05092, 0.56131],
        [0.73508, -0.05639, 0.64508],
        [0.63449, -0.05927, 0.73053],
    ],
    [
        [0.87958, 0.00003, 0.34187],
        [0.87655, 0.00005, 0.37697],
        [0.87297, 0.00002, 0.41860],
        [0.86616, -0.00003, 0.46987],
        [0.85683, -0.00001, 0.53036],
        [0.83979, -0.00003, 0.60091],
        [0.80465, -0.00002, 0.67576],
        [0.72363, 0.00000, 0.74973],
    ],
];

/// The lobe at `roughness`, between its two neighbours.
pub fn fuzz_fit(roughness: f32) -> [[f32; 3]; 8] {
    let at = (roughness.clamp(0.1, 1.0) - 0.1) * 10.0;
    let below = (at as usize).min(FITS.len() - 2);
    let t = at - below as f32;
    let mut fit = [[0.0; 3]; 8];
    for (i, entry) in fit.iter_mut().enumerate() {
        for (k, value) in entry.iter_mut().enumerate() {
            *value = FITS[below][i][k] + (FITS[below + 1][i][k] - FITS[below][i][k]) * t;
        }
    }
    fit
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Between two entries the lobe lies between them, outside the table it is the end's, and
    /// it never reflects more than it receives.
    #[test]
    fn the_default_lobe_is_read_between_its_entries() {
        let mid = fuzz_fit(0.55);
        for (i, value) in mid.iter().enumerate() {
            let (below, above) = (fuzz_fit(0.5)[i], fuzz_fit(0.6)[i]);
            assert!((value[2] - (below[2] + above[2]) / 2.0).abs() < 1e-4);
        }
        assert_eq!(fuzz_fit(0.0), fuzz_fit(0.1));
        assert_eq!(fuzz_fit(2.0), fuzz_fit(1.0));
        for entry in FITS.iter().flatten() {
            assert!(
                entry[0] > 0.0 && (0.0..=1.0).contains(&entry[2]),
                "{entry:?}"
            );
        }
    }
}
