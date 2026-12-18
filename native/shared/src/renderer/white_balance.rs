//! Bradford adaptation from the light on a grey card to linear sRGB's D65.

use super::Renderer;

type Matrix = [[f64; 3]; 3];
const XYZ_FROM_RGB: Matrix = [
    [0.41239080, 0.35758434, 0.18048079],
    [0.21263901, 0.71516868, 0.07219232],
    [0.01933082, 0.11919478, 0.95053215],
];
const RGB_FROM_XYZ: Matrix = [
    [3.24096994, -1.53738318, -0.49861076],
    [-0.96924364, 1.87596750, 0.04155506],
    [0.05563008, -0.20397696, 1.05697151],
];
const BRADFORD: Matrix = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];
const BRADFORD_INV: Matrix = [
    [0.98699291, -0.14705426, 0.15996265],
    [0.43230527, 0.51836027, 0.04929123],
    [-0.00852866, 0.04004282, 0.96848670],
];

// The fourth component pads each uniform row. The first row's w enables the shader.
pub(super) const OFF: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

fn transform(m: Matrix, v: [f64; 3]) -> [f64; 3] {
    m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2])
}

fn planckian_xy(t: f64) -> [f64; 2] {
    // Krystek's CIE 1960 uv fit reaches down to candlelight.
    let u = (0.860117757 + t * (1.54118254e-4 + t * 1.28641212e-7))
        / (1.0 + t * (8.42420235e-4 + t * 7.08145163e-7));
    let v = (0.317398726 + t * (4.22806245e-5 + t * 4.20481691e-8))
        / (1.0 + t * (-2.89741816e-5 + t * 1.61456053e-7));
    let d = 2.0 * u - 8.0 * v + 4.0;
    let warm = [3.0 * u / d, 2.0 * v / d];
    if t <= 4000.0 {
        return warm;
    }

    // Kim et al.'s upper cubic stays accurate to 25000 K. Join the fits
    // over their overlap so an animated setting crosses 4000 K smoothly.
    let r = 1000.0 / t;
    let x = ((-3.0258469 * r + 2.1070379) * r + 0.2226347) * r + 0.240390;
    let y = ((3.081758 * x - 5.8733867) * x + 3.75112997) * x - 0.37001483;
    let blend = ((t - 4000.0) / 1000.0).min(1.0);
    std::array::from_fn(|i| warm[i] + blend * ([x, y][i] - warm[i]))
}

fn source_white(kelvin: f64) -> [f64; 3] {
    let [x, y] = planckian_xy(kelvin);
    [x / y, 1.0, (1.0 - x - y) / y]
}

fn adaptation(kelvin: f32, strength: f32) -> [[f32; 4]; 3] {
    if !kelvin.is_finite() || !strength.is_finite() || kelvin <= 0.0 || strength <= 0.0 {
        return OFF;
    }
    // D65 is daylight, slightly off the blackbody locus at its nominal temperature.
    if kelvin == 6504.0 {
        return OFF;
    }

    // Both whites have Y = 1, so a neutral reflector keeps its scene luminance.
    let src = transform(BRADFORD, source_white(kelvin.clamp(1000.0, 25000.0) as f64));
    let dst = transform(BRADFORD, transform(XYZ_FROM_RGB, [1.0; 3]));
    let strength = strength.min(1.0) as f64;
    let mut rows = OFF;
    for col in 0..3 {
        let cone = transform(BRADFORD, XYZ_FROM_RGB.map(|row| row[col]));
        let adapted = std::array::from_fn(|i| cone[i] * dst[i] / src[i]);
        let rgb = transform(RGB_FROM_XYZ, transform(BRADFORD_INV, adapted));
        for row in 0..3 {
            let identity = OFF[row][col] as f64;
            rows[row][col] = (identity + strength * (rgb[row] - identity)) as f32;
        }
    }
    rows[0][3] = 1.0;
    rows
}

impl Renderer {
    /// Neutralise the light at this colour temperature. Zero strength disables it.
    pub fn set_white_balance(&mut self, kelvin: f32, strength: f32) {
        self.white_balance = adaptation(kelvin, strength);
    }
}

#[cfg(test)]
#[path = "white_balance_tests.rs"]
mod tests;
