//! A bone's keys as the animation player reads them: in floats, and blended in a straight line from
//! one key to the next (models_anim_sample.rs). The file's other two ways between keys are turned
//! into such keys here, so the player, the cooked format and their tests stay as they are.

use gltf::accessor::{DataType, Dimensions};
use gltf::animation::util::ReadOutputs;
use gltf::animation::{Channel, Interpolation, Property};

/// Straight pieces a second for the curve between two CUBICSPLINE keys, and at most between two.
const PIECES_A_SECOND: f32 = 60.0;
const MOST_PIECES: f32 = 600.0;

/// Whether a bone's channel has a form the loader reads: floats, or integers for a rotation.
pub(super) fn readable(channel: &Channel<'_>) -> bool {
    let output = channel.sampler().output();
    let floats = output.data_type() == DataType::F32;
    match channel.target().property() {
        Property::Rotation => {
            output.dimensions() == Dimensions::Vec4
                && (floats || output.data_type() != DataType::U32)
        }
        Property::Translation | Property::Scale => {
            output.dimensions() == Dimensions::Vec3 && floats
        }
        Property::MorphTargetWeights => true,
    }
}

/// A rotation channel's numbers that are stored as integers, as floats in -1..1.
pub(super) fn integer_rotations<'a, 's, F>(channel: &Channel<'a>, buffers: F) -> Vec<f32>
where
    F: Clone + Fn(gltf::Buffer<'a>) -> Option<&'s [u8]>,
{
    match channel.reader(buffers).read_outputs() {
        Some(ReadOutputs::Rotations(rotations)) => rotations.into_f32().flatten().collect(),
        _ => Vec::new(),
    }
}

/// `values`: the channel's numbers, `N` to a value. `rotation`: the values are unit quaternions.
pub(super) fn straight<const N: usize>(
    times: Vec<f32>,
    values: &[f32],
    interpolation: Interpolation,
    rotation: bool,
) -> (Vec<f32>, Vec<[f32; N]>) {
    let values: Vec<[f32; N]> = values
        .chunks_exact(N)
        .map(|value| std::array::from_fn(|i| value[i]))
        .collect();
    match interpolation {
        Interpolation::Linear => (times, values),
        Interpolation::Step => steps(&times, &values),
        Interpolation::CubicSpline => curve(&times, &values, rotation),
    }
}

/// Each value held until the next key: it is written once more at that key's time, just before it.
fn steps<const N: usize>(times: &[f32], values: &[[f32; N]]) -> (Vec<f32>, Vec<[f32; N]>) {
    let mut out = (Vec::new(), Vec::new());
    for (i, (&time, &value)) in times.iter().zip(values).enumerate() {
        if i > 0 {
            out.0.push(time);
            out.1.push(values[i - 1]);
        }
        out.0.push(time);
        out.1.push(value);
    }
    out
}

/// A CUBICSPLINE channel has three values a key: the slope before it, its value, the slope after it.
fn curve<const N: usize>(
    times: &[f32],
    values: &[[f32; N]],
    rotation: bool,
) -> (Vec<f32>, Vec<[f32; N]>) {
    let unit = |value: [f32; N]| {
        let length = value.iter().map(|x| x * x).sum::<f32>().sqrt();
        if rotation && length > 0.0 {
            value.map(|x| x / length)
        } else {
            value
        }
    };
    let keys: Vec<(f32, &[[f32; N]])> = times.iter().copied().zip(values.chunks_exact(3)).collect();
    let mut out = (Vec::new(), Vec::new());
    for pair in keys.windows(2) {
        let ((start, from), (end, to)) = (pair[0], pair[1]);
        let (a, b, span) = (from[1], to[1], end - start);
        let (leave, arrive) = (from[2].map(|x| x * span), to[0].map(|x| x * span));
        out.0.push(start);
        out.1.push(unit(a));
        // (both slopes along the straight line between the keys: the line is the curve)
        let is_straight = (0..N).all(|i| {
            let line = b[i] - a[i];
            (leave[i] - line).abs() < 1e-6 && (arrive[i] - line).abs() < 1e-6
        });
        if is_straight || span <= 0.0 {
            continue;
        }
        let pieces = (span * PIECES_A_SECOND).ceil().clamp(2.0, MOST_PIECES) as u32;
        for piece in 1..pieces {
            let t = piece as f32 / pieces as f32;
            let (t2, t3) = (t * t, t * t * t);
            out.0.push(start + span * t);
            out.1.push(unit(std::array::from_fn(|i| {
                (2.0 * t3 - 3.0 * t2 + 1.0) * a[i]
                    + (t3 - 2.0 * t2 + t) * leave[i]
                    + (3.0 * t2 - 2.0 * t3) * b[i]
                    + (t3 - t2) * arrive[i]
            })));
        }
    }
    if let Some((time, key)) = keys.last() {
        out.0.push(*time);
        out.1.push(unit(key[1]));
    }
    out
}
