//! Instance files (`BINS`): the one parser, for the world streamer's tiles and for
//! `loadInstanceBuffer`, which makes an ordinary instance buffer of a file.

use crate::renderer::Renderer;

const MAGIC: &[u8] = b"BINS";
const VERSION: u32 = 1;
/// Bytes before the instances, and of one instance (nine floats).
const HEADER: usize = 12;
const INSTANCE: usize = 36;
/// Bytes of one instance on the GPU.
const RECORD: u64 = 48;

/// An instance file: `BINS`, a version (1), a count, then nine floats an instance (position,
/// rotation about Y, scale, tint rgba: the layout of `createInstanceBuffer`), little-endian.
/// Returns the floats, or why there are none. A count over `most` or past the end of the file is
/// refused before anything is made room for, and so is a file with a number that is not finite:
/// such an instance has no place, and its cell no box.
pub(crate) fn read_instances(bytes: &[u8], most: u32) -> Result<Vec<f32>, String> {
    let word = |at: usize| {
        let four = bytes.get(at..at + 4)?;
        Some(u32::from_le_bytes([four[0], four[1], four[2], four[3]]))
    };
    let (Some(version), Some(count)) = (word(4), word(8)) else {
        return Err(format!(
            "{} bytes, shorter than an instance file's header of {HEADER}",
            bytes.len()
        ));
    };
    if !bytes.starts_with(MAGIC) {
        return Err("not an instance file (it does not start with BINS)".to_owned());
    }
    if version != VERSION {
        return Err(format!("version {version}; this engine reads {VERSION}"));
    }
    let data = &bytes[HEADER..];
    // (in 64 bits: on the web a count can overflow 32)
    if u64::from(count) * INSTANCE as u64 > data.len() as u64 {
        return Err(format!(
            "cut short: {count} instances named, room for {}",
            data.len() / INSTANCE
        ));
    }
    if count > most {
        return Err(format!(
            "{count} instances, more than the {most} this device has a buffer for"
        ));
    }
    let floats: Vec<f32> = data[..count as usize * INSTANCE]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if let Some(at) = floats.iter().position(|v| !v.is_finite()) {
        return Err(format!(
            "instance {} (the first is 0) has {} as number {} of its 9",
            at / 9,
            floats[at],
            at % 9 + 1
        ));
    }
    Ok(floats)
}

impl Renderer {
    /// Make an instance buffer of an instance file's `bytes` ([`read_instances`]), as
    /// `create_instance_buffer_lod` makes one of floats: `lod` is the thinning (start, end,
    /// minimum fraction, band, minimum density; a fraction of 1 or more: none). 0, and a line in
    /// the log that names the file, when it cannot be read or holds nothing.
    pub fn load_instance_buffer(&mut self, name: &str, bytes: &[u8], lod: [f32; 5]) -> u32 {
        let limits = self.device.limits();
        // (the GPU's culling reads an instance buffer whole, as a storage buffer)
        let room = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let most = u32::try_from(room / RECORD).unwrap_or(u32::MAX);
        let raw = match read_instances(bytes, most) {
            Ok(raw) if raw.is_empty() => Err("it holds no instances".to_owned()),
            other => other,
        };
        match raw {
            Ok(raw) => {
                let count = (raw.len() / 9) as u32;
                self.create_instance_buffer_lod(&raw, count, lod)
            }
            Err(why) => {
                crate::ffi::log_error(&format!("bloom: instance file {name}: {why}"));
                0
            }
        }
    }

    /// How many instances buffer `handle` holds (0: no such buffer).
    pub fn instance_buffer_count(&self, handle: u32) -> u32 {
        self.material_system
            .instance_buffers
            .get((handle as usize).wrapping_sub(1))
            .and_then(|slot| slot.as_ref())
            .map_or(0, |buffer| buffer.count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(version: u32, count: u32, floats: usize) -> Vec<u8> {
        let mut bytes = b"BINS".to_vec();
        bytes.extend(version.to_le_bytes());
        bytes.extend(count.to_le_bytes());
        for v in 0..floats {
            bytes.extend((v as f32 * 0.5).to_le_bytes());
        }
        bytes
    }

    #[test]
    fn an_instance_file_is_read_whole_or_not_at_all() {
        let bytes = file(1, 2, 18);
        let floats = read_instances(&bytes, u32::MAX).unwrap();
        assert_eq!(floats.len(), 18);
        assert_eq!(floats[17], 8.5);
        // what follows the instances is not read
        let mut longer = bytes.clone();
        longer.extend([1, 2, 3]);
        assert_eq!(read_instances(&longer, u32::MAX).unwrap(), floats);
        assert!(read_instances(&file(1, 0, 0), u32::MAX).unwrap().is_empty());
    }

    #[test]
    fn a_file_that_cannot_be_read_says_why() {
        let bytes = file(1, 2, 18);
        let why = |bytes: &[u8], most| read_instances(bytes, most).unwrap_err();
        assert!(why(&bytes[..bytes.len() - 1], u32::MAX).contains("cut short: 2 instances"));
        assert!(why(&file(2, 2, 18), u32::MAX).contains("version 2"));
        for short in [&b""[..], b"BIN", &bytes[..11]] {
            assert!(why(short, u32::MAX).contains("shorter than"));
        }
        let mut other = bytes.clone();
        other[0] = b'G';
        assert!(why(&other, u32::MAX).contains("BINS"));
        // a count no file of this size, and no device, has room for
        assert!(why(&file(1, u32::MAX, 18), u32::MAX).contains("room for 2"));
        assert!(why(&bytes, 1).contains("more than the 1"));
        assert!(read_instances(&bytes, 2).is_ok());
        // a number that is none, wherever it stands
        for (at, bad) in [(0, f32::NAN), (11, f32::INFINITY), (17, f32::NEG_INFINITY)] {
            let mut other = bytes.clone();
            other[HEADER + at * 4..][..4].copy_from_slice(&bad.to_le_bytes());
            let named = format!("instance {} ", at / 9);
            assert!(why(&other, u32::MAX).contains(&named), "{bad} at {at}");
        }
    }
}
