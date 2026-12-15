//! PNG of 8-bit RGBA, written with stored (uncompressed) deflate blocks, and read back only in that
//! form: bgpu's golden pictures need no image crate. A 64 x 64 picture is about 16 KB, and any
//! viewer opens it.

/// The PNG bytes of `rgba`, `width` x `height`, 8 bits a channel, rows top to bottom.
pub fn encode(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(
        rgba.len(),
        (width * height * 4) as usize,
        "RGBA of the size"
    );
    // Each row: filter type 0 (none), then its bytes.
    let row = (width * 4) as usize;
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for line in rgba.chunks_exact(row) {
        raw.push(0);
        raw.extend_from_slice(line);
    }
    // zlib: header, stored blocks of at most 65535 bytes, Adler-32.
    let mut zlib = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (at, block) in blocks.iter().enumerate() {
        zlib.push(u8::from(at + 1 == blocks.len()));
        let len = block.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    // Bit depth 8, colour type 6 (RGBA), deflate, adaptive filtering, no interlace.
    header.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &header);
    chunk(&mut png, b"IDAT", &zlib);
    chunk(&mut png, b"IEND", &[]);
    png
}

/// (width, height, RGBA) of a PNG `encode` wrote. Anything else (compressed data, another colour
/// type, a filter but none) is an error naming what.
pub fn decode(png: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if png.get(..8) != Some(b"\x89PNG\r\n\x1a\n".as_slice()) {
        return Err("not a PNG".into());
    }
    let (mut at, mut size, mut zlib) = (8, None, Vec::new());
    while at + 12 <= png.len() {
        let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
        let kind = &png[at + 4..at + 8];
        let data = png.get(at + 8..at + 8 + len).ok_or("a chunk cut short")?;
        let crc = png
            .get(at + 8 + len..at + 12 + len)
            .ok_or("a CRC cut short")?;
        if crc32(&png[at + 4..at + 8 + len]).to_be_bytes() != crc {
            return Err(format!("chunk {}: CRC", String::from_utf8_lossy(kind)));
        }
        match kind {
            b"IHDR" => {
                if data.get(8..13) != Some([8, 6, 0, 0, 0].as_slice()) {
                    return Err("not 8-bit RGBA without interlace".into());
                }
                let width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                let height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                size = Some((width, height));
            }
            b"IDAT" => zlib.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + len;
    }
    let (width, height) = size.ok_or("no IHDR")?;
    let raw = inflate_stored(&zlib)?;
    let row = (width * 4) as usize;
    if raw.len() != (row + 1) * height as usize {
        return Err(format!(
            "{} bytes of rows for {width} x {height}",
            raw.len()
        ));
    }
    let mut rgba = Vec::with_capacity(row * height as usize);
    for line in raw.chunks_exact(row + 1) {
        if line[0] != 0 {
            return Err(format!("row filter {} (only 0 is read)", line[0]));
        }
        rgba.extend_from_slice(&line[1..]);
    }
    Ok((width, height, rgba))
}

/// The bytes of a zlib stream of stored blocks.
fn inflate_stored(zlib: &[u8]) -> Result<Vec<u8>, String> {
    if zlib.len() < 6 || zlib[0] & 0x0f != 8 {
        return Err("not a zlib stream".into());
    }
    let (mut at, mut out) = (2, Vec::new());
    loop {
        let head = *zlib.get(at).ok_or("a block cut short")?;
        if head & 0b110 != 0 {
            return Err("a compressed block (only stored blocks are read)".into());
        }
        let len = zlib.get(at + 1..at + 3).ok_or("a block cut short")?;
        let len = u16::from_le_bytes([len[0], len[1]]) as usize;
        let data = zlib.get(at + 5..at + 5 + len).ok_or("a block cut short")?;
        out.extend_from_slice(data);
        at += 5 + len;
        if head & 1 == 1 {
            break;
        }
    }
    let sum = zlib.get(at..at + 4).ok_or("no Adler-32")?;
    if adler32(&out).to_be_bytes() != sum {
        return Err("Adler-32".into());
    }
    Ok(out)
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend_from_slice(kind);
    png.extend_from_slice(data);
    let crc = crc32(&png[start..]);
    png.extend_from_slice(&crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in bytes {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}
