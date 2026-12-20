use super::*;

fn fast() -> (image_dds::Quality, ctt_astcenc::Preset) {
    (image_dds::Quality::Fast, ctt_astcenc::Preset::Fast)
}

/// A lit window: a smooth glow from 0.05 to about 40 across, tinted, with a dark frame. Every
/// value a lightmap or a window interior holds, in one layer.
fn window(size: u32, tint: [f32; 3]) -> Rgba32FImage {
    Rgba32FImage::from_fn(size, size, |x, y| {
        let t = x as f32 / (size - 1) as f32;
        let glow = 0.05 * 800f32.powf(t);
        let row = 0.6 + 0.4 * (y as f32 / size as f32);
        let frame = if x % 16 == 0 || y % 16 == 0 {
            0.02
        } else {
            1.0
        };
        let [r, g, b] = tint.map(|c| c * glow * row * frame);
        image::Rgba([r, g, b, 1.0])
    })
}

/// Every format comes back from its file within its bound: half floats to their 11 bits, the two
/// block formats to a few percent on average (at `fast`, measured on an M1 Max: ASTC HDR 1.1%,
/// BC6H 3.5%), and every level to its source's mean within 10%, a level of one block included.
#[test]
fn each_format_round_trips_within_its_bound() {
    let layers = [window(32, [1.0, 0.8, 0.5]), window(32, [0.4, 0.7, 1.0])];
    // (format, mean, worst hundredth) of the relative error.
    for (format, mean_bound, worst_bound) in [
        (RGBA16F, 0.001, 0.001),
        // The worst hundredth is where a dark frame and the glow share a block.
        (BC6H, 0.05, 0.3),
        (ASTC_HDR, 0.03, 0.1),
    ] {
        let cooked = cook(&layers, format, fast()).unwrap();
        let file = cooked.array.to_ktx2().expect("serialises");
        let array = CompressedArray::from_ktx2(&file).expect("parses");
        assert_eq!(array.format, format);
        assert_eq!((array.width, array.height, array.layers), (32, 32, 2));
        assert_eq!(array.levels.len(), 6, "32 down to 1");
        assert!(!array.srgb);
        for (index, layer) in layers.iter().enumerate() {
            let source = &mips(layer)[0].0;
            let decoded = decode(array.layer(0, index as u32).unwrap(), 32, 32, format).unwrap();
            let (mean, worst, most) = error(source, &decoded);
            println!(
                "{format:?}, layer {index}: {:.3}% on average, {:.2}% worst hundredth, {:.1}% at most",
                mean * 100.0,
                worst * 100.0,
                most * 100.0
            );
            assert!(mean < mean_bound, "{format:?}: mean {mean}");
            assert!(worst < worst_bound, "{format:?}: worst hundredth {worst}");
            // The glow keeps its values past 1.
            let brightest = decoded
                .chunks_exact(4)
                .flat_map(|t| t[..3].to_vec())
                .fold(0.0, f32::max);
            assert!(brightest > 20.0, "{format:?}: {brightest}");
            assert!(decoded.chunks_exact(4).all(|t| (t[3] - 1.0).abs() < 1e-3));
        }
        assert!(
            cooked.errors[0].contains("on average"),
            "{:?}",
            cooked.errors
        );
        // Every level decodes to about the mean of the source's level.
        for level in 1..array.levels.len() {
            let side = 32 >> level;
            let decoded = decode(array.layer(level, 1).unwrap(), side, side, format).unwrap();
            let source = &mips(&layers[1])[level].0;
            let mean = |t: &[f32]| t.chunks_exact(4).map(|t| t[2]).sum::<f32>() / t.len() as f32;
            let off = (mean(&decoded) - mean(source)).abs() / mean(source);
            assert!(off < 0.1, "{format:?}, level {level}: {off}");
        }
    }
}

#[test]
fn mips_are_averaged_in_linear_light_and_clamped_to_what_a_half_holds() {
    let layer = Rgba32FImage::from_fn(4, 2, |x, _| match x {
        0 => image::Rgba([10.0, -3.0, f32::NAN, 0.25]),
        1 => image::Rgba([0.0, 1.0, 1e9, 0.5]),
        _ => image::Rgba([2.0, 2.0, 2.0, 1.0]),
    });
    let levels = mips(&layer);
    assert_eq!(levels.len(), 3);
    let top = &levels[0].0;
    // Below 0 and NaN are 0, past the largest half is the largest half, alpha is 1.
    assert_eq!(&top[..8], &[10.0, 0.0, 0.0, 1.0, 0.0, 1.0, HALF_MAX, 1.0]);
    // The 2x2 average of 10 and 0 above 10 and 0, in linear values: 5, not a mean of encodings.
    let half = &levels[1].0;
    assert_eq!(levels[1].1, (2, 1));
    assert_eq!(&half[..4], &[5.0, 0.5, HALF_MAX / 2.0, 1.0]);
    assert_eq!(&half[4..], &[2.0, 2.0, 2.0, 1.0]);
}

#[test]
fn what_is_no_hdr_array_is_refused() {
    let grey = |w, h| Rgba32FImage::from_pixel(w, h, image::Rgba([2.0, 2.0, 2.0, 1.0]));
    let refused = |layers: &[Rgba32FImage]| cook(layers, BC6H, fast()).err().expect("refused");
    assert!(refused(&[]).contains("needs a layer"));
    assert!(refused(&[grey(8, 8), grey(8, 4)]).contains("layer 1 is 8x4"));
    assert!(refused(&[grey(6, 8)]).contains("multiples of 4"));
    let many = vec![grey(4, 4); MAX_TEXTURE_ARRAY_LAYERS as usize + 1];
    assert!(refused(&many).contains("at most"));
    assert!(encode(&[0.0; 64], 4, 4, BlockFormat::Bc7, fast()).is_err());
}

/// OpenEXR and Radiance HDR keep values past 1; an 8-bit PNG is sRGB colour made linear. The
/// command writes one file per family, with the endings the engine looks for.
#[test]
fn sources_are_read_and_every_family_is_written() {
    let folder = std::env::temp_dir().join(format!("bloom-cook-hdr-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let glow = window(16, [1.0, 0.9, 0.7]);
    let exr = folder.join("glow.exr");
    image::DynamicImage::ImageRgba32F(glow.clone())
        .save(&exr)
        .expect("writes EXR");
    let radiance = folder.join("glow.hdr");
    image::DynamicImage::ImageRgb32F(image::DynamicImage::ImageRgba32F(glow.clone()).to_rgb32f())
        .save(&radiance)
        .expect("writes Radiance HDR");
    let png = folder.join("grey.png");
    image::RgbaImage::from_pixel(16, 16, image::Rgba([188, 188, 188, 128]))
        .save(&png)
        .unwrap();

    let (from_exr, alpha) = load(&exr).unwrap();
    assert!(!alpha);
    assert_eq!(from_exr.as_raw(), glow.as_raw(), "EXR is exact");
    let (from_radiance, _) = load(&radiance).unwrap();
    // RGBE: 8 bits of mantissa with a shared exponent.
    let (mean, _, _) = error(glow.as_raw(), from_radiance.as_raw());
    assert!(mean < 0.01, "{mean}");
    assert!(from_radiance.get_pixel(15, 8)[0] > 20.0);
    let (from_png, alpha) = load(&png).unwrap();
    assert!(alpha, "the PNG's alpha is reported");
    // sRGB 188 is half the light.
    assert!((from_png.get_pixel(3, 3)[0] - 0.5).abs() < 0.01);

    let out = folder.join("windows");
    let report = command(
        &out,
        &[exr, radiance, png],
        &[BC6H, ASTC_HDR, RGBA16F],
        fast(),
    )
    .unwrap();
    println!("{report}");
    for (suffix, format) in [
        (".bc.ktx2", BC6H),
        (".astc-hdr.ktx2", ASTC_HDR),
        (".rgba16f.ktx2", RGBA16F),
    ] {
        let file = std::fs::read(folder.join(format!("windows{suffix}"))).expect(suffix);
        let array = CompressedArray::from_ktx2(&file).expect("parses");
        assert_eq!((array.format, array.layers, array.width), (format, 3, 16));
    }
    assert!(
        report.contains("grey.png: its alpha is dropped"),
        "{report}"
    );
    std::fs::remove_dir_all(&folder).unwrap();
}
