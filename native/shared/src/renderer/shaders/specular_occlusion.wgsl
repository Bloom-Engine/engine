// Lagarde's specular visibility. The standard composite already dims the whole pixel.
fn specular_visibility(ndv: f32, roughness: f32, material_ao: f32, pair: vec2<f32>,
                       weight: f32, detailed: bool) -> f32 {
    let ao = min(material_ao, pair.r);
    let so = saturate(pow(ndv + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
    // The detailed composite uses a coloured multibounce term.
    if (detailed || all(pair == vec2<f32>(1.0))) { return so; }
    let w = round(weight * 255.0) / 255.0;
    let multiplier = mix(1.0, pair.r * pair.g, w);
    return clamp(so / max(multiplier, 1e-3), so, 1.0);
}
