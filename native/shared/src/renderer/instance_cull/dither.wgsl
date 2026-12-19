// Both pipelines evaluate the same integer in framebuffer coordinates.
fn bloom_keep_imposter(pixel: vec2<f32>, cut: u32) -> bool {
    let p=vec2<u32>(pixel);
    var h=p.x*0x9e3779b9u+p.y*0x85ebca6bu+(cut>>17u)*0xc2b2ae35u;
    h=(h^(h>>16u))*0x7feb352du;
    h=(h^(h>>15u))*0x846ca68bu;
    return ((h^(h>>16u))&65535u)<(cut&131071u);
}
fn bloom_keep_mesh(pixel: vec2<f32>, cut: u32) -> bool {
    return !bloom_keep_imposter(pixel,cut);
}
