fn imposter_atmosphere(hdr: vec3<f32>, world_pos: vec3<f32>, camera_pos: vec3<f32>) -> vec3<f32> {
    let ray = world_pos - camera_pos;
    let d = length(ray);
    let direction = normalize(ray / max(d, 0.001) + vec3<f32>(0.0, 0.18, 0.0));
    let sky = sample_env(direction, 0.35 * (env_mip_count() - 1.0));
    let amount = 1.0 - exp(-max(d - 400.0, 0.0) / 850.0);
    return mix(hdr, sky, amount * mix(0.8, 1.0, smoothstep(600.0, 2000.0, d)));
}
