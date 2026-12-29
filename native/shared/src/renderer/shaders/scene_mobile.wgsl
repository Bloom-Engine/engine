// The mobile scene shading (renderer/mobile_shading.rs): replaces
// shade_main_scene in the scene shader on mobile GPUs, the way Unreal's mobile
// renderer and Unity URP have their own forward base pass. Same inputs,
// outputs and lights; dropped: normal-map variance and curvature roughness
// (Toksvig / LEADR / screen-space kernel), the BRDF LUT (Karis's analytic
// environment BRDF instead, as Unreal mobile),
// coverage-dithered alpha masks (a plain alpha test), cloud shadows and the
// specular firefly caps. The texture reads are the canonical ones, so the
// GPU-driven variant rewrites them like the full shader's.
fn shade_main_scene(in: VertexOutputScene, front_facing: bool) -> SceneOut {
    var n = normalize(in.normal);
    set_strand_flow(in.world_pos, in.uv, n, in.tangent, material.uv_transforms[0].w);
    let optical_uv = eye_uv(in.uv, in, material.uv_transforms[1].w);
    let base_uv = material_uv(
        optical_uv, material.uv_transforms[0], material.uv_transforms[1],
    );
    let normal_uv = material_uv(
        in.uv, material.uv_transforms[2], material.uv_transforms[3],
    );
    let mr_uv = material_uv(
        in.uv, material.uv_transforms[4], material.uv_transforms[5],
    );
    let emissive_uv = material_uv(
        in.uv, material.uv_transforms[6], material.uv_transforms[7],
    );
    let occlusion_uv = material_uv(
        in.uv, material.uv_transforms[8], material.uv_transforms[9],
    );

    let lod_bias = lighting.shadow_cascade_splits.w;
    let nm_sample4 = textureSampleBias(normal_tex, normal_samp, normal_uv, 0.25 + lod_bias);
    let nm_sample = normalize((nm_sample4.xyz * 2.0 - 1.0) * vec3<f32>(
        material.uv_transforms[2].w,
        material.uv_transforms[3].w,
        1.0,
    ));
    // In uniform control flow: the branch below differs from pixel to pixel.
    let tbn_dp1 = dpdx(in.world_pos);
    let tbn_dp2 = dpdy(in.world_pos);
    let tbn_duv1 = dpdx(normal_uv);
    let tbn_duv2 = dpdy(normal_uv);
    let t_across = mesh_tangent_across(in.tangent.xyz, n);
    if (dot(t_across, t_across) > 1e-8) {
        let t_ortho = normalize(t_across);
        let b = cross(n, t_ortho) * in.tangent.w;
        n = normalize(t_ortho * nm_sample.x + b * nm_sample.y + n * nm_sample.z);
    } else {
        let tbn = compute_tbn(tbn_dp1, tbn_dp2, tbn_duv1, tbn_duv2, n);
        n = normalize(tbn * nm_sample);
    }

    // Geometric specular anti-aliasing (Tokuyoshi & Kaplanyan 2019): how fast the shading
    // normal turns across the pixel widens the roughness. Without it a 4K normal map at a phone's
    // render scale makes each pixel's highlight flip on and off; TAA then averages dark armour
    // with white sparkles into a pale, see-through figure (Pixel 4a, SH-069). Taken here, before
    // the cutout discard, so the derivatives are in uniform control flow.
    let dn_x = dpdx(n);
    let dn_y = dpdy(n);
    let spec_aa_kernel = min(0.5 * (dot(dn_x, dn_x) + dot(dn_y, dn_y)), 0.18);
    let base_tex = textureSampleBias(base_color_tex, base_color_samp, base_uv, lod_bias);
    let base_color = srgb_to_linear_v(base_tex.rgb) * in.color.rgb * eye_tissue(optical_uv,eye_strength);
    let authored_alpha = base_tex.a * in.color.a;
    let base_alpha = authored_alpha + max(0.0,-eye_strength)*authored_alpha*(1.0-authored_alpha);
    let alpha_cutoff = material.metal_rough.w;
    //PREPASS_STRIP_BEGIN — removed in the prepassed-pipeline variant.
    // After the cutout branch, Metal can block the second level at equal depth.
    if (dissolved(in.dissolve, in.clip_position.xy)) { discard; }
    if (alpha_cutoff > 0.0) {
        var survives = base_alpha >= alpha_cutoff;
        if (BLOOM_DETAILED_SURFACE && lighting.weather.z > 0.5) {
            let mask_lod = mask_texture_lod(base_uv, textureDimensions(base_color_tex), lod_bias);
            let coverage = textureSampleLevel(base_color_tex, base_color_samp, base_uv, mask_lod).a * in.color.a;
            survives = footprint_survives(base_uv, textureDimensions(base_color_tex), coverage, alpha_cutoff, mask_lod, material.emissive.w > 0.5);
        }
        if (!survives) { discard; }
    }
    //PREPASS_STRIP_END
    if (alpha_cutoff > 0.0 && dot(n, lighting.camera_pos.xyz - in.world_pos) < 0.0) {
        n = -n;
    }
    if (alpha_cutoff < 0.0 && !front_facing) {
        n = -n;
    }

    let mr_tex_sample = textureSample(mr_tex, mr_samp, mr_uv);
    let yarn = costume_weave(in.uv, in.tangent, n, mr_tex_sample.r, material.uv_transforms[0].w);
    n = yarn.xyz;
    let has_mr = material.metal_rough.z > 0.5 && material.metal_rough.z < 1.5;
    let has_spec_gloss = material.metal_rough.z > 1.5;
    let metallic = select(
        select(
            clamp(material.metal_rough.x, 0.0, 1.0),
            clamp(mr_tex_sample.b * material.metal_rough.x, 0.0, 1.0),
            has_mr,
        ),
        0.0,
        has_spec_gloss,
    );
    let roughness_raw = select(
        select(
            clamp(material.metal_rough.y, 0.045, 1.0),
            clamp(mr_tex_sample.g * material.metal_rough.y, 0.045, 1.0),
            has_mr,
        ),
        clamp(1.0 - mr_tex_sample.a * material.spec_gloss.a, 0.045, 1.0),
        has_spec_gloss,
    );
    let roughness_floor = max(roughness_raw + yarn.w, select(0.15, 0.045, has_spec_gloss) * (1.0 - metallic));
    let alpha_aa = roughness_floor * roughness_floor;
    let roughness = sqrt(sqrt(clamp(alpha_aa * alpha_aa + spec_aa_kernel, 0.0, 1.0)));
    // The lights' view of either workflow (see shade_pbr_f0).
    let authored_specular = srgb_to_linear_v(mr_tex_sample.rgb) * material.spec_gloss.rgb;
    let light_diffuse = select(base_color * (1.0 - metallic), base_color, has_spec_gloss);
    let light_f0 = select(
        mix(vec3<f32>(0.04), base_color, metallic),
        authored_specular,
        has_spec_gloss,
    );

    let em_tex_sample = textureSample(em_tex, em_samp, emissive_uv);
    let emissive = srgb_to_linear_v(em_tex_sample.rgb) * material.emissive.rgb;
    let sampled_occlusion = textureSample(occ_tex, occ_samp, occlusion_uv).r;
    let vertex_occlusion = select(1.0, clamp(in.color.a, 0.0, 1.0), lighting.bounce_terms.z > 0.5 && material.metal_rough.w == 0.0);
    let occlusion = mix(1.0, sampled_occlusion, material.uv_transforms[8].w) * vertex_occlusion;
    set_micro_shadow(material.micro_shadow, lighting.spot_light_count.z, mix(1.0, sampled_occlusion, material.uv_transforms[8].w));

    // --- Direct lighting ---
    let v = normalize(lighting.camera_pos.xyz - in.world_pos);
    set_leaf(alpha_cutoff, metallic, in.sheet,
             vec3<f32>(material.uv_transforms[4].w, material.uv_transforms[5].w, material.uv_transforms[6].w),
             base_color);
    var lit = lighting.ambient.rgb * lighting.ambient.a * base_color;
    lit += lighting.ambient.rgb * lighting.ambient.a * base_color * leaf_through;
    // (a room's surface, its indirect light baked per vertex: the sky and the street reach it through the openings and
    // round the room, not from the open sky its normal faces; the light's direction outdoors (the sun's side of the sky
    // warm, the other blue) is averaged out, so two walls of a room meeting at a corner share their light and its colour)
    let room_surface = vertex_occlusion < 0.999;
    if (irradiance_volume_on()) {
        var ind = indirect_irradiance(in.world_pos, n, lighting.ambient.rgb * lighting.ambient.a);
        if (room_surface) { ind = 0.5 * (ind + indirect_irradiance(in.world_pos, -n, lighting.ambient.rgb * lighting.ambient.a)); }
        lit = ind * light_diffuse * occlusion;
    }
    var bnc = bounce_irradiance(in.world_pos, n);
    if (room_surface) { bnc = 0.5 * (bnc + bounce_irradiance(in.world_pos, -n)); }
    lit += bnc * light_diffuse * occlusion;
    if (lighting.room_count.x > 0.5) {
        lit += room_light_irradiance(in.world_pos, n, in.clip_position.xy) * light_diffuse / PI;
    }
    let shadow_factor = sample_shadow(in.world_pos, normalize(in.normal), in.clip_position.xy);
    let direct_shadow = mix(select(lighting.point_light_count.y, 0.0, room_surface), 1.0, shadow_factor);   // (a room's surface: no floor, as core.rs)
    let legacy_dir = normalize(lighting.light_dir.xyz);
    if (alpha_cutoff > 0.0 && strand_strength == 0.0) {
        // A cut-out: Lambert on the sun's side, a leaf's transmission from the other (as core.rs).
        let ndl = dot(n, legacy_dir);
        lit += light_diffuse / PI * (max(ndl, 0.0) * micro_shadow(ndl) + leaf_through * max(-ndl, 0.0))
             * lighting.light_color.rgb * lighting.light_dir.w * direct_shadow;
    } else {
        lit += shade_pbr_f0(n, v, legacy_dir, lighting.light_color.rgb,
                            lighting.light_dir.w, light_diffuse, light_f0, roughness)
             * direct_shadow;
    }
    let dir_count = u32(lighting.dir_light_count.x);
    for (var i = 0u; i < dir_count; i++) {
        let dl = lighting.dir_lights[i];
        let l = normalize(dl.direction.xyz);
        lit += shade_pbr_f0(n, v, l, dl.color.rgb, dl.direction.w,
                            light_diffuse, light_f0, roughness);
    }
    // BEGIN-POINT-LIGHT-LOOP (the froxel-clustered variant replaces this
    // loop, as in the full shader)
    let pt_count = u32(lighting.point_light_count.x);
    for (var i = 0u; i < pt_count; i++) {
        let pl = lighting.point_lights[i];
        let to_light = pl.position.xyz - in.world_pos;
        let dist = length(to_light);
        let range = pl.position.w;
        if (dist < range && dist > 0.0) {
            let l = to_light / dist;
            let atten = 1.0 - (dist / range);
            let atten2 = atten * atten;
            lit += shade_pbr_f0(n, v, l, pl.color.rgb, pl.color.w * atten2,
                                light_diffuse, light_f0, roughness);
        }
    }
    // END-POINT-LIGHT-LOOP
    // (one argument a line: the layered-material variant rewrites the direct-light calls by their text)
    lit += shade_spot_lights(in.world_pos, n, v,
                             light_diffuse,
                             light_f0,
                             roughness);

    // --- Image-based lighting ---
    // Karis's analytic fit of the split-sum environment BRDF ("Physically
    // Based Shading on Mobile", the one Unreal's mobile renderer uses) in
    // place of the BRDF LUT.
    let n_dot_v = max(dot(n, v), 0.0);
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let rc = roughness * c0 + c1;
    let a004 = min(rc.x * rc.x, exp2(-9.28 * n_dot_v)) * rc.x + rc.y;
    let env_ab = vec2<f32>(-1.04, 1.04) * a004 + rc.zw;
    let env_brdf = light_f0 * env_ab.x + vec3<f32>(env_ab.y);
    // Multi-scatter compensation from the fit's energy, as the full shader
    // does from the LUT's (Fdez-Aguera 2019).
    let ess = env_ab.x + env_ab.y;
    let f_avg = light_f0 + (vec3<f32>(1.0) - light_f0) * (1.0 / 21.0);
    let ms = env_brdf * f_avg / (vec3<f32>(1.0) - f_avg * (1.0 - ess)) * (1.0 - ess);

    var irr_raw = textureSampleLevel(env_diffuse_tex, env_samp, seamless_equirect_uv(dir_to_equirect_uv(n)), 0.0).rgb;
    if (room_surface) {
        irr_raw = 0.5 * (irr_raw + textureSampleLevel(env_diffuse_tex, env_samp, seamless_equirect_uv(dir_to_equirect_uv(-n)), 0.0).rgb);
    }
    let irradiance = irr_raw * select(lighting.point_light_count.z, lighting.camera_pos.w, lighting.point_light_count.z < 0.0);   // (set_env_diffuse_intensity)
    let ibl_diffuse = irradiance * light_diffuse * (vec3<f32>(1.0) - env_brdf) * occlusion;
    let max_spec_mip = max(f32(textureNumLevels(env_tex)) - 1.0, 0.0);
    let prefiltered_env = env_sample_lod(reflect(-v, n), roughness * max_spec_mip);
    // SSR owns the smooth lobes when it runs (dir_light_count.z), as in the
    // full shader; a transparent draw, which SSR never sees, keeps its whole sky.
    let ssr_own = select(0.0, clamp(
        lighting.dir_light_count.z * (1.0 - smoothstep(0.45, 0.70, roughness)),
        0.0, 1.0), opaque_receiver);
    let prev_ndc = in.prev_clip.xy / in.prev_clip.w;
    let gtao = reproject_gtao(prev_ndc, in.prev_clip.w);
    let detailed_ao = BLOOM_DETAILED_SURFACE && irradiance_contact();
    let spec_occ = specular_visibility(n_dot_v, roughness, occlusion, gtao, 1.0 - shadow_factor, detailed_ao);
    // Cut-out foliage keeps only the share of the sky's reflection the game asks for
    // (set_cutout_env_specular), as the full shader does; without it every crown is pale mint.
    let foliage_spec_occ = select(1.0, 1.0 - lighting.frame_misc.w, alpha_cutoff > 0.0);
    let ibl_spec = prefiltered_env * (env_brdf + ms) * spec_occ * (1.0 - ssr_own) * foliage_spec_occ;
    let indirect_shadow = indirect_shadow_factor(shadow_factor);

    let hdr_raw = lit + (ibl_diffuse + ibl_spec) * indirect_shadow + emissive;
    let hdr = select(vec3<f32>(0.0), hdr_raw, hdr_raw == hdr_raw);

    let curr_ndc = in.curr_clip.xy / in.curr_clip.w;
    let vel = (curr_ndc - prev_ndc) * 0.5;
    let non_opaque_alpha = select(base_alpha, 1.0, alpha_cutoff > 0.0);
    var out_alpha = select(select(in.color.a, 1.0, lighting.bounce_terms.z > 0.5), non_opaque_alpha, alpha_cutoff != 0.0);
    if (BLOOM_DETAILED_SURFACE && strand_strength == 2.0 && alpha_cutoff < 0.0) {
        out_alpha *= ribbon_coverage(in.uv, fwidth(in.uv.x));
    }
    return SceneOut(
        vec4<f32>(hdr, out_alpha),
        vec2<f32>(metallic, roughness),
        vel,
        vec4<f32>(base_color, 1.0 - shadow_factor),
    );
}

