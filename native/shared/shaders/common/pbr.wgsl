// PBR common — GGX specular, Lambert diffuse, split-sum IBL.
//
// Depends on material_abi.wgsl (requires group 1 env + brdf_lut, group 2
// base/normal/mr/em/occ textures + material factors).

const PI: f32 = 3.14159265358979;

// =====================================================================
// Microfacet BRDF components
// =====================================================================

// Trowbridge-Reitz / GGX normal distribution.
fn d_ggx(n_dot_h: f32, roughness: f32) -> f32 {
  let a  = roughness * roughness;
  let a2 = a * a;
  let nh2 = n_dot_h * n_dot_h;
  let denom = nh2 * (a2 - 1.0) + 1.0;
  return a2 / (PI * denom * denom);
}

// Schlick-GGX geometry term with combined view + light masking.
fn g_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
  let r = roughness + 1.0;
  let k = (r * r) * 0.125;
  let gv = n_dot_v / (n_dot_v * (1.0 - k) + k);
  let gl = n_dot_l / (n_dot_l * (1.0 - k) + k);
  return gv * gl;
}

// Schlick's Fresnel approximation.
fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
  return f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - cos_theta, 5.0);
}

// Fresnel with a roughness term for IBL — fades the specular boost at
// grazing angles on rough surfaces, avoiding the "everything reflects"
// artifact.
fn f_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
  let inv_rough = vec3<f32>(1.0 - roughness);
  return f0 + (max(inv_rough, f0) - f0) * pow(1.0 - cos_theta, 5.0);
}

// =====================================================================
// Direct lighting — one directional or point light contribution
// =====================================================================

fn brdf_direct(
  n: vec3<f32>, v: vec3<f32>, l: vec3<f32>,
  albedo: vec3<f32>, metallic: f32, roughness: f32,
) -> vec3<f32> {
  let h = normalize(v + l);
  let n_dot_v = max(dot(n, v), 0.0001);
  let n_dot_l = max(dot(n, l), 0.0);
  let n_dot_h = max(dot(n, h), 0.0);
  let v_dot_h = max(dot(v, h), 0.0);

  // Dielectrics get F0 = 0.04; metals tint the reflection by the albedo.
  let f0 = mix(vec3<f32>(0.04), albedo, metallic);

  let d = d_ggx(n_dot_h, roughness);
  let g = g_smith(n_dot_v, n_dot_l, roughness);
  let f = f_schlick(v_dot_h, f0);

  let specular = (d * g * f) / max(4.0 * n_dot_v * n_dot_l, 0.0001);
  let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
  let diffuse = kd * albedo / PI;

  return (diffuse + specular) * n_dot_l;
}

// =====================================================================
// IBL — split-sum approximation
// =====================================================================
//
// env_diffuse_tex is a pre-convolved irradiance map sampled with the
// surface normal. env_tex is the original equirect HDR, sampled with a
// reflection vector and a roughness-derived mip bias. brdf_lut_tex is
// the pre-computed 2D LUT keyed on (n·v, roughness).
//
// Helper sampling functions assume equirectangular layout, matching the
// existing engine convention.

fn dir_to_equirect_uv(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let theta = acos(clamp(d.y, -1.0, 1.0));
  let phi   = atan2(d.z, d.x);
  let u     = phi / (2.0 * PI);
  return vec2<f32>(u - floor(u), theta / PI);
}

fn seamless_equirect_uv(uv: vec2<f32>) -> vec2<f32> {
  let tex_w = f32(textureDimensions(env_tex, 0).x);
  let half_texel = 0.5 / tex_w;
  return vec2<f32>(clamp(uv.x, half_texel, 1.0 - half_texel), uv.y);
}

fn sample_env(dir: vec3<f32>, lod: f32) -> vec3<f32> {
  return textureSampleLevel(env_tex, env_samp,
                            seamless_equirect_uv(dir_to_equirect_uv(dir)),
                            lod).rgb * view.camera_pos.w;
}

// (the environment's diffuse intensity: point_light_count.z, set_env_diffuse_intensity; negative
// follows its intensity)
fn sample_env_diffuse(normal: vec3<f32>) -> vec3<f32> {
  let k = select(view.point_light_count.z, view.camera_pos.w, view.point_light_count.z < 0.0);
  return textureSample(env_diffuse_tex, env_samp, dir_to_equirect_uv(normal)).rgb * k;
}

fn ibl(
  n: vec3<f32>, v: vec3<f32>,
  albedo: vec3<f32>, metallic: f32, roughness: f32, occlusion: f32,
) -> vec3<f32> {
  let r = reflect(-v, n);
  let n_dot_v = max(dot(n, v), 0.0001);
  let f0 = mix(vec3<f32>(0.04), albedo, metallic);
  let f  = f_schlick_roughness(n_dot_v, f0, roughness);

  // Diffuse IBL — convolved irradiance.
  let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
  let irr = sample_env_diffuse(n);
  let diffuse = kd * albedo * irr;

  // Specular IBL — roughness-weighted mip (approximation).
  // Real split-sum pre-filters per mip; we use a simple lod bias for
  // now. The engine can swap in a proper pre-filtered chain later.
  let lod = roughness * 6.0;
  let env = sample_env(r, lod);
  let brdf = textureSample(brdf_lut_tex, brdf_lut_samp,
                           vec2<f32>(n_dot_v, roughness)).rg;
  let specular = env * (f * brdf.x + brdf.y);

  return (diffuse + specular) * occlusion;
}

// A thin leaf, two-sided: the light leaving it toward the viewer from one light. Lambert on the side
// the light is on (base / pi), and through the leaf from the other side its diffuse transmission, a
// share of the base colour per linear RGB channel, held so that reflection and transmission
// together stay at most 1. `n` is the normal on the viewer's side (flip a card's normal toward the
// viewer first); `light` the light's irradiance (colour times intensity). A game's own foliage shader
// may call this for each light; the built-in cut-outs use the same model (core.rs `set_leaf`).
// (`shade_foliage` below keeps its older model for now.)
fn leaf_through_light(n: vec3<f32>, l: vec3<f32>, base: vec3<f32>, share: vec3<f32>, light: vec3<f32>) -> vec3<f32> {
  let through = min(max(share, vec3<f32>(0.0)), max(vec3<f32>(1.0) - base, vec3<f32>(0.0)) / max(base, vec3<f32>(1e-4)));
  let c = dot(n, l);
  return base / PI * select(through * -c, vec3<f32>(c), c >= 0.0) * light;
}

// A grass blade's transmission share (PROSPECT-D, Feret et al. 2017: N 1.5, Cab 40, Car 8, Cw 0.012
// cm, Cm 0.005 g/cm2; transmittance over reflectance per linear sRGB channel, each weighted by the
// channel's colour-matching sensitivity under a 6500 K light). A thick olive-like leaf is about
// (0.20, 0.265, 0.007), a typical broadleaf (0.56, 0.63, 0.038).
const LEAF_GRASS_THROUGH: vec3<f32> = vec3<f32>(0.86, 0.94, 0.08);
// Drying grass, by the same PROSPECT-D computation, for a game to mix per blade by its dryness:
// chlorophyll gone, brown pigment come, water lost. Half dry (Cab 15, Car 6, Cbrown 0.4, Cw 0.006),
// dry straw (Cab 2, Car 4, Cbrown 0.8, Cw 0.002; it lets through about what it reflects, a little
// warmer) and dead grey-brown blades (N 1.6, Cab 1, Car 2, Cbrown 1.6, Cw 0.001, Cm 0.006).
const LEAF_GRASS_HALFDRY_THROUGH: vec3<f32> = vec3<f32>(1.02, 0.98, 0.31);
const LEAF_GRASS_DRY_THROUGH: vec3<f32> = vec3<f32>(1.05, 0.99, 0.65);
const LEAF_GRASS_DEAD_THROUGH: vec3<f32> = vec3<f32>(0.91, 0.81, 0.55);

// =====================================================================
// EN-012 — Foliage shading model
// =====================================================================
//
// Foliage for a material with shading_model.x == 1 (set_material_foliage): the sun's light on a
// thin leaf (`leaf_through_light`), its share LEAF_GRASS_THROUGH * foliage_params.x * the
// transmission colour (shading_model.yzw). So `transmissionAmount` 1 is a grass blade, 0.25 about
// an olive leaf, 0 a leaf that lets nothing through. `base_color_lit` and the wrap factor
// (foliage_params.y) are no longer used. Ambient and sky are the material's own, as before.
//
// (Until it was made physical: a wrap-lambert without 1/pi, so pi times too bright in front against
// `brdf_direct`, and a lobe pow(v.-l, 4) * amount * colour, not normalised. Front-lit foliage through
// this helper is now darker by pi; a game that tuned its brightness against it should look again.)
fn shade_foliage(
  N_world: vec3<f32>, L_world: vec3<f32>, V_world: vec3<f32>,
  base_color_lit: vec3<f32>, sun_color: vec3<f32>, base_albedo: vec3<f32>,
) -> vec3<f32> {
  let n = select(N_world, -N_world, dot(N_world, V_world) < 0.0);
  let share = LEAF_GRASS_THROUGH * max(material.foliage_params.x, 0.0) * material.shading_model.yzw;
  return leaf_through_light(n, L_world, base_albedo, share, sun_color);
}
