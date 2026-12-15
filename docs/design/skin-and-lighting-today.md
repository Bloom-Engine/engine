# Skin and the lighting passes, as they are today

A starting point for character rendering (subsurface scattering, hair, eyes, character shadows).
It describes the code on main at 904509a6. Nothing here is a plan.

## The skin profile

- **API.** `Renderer::set_skin_material_profile(suffix, [r, g, b])` in
  `native/shared/src/renderer/skin_profile.rs`.
  - A skinned, opaque glTF primitive whose material name ends in `suffix` gets the profile. The
    longest matching suffix wins.
  - `skin_profile::candidate` excludes transmission, layered PBR and spec-gloss materials.
  - Widths of `[0, 0, 0]` remove the profile.
- **Where the widths go.** The three widths are written into the material uniform's `spec_gloss`
  lanes, which are unused in the metal-rough workflow. There is no new binding.
- **Shader.** The scene shader is specialised by text replacement in
  `create_skin_pipelines`:
  - `shade_pbr_f0` is renamed `skin_base_brdf`;
  - `shaders/common/skin_profile.wgsl` is appended, with its own `shade_pbr_f0`;
  - a vertex attribute, `@location(7) skin_weight`, is added.

  The scene shader calls `shade_pbr_f0` once per direct light, so the profile changes
  **direct light only**: the sun (`core.rs` ~1642), the directional lights (~1692) and the point
  and spot lights (~1710). Two pipelines exist, one with a depth prepass and one without.
- **`skin_weight`.** A per-vertex buffer from `skin_boundary::weights`:
  - It fades to the ordinary BRDF over 5 rings at the open edges of a skin patch, so a separate
    face and neck meet in the same light.
  - Vertices are welded by bind-pose position. Closed meshes get weight 1 everywhere.
- **The profile's diffuse term.** Per channel, `max(n·l + w, 0) / (1 + w)²`, with widths of
  about (0.55, 0.24, 0.12) in the game. Specular is a dielectric F0 of 0.028 over two GGX lobes:
  - a broad lobe, roughness at least 0.4;
  - an oil lobe, roughness at least 0.25, weighted 0.16.
- **Indirect light is not touched.**
  - IBL diffuse (`core.rs` ~1760) is `irradiance * base_color * kd * occlusion`, plain Lambert.
  - Probes, SSGI and traced GI reach skin the same way.
  - There is no diffusion pass, no transmission and no skin-specific occlusion.

### The terminator stripe (hand-over bug 1), a lead and not a verified cause

In full light, `n·l = 1`, the profile's diffuse per channel is `1 / (1 + w)`, which is bluer
than the albedo: red 0.65, green 0.81, blue 0.89.

At `n·l = 0` it is `w / (1 + w)²`: red 0.23, green 0.16, blue 0.10. That is a red-to-blue ratio
about 3.3 times the lit one.

That light is then multiplied by `direct_shadow` (`core.rs` ~1644). The shadow map darkens near
the geometric terminator, because of self-shadowing behind the normal offset. So only the
red-heavy band just before the shadow edge survives: a saturated stripe along every terminator.

Things to check first:
1. The wrap is not shadowed consistently with its widened lobe.
2. The per-channel normalisation shifts the hue of lit skin.

## Shadows that characters get

- **The sun.** A cascaded map, sampled in `sample_shadow` (`core.rs` ~840):
  - the cascade is chosen by view depth, with a dithered band at the splits;
  - the normal offset is about 1.5 texels;
  - filtering is `pcf_poisson16` or `pcf_tent4`.

  With the game's cascades a texel near the camera is about 1–2 cm, which is the stair-stepping
  seen on necks.
- **Virtual shadow maps** have their own path: `virtual_shadows/material_helper.wgsl` and
  `vsm_gpu_casters.rs`.
- **Local lights:** `local_light_shadows.rs`. `set_portrait_shadow_range(meters)`
  (`surface_profile.rs`) turns on a tighter local-light mode within that range.
  - Outside it the filter is one texel.
  - There is no per-character shadow map.
  - There are no contact shadows. SSAO is the only short-range occlusion, and the game turns it
    down in close-ups.
- **Shadow casting by hair strands:** strands do not cast into the shadow maps.
  - Find how the game draws strands before choosing between a deep shadow map and opacity
    layers.

## Indirect light characters get

- **Outdoors:** the environment (`env_diffuse_tex` irradiance, prefiltered specular with the BRDF
  LUT), SSGI (`ssgi_pass.rs`), and probes.
- **Traced GI:** `traced_gi.rs` and the `traced_diffuse` switch in `core.rs`. When traced GI is
  on, IBL diffuse is replaced by the traced result, which is also Lambert for skin.
- **Room light (traced indoor GI):** on engine main, but not yet bound to TypeScript.
  bloom-backend is adding the binding. A diffusion pass for skin should take its input after all
  indirect terms are summed, not only after direct light.

## Hooks a new lane will need

- **The material channels in use.** `spec_gloss` carries the widths, and `metal_rough.z > 1.5`
  marks spec-gloss materials. Any new skin data, such as a diffusion profile id or a thickness
  map, needs its own channel. `surface_profile.rs` already stores per-suffix overrides in
  UV-transform padding, so space there is nearly used up.
- **The text-replacement specialisation** is fragile: a rename in `core.rs` silently stops
  matching. A real permutation, a `#define` through `shader_include.rs`, would be safer before
  more skin terms are added.
- **The goldens.** Tests for the skin profile, if any, belong under `tests/` beside
  `skin_boundary` and `skin_profile`. The game's `people_defects.jpg` probe, with
  `--off skin` and `--noshadows`, is the current reference.
