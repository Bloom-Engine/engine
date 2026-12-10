# Vulkan backend: known issues

Found while building the Vulkan backend (branch `vulkan-backend`) and written down instead of fixed, unless a line
says otherwise. Each says where it was seen and what was not checked.

## Tests

- **`golden_many_point_lights_clustered_scene` fails** on gpu-layer d9d976ba and since, on Metal and on wgpu's Vulkan
  backend alike: mean difference 6.9 (tolerance 8), 1.88 % outlier channels (tolerance 1 %).
- **`local_light_shadows::a_wall_shadows_a_scene_node_from_a_local_light` tests nothing in a full run.** It needs the
  high capability tier, which is decided once per process by the first renderer. Run alone it does its work and dumps
  4 frames; in a full run of the suite it prints a skip and passes.
- **A skipped golden test passes.** Fixed for the case that hid a whole run: with `WGPU_BACKEND` set and no adapter of
  that backend, the test now fails. Without `WGPU_BACKEND` a missing adapter is still a pass.
- **Frames that differ between two runs of the same build**, on Metal (11) and on wgpu's Vulkan backend over MoltenVK
  (10 of the same 11, from three runs): `gltf_transmission_uses_physical_retained_and_cached_paths` 001 to 003,
  `motion_producer_audit-procedural_foliage_wind_reconstructs_previous_deformation_velocity` 000 to 004,
  `physical_texcoord_1_matches_between_retained_cached_shadow_and_reactive_paths` 002,
  `physical_transmission_casts_a_bounded_colored_directional_shadow` 001, and on Metal only
  `physical_transmission_gi_specialization_runs_on_software_sdf` 000.
- **The golden run leaves `native/shared/pt_geo_debug.txt` behind**, untracked.
- **`tools/check-file-lines.js` reports 7 files over the limit** on gpu-layer d9d976ba.

## wgpu's Vulkan backend as the reference, on a Mac

Run with the feature `vulkan-reference` and `WGPU_BACKEND=vulkan`, over MoltenVK 1.4.2.

- **One test per process.** In one process, after a test has failed, the next device creation crashes inside MoltenVK
  or Apple's driver (seen twice, at the tonemap LUT's submit). Not chased.
- **Workgroup memory is not zeroed by naga in this build.** MoltenVK cannot translate naga's zero-initialisation of a
  workgroup array of `vec3` (`probe_temporal_pipeline`): its Metal source names `gl_WorkGroupSize` without declaring
  it. The feature turns the zero-initialisation off in compute pipelines. No engine shader depends on it: the Metal
  frames are the same with it off (1,767 of 1,778 bit-identical, the 11 unstable ones, no other). On a real driver
  the reference runs with it on.
- **Metal's frames are not Vulkan's.** 901 of 1,778 frames differ between wgpu on Metal and wgpu on Vulkan over
  MoltenVK, every one by at most 1 per channel. The native Vulkan backend is compared with wgpu on Vulkan only.
- **wgpu's own backend is not silent under the validation layer** (counts over the whole suite):
  - 856 errors, vertex attribute beyond stride. A rule of the portability subset: MoltenVK only, not to be chased on
    a real driver.
  - 120 performance warnings, vertex attribute not consumed by the shader.
  - 80 errors at device destruction, objects not destroyed. The tests' teardown.
  - In two tests, `layered_pbr_motion::base_normal_minification_preserves_response_without_motion_sparkle` and
    `transparency::weighted_transparency_is_order_independent_for_intersecting_imported_blend`: `vkCmdCopyBuffer` and
    `vkCmdCopyBufferToImage` from a `VkBuffer` the layer no longer knows, 20 each, with the matching barrier and
    destroy errors. A copy from a buffer already destroyed, on the path Android ships. Which side frees it early,
    the engine or wgpu, is not known yet.

  "Validation silent" for the native backend means: no message that wgpu's backend does not also produce on the
  same test.

## Shaders

- **naga 29 decorates workgroup arrays with a stride**, which spirv-val rejects (VUID-StandaloneSpirv-None-10684):
  `probe_temporal` and `card_light_hw`. wgpu hands the same to every Vulkan driver today. Kept as it is.
- **naga 29 writes an invalid constant for `textureLoad` with unsigned coordinates** when image accesses are clamped
  in the shader. Worked around in `vs_main_scene` (signed coordinates for the morph fetch); see
  `docs/android-known-issues.md`. spirv-val over every cooked module is part of the cooker's run, so a new case shows.

## The renderer, seen while declaring the graph's steps (from reading, not confirmed by a run)

- One uniform buffer is written once per mip inside a single encoder in the environment prefilter and the procedural
  IBL bake (`prefilter_uniform_buffer`), and likewise in the SDF bake. If so, every mip is drawn with the last value.
- The translucent pass may sample the HDR target while it is attached.
