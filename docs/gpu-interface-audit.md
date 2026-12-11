# Call sites behind `gpu-interface.md`

Lines at 6c358f68, under `native/shared/src`, tests left out. `*`: never ran in the measured tests, classified from the
code. How it was made: the end of `gpu-interface.md`.

## `create_bind_group`

**Every frame (4)**: `renderer/impulse_field.rs` 253; `renderer/material_system.rs` 2199; `renderer/pt_dynamic_skin.rs` 242*; `renderer/refractive_reflections.rs` 160

**On a game call or a content edit (11)**: `renderer/glsl_render_target.rs` 227*; `renderer/layered_pbr_refraction.rs` 800; `renderer/layered_pbr_scene.rs` 1372; `renderer/material_system.rs` 1283*, 1509*, 1728*; `renderer/mod.rs` 12457, 12615; `renderer/texture_store.rs` 199*, 496*, 565*

**Diagnostics and captures (6)**: `renderer/pt_temporal_diagnostics.rs` 158; `renderer/quality_capture.rs` 393; `renderer/ssgi_temporal_diagnostics.rs` 286, 339, 392; `renderer/tonemap_lut.rs` 199*

**Cached: once, on load, growth, resize or a new plan (106)**: `far_shadow.rs` 78*; `postfx.rs` 192*; `renderer/final_pass.rs` 81, 209; `renderer/froxel.rs` 362; `renderer/gi_bake.rs` 361, 606, 671, 851*; `renderer/gpu_driven.rs` 1174, 1217; `renderer/hiz.rs` 48, 110, 190, 328; `renderer/joint_pages.rs` 129; `renderer/layered_pbr_pt.rs` 1942; `renderer/lighting.rs` 237; `renderer/local_light_shadows.rs` 632; `renderer/material_indirection.rs` 1288; `renderer/material_system.rs` 434, 640, 677, 1111*, 2004; `renderer/material_system_wasm.rs` 29*; `renderer/mod.rs` 2158, 2182, 2517, 3098, 3275, 3440, 3696, 3832, 9566, 9658, 9944, 9995, 11228*, 11349*, 12382, 12913, 14586; `renderer/model_draw.rs` 876; `renderer/morph_pass.rs` 858; `renderer/occlusion.rs` 301; `renderer/planar_pass.rs` 173*, 193*, 612*; `renderer/postfx_chain.rs` 214, 236, 644, 884, 965, 1128, 1213, 1297, 1380, 1531, 1673; `renderer/pt_pass.rs` 557, 577, 673; `renderer/scene_pass.rs` 1504; `renderer/ssgi_pass.rs` 140, 309, 404, 549, 735, 865; `renderer/ssr_pass.rs` 147, 344; `renderer/texture_store.rs` 82, 382, 630, 845*, 948*; `renderer/tonemap_lut.rs` 70; `renderer/transmitted_shadows.rs` 750, 778, 1410; `renderer/visibility_buffer.rs` 612, 652, 669; `renderer/volumetric_fog.rs` 517*, 577*, 891*; `renderer/vsm_gpu_casters.rs` 282*; `scene.rs` 2578*, 2631; `shadows.rs` 561, 699, 753; `virtual_geometry/draw_emission.rs` 165, 177, 427; `virtual_geometry/hiz.rs` 129, 171, 300; `virtual_geometry/shading.rs` 59; `virtual_geometry/traversal.rs` 437; `virtual_geometry/visibility.rs` 116; `virtual_shadow_gpu_receiver.rs` 368*, 398*, 470*; `virtual_shadows.rs` 1330*

## `create_view`

**Every frame (3)**: `renderer/mod.rs` 12963, 12969, 13253

**On a game call or a content edit (20)**: `ffi_core/draw.rs` 653*, 673*; `renderer/glsl_render_target.rs` 129*, 226*, 291*; `renderer/layered_pbr_refraction.rs` 744, 781*, 790*; `renderer/layered_pbr_scene.rs` 1330, 1355*, 1363; `renderer/mod.rs` 8890*, 8905*, 12428, 12450, 12598, 12610*; `renderer/texture_store.rs` 198*, 495*, 559*

**Diagnostics and captures (4)**: `renderer/pt_temporal_diagnostics.rs` 50; `renderer/ssgi_temporal_diagnostics.rs` 92; `renderer/ssr_temporal_diagnostics.rs` 129; `renderer/temporal_diagnostics.rs` 248

**Cached: once, on load, growth, resize or a new plan (108)**: `postfx.rs` 335*, 358*; `renderer/color_grade.rs` 133; `renderer/formats.rs` 138, 170, 196, 224, 250, 279, 304, 338, 373, 413, 497, 579, 625, 665*, 708, 734, 760, 802, 826, 867, 898, 929, 960, 989, 1022, 1067, 1071; `renderer/impulse_field.rs` 168; `renderer/layered_pbr_scene.rs` 695; `renderer/layered_pbr_ssr.rs` 352; `renderer/local_light_shadows.rs` 529, 549; `renderer/material_system.rs` 463, 489, 518, 569, 570, 805, 822; `renderer/material_system/texture_arrays.rs` 177*; `renderer/mod.rs` 2309, 2354, 2412, 2454, 2516, 3016, 3332, 3334, 3356, 3737, 4166, 6796, 6818, 6856, 9647, 9650, 9653, 9656, 11227*, 11268*, 11324*, 11348*, 11373*, 11654, 11725*, 11728*, 11733*, 11736*, 12381, 12825*, 12832*, 14585; `renderer/morph_pass.rs` 275; `renderer/occlusion.rs` 182; `renderer/planar_pass.rs` 512*, 519*; `renderer/planar_reflection.rs` 108*, 124*, 144*; `renderer/post_pass.rs` 278; `renderer/pt_pass.rs` 571; `renderer/ssr_pass.rs` 88*, 91; `renderer/texture_store.rs` 81, 381, 629, 844*, 947*; `renderer/tonemap_lut.rs` 39; `renderer/transient.rs` 266, 397*; `renderer/transmitted_shadows.rs` 718, 721; `renderer/visibility_buffer.rs` 594, 610; `renderer/volumetric_fog.rs` 446*; `shadows.rs` 608, 616, 641; `virtual_geometry/hiz.rs` 105; `virtual_geometry/shading.rs` 58; `virtual_shadows.rs` 1284*, 1291*, 1314*, 1544*

## `create_buffer`

**Diagnostics and captures (8)**: `renderer/quality_capture.rs` 350, 356, 470; `renderer/quality_readback.rs` 50; `renderer/queries.rs` 79*, 163*; `renderer/tonemap_lut.rs` 187*, 193*

**Cached: once, on load, growth, resize or a new plan (125)**: `far_shadow.rs` 72*; `profiler.rs` 329, 335; `renderer/froxel.rs` 344, 350, 356; `renderer/geometry_arena.rs` 232, 244; `renderer/gi_bake.rs` 355, 890*; `renderer/gpu_driven.rs` 183, 189, 1074, 1087; `renderer/impulse_field.rs` 144; `renderer/joint_pages.rs` 331; `renderer/layered_pbr_pt_resources.rs` 19; `renderer/local_light_shadows.rs` 130, 626, 650; `renderer/material_api.rs` 495*; `renderer/material_indirection.rs` 650, 707*, 921; `renderer/material_instancing.rs` 443, 472*; `renderer/material_system.rs` 424, 535, 667, 1089*, 1998; `renderer/mod.rs` 2580, 2607, 2613, 2619, 2625, 2825, 2852, 3092, 3130, 3363, 3641, 3757, 4340, 4510, 4575, 4739, 4851, 4919, 5005, 5094, 5245, 5378, 5462, 5610, 6251, 6265, 6519, 6631, 6644, 6770, 6978, 7160, 7330, 7665, 7770, 7877, 7982, 8084, 9184, 10110, 14207*, 14217*, 14231*, 14241*; `renderer/model_draw.rs` 930*; `renderer/morph_pass.rs` 587, 675, 1060*; `renderer/occlusion.rs` 184; `renderer/planar_pass.rs` 167*, 187*; `renderer/post_pass.rs` 239; `renderer/pt_dynamic_skin.rs` 118*; `renderer/pt_geometry.rs` 165, 173, 211; `renderer/pt_pass.rs` 244, 259, 273, 283, 289, 777*; `renderer/refractive_reflections.rs` 117; `renderer/transient.rs` 270*; `renderer/transmitted_shadows.rs` 740; `renderer/volumetric_fog.rs` 459*; `renderer/vsm_gpu_casters.rs` 270*, 276*; `scene.rs` 2530; `shadows.rs` 746; `virtual_geometry/draw_emission.rs` 139, 147, 156, 403, 409, 418; `virtual_geometry/gpu_pool.rs` 1722; `virtual_geometry/hiz.rs` 404; `virtual_geometry/streaming.rs` 200; `virtual_geometry/traversal.rs` 399*, 405*, 411*, 417*, 423*, 429*, 811; `virtual_geometry/visibility.rs` 96; `virtual_shadow_gpu_receiver.rs` 359*, 380*, 386*, 400*; `virtual_shadows.rs` 1322*, 1344*, 1549*

## `create_buffer_init`

**On a game call or a content edit (6)**: `renderer/glsl_render_target.rs` 221*; `renderer/layered_pbr_refraction.rs` 727, 734; `renderer/layered_pbr_scene.rs` 1321; `renderer/mod.rs` 12339, 12587

**Cached: once, on load, growth, resize or a new plan (36)**: `postfx.rs` 173*; `renderer/froxel.rs` 338; `renderer/gi_bake.rs` 326, 333, 340, 347; `renderer/gpu_driven.rs` 431*, 436*; `renderer/material_system.rs` 661, 1426*; `renderer/mod.rs` 2153, 2171, 2212, 2693, 2699, 12361, 14370, 14377, 14519, 14550*, 14565; `renderer/morph_pass.rs` 473; `renderer/occlusion.rs` 163; `renderer/postfx_chain.rs` 178, 198; `renderer/skin_profile.rs` 60; `renderer/transmitted_shadows.rs` 860; `renderer/vertex_formats.rs` 117; `scene.rs` 2044, 2051, 2068*, 2197, 2206, 2396; `scene/shared_mesh.rs` 84*, 89*

## `create_texture`

**On a game call or a content edit (2)**: `ffi_core/draw.rs` 658*; `renderer/mod.rs` 8891*

**Diagnostics and captures (5)**: `renderer/pt_temporal_diagnostics.rs` 32; `renderer/ssgi_temporal_diagnostics.rs` 58, 75; `renderer/ssr_temporal_diagnostics.rs` 111; `renderer/temporal_diagnostics.rs` 230

**Cached: once, on load, growth, resize or a new plan (76)**: `postfx.rs` 321*, 344*; `renderer/color_grade.rs` 111; `renderer/formats.rs` 115, 147, 180, 210, 236, 265, 290, 322, 355, 392, 479, 565, 611, 643*, 692, 718, 746, 788, 812, 853, 884, 915, 946, 975, 1008, 1053; `renderer/impulse_field.rs` 152; `renderer/layered_pbr_scene.rs` 662; `renderer/layered_pbr_ssr.rs` 338; `renderer/local_light_shadows.rs` 511; `renderer/material_system.rs` 555, 808; `renderer/material_system/texture_arrays.rs` 62*; `renderer/mod.rs` 2275, 2321, 2378, 2420, 3001, 3317, 3341, 3722, 6782, 6803, 6822, 8164, 9061, 11141*, 11182*, 11302*; `renderer/morph_pass.rs` 261; `renderer/occlusion.rs` 168; `renderer/planar_reflection.rs` 94*, 110*, 130*; `renderer/post_pass.rs` 264; `renderer/texture_store.rs` 337, 611, 770*, 898*; `renderer/tonemap_lut.rs` 25; `renderer/transient.rs` 251, 383*; `renderer/transmitted_shadows.rs` 685, 701; `renderer/visibility_buffer.rs` 584, 597; `renderer/volumetric_fog.rs` 431*; `shadows.rs` 588, 622; `virtual_geometry/hiz.rs` 91; `virtual_shadows.rs` 1270*, 1300*, 1530*

## `create_texture_with_data`

**On a game call or a content edit (2)**: `renderer/texture_store.rs` 179*, 475*

**Cached: once, on load, growth, resize or a new plan (8)**: `renderer/material_system.rs` 444, 470, 499, 786; `renderer/mod.rs` 2497, 4146; `renderer/texture_store.rs` 62, 316*

