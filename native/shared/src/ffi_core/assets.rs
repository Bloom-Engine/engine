//! Texture/image/font/file loading, staging, screenshots.
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_assets {
    () => {
        // bloom_set_model_skinned_cpu_geometry  [models3d]: whether models loaded from now on
        // keep their skinned and morphed geometry on the CPU (crate::models,
        // models_gpu_only_skinned.rs). `bloom_set_model_cpu_geometry` is in models.rs.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_set_model_skinned_cpu_geometry(keep: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_model_skinned_cpu_geometry", move || {
                $crate::models::set_skinned_cpu_geometry_kept(keep != 0.0);
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_set_model_skinned_cpu_geometry(_keep: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_set_model_skinned_cpu_geometry", "models3d");
            0.0
        }

        // bloom_take_screenshot  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_take_screenshot(path_ptr: *const u8) {
            $crate::ffi::guard("bloom_take_screenshot", move || {
                // Through the platform's resolver, as writeFile does: on Android the
                // process's working directory is `/` (read-only), so a relative capture
                // path must land under the app's files directory. Desktop resolvers
                // return the path unchanged.
                // (In a read-only install every write goes to the save folder: install_paths.)
                let path = $crate::string_header::str_from_header(path_ptr);
                let path = $crate::install_paths::for_writing(path, bloom_resolve_asset_path(path))
                    .into_owned();
                eprintln!("bloom: screenshot requested -> '{}'", path);
                let eng = engine();
                eng.renderer.screenshot_requested = true;
                eng.renderer.pending_screenshot_path = Some(path);
            })
        }

        // Status-returning capture entry point for deterministic tooling.
        // This distinct ABI avoids Perry's legacy void-import lowering for
        // bloom_take_screenshot while preserving that public API unchanged.
        #[no_mangle]
        pub extern "C" fn bloom_capture_frame_to_png(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_capture_frame_to_png", move || {
                let path = match $crate::string_header::try_str_from_header(path_ptr) {
                    Some(path) if !path.is_empty() => {
                        $crate::install_paths::for_writing(path, path.into()).into_owned()
                    }
                    _ => return 0.0,
                };
                if let Some(parent) = std::path::Path::new(&path).parent() {
                    if !parent.as_os_str().is_empty() {
                        if let Err(error) = std::fs::create_dir_all(parent) {
                            eprintln!(
                                "bloom: cannot create deterministic capture directory \
                                 '{parent:?}': {error}"
                            );
                            return 0.0;
                        }
                    }
                }
                eprintln!("bloom: deterministic capture requested -> '{}'", path);
                let eng = engine();
                eng.renderer.screenshot_requested = true;
                eng.renderer.pending_screenshot_path = Some(path);
                // Native fallback for Perry builds that lose the sibling
                // debug-capture call while lowering a class method. The
                // qualification runner sets this variable explicitly.
                if eng.renderer.pending_quality_capture_dir.is_none() {
                    if let Ok(directory) = std::env::var("BLOOM_QUALITY_INTERMEDIATES") {
                        if !directory.is_empty() {
                            eng.renderer.pending_quality_capture_dir = Some(directory);
                        }
                    }
                }
                1.0
            })
        }

        /// Queue the standard named render-graph diagnostics alongside the
        /// next frame capture. This path is qualification-only and executes
        /// after the measured window.
        #[no_mangle]
        pub extern "C" fn bloom_capture_debug_intermediates(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_capture_debug_intermediates", move || {
                let path = match $crate::string_header::try_str_from_header(path_ptr) {
                    Some(path) if !path.is_empty() => {
                        $crate::install_paths::for_writing(path, path.into()).into_owned()
                    }
                    _ => return 0.0,
                };
                // The frame PNG and graph diagnostics are commonly queued
                // together. Create the shared directory synchronously so the
                // screenshot writer cannot race the later diagnostic
                // readback's directory creation on a fresh numbered capture.
                if let Err(error) = std::fs::create_dir_all(&path) {
                    eprintln!(
                        "bloom: cannot create debug capture directory '{}': {error}",
                        path
                    );
                    return 0.0;
                }
                engine().renderer.pending_quality_capture_dir = Some(path);
                1.0
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_capture_frame_ready() -> f64 {
            let renderer = &engine().renderer;
            if renderer.screenshot_requested
                || renderer.pending_screenshot_path.is_some()
                || renderer.pending_quality_capture_dir.is_some()
            {
                0.0
            } else {
                1.0
            }
        }

        // bloom_load_font  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_load_font(path_ptr: *const u8, _size: f64) -> f64 {
            $crate::ffi::guard("bloom_load_font", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                match std::fs::read(path) {
                    Ok(data) => engine().text.load_font(&data) as f64,
                    Err(_) => 0.0,
                }
            })
        }

        // bloom_render_emoji — one emoji cluster drawn by the system (Core Text on
        // Apple platforms) into a PNG at `path`; returns the baseline's distance
        // from the image top in pixels, or 0 where emoji can't be rendered.
        #[no_mangle]
        pub extern "C" fn bloom_render_emoji(
            text_ptr: *const u8,
            size: f64,
            path_ptr: *const u8,
        ) -> f64 {
            $crate::ffi::guard("bloom_render_emoji", move || {
                let text = $crate::string_header::str_from_header(text_ptr);
                let path = $crate::string_header::str_from_header(path_ptr);
                $crate::emoji::render_emoji_png(text, size, path).unwrap_or(0.0)
            })
        }

        // bloom_unload_font  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_unload_font(font_handle: f64) {
            $crate::ffi::guard("bloom_unload_font", move || {
                engine().text.unload_font(font_handle as usize);
            })
        }

        // bloom_load_sound  [source: curated]
        #[no_mangle]
        pub extern "C" fn bloom_load_sound(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_load_sound", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                match std::fs::read(path) {
                    Ok(data) => match $crate::audio::decode_audio(path, &data) {
                        Some(s) => engine().audio.load_sound(s),
                        None => 0.0,
                    },
                    Err(_) => 0.0,
                }
            })
        }

        // bloom_load_texture  [source: curated]
        #[no_mangle]
        pub extern "C" fn bloom_load_texture(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_load_texture", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                match std::fs::read(path) {
                    Ok(data) => {
                        let eng = engine();
                        let $crate::engine::EngineState {
                            ref mut textures,
                            ref mut renderer,
                            ..
                        } = *eng;
                        textures.load_texture(renderer, &data)
                    }
                    Err(_) => 0.0,
                }
            })
        }

        // Rewrite a texture made by bloom_load_texture_rgba8_scratch with the RGBA8 in the mesh
        // scratch (same size and kind), in place: 1 when written.
        #[no_mangle]
        pub extern "C" fn bloom_update_texture_rgba8_scratch(
            handle: f64,
            width: f64,
            height: f64,
            kind: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_update_texture_rgba8_scratch", move || {
                let (width, height) = (width as u32, height as u32);
                let Some(texel_count) = width.checked_mul(height).map(|count| count as usize)
                else {
                    return 0.0;
                };
                let eng = engine();
                if width == 0 || height == 0 || eng.models.scratch_u32s().len() < texel_count {
                    return 0.0;
                }
                let mut bytes = Vec::with_capacity(texel_count * 4);
                for &texel in &eng.models.scratch_u32s()[..texel_count] {
                    bytes.extend_from_slice(&texel.to_le_bytes());
                }
                eng.models.mesh_scratch_reset();
                let $crate::engine::EngineState {
                    ref mut textures,
                    ref mut renderer,
                    ..
                } = *eng;
                let written = textures.update_texture_rgba8(
                    renderer,
                    handle,
                    width,
                    height,
                    &bytes,
                    kind as u32,
                );
                if written {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // Upload RGBA8 supplied through the all-f64 mesh scratch. Each u32 is
        // one little-endian texel: r | g<<8 | b<<16 | a<<24. This keeps raw
        // texture uploads callable from Perry without an unsafe array pointer.
        #[no_mangle]
        pub extern "C" fn bloom_load_texture_rgba8_scratch(
            width: f64,
            height: f64,
            kind: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_load_texture_rgba8_scratch", move || {
                let width = width as u32;
                let height = height as u32;
                let Some(texel_count) = width.checked_mul(height).map(|count| count as usize)
                else {
                    return 0.0;
                };
                let eng = engine();
                if width == 0 || height == 0 || eng.models.scratch_u32s().len() < texel_count {
                    return 0.0;
                }
                let mut bytes = Vec::with_capacity(texel_count * 4);
                for &texel in &eng.models.scratch_u32s()[..texel_count] {
                    bytes.extend_from_slice(&texel.to_le_bytes());
                }
                eng.models.mesh_scratch_reset();
                let $crate::engine::EngineState {
                    ref mut textures,
                    ref mut renderer,
                    ..
                } = *eng;
                textures.load_texture_rgba8(renderer, width, height, &bytes, kind as u32)
            })
        }

        // Bind a texture to one of a custom material's 2D slots (0: white again): 1 when bound.
        #[no_mangle]
        pub extern "C" fn bloom_set_material_texture(
            material: f64,
            slot: f64,
            texture: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_material_texture", move || {
                let eng = engine();
                let $crate::engine::EngineState {
                    ref textures,
                    ref mut renderer,
                    ..
                } = *eng;
                if textures.set_material_texture(renderer, material, slot, texture) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_unload_texture  [source: curated]
        #[no_mangle]
        pub extern "C" fn bloom_unload_texture(handle: f64) {
            $crate::ffi::guard("bloom_unload_texture", move || {
                let eng = engine();
                let $crate::engine::EngineState {
                    ref mut textures,
                    ref mut renderer,
                    ..
                } = *eng;
                textures.unload_texture(handle, renderer);
            })
        }

        // bloom_get_texture_width  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_texture_width(handle: f64) -> f64 {
            $crate::ffi::guard("bloom_get_texture_width", move || {
                let eng = engine();
                eng.textures
                    .get(handle)
                    .map(|t| t.width as f64)
                    .unwrap_or(0.0)
            })
        }

        // bloom_get_texture_height  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_texture_height(handle: f64) -> f64 {
            $crate::ffi::guard("bloom_get_texture_height", move || {
                let eng = engine();
                eng.textures
                    .get(handle)
                    .map(|t| t.height as f64)
                    .unwrap_or(0.0)
            })
        }

        // bloom_load_image  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_load_image(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_load_image", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                match std::fs::read(path) {
                    Ok(data) => engine().textures.load_image(&data),
                    Err(_) => 0.0,
                }
            })
        }

        // bloom_image_resize  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_image_resize(handle: f64, w: f64, h: f64) {
            $crate::ffi::guard("bloom_image_resize", move || {
                engine().textures.image_resize(handle, w as u32, h as u32);
            })
        }

        // bloom_image_crop  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_image_crop(handle: f64, x: f64, y: f64, w: f64, h: f64) {
            $crate::ffi::guard("bloom_image_crop", move || {
                engine()
                    .textures
                    .image_crop(handle, x as u32, y as u32, w as u32, h as u32);
            })
        }

        // bloom_image_flip_h  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_image_flip_h(handle: f64) {
            $crate::ffi::guard("bloom_image_flip_h", move || {
                engine().textures.image_flip_h(handle);
            })
        }

        // bloom_image_flip_v  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_image_flip_v(handle: f64) {
            $crate::ffi::guard("bloom_image_flip_v", move || {
                engine().textures.image_flip_v(handle);
            })
        }

        // bloom_load_texture_from_image  [source: curated]
        #[no_mangle]
        pub extern "C" fn bloom_load_texture_from_image(handle: f64) -> f64 {
            $crate::ffi::guard("bloom_load_texture_from_image", move || {
                let eng = engine();
                let $crate::engine::EngineState {
                    ref mut textures,
                    ref mut renderer,
                    ..
                } = *eng;
                textures.load_texture_from_image(handle, renderer)
            })
        }

        // bloom_gen_texture_mipmaps  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_gen_texture_mipmaps(_handle: f64) {
            $crate::ffi::guard("bloom_gen_texture_mipmaps", move || {
                // Mipmap generation is handled by the GPU texture creation pipeline
                // This is a no-op for now as wgpu handles mipmaps internally
            })
        }

        // bloom_load_shader  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_load_shader(source_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_load_shader", move || {
                let source = $crate::string_header::str_from_header(source_ptr);
                engine().renderer.load_custom_shader(source) as f64
            })
        }

        // bloom_load_music  [source: curated]
        #[no_mangle]
        pub extern "C" fn bloom_load_music(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_load_music", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                match std::fs::read(path) {
                    // Streams OGG/MP3 from the compressed bytes (background
                    // decode worker); WAV and wasm32 fully decode.
                    Ok(data) => engine().audio.load_music_bytes(path, data),
                    Err(_) => 0.0,
                }
            })
        }

        // bloom_write_file  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_write_file(path_ptr: *const u8, data_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_write_file", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str =
                    &$crate::install_paths::for_writing(path, bloom_resolve_asset_path(path));
                // A string that failed ABI validation must NOT be written as "" and
                // reported as a success. That is not a save, it is a deletion with a
                // thumbs-up, and it is exactly what happened to every world the
                // editor ever saved.
                let data = match $crate::string_header::try_str_from_header(data_ptr) {
                    Some(d) => d,
                    None => return 0.0,
                };
                match std::fs::write(path, data.as_bytes()) {
                    Ok(_) => 1.0,
                    Err(_) => 0.0,
                }
            })
        }

        // bloom_set_color_grade — load a colour-grade table (a strip PNG:
        // N*N wide, N high) and set its strength. An empty path removes the
        // grade. Returns 0 if the file is missing or not a strip.
        #[no_mangle]
        pub extern "C" fn bloom_set_color_grade(path_ptr: *const u8, strength: f64) -> f64 {
            $crate::ffi::guard("bloom_set_color_grade", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                if path.is_empty() {
                    engine().renderer.clear_color_grade();
                    return 1.0;
                }
                let path: &str = &bloom_resolve_asset_path(path);
                match std::fs::read(path) {
                    Ok(data)
                        if engine()
                            .renderer
                            .set_color_grade_lut(&data, strength as f32) =>
                    {
                        1.0
                    }
                    _ => 0.0,
                }
            })
        }

        // bloom_set_color_grade_strength — 0 = off, 1 = the grade as authored.
        #[no_mangle]
        pub extern "C" fn bloom_set_color_grade_strength(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_color_grade_strength", move || {
                engine().renderer.set_color_grade_strength(strength as f32);
            })
        }

        // bloom_write_color_grade_neutral — write the neutral strip of edge
        // `size` as a PNG, the image to grade in an editor and load back.
        #[no_mangle]
        pub extern "C" fn bloom_write_color_grade_neutral(path_ptr: *const u8, size: f64) -> f64 {
            $crate::ffi::guard("bloom_write_color_grade_neutral", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str =
                    &$crate::install_paths::for_writing(path, bloom_resolve_asset_path(path));
                if $crate::renderer::write_color_grade_neutral(path, size as u32) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_set_crash_report_path — where a panic or a fatal signal
        // writes its report (appended). The game reads the file on its next
        // launch and clears it. Empty = no file; stderr always gets it.
        #[no_mangle]
        pub extern "C" fn bloom_set_crash_report_path(path_ptr: *const u8) {
            $crate::ffi::guard("bloom_set_crash_report_path", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                if path.is_empty() {
                    $crate::crash::set_report_path("");
                } else {
                    let resolved: &str =
                        &$crate::install_paths::for_writing(path, bloom_resolve_asset_path(path));
                    $crate::crash::set_report_path(resolved);
                }
            })
        }

        // bloom_launch_process  [EN-048]
        //
        // Perry's `child_process.spawn` COMPILES and then does nothing — it returns a
        // child with an undefined pid and no process is started. So a tool that wants
        // to launch another program (the editor's play-in-editor: save the level, run
        // the game on it) has nowhere to go.
        //
        // Fire-and-forget by design. The caller is a GUI that must not block on, or
        // die with, the thing it launched: close the game, and you are back in the
        // editor with your undo history intact.
        //
        // `args` is newline-separated. Not shell-escaped and not shell-interpreted —
        // there is no shell here, which is also why there is nothing to inject into.
        #[no_mangle]
        pub extern "C" fn bloom_launch_process(
            cmd_ptr: *const u8,
            args_ptr: *const u8,
            cwd_ptr: *const u8,
        ) -> f64 {
            $crate::ffi::guard("bloom_launch_process", move || {
                let cmd = $crate::string_header::str_from_header(cmd_ptr);
                if cmd.is_empty() {
                    return 0.0;
                }
                let args = $crate::string_header::str_from_header(args_ptr);
                let cwd = $crate::string_header::str_from_header(cwd_ptr);

                // Resolve the program against `cwd` when it is a bare name.
                //
                // Rust's `Command::current_dir` sets the CHILD's working directory --
                // it does NOT affect how the program is FOUND, which happens in the
                // parent's context. So launching "main.exe" with cwd "<project>"
                // fails with "program not found" even though main.exe is sitting
                // right there in <project>. Which is exactly what it did.
                let bare = !cmd
                    .chars()
                    .any(|ch| ch == '/' || ch == std::path::MAIN_SEPARATOR);
                let resolved: std::path::PathBuf = if !cwd.is_empty() && bare {
                    std::path::Path::new(cwd).join(cmd)
                } else {
                    std::path::PathBuf::from(cmd)
                };
                let mut c = std::process::Command::new(&resolved);
                for a in args.split('\n') {
                    if !a.is_empty() {
                        c.arg(a);
                    }
                }
                if !cwd.is_empty() {
                    c.current_dir(cwd);
                }
                // Detach: we never wait on it, and we do not want its output in ours.
                c.stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null());
                let r = c.spawn();
                match r {
                    Ok(child) => child.id() as f64,
                    Err(_) => 0.0,
                }
            })
        }

        // Perry native executables do not expose Node's `process` global.
        // Keep argv access in the engine ABI so command-line tools work on
        // every native host without runtime-specific globals.
        #[no_mangle]
        pub extern "C" fn bloom_command_line_arg_count() -> f64 {
            std::env::args_os().count() as f64
        }

        #[no_mangle]
        pub extern "C" fn bloom_command_line_arg(index: f64) -> *const u8 {
            let value = std::env::args_os()
                .nth(index.max(0.0) as usize)
                .map(|value| value.to_string_lossy().into_owned())
                .unwrap_or_default();
            $crate::string_header::alloc_perry_string(&value)
        }

        // The user's preferred languages (BCP 47, most preferred first), for
        // navigator.languages and game translations; see locale.rs.
        #[no_mangle]
        pub extern "C" fn bloom_preferred_language_count() -> f64 {
            $crate::locale::preferred_languages().len() as f64
        }

        #[no_mangle]
        pub extern "C" fn bloom_preferred_language(index: f64) -> *const u8 {
            let value = $crate::locale::preferred_languages()
                .into_iter()
                .nth(index.max(0.0) as usize)
                .unwrap_or_default();
            $crate::string_header::alloc_perry_string(&value)
        }

        // bloom_file_exists  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_file_exists(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_file_exists", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                if std::path::Path::new(path).exists() {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_read_file  [source: curated]
        #[no_mangle]
        pub extern "C" fn bloom_read_file(path_ptr: *const u8) -> *const u8 {
            $crate::ffi::guard("bloom_read_file", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                // (UTF-8; a BOM dropped, bad bytes as U+FFFD, as on the web: text_file.rs)
                match std::fs::read(path) {
                    Ok(bytes) => $crate::string_header::alloc_perry_string(
                        &$crate::text_file::decode_text(bytes, path),
                    ),
                    Err(_) => $crate::string_header::alloc_perry_string(""),
                }
            })
        }

        // bloom_load_render_texture  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_load_render_texture(width: f64, height: f64) -> f64 {
            $crate::ffi::guard("bloom_load_render_texture", move || {
                let w = width as u32;
                let h = height as u32;
                let eng = engine();
                let rt_handle = eng.textures.load_render_texture(w, h);

                // Create the GPU texture via the renderer's public method.
                let (bind_group_idx, _tex_vec_idx) = eng.renderer.create_render_texture(w, h);

                // Register as a texture handle so drawTexture can sample it.
                let tex_handle = eng.textures.textures.alloc($crate::textures::TextureData {
                    bind_group_idx,
                    width: w,
                    height: h,
                });
                eng.textures
                    .set_render_texture_handle(rt_handle, tex_handle);

                rt_handle
            })
        }

        // Explicit render-target color treatment for compatibility renderers:
        // 0=sRGB RGBA8, 1=linear RGBA8, 2=linear RGBA16F.
        #[no_mangle]
        pub extern "C" fn bloom_load_render_texture_kind(
            width: f64,
            height: f64,
            kind: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_load_render_texture_kind", move || {
                let w = (width as u32).max(1);
                let h = (height as u32).max(1);
                let kind = (kind as u32).min(2);
                let eng = engine();
                let rt_handle = eng.textures.load_render_texture_kind(w, h);
                let (bind_group_idx, _) = eng.renderer.create_render_texture_kind(w, h, kind);
                let tex_handle = eng.textures.textures.alloc($crate::textures::TextureData {
                    bind_group_idx,
                    width: w,
                    height: h,
                });
                eng.textures
                    .set_render_texture_handle(rt_handle, tex_handle);
                rt_handle
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_render_texture_glsl(
            render_texture: f64,
            source_ptr: *const u8,
        ) -> f64 {
            $crate::ffi::guard("bloom_render_texture_glsl", move || {
                let source = $crate::string_header::str_from_header(source_ptr);
                let eng = engine();
                let Some(rt) = eng.textures.render_textures.get(render_texture) else {
                    return 0.0;
                };
                let Some(texture) = eng.textures.textures.get(rt.texture_handle) else {
                    return 0.0;
                };
                match eng
                    .renderer
                    .render_glsl_fragment_to_texture(texture.bind_group_idx as usize, source)
                {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("[compat-glsl] {error}");
                        0.0
                    }
                }
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_render_texture_sobel(
            render_texture: f64,
            source_texture: f64,
            strength: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_render_texture_sobel", move || {
                let eng = engine();
                let Some(rt) = eng.textures.render_textures.get(render_texture) else {
                    return 0.0;
                };
                let Some(target) = eng.textures.textures.get(rt.texture_handle) else {
                    return 0.0;
                };
                let Some(source) = eng.textures.textures.get(source_texture) else {
                    return 0.0;
                };
                match eng.renderer.render_sobel_to_texture(
                    target.bind_group_idx as usize,
                    source.bind_group_idx as usize,
                    strength as f32,
                ) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("[compat-sobel] {error}");
                        0.0
                    }
                }
            })
        }

        // bloom_unload_render_texture  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_unload_render_texture(handle: f64) {
            $crate::ffi::guard("bloom_unload_render_texture", move || {
                engine().textures.unload_render_texture(handle);
            })
        }

        // bloom_stage_texture  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_stage_texture(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_stage_texture", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                match std::fs::read(path) {
                    Ok(data) => $crate::staging::decode_and_stage_texture(&data),
                    Err(_) => 0.0,
                }
            })
        }

        // bloom_stage_sound  [source: curated]
        #[no_mangle]
        pub extern "C" fn bloom_stage_sound(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_stage_sound", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                let data = match std::fs::read(path) {
                    Ok(d) => d,
                    Err(_) => return 0.0,
                };
                match $crate::audio::decode_audio(path, &data) {
                    Some(s) => $crate::staging::stage_sound(s),
                    None => 0.0,
                }
            })
        }

        // bloom_commit_texture  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_commit_texture(staging_handle: f64) -> f64 {
            $crate::ffi::guard("bloom_commit_texture", move || {
                let staged = match $crate::staging::take_texture(staging_handle) {
                    Some(s) => s,
                    None => return 0.0,
                };
                let eng = engine();
                let bind_group_idx = staged.register(&mut eng.renderer);
                eng.textures.textures.alloc($crate::textures::TextureData {
                    bind_group_idx,
                    width: staged.width,
                    height: staged.height,
                })
            })
        }

        // bloom_commit_sound  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_commit_sound(staging_handle: f64) -> f64 {
            $crate::ffi::guard(
                "bloom_commit_sound",
                move || match $crate::staging::take_sound(staging_handle) {
                    Some(sd) => engine().audio.load_sound(sd),
                    None => 0.0,
                },
            )
        }

        // bloom_commit_music  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_commit_music(staging_handle: f64) -> f64 {
            $crate::ffi::guard(
                "bloom_commit_music",
                move || match $crate::staging::take_sound(staging_handle) {
                    Some(sd) => engine().audio.load_music(sd),
                    None => 0.0,
                },
            )
        }
    };
}
