//! 2D/3D immediate-mode drawing, render modes, text.
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_draw {
    () => {
        // bloom_clear_background  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_clear_background(r: f64, g: f64, b: f64, a: f64) {
            $crate::ffi::guard("bloom_clear_background", move || {
                engine().renderer.set_clear_color(r, g, b, a);
            })
        }

        // bloom_draw_line  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_line(
            x1: f64,
            y1: f64,
            x2: f64,
            y2: f64,
            thickness: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_line", move || {
                engine()
                    .renderer
                    .draw_line(x1, y1, x2, y2, thickness, r, g, b, a);
            })
        }

        // bloom_draw_rect  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_rect(
            x: f64,
            y: f64,
            w: f64,
            h: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_rect", move || {
                engine().renderer.draw_rect(x, y, w, h, r, g, b, a);
            })
        }

        // bloom_draw_rect_lines  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_rect_lines(
            x: f64,
            y: f64,
            w: f64,
            h: f64,
            thickness: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_rect_lines", move || {
                engine()
                    .renderer
                    .draw_rect_lines(x, y, w, h, thickness, r, g, b, a);
            })
        }

        // bloom_draw_circle  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_circle(
            cx: f64,
            cy: f64,
            radius: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_circle", move || {
                engine().renderer.draw_circle(cx, cy, radius, r, g, b, a);
            })
        }

        // bloom_draw_circle_lines  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_circle_lines(
            cx: f64,
            cy: f64,
            radius: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_circle_lines", move || {
                engine()
                    .renderer
                    .draw_circle_lines(cx, cy, radius, r, g, b, a);
            })
        }

        // bloom_draw_triangle  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_triangle(
            x1: f64,
            y1: f64,
            x2: f64,
            y2: f64,
            x3: f64,
            y3: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_triangle", move || {
                engine()
                    .renderer
                    .draw_triangle(x1, y1, x2, y2, x3, y3, r, g, b, a);
            })
        }

        // bloom_draw_poly  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_poly(
            cx: f64,
            cy: f64,
            sides: f64,
            radius: f64,
            rotation: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_poly", move || {
                engine()
                    .renderer
                    .draw_poly(cx, cy, sides, radius, rotation, r, g, b, a);
            })
        }

        // bloom_draw_text  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_text(
            text_ptr: *const u8,
            x: f64,
            y: f64,
            size: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_text", move || {
                let text = $crate::string_header::str_from_header(text_ptr);
                let eng = engine();
                // Need to split borrow: take text out temporarily
                let mut text_renderer =
                    std::mem::replace(&mut eng.text, $crate::text_renderer::TextRenderer::empty());
                text_renderer.draw_text(&mut eng.renderer, text, x, y, size as u32, r, g, b, a);
                eng.text = text_renderer;
            })
        }

        // bloom_measure_text  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_measure_text(text_ptr: *const u8, size: f64) -> f64 {
            $crate::ffi::guard("bloom_measure_text", move || {
                let text = $crate::string_header::str_from_header(text_ptr);
                engine().text.measure_text(text, size as u32)
            })
        }

        // bloom_text_line_breaks  [source: shared]: the places where a line of the text may end
        // (text_breaks.rs); returns how many, for bloom_text_line_break_at / _mandatory to read.
        #[no_mangle]
        pub extern "C" fn bloom_text_line_breaks(text_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_text_line_breaks", move || {
                let text = $crate::string_header::str_from_header(text_ptr);
                $crate::text_breaks::ask(text) as f64
            })
        }

        // bloom_text_line_break_at: break `index`'s position in UTF-16 code units; -1 past the last.
        #[no_mangle]
        pub extern "C" fn bloom_text_line_break_at(index: f64) -> f64 {
            $crate::ffi::guard("bloom_text_line_break_at", move || {
                $crate::text_breaks::at(index.max(0.0) as usize).map_or(-1.0, |b| f64::from(b.at))
            })
        }

        // bloom_text_line_break_mandatory: 1 when the line must end there (after a line feed).
        #[no_mangle]
        pub extern "C" fn bloom_text_line_break_mandatory(index: f64) -> f64 {
            $crate::ffi::guard("bloom_text_line_break_mandatory", move || {
                let found = $crate::text_breaks::at(index.max(0.0) as usize);
                f64::from(u8::from(found.is_some_and(|b| b.mandatory)))
            })
        }

        // bloom_draw_text_wrapped  [source: shared]: the text wrapped to max_width (text_wrap.rs), a
        // line every line_height down; returns how many lines. Font 0 is the default font.
        #[no_mangle]
        pub extern "C" fn bloom_draw_text_wrapped(
            font_handle: f64,
            text_ptr: *const u8,
            x: f64,
            y: f64,
            size: f64,
            spacing: f64,
            max_width: f64,
            line_height: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_draw_text_wrapped", move || {
                let text = $crate::string_header::str_from_header(text_ptr);
                let eng = engine();
                let mut text_renderer =
                    std::mem::replace(&mut eng.text, $crate::text_renderer::TextRenderer::empty());
                let lines = text_renderer.draw_text_wrapped(
                    &mut eng.renderer,
                    font_handle as usize,
                    text,
                    (x, y),
                    size as u32,
                    spacing as f32,
                    (max_width as f32, line_height),
                    (r, g, b, a),
                );
                eng.text = text_renderer;
                lines as f64
            })
        }

        // bloom_measure_text_wrapped  [source: shared]: how many lines the text takes wrapped to
        // max_width, as bloom_draw_text_wrapped draws it.
        #[no_mangle]
        pub extern "C" fn bloom_measure_text_wrapped(
            font_handle: f64,
            text_ptr: *const u8,
            size: f64,
            spacing: f64,
            max_width: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_measure_text_wrapped", move || {
                let text = $crate::string_header::str_from_header(text_ptr);
                let lines = engine().text.wrap_text(
                    font_handle as usize,
                    text,
                    size as u32,
                    spacing as f32,
                    max_width as f32,
                );
                lines.len() as f64
            })
        }

        // bloom_draw_text_ex  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_text_ex(
            font_handle: f64,
            text_ptr: *const u8,
            x: f64,
            y: f64,
            size: f64,
            spacing: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_text_ex", move || {
                let text = $crate::string_header::str_from_header(text_ptr);
                let eng = engine();
                let mut text_renderer =
                    std::mem::replace(&mut eng.text, $crate::text_renderer::TextRenderer::empty());
                text_renderer.draw_text_ex(
                    &mut eng.renderer,
                    font_handle as usize,
                    text,
                    x,
                    y,
                    size as u32,
                    spacing as f32,
                    r,
                    g,
                    b,
                    a,
                );
                eng.text = text_renderer;
            })
        }

        // bloom_measure_text_ex  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_measure_text_ex(
            font_handle: f64,
            text_ptr: *const u8,
            size: f64,
            spacing: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_measure_text_ex", move || {
                let text = $crate::string_header::str_from_header(text_ptr);
                engine().text.measure_text_ex(
                    font_handle as usize,
                    text,
                    size as u32,
                    spacing as f32,
                )
            })
        }

        // bloom_draw_texture  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_texture(
            handle: f64,
            x: f64,
            y: f64,
            tint_r: f64,
            tint_g: f64,
            tint_b: f64,
            tint_a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_texture", move || {
                let eng = engine();
                if let Some(tex) = eng.textures.get(handle) {
                    let bind_group_idx = tex.bind_group_idx;
                    eng.renderer
                        .draw_texture(bind_group_idx, x, y, tint_r, tint_g, tint_b, tint_a);
                }
            })
        }

        // bloom_draw_texture_rec  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_texture_rec(
            handle: f64,
            src_x: f64,
            src_y: f64,
            src_w: f64,
            src_h: f64,
            dst_x: f64,
            dst_y: f64,
            tint_r: f64,
            tint_g: f64,
            tint_b: f64,
            tint_a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_texture_rec", move || {
                let eng = engine();
                if let Some(tex) = eng.textures.get(handle) {
                    let bind_group_idx = tex.bind_group_idx;
                    eng.renderer.draw_texture_rec(
                        bind_group_idx,
                        src_x,
                        src_y,
                        src_w,
                        src_h,
                        dst_x,
                        dst_y,
                        tint_r,
                        tint_g,
                        tint_b,
                        tint_a,
                    );
                }
            })
        }

        // bloom_draw_texture_pro  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_texture_pro(
            handle: f64,
            src_x: f64,
            src_y: f64,
            src_w: f64,
            src_h: f64,
            dst_x: f64,
            dst_y: f64,
            dst_w: f64,
            dst_h: f64,
            origin_x: f64,
            origin_y: f64,
            rotation: f64,
            tint_r: f64,
            tint_g: f64,
            tint_b: f64,
            tint_a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_texture_pro", move || {
                let eng = engine();
                if let Some(tex) = eng.textures.get(handle) {
                    let bind_group_idx = tex.bind_group_idx;
                    eng.renderer.draw_texture_pro(
                        bind_group_idx,
                        src_x,
                        src_y,
                        src_w,
                        src_h,
                        dst_x,
                        dst_y,
                        dst_w,
                        dst_h,
                        origin_x,
                        origin_y,
                        rotation,
                        tint_r,
                        tint_g,
                        tint_b,
                        tint_a,
                    );
                }
            })
        }

        // bloom_begin_mode_2d  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_begin_mode_2d(
            offset_x: f64,
            offset_y: f64,
            target_x: f64,
            target_y: f64,
            rotation: f64,
            zoom: f64,
        ) {
            $crate::ffi::guard("bloom_begin_mode_2d", move || {
                engine().renderer.begin_mode_2d(
                    offset_x as f32,
                    offset_y as f32,
                    target_x as f32,
                    target_y as f32,
                    rotation as f32,
                    zoom as f32,
                );
            })
        }

        // bloom_end_mode_2d  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_end_mode_2d() {
            $crate::ffi::guard("bloom_end_mode_2d", move || {
                engine().renderer.end_mode_2d();
            })
        }

        // bloom_begin_mode_3d  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_begin_mode_3d(
            pos_x: f64,
            pos_y: f64,
            pos_z: f64,
            target_x: f64,
            target_y: f64,
            target_z: f64,
            up_x: f64,
            up_y: f64,
            up_z: f64,
            fovy: f64,
            projection: f64,
        ) {
            $crate::ffi::guard("bloom_begin_mode_3d", move || {
                engine().renderer.begin_mode_3d(
                    pos_x as f32,
                    pos_y as f32,
                    pos_z as f32,
                    target_x as f32,
                    target_y as f32,
                    target_z as f32,
                    up_x as f32,
                    up_y as f32,
                    up_z as f32,
                    fovy as f32,
                    projection as f32,
                );
            })
        }

        // bloom_end_mode_3d  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_end_mode_3d() {
            $crate::ffi::guard("bloom_end_mode_3d", move || {
                engine().renderer.end_mode_3d();
            })
        }

        // ---- split screen (renderer/split_views.rs) ----

        // bloom_set_split_view_count(n) — 0/1 one view (default), 2 halves
        // (top, bottom), 3-4 quarters. Returns the count now in effect.
        #[no_mangle]
        pub extern "C" fn bloom_set_split_view_count(n: f64) -> f64 {
            $crate::ffi::guard("bloom_set_split_view_count", move || {
                let r = &mut engine().renderer;
                r.set_split_view_count(n.max(0.0) as u32);
                r.split_view_count() as f64
            })
        }

        // bloom_get_split_view_count() — 0 when not split.
        #[no_mangle]
        pub extern "C" fn bloom_get_split_view_count() -> f64 {
            $crate::ffi::guard("bloom_get_split_view_count", move || {
                engine().renderer.split_view_count() as f64
            })
        }

        // bloom_set_split_view_camera(view, pos, target, up, fovy, projection)
        // — the camera view `view` renders with this frame and the next ones.
        #[no_mangle]
        pub extern "C" fn bloom_set_split_view_camera(
            view: f64,
            pos_x: f64,
            pos_y: f64,
            pos_z: f64,
            target_x: f64,
            target_y: f64,
            target_z: f64,
            up_x: f64,
            up_y: f64,
            up_z: f64,
            fovy: f64,
            projection: f64,
        ) {
            $crate::ffi::guard("bloom_set_split_view_camera", move || {
                engine().renderer.set_split_view_camera(
                    view.max(0.0) as u32,
                    $crate::renderer::split_views::SplitCamera {
                        pos: [pos_x as f32, pos_y as f32, pos_z as f32],
                        target: [target_x as f32, target_y as f32, target_z as f32],
                        up: [up_x as f32, up_y as f32, up_z as f32],
                        fovy: fovy as f32,
                        projection: projection as f32,
                        set: true,
                    },
                );
            })
        }

        // bloom_get_split_view_rect(view, part) — the view's rectangle in
        // screen (2D overlay) units: part 0 x, 1 y, 2 width, 3 height. The
        // whole screen when not split.
        #[no_mangle]
        pub extern "C" fn bloom_get_split_view_rect(view: f64, part: f64) -> f64 {
            $crate::ffi::guard("bloom_get_split_view_rect", move || {
                let r = engine()
                    .renderer
                    .split_view_rect_logical(view.max(0.0) as u32);
                r[(part.max(0.0) as usize).min(3)] as f64
            })
        }

        // bloom_draw_cube  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_cube(
            x: f64,
            y: f64,
            z: f64,
            w: f64,
            h: f64,
            d: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_cube", move || {
                engine().renderer.draw_cube(x, y, z, w, h, d, r, g, b, a);
            })
        }

        // bloom_draw_cube_wires  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_cube_wires(
            x: f64,
            y: f64,
            z: f64,
            w: f64,
            h: f64,
            d: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_cube_wires", move || {
                engine()
                    .renderer
                    .draw_cube_wires(x, y, z, w, h, d, r, g, b, a);
            })
        }

        // bloom_draw_sphere  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_sphere(
            cx: f64,
            cy: f64,
            cz: f64,
            radius: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_sphere", move || {
                engine()
                    .renderer
                    .draw_sphere(cx, cy, cz, radius, r, g, b, a);
            })
        }

        // bloom_draw_sphere_wires  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_sphere_wires(
            cx: f64,
            cy: f64,
            cz: f64,
            radius: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_sphere_wires", move || {
                engine()
                    .renderer
                    .draw_sphere_wires(cx, cy, cz, radius, r, g, b, a);
            })
        }

        // bloom_draw_cylinder  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_cylinder(
            x: f64,
            y: f64,
            z: f64,
            radius_top: f64,
            radius_bottom: f64,
            height: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_cylinder", move || {
                engine().renderer.draw_cylinder(
                    x,
                    y,
                    z,
                    radius_top,
                    radius_bottom,
                    height,
                    r,
                    g,
                    b,
                    a,
                );
            })
        }

        // bloom_draw_plane  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_plane(
            cx: f64,
            cy: f64,
            cz: f64,
            w: f64,
            d: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_plane", move || {
                engine().renderer.draw_plane(cx, cy, cz, w, d, r, g, b, a);
            })
        }

        // bloom_draw_grid  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_grid(slices: f64, spacing: f64) {
            $crate::ffi::guard("bloom_draw_grid", move || {
                engine().renderer.draw_grid(slices as i32, spacing);
            })
        }

        // bloom_draw_ray  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_draw_ray(
            origin_x: f64,
            origin_y: f64,
            origin_z: f64,
            dir_x: f64,
            dir_y: f64,
            dir_z: f64,
            r: f64,
            g: f64,
            b: f64,
            a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_ray", move || {
                engine().renderer.draw_ray(
                    origin_x, origin_y, origin_z, dir_x, dir_y, dir_z, r, g, b, a,
                );
            })
        }

        // bloom_begin_texture_mode  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_begin_texture_mode(handle: f64) {
            $crate::ffi::guard("bloom_begin_texture_mode", move || {
                let eng = engine();
                let (w, h, bg_idx) = match eng.textures.render_textures.get(handle) {
                    Some(rt) => {
                        let tex_handle = rt.texture_handle;
                        match eng.textures.textures.get(tex_handle) {
                            Some(td) => (rt.width, rt.height, td.bind_group_idx as usize),
                            None => return,
                        }
                    }
                    None => return,
                };
                if let Some(texture) = eng.renderer.get_texture_ref(bg_idx) {
                    // We need to call begin_texture_mode with a reference to the texture,
                    // but get_texture_ref borrows renderer immutably. Clone the texture view
                    // data we need first, then call the mutable method.
                    let color_view =
                        texture.create_view(&$crate::gpu::TextureViewDescriptor::default());
                    // Create depth texture for this RT.
                    let depth_tex =
                        eng.renderer
                            .device
                            .create_texture(&$crate::gpu::TextureDescriptor {
                                label: Some("rt_depth"),
                                size: $crate::gpu::Extent3d {
                                    width: w,
                                    height: h,
                                    depth_or_array_layers: 1,
                                },
                                mip_level_count: 1,
                                sample_count: 1,
                                dimension: $crate::gpu::TextureDimension::D2,
                                format: $crate::gpu::TextureFormat::Depth32Float,
                                usage: $crate::gpu::TextureUsages::RENDER_ATTACHMENT,
                                view_formats: &[],
                            });
                    let depth_view =
                        depth_tex.create_view(&$crate::gpu::TextureViewDescriptor::default());
                    eng.renderer.rt_color_view = Some(color_view);
                    eng.renderer.rt_depth_view = Some(depth_view);
                    eng.renderer.rt_depth_texture = Some(depth_tex);
                    eng.renderer.rt_width = w;
                    eng.renderer.rt_height = h;
                }
            })
        }

        // bloom_end_texture_mode  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_end_texture_mode() {
            $crate::ffi::guard("bloom_end_texture_mode", move || {
                engine().renderer.end_texture_mode();
            })
        }
    };
}
