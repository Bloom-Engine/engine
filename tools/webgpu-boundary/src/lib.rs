//! One frame's commands, sent to JavaScript two ways: one import call per command, or one
//! buffer of words that JavaScript plays. The frame is described by counts, so both ways send
//! the same commands.
#[link(wasm_import_module = "gpu")]
extern "C" {
    fn begin_pass(target: u32, load: u32, r: f32, g: f32, b: f32, a: f32);
    fn set_pipeline(pipeline: u32);
    fn set_bind_group(index: u32, group: u32);
    fn draw(vertices: u32, instances: u32);
    fn end_pass();
    fn begin_compute();
    fn set_compute_pipeline(pipeline: u32);
    fn set_compute_bind_group(index: u32, group: u32);
    fn dispatch(x: u32, y: u32, z: u32);
    fn end_compute();
    fn write_buffer(buffer: u32, offset: u32, ptr: *const u8, len: u32);
    fn play(ptr: *const u32, words: u32);
    // The way generated bindings build a descriptor: one call per object and per field.
    fn obj_new() -> u32;
    fn arr_new() -> u32;
    fn set_ref(object: u32, key: u32, value: u32);
    fn set_enum(object: u32, key: u32, value: u32);
    fn set_num(object: u32, key: u32, value: f64);
    fn set_target(object: u32, key: u32, target: u32);
    fn arr_push(array: u32, value: u32);
    fn begin_pass_with(descriptor: u32);
    fn drop_ref(object: u32);
}

/// As `by_calls`, but a render pass's descriptor is built field by field across the boundary.
#[no_mangle]
pub extern "C" fn by_fields(passes: u32, draws: u32, computes: u32, writes: u32) {
    unsafe {
        for w in 0..writes {
            write_buffer(w % 8, 0, DATA.as_ptr(), 256);
        }
        for c in 0..computes {
            begin_compute();
            set_compute_pipeline(c % 2);
            set_compute_bind_group(0, c % 4);
            dispatch(1, 1, 1);
            end_compute();
        }
        for p in 0..passes {
            let descriptor = obj_new();
            let attachments = arr_new();
            let attachment = obj_new();
            set_target(attachment, 0, p % 4);
            set_enum(attachment, 1, 0);
            set_enum(attachment, 2, 1);
            let clear = obj_new();
            set_num(clear, 3, 0.1);
            set_num(clear, 4, 0.2);
            set_num(clear, 5, 0.3);
            set_num(clear, 6, 1.0);
            set_ref(attachment, 7, clear);
            arr_push(attachments, attachment);
            set_ref(descriptor, 8, attachments);
            begin_pass_with(descriptor);
            drop_ref(clear);
            drop_ref(attachment);
            drop_ref(attachments);
            drop_ref(descriptor);
            for d in 0..draws {
                if d % 16 == 0 {
                    set_pipeline((d / 16) % 2);
                    set_bind_group(0, 0);
                }
                set_bind_group(1, d % 4);
                draw(3, 1);
            }
            end_pass();
        }
    }
}

static mut WORDS: Vec<u32> = Vec::new();
static DATA: [u8; 256] = [7; 256];

#[no_mangle]
pub extern "C" fn by_calls(passes: u32, draws: u32, computes: u32, writes: u32) {
    unsafe {
        for w in 0..writes {
            write_buffer(w % 8, 0, DATA.as_ptr(), 256);
        }
        for c in 0..computes {
            begin_compute();
            set_compute_pipeline(c % 2);
            set_compute_bind_group(0, c % 4);
            dispatch(1, 1, 1);
            end_compute();
        }
        for p in 0..passes {
            begin_pass(p % 4, 1, 0.1, 0.2, 0.3, 1.0);
            for d in 0..draws {
                // A pipeline change every 16 draws, a bind group for every draw: a material's.
                if d % 16 == 0 {
                    set_pipeline((d / 16) % 2);
                    set_bind_group(0, 0);
                }
                set_bind_group(1, d % 4);
                draw(3, 1);
            }
            end_pass();
        }
    }
}

#[no_mangle]
pub extern "C" fn by_buffer(passes: u32, draws: u32, computes: u32, writes: u32) {
    unsafe {
        let words = &mut *core::ptr::addr_of_mut!(WORDS);
        words.clear();
        for w in 0..writes {
            words.extend_from_slice(&[11, w % 8, 0, DATA.as_ptr() as u32, 256]);
        }
        for c in 0..computes {
            words.extend_from_slice(&[6, 7, c % 2, 8, 0, c % 4, 9, 1, 1, 1, 10]);
        }
        for p in 0..passes {
            words.extend_from_slice(&[1, p % 4, 1, 0.1f32.to_bits(), 0.2f32.to_bits(), 0.3f32.to_bits(), 1.0f32.to_bits()]);
            for d in 0..draws {
                if d % 16 == 0 {
                    words.extend_from_slice(&[2, (d / 16) % 2, 3, 0, 0]);
                }
                words.extend_from_slice(&[3, 1, d % 4, 4, 3, 1]);
            }
            words.push(5);
        }
        play(words.as_ptr(), words.len() as u32);
    }
}
