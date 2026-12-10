# wgpu-hal 29.0.1, patched for Bloom

Upstream crates.io `wgpu-hal` 29.0.1 (without its examples) with one change, in the Vulkan backend (search for
"Bloom patch"). Used through `[patch.crates-io]` by the platform crates that can run on Vulkan (android, linux,
windows) and by `bloom-shared`'s own tests. The version is the one their lock files already had. The Apple crates
keep the upstream crate: they only use its Metal backend, which is unchanged here.

## Framebuffers kept across frames (2026-12-10)

`src/vulkan/framebuffer_cache.rs` (new), used in `command.rs` (`make_framebuffer`, `make_temp_texture_view`),
`device.rs` (`destroy_texture_view`, `destroy_texture`) and `mod.rs` (`DeviceShared`).

Upstream caches framebuffers in the command encoder and destroys them all in `reset_all`, which wgpu-core calls for
every encoder once its submission has finished. So every render pass of every frame creates a framebuffer and
destroys it again. On a Pixel 4a (Adreno 618) `vkCreateFramebuffer` and `vkDestroyFramebuffer` were 38% of the game
thread. The documentation at the top of upstream's `mod.rs` describes a cache on the device, emptied when a view is
removed; that is what this patch implements.

- The cache is on the device (`DeviceShared::framebuffers`, one mutex, locked once per render pass). Its keys hold
  the views' identities, which are never reused, not only their handles, which a driver may hand out again.
- `destroy_texture_view` destroys the framebuffers the view is in, then the view. This is safe where destroying the
  view is: a command buffer that uses the framebuffer uses all its views, and wgpu-core destroys a view only after
  the last submission that used it.
- The 2D views upstream makes for render passes into slices of 3D textures were kept per encoder, until the encoder
  itself went. They are on the device too and go with the texture (`destroy_texture`), framebuffers first.
- What is left is destroyed with the device, before the render passes.
- A failure of `vkCreateFramebuffer` is mapped to a `DeviceError` (upstream unwraps it in place; its caller still
  unwraps).

A view made anew every frame still costs a framebuffer every frame: the swapchain's view, and any view the engine
creates per frame. Keep views of render targets.

Tests: unit tests in `framebuffer_cache.rs` (`cargo test --lib --features vulkan` here), and
`native/shared/tests/framebuffer_lifetimes.rs`, which on Vulkan counts the framebuffers made and is meant to be run
under the validation layer too. Drop this copy when upstream keeps framebuffers across resets (30.0.1 does not).
