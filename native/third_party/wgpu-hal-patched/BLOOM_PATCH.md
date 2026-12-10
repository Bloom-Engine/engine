# wgpu-hal 29.0.1, patched for Bloom

Upstream crates.io `wgpu-hal` 29.0.1 (without its examples) with one change, in the Vulkan backend (search for
"Bloom patch"). Used through `[patch.crates-io]` by the platform crates that can run on Vulkan (android, linux,
windows) and by `bloom-shared`'s own tests. The version is the one their lock files already had. The Apple crates
keep the upstream crate: they only use its Metal backend, which behaves the same here.

## Framebuffers kept across frames (2026-12-10)

`src/vulkan/framebuffer_cache.rs` (new), used in `command.rs` (`make_framebuffer`, `make_temp_texture_view`),
`device.rs` (`create_texture_view`, `destroy_texture_view`, `destroy_texture`), `swapchain/native.rs` and `mod.rs`
(`DeviceShared`, `TextureView`).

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

### Swapchain images

wgpu's callers make a new view of the surface's texture every frame, and wgpu-core makes one of its own, so the
passes that draw to the screen (two per frame in Bloom) still cost a framebuffer each. Upstream also gives the image
a new identity with every acquisition. Now each image has one identity for the life of its swapchain
(`swapchain/native.rs`), and `create_texture_view` hands out one `VkImageView` per image and description, from the
device's cache. `destroy_texture_view` leaves those alone; `Swapchain::release_resources` destroys them, framebuffers
first, after the `vkDeviceWaitIdle` upstream already does there. That runs whenever the surface is configured anew
(resize, rotation) or goes away. A caller may still hold a `wgpu::TextureView` then: wgpu-core refuses to use one
whose surface texture was presented, and dropping it destroys nothing.

### How many are held

One framebuffer per combination of views, render pass and size drawn with, as long as all its views live, plus the
same per swapchain image. Replacing a target gives its framebuffers back. Nothing is evicted by age: a pass that is no
longer drawn keeps its framebuffers until its targets go.

Any other view the engine creates per frame still costs a framebuffer per frame. Keep views of render targets.

Tests: unit tests in `framebuffer_cache.rs` (`cargo test --lib --features vulkan` here), and
`native/shared/tests/framebuffer_lifetimes.rs` and `framebuffer_surface.rs`, which on Vulkan count the framebuffers
made and are meant to be run under the validation layer too. The layer is silent unless a settings file gives it a
log (`VK_LAYER_SETTINGS_PATH`; `debug_action = VK_DBG_LAYER_ACTION_LOG_MSG`, `log_filename`). Drop this copy when upstream keeps framebuffers across resets (30.0.1 does not).

## Metal objects by reference (2026-12-10)

`src/metal/mod.rs`: `raw_handle` on `Buffer`, `TextureView` and `AccelerationStructure`, as `Texture` has upstream, and `ON_SUBMIT`, a hook that sees command
buffers before they are committed, to time them, and
`ONE_AT_A_TIME`, which keeps those times apart. Only `bloom-shared`'s `metal-hybrid` test build calls them.

## Vulkan buffer by reference (2026-12-10)

`src/vulkan/mod.rs`: `raw_handle` on `Buffer`, as `Texture` and `TextureView` have upstream. Only `bloom-shared`'s
`vulkan-hybrid` test build calls it.
