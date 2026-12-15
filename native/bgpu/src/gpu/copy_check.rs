//! WebGPU's rule for the aspect of a copy between a texture and a buffer, the same on every native
//! backend: the backends size such a copy by `block_copy_size(Some(aspect))`, and where WebGPU has
//! no bytes for the aspect there is nothing to size it by.

use super::{TextureAspect, TextureFormat};

/// Why WebGPU refuses a copy of `aspect` of `format` to or from a buffer (`write_texture`
/// included), if it does: the aspect has no bytes in a buffer. That is the depth of the "24plus"
/// formats (whose format is the device's choice: Vulkan's `DepthFormats`), and both aspects of a
/// depth-stencil format at once. A copy between textures is not this rule's.
pub(crate) fn refused(format: TextureFormat, aspect: TextureAspect) -> Option<String> {
    format.block_copy_size(Some(aspect)).is_none().then(|| {
        format!(
            "a copy of the {aspect:?} aspect of {format:?} to or from a buffer: WebGPU has no \
             bytes for it (copy one aspect, and not the depth of Depth24Plus formats)"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use TextureAspect as A;
    use TextureFormat as F;

    #[test]
    fn the_aspects_webgpu_copies_are_allowed_and_the_rest_refused() {
        for (format, aspect) in [
            (F::Rgba8Unorm, A::All),
            (F::Depth32Float, A::All),
            (F::Depth32Float, A::DepthOnly),
            (F::Depth24PlusStencil8, A::StencilOnly),
            (F::Depth32FloatStencil8, A::DepthOnly),
            (F::Depth32FloatStencil8, A::StencilOnly),
            (F::Stencil8, A::All),
        ] {
            assert_eq!(refused(format, aspect), None, "{format:?} {aspect:?}");
        }
        for (format, aspect) in [
            (F::Depth24Plus, A::All),
            (F::Depth24Plus, A::DepthOnly),
            (F::Depth24PlusStencil8, A::DepthOnly),
            (F::Depth24PlusStencil8, A::All),
            (F::Depth32FloatStencil8, A::All),
        ] {
            assert!(refused(format, aspect).is_some(), "{format:?} {aspect:?}");
        }
    }
}
