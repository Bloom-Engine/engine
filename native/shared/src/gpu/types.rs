//! Bloom's own vocabulary for GPU objects: what the renderer writes, whatever
//! the backend. A backend converts these once, when the object is created.

/// A debug label.
pub type Label<'a> = Option<&'a str>;

/// A set of flags with the operators the renderer uses.
macro_rules! flags {
    ($(#[$doc:meta])* $name:ident: $($(#[$flag_doc:meta])* $flag:ident = $bit:expr;)*) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name(u32);

        impl $name {
            $($(#[$flag_doc])* pub const $flag: Self = Self(1 << $bit);)*

            /// Every flag with its name.
            #[allow(dead_code)]
            pub(crate) const FLAGS: &'static [(&'static str, Self)] =
                &[$((stringify!($flag), Self::$flag)),*];

            pub const fn empty() -> Self {
                Self(0)
            }

            /// Every flag.
            pub const fn all() -> Self {
                Self(0 $(| 1 << $bit)*)
            }

            pub const fn bits(self) -> u32 {
                self.0
            }

            /// The flags of these bits; bits that are no flag are dropped.
            pub const fn from_bits_truncate(bits: u32) -> Self {
                Self(bits & Self::all().0)
            }

            pub const fn intersects(self, other: Self) -> bool {
                self.0 & other.0 != 0
            }

            /// Sets or clears `other`.
            pub fn set(&mut self, other: Self, on: bool) {
                if on {
                    self.0 |= other.0;
                } else {
                    self.0 &= !other.0;
                }
            }

            pub const fn union(self, other: Self) -> Self {
                Self(self.0 | other.0)
            }

            pub const fn contains(self, other: Self) -> bool {
                self.0 & other.0 == other.0
            }

            pub const fn is_empty(self) -> bool {
                self.0 == 0
            }
        }

        impl std::ops::BitOr for $name {
            type Output = Self;
            fn bitor(self, other: Self) -> Self {
                self.union(other)
            }
        }

        impl std::ops::BitAnd for $name {
            type Output = Self;
            fn bitand(self, other: Self) -> Self {
                Self(self.0 & other.0)
            }
        }

        impl std::ops::BitOrAssign for $name {
            fn bitor_assign(&mut self, other: Self) {
                *self = self.union(other);
            }
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let names = Self::FLAGS.iter().filter(|(_, flag)| self.contains(*flag));
                let names: Vec<_> = names.map(|(name, _)| *name).collect();
                write!(f, concat!(stringify!($name), "({})"), names.join(" | "))
            }
        }
    };
}

pub(super) use flags;

flags! {
    /// What a buffer may be used for.
    BufferUsages:
    MAP_READ = 0;
    MAP_WRITE = 1;
    COPY_SRC = 2;
    COPY_DST = 3;
    INDEX = 4;
    VERTEX = 5;
    UNIFORM = 6;
    STORAGE = 7;
    INDIRECT = 8;
    QUERY_RESOLVE = 9;
    /// Geometry an acceleration structure is built from.
    BLAS_INPUT = 10;
    /// Instances a top-level acceleration structure is built from.
    TLAS_INPUT = 11;
}

impl Default for BufferUsages {
    fn default() -> Self {
        Self::empty()
    }
}

#[derive(Clone, Debug)]
pub struct BufferDescriptor<'a> {
    pub label: Label<'a>,
    pub size: u64,
    pub usage: BufferUsages,
    pub mapped_at_creation: bool,
}

/// A buffer created with its contents; the size is rounded up to 4 bytes.
#[derive(Clone, Debug)]
pub struct BufferInitDescriptor<'a> {
    pub label: Label<'a>,
    pub contents: &'a [u8],
    pub usage: BufferUsages,
}
