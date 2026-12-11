//! Model-wide visual parameters from MuJoCo 4.0.1.

trait Field: Sized {
    fn decode(words: &mut impl Iterator<Item = u32>) -> Self;
    #[cfg(feature = "rust-engine")]
    fn encode(self, words: &mut Vec<u32>);
    #[cfg(feature = "rust-engine")]
    fn parse(raw: &str) -> Option<Self>;
}

macro_rules! scalar {
    ($ty:ty, $decode:expr, $encode:expr, $parse:expr) => {
        impl Field for $ty {
            fn decode(words: &mut impl Iterator<Item = u32>) -> Self {
                ($decode)(words.next().unwrap())
            }
            #[cfg(feature = "rust-engine")]
            fn encode(self, words: &mut Vec<u32>) {
                words.push(($encode)(self));
            }
            #[cfg(feature = "rust-engine")]
            fn parse(raw: &str) -> Option<Self> {
                ($parse)(raw.trim())
            }
        }
    };
}

scalar!(i32, |x| x as i32, |x| x as u32, |v: &str| v.parse().ok());
scalar!(bool, |x| x != 0, u32::from, |v: &str| v.parse().ok());
scalar!(f32, f32::from_bits, f32::to_bits, |v: &str| v
    .parse::<f32>()
    .ok()
    .filter(|x| x.is_finite()));

impl<const N: usize> Field for [f32; N] {
    fn decode(words: &mut impl Iterator<Item = u32>) -> Self {
        std::array::from_fn(|_| f32::decode(words))
    }
    #[cfg(feature = "rust-engine")]
    fn encode(self, words: &mut Vec<u32>) {
        words.extend(self.map(f32::to_bits));
    }
    #[cfg(feature = "rust-engine")]
    fn parse(raw: &str) -> Option<Self> {
        raw.split_whitespace()
            .map(<f32 as Field>::parse)
            .collect::<Option<Vec<_>>>()?
            .try_into()
            .ok()
    }
}

/// When the built-in camera headlight is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadlightMode {
    Off,
    On,
    Auto,
}
scalar!(
    HeadlightMode,
    |x| match x {
        0 => Self::Off,
        1 => Self::On,
        _ => Self::Auto,
    },
    |mode| match mode {
        Self::Off => 0,
        Self::On => 1,
        Self::Auto => 2,
    },
    |v| match v {
        "false" | "0" => Some(Self::Off),
        "true" | "1" => Some(Self::On),
        "auto" | "2" => Some(Self::Auto),
        _ => None,
    }
);

macro_rules! settings {
    ($($group:ident: $Group:ident { $($field:ident: $ty:ty = $default:expr),+ $(,)? }),+ $(,)?) => {
        /// Model-wide visual parameters, grouped as in MJCF.
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        pub struct VisualSettings { $(pub $group: $Group),+ }

        $(
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $Group { $(pub $field: $ty),+ }

        impl Default for $Group {
            fn default() -> Self {
                Self { $($field: $default),+ }
            }
        }
        )+

        impl VisualSettings {
            pub(crate) const BYTE_SIZE: usize = 632;

            pub(crate) fn decode(input: &[u8], decode_word: fn([u8; 4]) -> u32) -> Self {
                assert_eq!(input.len(), Self::BYTE_SIZE);
                let mut words = input.chunks_exact(4).map(|chunk| decode_word(chunk.try_into().unwrap()));
                Self { $($group: $Group { $($field: <$ty>::decode(&mut words)),+ }),+ }
            }

            #[cfg(feature = "rust-engine")]
            pub(crate) fn encode(&self, output: &mut [u8]) {
                let mut words = Vec::with_capacity(Self::BYTE_SIZE / 4);
                $( $( self.$group.$field.encode(&mut words); )+ )+
                assert_eq!(output.len(), words.len() * 4);
                for (word, bytes) in words.into_iter().zip(output.chunks_exact_mut(4)) {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
            }

            #[cfg(feature = "rust-engine")]
            pub(crate) fn is_group(group: &str) -> bool {
                matches!(group, $(stringify!($group))|+)
            }

            #[cfg(feature = "rust-engine")]
            pub(crate) fn set(&mut self, group: &str, field: &str, value: &str) -> Result<(), String> {
                $( $( if (group, field) == (stringify!($group), stringify!($field)) {
                    self.$group.$field = <$ty as Field>::parse(value)
                        .ok_or_else(|| format!("Invalid visual {group} attribute {field}={value:?}"))?;
                    return Ok(());
                } )+ )+
                Err(format!("Unknown visual {group} attribute {field:?}"))
            }
        }
    };
}

settings! {
    global: VisualGlobal {
        cameraid: i32 = -1, orthographic: bool = false, fovy: f32 = 45., ipd: f32 = 0.068,
        azimuth: f32 = 90., elevation: f32 = -45., linewidth: f32 = 1., glow: f32 = 0.3,
        realtime: f32 = 1., offwidth: i32 = 640, offheight: i32 = 480,
        ellipsoidinertia: bool = false, bvactive: bool = false,
    },
    quality: VisualQuality {
        shadowsize: i32 = 4096, offsamples: i32 = 4, numslices: i32 = 28, numstacks: i32 = 16,
        numquads: i32 = 4,
    },
    headlight: VisualHeadlight {
        ambient: [f32; 3] = [0.1; 3], diffuse: [f32; 3] = [0.4; 3],
        specular: [f32; 3] = [0.5; 3], active: HeadlightMode = HeadlightMode::Auto,
    },
    map: VisualMap {
        stiffness: f32 = 100., stiffnessrot: f32 = 500., force: f32 = 0.005, torque: f32 = 0.1,
        alpha: f32 = 0.3, fogstart: f32 = 3., fogend: f32 = 10., znear: f32 = 0.01,
        zfar: f32 = 50., haze: f32 = 0.3, shadowclip: f32 = 1., shadowscale: f32 = 0.6,
        actuatortendon: f32 = 2.,
    },
    scale: VisualScale {
        forcewidth: f32 = 0.1, contactwidth: f32 = 0.3, contactheight: f32 = 0.1,
        connect: f32 = 0.2, com: f32 = 0.4, camera: f32 = 0.3, light: f32 = 0.3,
        selectpoint: f32 = 0.2, jointlength: f32 = 1., jointwidth: f32 = 0.1,
        actuatorlength: f32 = 0.7, actuatorwidth: f32 = 0.2, framelength: f32 = 1.,
        framewidth: f32 = 0.1, constraint: f32 = 0.1, slidercrank: f32 = 0.2,
        frustum: f32 = 10.,
    },
    rgba: VisualColors {
        fog: [f32; 4] = [0., 0., 0., 1.], haze: [f32; 4] = [1.; 4],
        force: [f32; 4] = [1., 0.5, 0.5, 1.], inertia: [f32; 4] = [0.8, 0.2, 0.2, 0.6],
        joint: [f32; 4] = [0.2, 0.6, 0.8, 1.], actuator: [f32; 4] = [0.2, 0.25, 0.2, 1.],
        actuatornegative: [f32; 4] = [0.2, 0.6, 0.9, 1.], actuatorpositive: [f32; 4] = [0.9, 0.4, 0.2, 1.],
        com: [f32; 4] = [0.9, 0.9, 0.9, 1.], camera: [f32; 4] = [0.6, 0.9, 0.6, 1.],
        light: [f32; 4] = [0.6, 0.6, 0.9, 1.], selectpoint: [f32; 4] = [0.9, 0.9, 0.1, 1.],
        connect: [f32; 4] = [0.2, 0.2, 0.8, 1.], contactpoint: [f32; 4] = [0.9, 0.6, 0.2, 1.],
        contactforce: [f32; 4] = [0.7, 0.9, 0.9, 1.], contactfriction: [f32; 4] = [0.9, 0.8, 0.4, 1.],
        contacttorque: [f32; 4] = [0.9, 0.7, 0.9, 1.], contactgap: [f32; 4] = [0.5, 0.8, 0.9, 1.],
        rangefinder: [f32; 4] = [1., 1., 0.1, 1.], constraint: [f32; 4] = [0.9, 0., 0., 1.],
        slidercrank: [f32; 4] = [0.5, 0.3, 0.8, 1.], crankbroken: [f32; 4] = [0.9, 0., 0., 1.],
        frustum: [f32; 4] = [1., 1., 0., 0.2], bv: [f32; 4] = [0., 1., 0., 0.5],
        bvactive: [f32; 4] = [1., 0., 0., 0.5],
    },
}

/// Scene statistics in the reference pose, including any authored MJCF overrides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneStatistics {
    pub mean_inertia: f64,
    pub mean_mass: f64,
    pub mean_size: f64,
    pub extent: f64,
    pub center: [f64; 3],
}

impl Default for SceneStatistics {
    fn default() -> Self {
        Self {
            mean_inertia: 1.,
            mean_mass: 1.,
            mean_size: 0.2,
            extent: 2.,
            center: [0.; 3],
        }
    }
}
