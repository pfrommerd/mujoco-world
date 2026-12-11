macro_rules! object_types {
    ($($kind:ident = $code:literal, $tag:literal, $count:expr;)*) => {
        /// MuJoCo object type as stored in a compiled tuple.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(i32)]
        pub enum ObjectType {
            $($kind = $code,)*
        }

        impl ObjectType {
            pub(crate) fn from_code(code: i32) -> Option<Self> {
                match code {
                    $($code => Some(Self::$kind),)*
                    _ => None,
                }
            }

            #[cfg(feature = "rust-engine")]
            pub(crate) fn from_tag(tag: &str) -> Option<Self> {
                match tag {
                    $($tag => Some(Self::$kind),)*
                    _ => None,
                }
            }

            #[cfg(feature = "rust-engine")]
            pub(crate) fn count_field(self) -> Option<&'static str> {
                match self { $(Self::$kind => $count,)* }
            }
        }
    };
}

object_types! {
    Unknown = 0, "unknown", None;
    Body = 1, "body", Some("nbody");
    XBody = 2, "xbody", Some("nbody");
    Joint = 3, "joint", Some("njnt");
    Dof = 4, "dof", Some("nv");
    Geom = 5, "geom", Some("ngeom");
    Site = 6, "site", Some("nsite");
    Camera = 7, "camera", Some("ncam");
    Light = 8, "light", Some("nlight");
    Flex = 9, "flex", Some("nflex");
    Mesh = 10, "mesh", Some("nmesh");
    Skin = 11, "skin", Some("nskin");
    HeightField = 12, "hfield", Some("nhfield");
    Texture = 13, "texture", Some("ntex");
    Material = 14, "material", Some("nmat");
    Pair = 15, "pair", Some("npair");
    Exclude = 16, "exclude", Some("nexclude");
    Equality = 17, "equality", Some("neq");
    Tendon = 18, "tendon", Some("ntendon");
    Actuator = 19, "actuator", Some("nactuator");
    Sensor = 20, "sensor", Some("nsensor");
    Numeric = 21, "numeric", Some("nnumeric");
    Text = 22, "text", Some("ntext");
    Tuple = 23, "tuple", Some("ntuple");
    Keyframe = 24, "key", Some("nkey");
    Plugin = 25, "plugin", Some("nplugin");
    Frame = 100, "frame", None;
    Default = 101, "default", None;
    Model = 102, "model", None;
}

/// A typed object reference and its user-defined parameter in an MJCF tuple.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TupleElement {
    pub object_type: ObjectType,
    /// Index in the compiled model's table for this object type.
    pub object_id: i32,
    pub parameter: f64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct CustomData {
    pub text: Vec<(String, String)>,
    pub numeric: Vec<(String, Vec<f64>)>,
    pub tuples: Vec<(String, Vec<TupleElement>)>,
}
