//! Built-in sensor metadata shared by the Rust MJCF compiler and MJB codec.
use crate::mjcf::Model;

pub(crate) const DISABLE_SENSOR: i32 = 1 << 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectType {
    World = 0,
    Body = 1,
    XBody = 2,
    Joint = 3,
    Geom = 5,
    Site = 6,
    Camera = 7,
    Tendon = 18,
    Actuator = 19,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Object {
    pub kind: ObjectType,
    pub id: usize,
}

impl Object {
    pub(crate) fn kind_from_code(code: i32) -> Option<ObjectType> {
        use ObjectType::*;
        [
            World, Body, XBody, Joint, Geom, Site, Camera, Tendon, Actuator,
        ]
        .into_iter()
        .find(|kind| *kind as i32 == code)
    }

    pub(crate) fn frame_type(name: &str) -> Option<ObjectType> {
        use ObjectType::*;
        match name {
            "body" => Some(Body),
            "xbody" => Some(XBody),
            "geom" => Some(Geom),
            "site" => Some(Site),
            "camera" => Some(Camera),
            _ => None,
        }
    }

    pub(crate) fn is_frame(self) -> bool {
        use ObjectType::*;
        matches!(self.kind, Body | XBody | Geom | Site | Camera)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    Single(ObjectType, &'static str),
    Frame { reference: bool },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Metadata {
    pub code: i32,
    pub tag: &'static str,
    pub stage: i32,
    pub dimension: usize,
    pub datatype: i32,
    pub target: Target,
}

macro_rules! sensors {
    ($( $variant:ident, $tag:literal, $code:literal, $stage:literal, $dimension:literal, $datatype:literal, $target:expr; )*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum SensorKind { $($variant),* }

        impl SensorKind {
            pub(crate) fn metadata(self) -> Metadata {
                use ObjectType::*;
                use Target::*;
                match self {
                    $( Self::$variant => Metadata { code: $code, tag: $tag, stage: $stage, dimension: $dimension, datatype: $datatype, target: $target }, )*
                }
            }

            pub(crate) fn from_tag(tag: &str) -> Option<Self> {
                match tag { $( $tag => Some(Self::$variant), )* _ => None }
            }

            pub(crate) fn from_code(code: i32) -> Option<Self> {
                match code { $( $code => Some(Self::$variant), )* _ => None }
            }
        }
    }
}

sensors! {
    Accelerometer, "accelerometer", 1, 3, 3, 0, Single(Site, "site");
    Velocimeter, "velocimeter", 2, 2, 3, 0, Single(Site, "site");
    Gyro, "gyro", 3, 2, 3, 0, Single(Site, "site");
    Magnetometer, "magnetometer", 6, 1, 3, 0, Single(Site, "site");
    JointPosition, "jointpos", 9, 1, 1, 0, Single(Joint, "joint");
    JointVelocity, "jointvel", 10, 2, 1, 0, Single(Joint, "joint");
    TendonPosition, "tendonpos", 11, 1, 1, 0, Single(Tendon, "tendon");
    TendonVelocity, "tendonvel", 12, 2, 1, 0, Single(Tendon, "tendon");
    ActuatorPosition, "actuatorpos", 13, 1, 1, 0, Single(Actuator, "actuator");
    ActuatorVelocity, "actuatorvel", 14, 2, 1, 0, Single(Actuator, "actuator");
    ActuatorForce, "actuatorfrc", 15, 3, 1, 0, Single(Actuator, "actuator");
    JointActuatorForce, "jointactuatorfrc", 16, 3, 1, 0, Single(Joint, "joint");
    TendonActuatorForce, "tendonactuatorfrc", 17, 3, 1, 0, Single(Tendon, "tendon");
    BallQuaternion, "ballquat", 18, 1, 4, 3, Single(Joint, "joint");
    BallAngularVelocity, "ballangvel", 19, 2, 3, 0, Single(Joint, "joint");
    JointLimitPosition, "jointlimitpos", 20, 1, 1, 0, Single(Joint, "joint");
    JointLimitVelocity, "jointlimitvel", 21, 2, 1, 0, Single(Joint, "joint");
    JointLimitForce, "jointlimitfrc", 22, 3, 1, 0, Single(Joint, "joint");
    TendonLimitPosition, "tendonlimitpos", 23, 1, 1, 0, Single(Tendon, "tendon");
    TendonLimitVelocity, "tendonlimitvel", 24, 2, 1, 0, Single(Tendon, "tendon");
    TendonLimitForce, "tendonlimitfrc", 25, 3, 1, 0, Single(Tendon, "tendon");
    FramePosition, "framepos", 26, 1, 3, 0, Frame { reference: true };
    FrameQuaternion, "framequat", 27, 1, 4, 3, Frame { reference: true };
    FrameXAxis, "framexaxis", 28, 1, 3, 2, Frame { reference: true };
    FrameYAxis, "frameyaxis", 29, 1, 3, 2, Frame { reference: true };
    FrameZAxis, "framezaxis", 30, 1, 3, 2, Frame { reference: true };
    FrameLinearVelocity, "framelinvel", 31, 2, 3, 0, Frame { reference: true };
    FrameAngularVelocity, "frameangvel", 32, 2, 3, 0, Frame { reference: true };
    FrameLinearAcceleration, "framelinacc", 33, 3, 3, 0, Frame { reference: false };
    FrameAngularAcceleration, "frameangacc", 34, 3, 3, 0, Frame { reference: false };
    SubtreeCom, "subtreecom", 35, 1, 3, 0, Single(Body, "body");
    SubtreeLinearVelocity, "subtreelinvel", 36, 2, 3, 0, Single(Body, "body");
    SubtreeAngularMomentum, "subtreeangmom", 37, 2, 3, 0, Single(Body, "body");
    Clock, "clock", 45, 1, 1, 0, Single(World, "");
}

#[derive(Clone, Debug)]
pub(crate) struct Sensor {
    pub name: String,
    pub kind: SensorKind,
    pub object: Object,
    pub reference: Option<Object>,
    pub address: usize,
    pub cutoff: f64,
    pub noise: f64,
    pub user: Vec<f64>,
}

impl Sensor {
    pub(crate) fn dimension(&self) -> usize {
        self.kind.metadata().dimension
    }

    pub(crate) fn validate(&self, model: &Model) -> Result<(), String> {
        use ObjectType::*;
        let valid_id = |object: Object| {
            object.id
                < match object.kind {
                    World => 0,
                    Body | XBody => model.bodies.len(),
                    Joint => model.joints.len(),
                    Geom => model.geoms.len(),
                    Site => model.sites.len(),
                    Camera => model.cameras.len(),
                    Actuator => model.actuators.len(),
                    Tendon => model.tendons.len(),
                }
                || object.kind == World && object.id == usize::MAX
        };
        let valid_type = match self.kind.metadata().target {
            Target::Single(kind, _) => self.object.kind == kind && self.reference.is_none(),
            Target::Frame { reference } => {
                self.object.is_frame()
                    && self
                        .reference
                        .is_none_or(|object| reference && object.is_frame())
            }
        };
        if !valid_type
            || !valid_id(self.object)
            || self.reference.is_some_and(|target| !valid_id(target))
        {
            return Err(format!("Invalid object for sensor {:?}", self.name));
        }
        if self.object.kind == Joint {
            let joint = &model.joints[self.object.id];
            use SensorKind::*;
            let valid = match self.kind {
                BallQuaternion | BallAngularVelocity => joint.kind == crate::JointKind::Ball,
                JointLimitPosition | JointLimitVelocity | JointLimitForce => joint.range.is_some(),
                _ => joint.dofs().len() == 1,
            };
            if !valid {
                return Err(format!(
                    "Invalid joint {:?} for sensor {}",
                    joint.name,
                    self.kind.metadata().tag
                ));
            }
        }
        if self.object.kind == Tendon
            && matches!(
                self.kind,
                SensorKind::TendonLimitPosition
                    | SensorKind::TendonLimitVelocity
                    | SensorKind::TendonLimitForce
            )
            && model.tendons[self.object.id].range.is_none()
        {
            return Err(format!("Sensor {:?} requires a limited tendon", self.name));
        }
        if self.kind.metadata().datatype >= 2 && self.cutoff > 0. {
            return Err("Unit-vector and quaternion sensors cannot use a cutoff".into());
        }
        if self.cutoff < 0. || self.noise < 0. {
            return Err("Sensor cutoff and noise must be nonnegative".into());
        }
        Ok(())
    }
}
