//! Built-in sensor metadata shared by the Rust MJCF compiler and MJB codec.
use crate::{mjcf::Model, sampling::Sampling};

pub(crate) use crate::ObjectType;

pub(crate) const DISABLE_SENSOR: i32 = 1 << 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Object {
    pub kind: ObjectType,
    pub id: usize,
}

impl Object {
    pub(crate) const UNATTACHED: Self = Self {
        kind: ObjectType::Unknown,
        id: usize::MAX,
    };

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

    pub(crate) fn matches_body(self, model: &Model, mut body: usize) -> bool {
        if self.kind == ObjectType::XBody {
            while body > self.id {
                body = model.bodies[body].parent;
            }
        }
        body == self.id
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    Single(ObjectType, &'static str),
    Pair((ObjectType, &'static str), (ObjectType, &'static str)),
    Frame { reference: bool },
    SiteOrCamera,
    ContactFilter,
    InsideSite,
    GeometryPair,
    User,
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
                use ObjectType::{Actuator, Body, Camera, Geom, Joint, Mesh, Site, Tendon, Unknown};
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
    Touch, "touch", 0, 3, 1, 1, Single(Site, "site");
    Accelerometer, "accelerometer", 1, 3, 3, 0, Single(Site, "site");
    Velocimeter, "velocimeter", 2, 2, 3, 0, Single(Site, "site");
    Gyro, "gyro", 3, 2, 3, 0, Single(Site, "site");
    Force, "force", 4, 3, 3, 0, Single(Site, "site");
    Torque, "torque", 5, 3, 3, 0, Single(Site, "site");
    Magnetometer, "magnetometer", 6, 1, 3, 0, Single(Site, "site");
    Rangefinder, "rangefinder", 7, 1, 0, 0, SiteOrCamera;
    CameraProjection, "camprojection", 8, 1, 2, 0, Pair((Site, "site"), (Camera, "camera"));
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
    InsideSite, "insidesite", 38, 1, 1, 1, InsideSite;
    GeometryDistance, "distance", 39, 1, 1, 0, GeometryPair;
    GeometryNormal, "normal", 40, 1, 3, 2, GeometryPair;
    GeometrySegment, "fromto", 41, 1, 6, 0, GeometryPair;
    Contact, "contact", 42, 1, 0, 0, ContactFilter;
    PotentialEnergy, "e_potential", 43, 1, 1, 0, Single(Unknown, "");
    KineticEnergy, "e_kinetic", 44, 1, 1, 0, Single(Unknown, "");
    Clock, "clock", 45, 1, 1, 0, Single(Unknown, "");
    Tactile, "tactile", 46, 2, 0, 0, Pair((Mesh, "mesh"), (Geom, "geom"));
    TouchGrid, "plugin", 47, 3, 0, 0, Single(Site, "objname");
    User, "user", 48, 3, 0, 0, User;
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct UserSensorSpec {
    pub stage: i32,
    pub datatype: i32,
}

#[derive(Clone, Debug)]
pub(crate) struct Sensor {
    pub name: String,
    pub kind: SensorKind,
    pub object: Object,
    pub reference: Option<Object>,
    pub address: usize,
    pub dimension: usize,
    pub cutoff: f64,
    pub noise: f64,
    pub sampling: Sampling,
    pub int_parameters: [i32; 3],
    pub user_spec: Option<UserSensorSpec>,
    pub touch_grid: Option<crate::mjcf::touch_grid::TouchGrid>,
}

impl SensorKind {
    pub(crate) fn dimension(
        self,
        model: &Model,
        object: Object,
        parameters: [i32; 3],
    ) -> Option<usize> {
        let dimension = if self == Self::Contact {
            let [mask, reduction, slots] = parameters;
            if !(1..=511).contains(&mask)
                || !(0..=3).contains(&reduction)
                || slots <= 0
                || (reduction == 3 && mask & ContactField::VELOCITY != 0)
            {
                return None;
            }
            ContactField::selected(mask)
                .map(ContactField::width)
                .sum::<usize>()
                .checked_mul(slots as usize)?
        } else if self == Self::Tactile && object.kind == ObjectType::Mesh {
            model.meshes.get(object.id)?.vertices.len().checked_mul(3)?
        } else if self == Self::Rangefinder {
            let fields = parameters[0];
            if !(1..=63).contains(&fields) {
                return None;
            }
            let pixel_count = match object.kind {
                ObjectType::Site => 1,
                ObjectType::Camera => {
                    let [width, height] = model.cameras.get(object.id)?.resolution;
                    if width <= 0 || height <= 0 {
                        return None;
                    }
                    width.checked_mul(height)? as usize
                }
                _ => return None,
            };
            RangeField::selected(fields)
                .map(RangeField::width)
                .sum::<usize>()
                .checked_mul(pixel_count)?
        } else if matches!(
            self,
            Self::ActuatorPosition | Self::ActuatorVelocity | Self::ActuatorForce
        ) && object.kind == ObjectType::Actuator
            && let Some(actuator) = model.actuators.get(object.id)
        {
            actuator.outputs().len()
        } else {
            self.metadata().dimension
        };
        i32::try_from(dimension)
            .ok()
            .map(|dimension| dimension as usize)
    }

    pub(crate) fn stage(self, parameters: [i32; 3]) -> i32 {
        if self != Self::Contact {
            return self.metadata().stage;
        }
        let [fields, reduction, _] = parameters;
        if fields & ContactField::FORCE != 0 || reduction >= 2 {
            3
        } else if fields & ContactField::VELOCITY != 0 {
            2
        } else {
            1
        }
    }

    pub(crate) fn datatype(self, parameters: [i32; 3]) -> i32 {
        if self == Self::InsideSite && parameters[0] != 0 {
            0
        } else {
            self.metadata().datatype
        }
    }
}

impl Sensor {
    pub(crate) fn dimension(&self) -> usize {
        self.dimension
    }

    pub(crate) fn stage(&self) -> i32 {
        self.user_spec
            .map_or_else(|| self.kind.stage(self.int_parameters), |spec| spec.stage)
    }

    pub(crate) fn datatype(&self) -> i32 {
        self.user_spec.map_or_else(
            || self.kind.datatype(self.int_parameters),
            |spec| spec.datatype,
        )
    }

    pub(crate) fn validate(&self, model: &Model) -> Result<(), String> {
        self.sampling.validate()?;
        if self.sampling.samples > 0
            && 2 + (1 + self.dimension as u64) * self.sampling.samples as u64 > i32::MAX as u64
        {
            return Err("Sensor history exceeds MuJoCo index limits".into());
        }
        use ObjectType::*;
        let valid_id = |object: Object| {
            object.id
                < match object.kind {
                    Unknown => 0,
                    Body | XBody => model.bodies.len(),
                    Joint => model.joints.len(),
                    Geom => model.geoms.len(),
                    Site => model.sites.len(),
                    Camera => model.cameras.len(),
                    Mesh => model.meshes.len(),
                    Actuator => model.actuators.len(),
                    Tendon => model.tendons.len(),
                    _ => 0,
                }
                || object == Object::UNATTACHED
        };
        let valid_type = match self.kind.metadata().target {
            Target::Single(kind, _) => {
                self.object.kind == kind
                    && self.reference.is_none_or(|reference| {
                        self.kind == SensorKind::TouchGrid && reference.is_frame()
                    })
            }
            Target::Pair((kind, _), (reference, _)) => {
                self.object.kind == kind
                    && self
                        .reference
                        .is_some_and(|object| object.kind == reference)
            }
            Target::SiteOrCamera => {
                matches!(self.object.kind, Site | Camera) && self.reference.is_none()
            }
            Target::ContactFilter => {
                matches!(self.object.kind, Unknown | Body | XBody | Geom | Site)
                    && self
                        .reference
                        .is_none_or(|object| matches!(object.kind, Body | XBody | Geom))
            }
            Target::InsideSite => {
                self.object.is_frame() && self.reference.is_some_and(|object| object.kind == Site)
            }
            Target::GeometryPair => {
                matches!(self.object.kind, Body | Geom)
                    && self
                        .reference
                        .is_some_and(|object| matches!(object.kind, Body | Geom))
            }
            Target::Frame { reference } => {
                self.object.is_frame()
                    && self
                        .reference
                        .is_none_or(|object| reference && object.is_frame())
            }
            // The model compiler resolves names after all object tables are built.
            // The MJB reader validates user references against the binary tables.
            Target::User => true,
        };
        if !valid_type
            || (self.kind != SensorKind::User
                && (!valid_id(self.object)
                    || self.reference.is_some_and(|target| !valid_id(target))))
        {
            return Err(format!("Invalid object for sensor {:?}", self.name));
        }
        if let Some(spec) = self.user_spec {
            if !(0..=3).contains(&spec.stage)
                || !(0..=3).contains(&spec.datatype)
                || (spec.datatype == 2 && self.dimension != 3)
                || (spec.datatype == 3 && self.dimension != 4)
            {
                return Err("Invalid user sensor stage, datatype or dimension".into());
            }
        }
        if self.kind == SensorKind::Tactile {
            let body = model.geoms[self.reference.unwrap().id].body;
            if !model
                .geoms
                .iter()
                .any(|geom| geom.body == body && (geom.contype != 0 || geom.conaffinity != 0))
            {
                return Err("Tactile sensor requires a body with a collision geom".into());
            }
        }
        if matches!(self.kind.metadata().target, Target::GeometryPair) {
            let reference = self.reference.unwrap();
            if self.object.kind == reference.kind && self.object.id == reference.id {
                return Err("Distance sensor operands must be different".into());
            }
            if [self.object, reference].into_iter().any(|object| {
                object.kind == Geom
                    && matches!(model.geoms[object.id].shape, crate::Shape::HeightField(_))
            }) {
                return Err("Distance sensors cannot directly reference a heightfield geom".into());
            }
        }
        if self.kind == SensorKind::InsideSite && self.int_parameters[0] != 0 {
            let shape = model.sites[self.reference.unwrap().id].shape;
            let compact =
                |shape| !matches!(shape, crate::Shape::Plane | crate::Shape::HeightField(_));
            let compact_geom = |geom: &crate::mjcf::Geom| geom.sdf.is_none() && compact(geom.shape);
            let valid = match self.object.kind {
                Geom => compact_geom(&model.geoms[self.object.id]),
                Site => compact(model.sites[self.object.id].shape),
                Body | XBody => {
                    let mut geoms = model
                        .geoms
                        .iter()
                        .filter(|geom| self.object.matches_body(model, geom.body));
                    geoms.next().is_some_and(compact_geom) && geoms.all(compact_geom)
                }
                _ => false,
            };
            if !compact(shape) || !valid {
                return Err("Enclosed insidesite requires a compact convex site and at least one compact convex object".into());
            }
        }
        if self.kind == SensorKind::CameraProjection
            && let Some(reference) = self.reference
            && model.cameras[reference.id]
                .resolution
                .iter()
                .any(|&dimension| dimension <= 0)
        {
            return Err("Camera projection sensor requires positive camera resolution".into());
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
        if self.datatype() >= 2 && self.kind != SensorKind::GeometryNormal && self.cutoff > 0. {
            return Err("Unit-vector and quaternion sensors cannot use a cutoff".into());
        }
        if self.cutoff < 0. || self.noise < 0. {
            return Err("Sensor cutoff and noise must be nonnegative".into());
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, mjb, native::Library};

    #[test]
    fn user_sensor_declarations_match_native_through_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = br#"<mujoco>
            <option gravity="0 0 0"/>
            <worldbody>
                <body name="slider">
                    <joint name="slide" type="slide"/>
                    <geom size=".08"/>
                </body>
            </worldbody>
            <custom>
                <numeric name="scale" data="2 3"/>
                <tuple name="sensors"><element objtype="sensor" objname="positive"/></tuple>
            </custom>
            <keyframe><key name="start" time=".1"/></keyframe>
            <sensor>
                <clock name="clock"/>
                <user name="absent" dim="0" needstage="none"/>
                <user name="direction" dim="3" needstage="pos" datatype="axis"
                      objtype="body" objname="slider" user="1 2 3"/>
                <user name="orientation" dim="4" needstage="vel" datatype="quaternion"
                      objtype="joint" objname="slide" noise=".001"/>
                <user name="positive" dim="2" datatype="positive" cutoff=".09"
                      objtype="numeric" objname="scale"/>
                <user name="tuples" dim="1" objtype="tuple" objname="sensors"/>
                <user name="rest" dim="1" objtype="key" objname="start"/>
                <user name="later" dim="1" objtype="sensor" objname="jnt"/>
                <user name="unknown" dim="1" objtype="nonsense" objname="ignored"/>
                <jointpos name="jnt" joint="slide"/>
            </sensor>
        </mujoco>"#;
        let reference = library.load_bundle("sensor.xml", xml, &assets).unwrap();
        let rust = Model::from_bytes("sensor.xml", xml, &assets).unwrap();
        let native_mjb = reference.to_hermetic_mjb().unwrap();
        let rust_mjb = rust.to_hermetic_mjb().unwrap();
        let native_decoded = mjb::read(&native_mjb).unwrap();
        let rust_decoded = mjb::read(&rust_mjb).unwrap();
        for (actual, expected) in rust_decoded.sensors.iter().zip(&native_decoded.sensors) {
            assert_eq!(actual.name, expected.name);
            assert_eq!(actual.kind, expected.kind);
            assert_eq!(actual.address, expected.address);
            assert_eq!(actual.dimension(), expected.dimension());
            assert_eq!(actual.stage(), expected.stage());
            assert_eq!(actual.datatype(), expected.datatype());
            assert_eq!(actual.object, expected.object);
            assert_eq!(actual.reference, expected.reference);
            assert_eq!(actual.int_parameters, expected.int_parameters);
            assert_eq!(actual.cutoff, expected.cutoff);
            assert_eq!(actual.noise, expected.noise);
        }
        let rust_from_native =
            Model::from_bytes("sensor.mjb", &native_mjb, &Assets::new()).unwrap();
        let native_from_rust = library.load_mjb(&rust_mjb).unwrap();
        assert_eq!(rust.sensors(), rust_from_native.sensors());
        assert_eq!(rust.sensors().len(), 10);
        let mut rust = [
            rust.make_data().unwrap(),
            rust_from_native.make_data().unwrap(),
        ];
        let mut native = [
            reference.make_data().unwrap(),
            native_from_rust.make_data().unwrap(),
        ];
        for _ in 0..4 {
            for data in &mut native {
                data.step();
            }
            for data in &mut rust {
                data.step().unwrap();
                assert_eq!(data.sensor(1), Some([].as_slice()));
                assert_eq!(data.sensordata(), native[0].sensordata());
            }
            assert_eq!(native[1].sensordata(), native[0].sensordata());
            assert_eq!(&native[0].sensordata()[1..14], &[0.; 13]);
        }
    }

    #[test]
    fn rejects_invalid_user_sensor_declarations_like_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        for declaration in [
            "",
            r#"dim="-1""#,
            r#"dim="2" datatype="axis""#,
            r#"dim="3" datatype="quaternion""#,
            r#"dim="3" datatype="axis" cutoff=".5""#,
            r#"dim="1" needstage="other""#,
            r#"dim="1" objtype="body""#,
            r#"dim="1" objname="world""#,
            r#"dim="1" objtype="body" objname="absent""#,
            r#"dim="1" nsample="2""#,
            r#"dim="1" reftype="body" refname="world""#,
        ] {
            let xml = format!("<mujoco><sensor><user {declaration}/></sensor></mujoco>");
            let assets = Assets::new();
            assert!(
                Model::from_bytes("sensor.xml", xml.as_bytes(), &assets).is_err(),
                "{declaration}"
            );
            assert!(
                library
                    .load_bundle("sensor.xml", xml.as_bytes(), &assets)
                    .is_err(),
                "{declaration}"
            );
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum RangeField {
    Distance,
    Direction,
    Origin,
    Point,
    Normal,
    Depth,
}

impl RangeField {
    const ALL: [Self; 6] = [
        Self::Distance,
        Self::Direction,
        Self::Origin,
        Self::Point,
        Self::Normal,
        Self::Depth,
    ];

    pub(crate) fn selected(mask: i32) -> impl Iterator<Item = Self> {
        Self::ALL
            .into_iter()
            .filter(move |field| mask & (1 << *field as i32) != 0)
    }

    pub(crate) fn width(self) -> usize {
        match self {
            Self::Distance | Self::Depth => 1,
            _ => 3,
        }
    }

    pub(crate) fn parse_mask(value: &str) -> Result<i32, String> {
        let mut mask = 0;
        let mut previous = 0;
        for name in value.split_whitespace() {
            let field = match name {
                "dist" => Self::Distance,
                "dir" => Self::Direction,
                "origin" => Self::Origin,
                "point" => Self::Point,
                "normal" => Self::Normal,
                "depth" => Self::Depth,
                _ => return Err(format!("Invalid rangefinder data field {name:?}")),
            };
            let bit = 1 << field as i32;
            if mask & bit != 0 {
                return Err(format!("Duplicate rangefinder data field {name:?}"));
            }
            if bit < previous {
                return Err("Rangefinder data fields must follow the order dist, dir, origin, point, normal, depth".into());
            }
            mask |= bit;
            previous = bit;
        }
        Ok(if mask == 0 { 1 } else { mask })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ContactField {
    Found,
    Force,
    Torque,
    Distance,
    Position,
    Normal,
    Tangent,
    LinearVelocity,
    AngularVelocity,
}

impl ContactField {
    const ALL: [Self; 9] = [
        Self::Found,
        Self::Force,
        Self::Torque,
        Self::Distance,
        Self::Position,
        Self::Normal,
        Self::Tangent,
        Self::LinearVelocity,
        Self::AngularVelocity,
    ];
    const FORCE: i32 = Self::Force.bit() | Self::Torque.bit();
    pub(crate) const VELOCITY: i32 = Self::LinearVelocity.bit() | Self::AngularVelocity.bit();

    const fn bit(self) -> i32 {
        1 << self as i32
    }

    pub(crate) fn selected(mask: i32) -> impl Iterator<Item = Self> {
        Self::ALL
            .into_iter()
            .filter(move |field| mask & field.bit() != 0)
    }

    pub(crate) fn width(self) -> usize {
        match self {
            Self::Found | Self::Distance => 1,
            _ => 3,
        }
    }

    pub(crate) fn parse_mask(value: &str) -> Result<i32, String> {
        let mut mask = 0;
        for name in value.split_whitespace() {
            let field = match name {
                "found" => Self::Found,
                "force" => Self::Force,
                "torque" => Self::Torque,
                "dist" => Self::Distance,
                "pos" => Self::Position,
                "normal" => Self::Normal,
                "tangent" => Self::Tangent,
                "linvel" => Self::LinearVelocity,
                "angvel" => Self::AngularVelocity,
                _ => return Err(format!("Invalid contact data field {name:?}")),
            };
            let bit = field.bit();
            if mask >= bit {
                return Err("Contact data fields must follow the order found, force, torque, dist, pos, normal, tangent, linvel, angvel".into());
            }
            mask |= bit;
        }
        Ok(if mask == 0 { Self::Found.bit() } else { mask })
    }
}
