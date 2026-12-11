use crate::ObjectType;

#[derive(Clone, Copy)]
pub(crate) enum UserKind {
    Body,
    Joint,
    Geom,
    Site,
    Camera,
    Tendon,
    Actuator,
    Sensor,
}

impl UserKind {
    pub const ALL: [Self; 8] = [
        Self::Body,
        Self::Joint,
        Self::Geom,
        Self::Site,
        Self::Camera,
        Self::Tendon,
        Self::Actuator,
        Self::Sensor,
    ];

    fn from_object(kind: ObjectType) -> Option<Self> {
        Some(match kind {
            ObjectType::Body | ObjectType::XBody => Self::Body,
            ObjectType::Joint => Self::Joint,
            ObjectType::Geom => Self::Geom,
            ObjectType::Site => Self::Site,
            ObjectType::Camera => Self::Camera,
            ObjectType::Tendon => Self::Tendon,
            ObjectType::Actuator => Self::Actuator,
            ObjectType::Sensor => Self::Sensor,
            _ => return None,
        })
    }

    #[cfg(feature = "rust-engine")]
    pub fn fields(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Body => ("nbody", "nuser_body", "body_user"),
            Self::Joint => ("njnt", "nuser_jnt", "jnt_user"),
            Self::Geom => ("ngeom", "nuser_geom", "geom_user"),
            Self::Site => ("nsite", "nuser_site", "site_user"),
            Self::Camera => ("ncam", "nuser_cam", "cam_user"),
            Self::Tendon => ("ntendon", "nuser_tendon", "tendon_user"),
            Self::Actuator => ("nactuator", "nuser_actuator", "actuator_user"),
            Self::Sensor => ("nsensor", "nuser_sensor", "sensor_user"),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct UserRows {
    pub count: usize,
    pub width: usize,
    pub values: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ObjectUserData(pub [UserRows; UserKind::ALL.len()]);

impl ObjectUserData {
    pub fn width(&self, kind: ObjectType) -> Option<usize> {
        let kind = UserKind::from_object(kind)?;
        Some(self.0[kind as usize].width)
    }

    pub fn row(&self, kind: ObjectType, index: usize) -> Option<&[f64]> {
        let kind = UserKind::from_object(kind)?;
        let rows = &self.0[kind as usize];
        if index >= rows.count {
            return None;
        }
        let start = rows.width * index;
        rows.values.get(start..start + rows.width)
    }
}
