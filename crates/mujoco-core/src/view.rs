//! Engine-agnostic access to a compiled model and its simulation state.
//!
//! Both the Rust engine and the native bindings implement these traits on the
//! crate-root [`Model`](crate::Model) and [`Data`](crate::Data). With the
//! `native-bindings` feature, [`raw`](crate::raw) provides the same view over
//! borrowed upstream MuJoCo pointers, such as those owned by the `mujoco` Python
//! package. Values follow MuJoCo's conventions: quaternions are `[w, x, y, z]`
//! and rotation matrices are row-major like `xmat`.

use std::ops::Range;

/// Named object types that tasks reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ObjectKind {
    Actuator,
    Body,
    Camera,
    Geom,
    Joint,
    /// A plugin instance, such as a controller.
    Plugin,
    Site,
}

impl ObjectKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Actuator => "actuator",
            Self::Body => "body",
            Self::Camera => "camera",
            Self::Geom => "geom",
            Self::Joint => "joint",
            Self::Plugin => "plugin",
            Self::Site => "site",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointType {
    Free,
    Ball,
    Slide,
    Hinge,
}

impl JointType {
    /// Position and velocity widths.
    pub const fn widths(self) -> (usize, usize) {
        match self {
            Self::Free => (7, 6),
            Self::Ball => (4, 3),
            Self::Slide | Self::Hinge => (1, 1),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeomType {
    Plane,
    HeightField,
    Sphere,
    Capsule,
    Ellipsoid,
    Cylinder,
    Box,
    Mesh,
    Sdf,
    Other,
}

impl GeomType {
    /// Convert MuJoCo's `mjtGeom` code.
    pub const fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Plane,
            1 => Self::HeightField,
            2 => Self::Sphere,
            3 => Self::Capsule,
            4 => Self::Ellipsoid,
            5 => Self::Cylinder,
            6 => Self::Box,
            7 => Self::Mesh,
            8 => Self::Sdf,
            _ => Self::Other,
        }
    }
}

/// A world-frame position and row-major rotation matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub pos: [f64; 3],
    pub mat: [f64; 9],
}

/// One active contact between two geoms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactRecord {
    pub geoms: [usize; 2],
    pub dist: f64,
    /// Whether MuJoCo excluded the contact from the constraint solver.
    pub exclude: bool,
}

/// Static model queries.
pub trait ModelView {
    type Data: DataView;

    fn object_id(&self, kind: ObjectKind, name: &str) -> Option<usize>;
    fn nq(&self) -> usize;
    fn nv(&self) -> usize;
    fn ngeom(&self) -> usize;
    fn joint_type(&self, joint: usize) -> JointType;
    fn joint_qposadr(&self, joint: usize) -> usize;
    fn joint_dofadr(&self, joint: usize) -> usize;
    fn body_parent(&self, body: usize) -> usize;
    fn geom_body(&self, geom: usize) -> usize;
    fn geom_type(&self, geom: usize) -> GeomType;
    fn geom_size(&self, geom: usize) -> [f64; 3];
    /// Whether the geom has a nonzero `contype` or `conaffinity`.
    fn geom_collides(&self, geom: usize) -> bool;
    fn geom_margin(&self, geom: usize) -> f64;
    /// Mesh or SDF vertices in the geom frame, or an empty list for other geom types.
    fn geom_mesh_vertices(&self, geom: usize) -> Vec<[f64; 3]>;
    /// Control slots driven by an actuator.
    fn actuator_controls(&self, actuator: usize) -> Range<usize>;
    /// Allocate simulation state at the model's reference configuration.
    fn make_data(&self) -> Result<Self::Data, String>;
}

/// Simulation state and the engine operations tasks use.
pub trait DataView {
    fn qpos(&self) -> &[f64];
    fn qpos_mut(&mut self) -> &mut [f64];
    fn qvel(&self) -> &[f64];
    fn qvel_mut(&mut self) -> &mut [f64];
    fn ctrl(&self) -> &[f64];
    fn ctrl_mut(&mut self) -> &mut [f64];
    fn body_frame(&self, body: usize) -> Frame;
    /// Body orientation as stored by the engine (`xquat`).
    fn body_quat(&self, body: usize) -> [f64; 4];
    fn geom_frame(&self, geom: usize) -> Frame;
    fn site_frame(&self, site: usize) -> Frame;
    fn camera_frame(&self, camera: usize) -> Frame;
    fn contacts(&self) -> Vec<ContactRecord>;
    fn forward(&mut self) -> Result<(), String>;
    fn step(&mut self) -> Result<(), String>;
    /// Compute position and velocity stages before changing controls or applied forces.
    fn step1(&mut self) -> Result<(), String> {
        Err("This data view does not support split steps".into())
    }
    /// Finish a prepared step. RK4 uses Euler when stepping in two phases.
    fn step2(&mut self) -> Result<(), String> {
        Err("This data view does not support split steps".into())
    }
    fn normalize_quaternions(&mut self);
    /// Seed a controller plugin's reference from the listed joints' positions.
    fn set_controller_reference(&mut self, plugin: usize, joints: &[usize]) -> Result<(), String>;
}

// Read the entire request before mutating plugin state, including when a
// task supplies a subset or a different ordering of the configured joints.
pub(crate) fn controller_reference(
    qpos: &[f64],
    joints: &[usize],
    address: impl Fn(usize) -> Option<usize>,
) -> Result<Vec<f64>, String> {
    joints
        .iter()
        .map(|&joint| {
            address(joint)
                .and_then(|i| qpos.get(i))
                .copied()
                .ok_or_else(|| format!("Unknown controller joint {joint}"))
        })
        .collect()
}

pub(crate) fn seed_reference(state: &mut [f64], values: &[f64]) -> Result<(), String> {
    state
        .get_mut(..values.len())
        .ok_or("Controller plugin state is smaller than its joint list")?
        .copy_from_slice(values);
    Ok(())
}

/// Row-major rotation matrix of a unit quaternion, as `mju_quat2Mat`.
pub fn quat_to_mat([w, x, y, z]: [f64; 4]) -> [f64; 9] {
    let (ww, xx, yy, zz) = (w * w, x * x, y * y, z * z);
    let (wx, wy, wz, xy, xz, yz) = (w * x, w * y, w * z, x * y, x * z, y * z);
    [
        ww + xx - yy - zz,
        2. * (xy - wz),
        2. * (xz + wy),
        2. * (xy + wz),
        ww - xx + yy - zz,
        2. * (yz - wx),
        2. * (xz - wy),
        2. * (yz + wx),
        ww - xx - yy + zz,
    ]
}
