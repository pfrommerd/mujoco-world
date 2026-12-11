//! Camera and light modes and their reference frames at qpos0.

use nalgebra::{Matrix3, Translation3, UnitQuaternion};

use super::{Compiler, Element, Model, Pose, Vec3};
use crate::{Camera, CameraIntrinsics};

pub(super) fn validate_camera_attributes(node: &Element) -> Result<(), String> {
    if node.attr("fovy").is_some() && node.attr("sensorsize").is_some() {
        return Err("Camera fovy and sensorsize are mutually exclusive".into());
    }
    Ok(())
}

pub(super) fn compile_camera(
    node: &Element,
    body: usize,
    pose: Pose,
    scale: f64,
    znear: f32,
) -> Result<Camera, String> {
    let orthographic = match node.attr("projection").unwrap_or("perspective") {
        "perspective" => false,
        "orthographic" => true,
        value => return Err(format!("Unsupported camera projection {value:?}")),
    };
    let mut fovy = node.number("fovy", 45.)?;
    if fovy >= 180. {
        return Err("Camera fovy must be below 180".into());
    }
    let mut resolution = [1; 2];
    if let Some(value) = node.attr("resolution") {
        let mut words = value.split_whitespace();
        for dimension in &mut resolution {
            *dimension = words
                .next()
                .and_then(|word| word.parse().ok())
                .ok_or("Invalid camera resolution")?;
        }
        if words.next().is_some() {
            return Err("Invalid camera resolution".into());
        }
    }
    let mut output = 0;
    for name in node.attr("output").unwrap_or_default().split_whitespace() {
        let flag = match name {
            "rgb" => 1,
            "depth" => 2,
            "distance" => 4,
            "normal" => 8,
            "segmentation" => 16,
            _ => return Err(format!("Invalid camera output {name:?}")),
        };
        if output & flag != 0 {
            return Err(format!("Duplicate camera output {name:?}"));
        }
        output |= flag;
    }
    let lengths = |key| {
        node.array(key, [0.; 2])
            .map(|values| values.map(|v| (f64::from(v as f32) * scale) as f32))
    };
    let sensor_size = lengths("sensorsize")?;
    let focal_length = lengths("focal")?;
    let principal_point = lengths("principal")?;
    let focal_pixel = node.array("focalpixel", [0.; 2])?.map(|v| v as f32);
    let principal_pixel = node.array("principalpixel", [0.; 2])?.map(|v| v as f32);
    let mut intrinsics = CameraIntrinsics {
        sensor_size,
        focal_length: [znear; 2],
        principal_point: [0.; 2],
    };
    if sensor_size.iter().all(|&size| size > 0.) {
        if resolution.iter().any(|&value| value <= 0) {
            return Err("Camera sensorsize requires positive resolution".into());
        }
        for axis in 0..2 {
            let density = resolution[axis] as f32 / sensor_size[axis];
            let physical = |pixels, length| {
                if pixels == 0. {
                    length
                } else {
                    pixels / density
                }
            };
            intrinsics.focal_length[axis] = physical(focal_pixel[axis], focal_length[axis]);
            intrinsics.principal_point[axis] =
                physical(principal_pixel[axis], principal_point[axis]);
        }
        fovy = f64::from((sensor_size[1] / 2.).atan2(intrinsics.focal_length[1])) * 360.
            / std::f64::consts::PI;
    } else if [focal_length, principal_point, focal_pixel, principal_pixel]
        .into_iter()
        .flatten()
        .any(|value| value != 0.)
    {
        return Err("Camera focal and principal parameters require sensorsize".into());
    }

    Ok(Camera {
        name: node.name(),
        body,
        pose,
        fovy,
        orthographic,
        ipd: node.number("ipd", 0.068)? * scale,
        resolution,
        output: if output == 0 { 1 } else { output },
        intrinsics,
    })
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(i32)]
pub(crate) enum ViewMode {
    #[default]
    Fixed = 0,
    Track = 1,
    TrackCom = 2,
    TargetBody = 3,
    TargetBodyCom = 4,
}

impl ViewMode {
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.unwrap_or("fixed") {
            "fixed" => Ok(Self::Fixed),
            "track" => Ok(Self::Track),
            "trackcom" => Ok(Self::TrackCom),
            "targetbody" => Ok(Self::TargetBody),
            "targetbodycom" => Ok(Self::TargetBodyCom),
            mode => Err(format!("Unknown camera or light mode {mode:?}")),
        }
    }

    pub(crate) fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => Self::Fixed,
            1 => Self::Track,
            2 => Self::TrackCom,
            3 => Self::TargetBody,
            4 => Self::TargetBodyCom,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Placement {
    pub mode: ViewMode,
    pub target: Option<usize>,
    pub offset: Vec3,
    pub offset_com: Vec3,
}

impl Placement {
    fn new(
        mode: ViewMode,
        target: Option<usize>,
        body: usize,
        position: Vec3,
        poses: &[Pose],
        centers: &[Vec3],
    ) -> Self {
        Self {
            mode,
            target,
            offset: position - poses[body].translation.vector,
            offset_com: position - centers[target.unwrap_or(body)],
        }
    }

    fn tracked_position(&self, body: usize, poses: &[Pose], centers: &[Vec3]) -> Option<Vec3> {
        match self.mode {
            ViewMode::Track => Some(poses[body].translation.vector + self.offset),
            ViewMode::TrackCom => Some(centers[body] + self.offset_com),
            _ => None,
        }
    }

    fn look_at(&self, poses: &[Pose], centers: &[Vec3]) -> Option<Vec3> {
        let target = self.target?;
        match self.mode {
            ViewMode::TargetBody => Some(poses[target].translation.vector),
            ViewMode::TargetBodyCom => Some(centers[target]),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct CameraPlacement {
    pub placement: Placement,
    pub rotation0: UnitQuaternion<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct LightPlacement {
    pub active: bool,
    pub placement: Placement,
    pub direction0: Vec3,
}

impl Compiler<'_> {
    pub(super) fn finish_placements(&mut self) -> Result<(), String> {
        let model = &mut self.model;
        if model.cameras.is_empty() && model.lights.is_empty() {
            return Ok(());
        }
        let poses = model.reference_body_poses();
        let mut centers = vec![Vec3::zeros(); poses.len()];
        model.subtree_centers(&poses, &model.subtree_masses(), &mut centers);
        let resolve_target = |name: &Option<String>| {
            name.as_ref()
                .map(|name| {
                    model
                        .bodies
                        .iter()
                        .position(|body| body.name == *name)
                        .ok_or_else(|| format!("Unknown camera or light target body {name:?}"))
                })
                .transpose()
        };
        for ((camera, rig), name) in model
            .cameras
            .iter()
            .zip(&mut model.camera_placements)
            .zip(&self.camera_targets)
        {
            let reference = poses[camera.body] * camera.pose;
            rig.rotation0 = reference.rotation;
            rig.placement = Placement::new(
                rig.placement.mode,
                resolve_target(name)?,
                camera.body,
                reference.translation.vector,
                &poses,
                &centers,
            );
        }
        for ((light, rig), name) in model
            .lights
            .iter()
            .zip(&mut model.light_placements)
            .zip(&self.light_targets)
        {
            let reference = poses[light.body];
            let position = reference.transform_point(&light.position.into()).coords;
            rig.direction0 = (reference.rotation * light.direction).normalize();
            rig.placement = Placement::new(
                rig.placement.mode,
                resolve_target(name)?,
                light.body,
                position,
                &poses,
                &centers,
            );
        }
        Ok(())
    }
}

impl Model {
    pub(crate) fn reference_body_poses(&self) -> Vec<Pose> {
        let mut poses = vec![Pose::identity()];
        for body in self.bodies.iter().skip(1) {
            poses.push(poses[body.parent] * body.pose);
        }
        poses
    }

    pub(crate) fn subtree_masses(&self) -> Vec<f64> {
        if let Some(masses) = &self.compiled_subtree_masses {
            return masses.clone();
        }
        let mut masses: Vec<_> = self.bodies.iter().map(|body| body.inertia.mass).collect();
        for (i, body) in self.bodies.iter().enumerate().skip(1).rev() {
            masses[body.parent] += masses[i];
        }
        masses
    }

    pub(crate) fn needs_view_centers(&self) -> bool {
        self.camera_placements
            .iter()
            .map(|item| item.placement.mode)
            .chain(self.light_placements.iter().map(|item| item.placement.mode))
            .any(|mode| matches!(mode, ViewMode::TrackCom | ViewMode::TargetBodyCom))
    }

    // MuJoCo's mj_comPos transforms inertial centers with xmat * ipos and
    // adds xpos afterward. Keep that matrix operation order here instead of
    // using a quaternion point transform; the rounding feeds M and qpos0
    // reference weights.
    pub(crate) fn subtree_centers(&self, poses: &[Pose], masses: &[f64], centers: &mut [Vec3]) {
        let world_center = |i: usize| {
            let pose = poses[i];
            let center = self.bodies[i].inertia.center;
            let rotation = crate::collision::geometry_query::rotation_matrix(&pose);
            let offset = Vec3::new(
                rotation[(0, 0)] * center[0]
                    + rotation[(0, 1)] * center[1]
                    + rotation[(0, 2)] * center[2],
                rotation[(1, 0)] * center[0]
                    + rotation[(1, 1)] * center[1]
                    + rotation[(1, 2)] * center[2],
                rotation[(2, 0)] * center[0]
                    + rotation[(2, 1)] * center[1]
                    + rotation[(2, 2)] * center[2],
            );
            pose.translation.vector + offset
        };
        for (i, (body, center)) in self.bodies.iter().zip(&mut *centers).enumerate() {
            *center = body.inertia.mass * world_center(i);
        }
        for (i, body) in self.bodies.iter().enumerate().skip(1).rev() {
            let moment = centers[i];
            centers[body.parent] += moment;
        }
        for (i, (center, &mass)) in centers.iter_mut().zip(masses).enumerate() {
            *center = if mass < 1e-15 {
                world_center(i)
            } else {
                // mj_comPos computes one reciprocal then scales all three
                // components (mju_scl3); component-wise division rounds
                // differently and perturbs subtree-COM Jacobians.
                *center * (1. / mass)
            };
        }
    }

    pub(crate) fn camera_pose(&self, poses: &[Pose], centers: &[Vec3], index: usize) -> Pose {
        let camera = &self.cameras[index];
        let rig = &self.camera_placements[index];
        if let Some(position) = rig.placement.tracked_position(camera.body, poses, centers) {
            return Pose::from_parts(Translation3::from(position), rig.rotation0);
        }
        let mut pose = poses[camera.body] * camera.pose;
        if let Some(target) = rig.placement.look_at(poses, centers) {
            let z = (pose.translation.vector - target)
                .try_normalize(1e-15)
                .unwrap_or_else(Vec3::x);
            let x = Vec3::z()
                .cross(&z)
                .try_normalize(1e-15)
                .unwrap_or_else(Vec3::x);
            let y = z.cross(&x).normalize();
            pose.rotation = UnitQuaternion::from_matrix(&Matrix3::from_columns(&[x, y, z]));
        }
        pose
    }

    #[cfg(any(test, feature = "viewer-metadata"))]
    pub(crate) fn light_pose(
        &self,
        poses: &[Pose],
        centers: &[Vec3],
        index: usize,
    ) -> (Vec3, Vec3) {
        let (light, rig) = self
            .lights
            .iter()
            .zip(&self.light_placements)
            .filter(|(_, rig)| rig.active)
            .nth(index)
            .expect("active light index");
        if let Some(position) = rig.placement.tracked_position(light.body, poses, centers) {
            return (position, rig.direction0);
        }
        let pose = poses[light.body];
        let position = pose.transform_point(&light.position.into()).coords;
        let direction = rig.placement.look_at(poses, centers).map_or_else(
            || pose.rotation * light.direction,
            |target| target - position,
        );
        (
            position,
            direction.try_normalize(1e-15).unwrap_or_else(Vec3::x),
        )
    }
}
