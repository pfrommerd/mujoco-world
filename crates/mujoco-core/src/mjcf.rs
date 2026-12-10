//! Compiler for the supported subset of MuJoCo 4.0.1 MJCF.
use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{
    Isometry3, Matrix3, Quaternion, Rotation3, Translation3, Unit, UnitQuaternion, Vector3,
};
use parry3d_f64::shape::SharedShape;
use quick_xml::{Reader, events::Event};

use crate::{
    Assets, Camera, HeightField, JointKind, Light, Mesh, Shape, Site,
    controllers::{Controller, PluginDefinition},
    sensor::{Object, ObjectType, Sensor, SensorKind, Target},
};

mod contact;
mod heightfield;
mod mesh;
mod texture;
mod tendon;
mod urdf;
pub(crate) use contact::{
    ContactExclude, ContactParameters, Contacts, DISABLE_CONTACT, DISABLE_FILTER_PARENT,
    ExplicitPair, body_signature, valid_dimension,
};
pub(crate) use tendon::{SpatialWrap, Tendon, TendonPath, Transmission};

pub(crate) type Vec3 = Vector3<f64>;
pub(crate) type Pose = Isometry3<f64>;
type Attributes = BTreeMap<String, String>;

#[derive(Clone, Debug, Default)]
struct Element {
    tag: String,
    attrs: Attributes,
    children: Vec<Self>,
    directory: String,
}

impl Element {
    fn attr(&self, key: &str) -> Option<&str> {
        self.attrs.get(key).map(String::as_str)
    }

    fn name(&self) -> String {
        self.attr("name").unwrap_or_default().into()
    }

    fn required(&self, key: &str) -> Result<&str, String> {
        self.attr(key)
            .ok_or_else(|| format!("<{}> needs {key}", self.tag))
    }

    fn check(&self, allowed: &str) -> Result<(), String> {
        for key in self.attrs.keys() {
            if !allowed.split_ascii_whitespace().any(|k| k == key) {
                return Err(format!("Unsupported MJCF attribute <{}> {key}", self.tag));
            }
        }
        Ok(())
    }

    fn leaf(&self, allowed: &str) -> Result<(), String> {
        self.check(allowed)?;
        if let Some(child) = self.children.first() {
            return Err(format!(
                "Unsupported MJCF <{}> in <{}>",
                child.tag, self.tag
            ));
        }
        Ok(())
    }

    fn number(&self, key: &str, fallback: f64) -> Result<f64, String> {
        Ok(self.array(key, [fallback])?[0])
    }

    fn integer(&self, key: &str, fallback: u32) -> Result<u32, String> {
        self.attr(key).map_or(Ok(fallback), |value| {
            value
                .parse()
                .map_err(|_| format!("Invalid <{}> {key}={value:?}", self.tag))
        })
    }

    fn boolean(&self, key: &str, fallback: bool) -> Result<bool, String> {
        match self.attr(key) {
            None => Ok(fallback),
            Some("true") => Ok(true),
            Some("false") => Ok(false),
            Some(value) => Err(format!("Invalid <{}> {key}={value:?}", self.tag)),
        }
    }

    fn array<const N: usize>(&self, key: &str, fallback: [f64; N]) -> Result<[f64; N], String> {
        let Some(value) = self.attr(key) else {
            return Ok(fallback);
        };
        values(value)?
            .try_into()
            .map_err(|_| format!("<{}> {key} needs {N} values", self.tag))
    }

    fn partial_array<const N: usize>(
        &self,
        key: &str,
        mut result: [f64; N],
    ) -> Result<[f64; N], String> {
        if let Some(value) = self.attr(key) {
            let values = values(value)?;
            if values.is_empty() || values.len() > N {
                return Err(format!("<{}> {key} needs one to {N} values", self.tag));
            }
            result[..values.len()].copy_from_slice(&values);
        }
        Ok(result)
    }

    fn pose(&self, angle: f64) -> Result<Pose, String> {
        let rotation = match (
            self.attr("quat"),
            self.attr("euler"),
            self.attr("axisangle"),
        ) {
            (Some(_), None, None) => {
                let [w, x, y, z] = self.array("quat", [1., 0., 0., 0.])?;
                let q = Quaternion::new(w, x, y, z);
                if q.norm_squared() < 1e-30 {
                    return Err("Zero MJCF quaternion".into());
                }
                UnitQuaternion::new_normalize(q)
            }
            (None, Some(_), None) => {
                let [x, y, z] = self.array("euler", [0.; 3])?.map(|x| x * angle);
                UnitQuaternion::from_axis_angle(&Vec3::x_axis(), x)
                    * UnitQuaternion::from_axis_angle(&Vec3::y_axis(), y)
                    * UnitQuaternion::from_axis_angle(&Vec3::z_axis(), z)
            }
            (None, None, Some(_)) => {
                let [x, y, z, theta] = self.array("axisangle", [0.; 4])?;
                UnitQuaternion::from_axis_angle(&unit(Vec3::new(x, y, z))?, theta * angle)
            }
            (None, None, None) => UnitQuaternion::identity(),
            _ => return Err(format!("<{}> specifies several orientations", self.tag)),
        };
        Ok(Pose::from_parts(
            Translation3::from(self.array("pos", [0.; 3])?),
            rotation,
        ))
    }
}

fn values(value: &str) -> Result<Vec<f64>, String> {
    value
        .split_ascii_whitespace()
        .map(|word| {
            let n: f64 = word
                .parse()
                .map_err(|_| format!("Invalid MJCF number {word:?}"))?;
            n.is_finite()
                .then_some(n)
                .ok_or_else(|| format!("Nonfinite MJCF number {word:?}"))
        })
        .collect()
}

fn unit(axis: Vec3) -> Result<Unit<Vec3>, String> {
    Unit::try_new(axis, 1e-15).ok_or_else(|| "Zero MJCF axis".into())
}

fn parse(xml: &str) -> Result<Element, String> {
    let mut reader = Reader::from_str(xml);
    let mut stack = vec![Element::default()];
    loop {
        match reader.read_event().map_err(|e| e.to_string())? {
            event @ (Event::Start(_) | Event::Empty(_)) => {
                let open = matches!(event, Event::Start(_));
                let tag = match event {
                    Event::Start(tag) | Event::Empty(tag) => tag,
                    _ => unreachable!(),
                };
                let mut node = Element {
                    tag: std::str::from_utf8(tag.name().as_ref())
                        .map_err(|e| e.to_string())?
                        .into(),
                    ..Element::default()
                };
                for attr in tag.attributes() {
                    let attr = attr.map_err(|e| e.to_string())?;
                    let key = std::str::from_utf8(attr.key.as_ref()).map_err(|e| e.to_string())?;
                    let value = attr
                        .decode_and_unescape_value(reader.decoder())
                        .map_err(|e| e.to_string())?;
                    node.attrs.insert(key.into(), value.into_owned());
                }
                if open {
                    if stack.len() >= 128 {
                        return Err("MJCF nesting exceeds 128 levels".into());
                    }
                    stack.push(node);
                } else {
                    stack.last_mut().unwrap().children.push(node);
                }
            }
            Event::End(_) if stack.len() > 1 => {
                let node = stack.pop().unwrap();
                stack.last_mut().unwrap().children.push(node);
            }
            Event::Text(_) | Event::CData(_) | Event::GeneralRef(_) => {}
            Event::Decl(_) | Event::Comment(_) => {}
            Event::Eof => break,
            _ => return Err("Unexpected XML content in MJCF".into()),
        }
    }
    let mut document = stack.pop().unwrap();
    if !stack.is_empty() || document.children.len() != 1 {
        return Err("Expected one complete XML document".into());
    }
    Ok(document.children.remove(0))
}

fn directory(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(directory, _)| directory)
}

fn bundle_path(directory: &str, path: &str) -> Result<String, String> {
    if path.starts_with(['/', '\\']) || path.contains(':') || path.contains('\0') {
        return Err(format!(
            "Expected a relative model bundle path, got {path:?}"
        ));
    }
    let mut parts = directory
        .split('/')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>();
    for part in path.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." if parts.pop().is_some() => {}
            ".." => return Err(format!("Model path {path:?} escapes the bundle")),
            part => parts.push(part),
        }
    }
    Ok(parts.join("/"))
}

fn expand_includes(
    node: &mut Element,
    model_dir: &str,
    source_dir: &str,
    assets: &Assets,
    included: &mut BTreeSet<String>,
    depth: usize,
) -> Result<(), String> {
    if depth >= 128 {
        return Err("Expanded MJCF nesting exceeds 128 levels".into());
    }
    node.directory = source_dir.into();
    let children = std::mem::take(&mut node.children);
    for mut child in children {
        if child.tag == "include" {
            child.leaf("file")?;
            let file = child.required("file")?;
            let primary = bundle_path(model_dir, file);
            let relative = bundle_path(source_dir, file);
            let path = primary
                .into_iter()
                .chain(relative)
                .find(|path| assets.contains_key(path))
                .ok_or_else(|| format!("Missing MJCF include {file:?}"))?;
            if !included.insert(path.clone()) {
                return Err(format!("MJCF file {path:?} is already included"));
            }
            let xml = std::str::from_utf8(&assets[&path]).map_err(|e| format!("{path}: {e}"))?;
            let mut document = parse(xml).map_err(|e| format!("{path}: {e}"))?;
            if document.children.is_empty() {
                return Err(format!("Empty MJCF include {path:?}"));
            }
            expand_includes(
                &mut document,
                model_dir,
                directory(&path),
                assets,
                included,
                depth + 1,
            )?;
            node.children.extend(document.children);
        } else {
            expand_includes(
                &mut child,
                model_dir,
                source_dir,
                assets,
                included,
                depth + 1,
            )?;
            node.children.push(child);
        }
    }
    Ok(())
}

impl Mesh {
    fn stl(bytes: &[u8]) -> Result<Self, String> {
        let count = bytes
            .get(80..84)
            .map(|header| u32::from_le_bytes(header.try_into().unwrap()))
            .ok_or("Invalid binary STL header")?;
        let faces = bytes.get(84..).unwrap();
        if count == 0
            || faces.len() / 50 != count as usize
            || faces.len() % 50 != 0
            || count > u32::MAX / 3
        {
            return Err("Invalid binary STL triangle count".into());
        }
        let mut mesh = Self {
            vertices: Vec::new(),
            faces: Vec::with_capacity(count as usize),
        };
        let mut vertices = BTreeMap::<[u32; 3], u32>::new();
        for triangle in faces.chunks_exact(50) {
            let mut face = [0; 3];
            for (index, vertex) in face.iter_mut().zip(triangle[12..48].chunks_exact(12)) {
                let point = [0, 4, 8]
                    .map(|start| f32::from_le_bytes(vertex[start..start + 4].try_into().unwrap()));
                if !point.iter().all(|value| value.is_finite()) {
                    return Err("Nonfinite binary STL vertex".into());
                }
                let key = point.map(|coordinate| {
                    if coordinate == 0. {
                        0
                    } else {
                        coordinate.to_bits()
                    }
                });
                *index = *vertices.entry(key).or_insert_with(|| {
                    let index = mesh.vertices.len() as u32;
                    mesh.vertices.push(point.map(f64::from).into());
                    index
                });
            }
            mesh.faces.push(face);
        }
        Ok(mesh)
    }

    fn inertia(&self, density: f64, mass: Option<f64>) -> Result<Inertia, String> {
        let origin = self.vertices.iter().sum::<Vec3>() / self.vertices.len() as f64;
        let mut volume = 0.;
        let mut moment = Vec3::zeros();
        let mut second = Matrix3::zeros();
        for face in &self.faces {
            let [a, b, c] = face.map(|i| self.vertices[i as usize] - origin);
            let tetra = a.dot(&b.cross(&c)).abs() / 6.;
            let sum = a + b + c;
            volume += tetra;
            moment += tetra * sum / 4.;
            second += tetra / 20.
                * (sum * sum.transpose()
                    + a * a.transpose()
                    + b * b.transpose()
                    + c * c.transpose());
        }
        if volume < 1e-15 {
            return Err("Mesh inertia needs a nonzero volume".into());
        }
        let center = moment / volume;
        let covariance = second / volume - center * center.transpose();
        let mass = mass.unwrap_or(density * volume);
        Ok(Inertia::from_tensor(
            mass,
            origin + center,
            mass * (Matrix3::identity() * covariance.trace() - covariance),
        ))
    }
}

#[derive(Clone, Debug)]
pub struct Geom {
    pub name: String,
    pub body: usize,
    pub pose: Pose,
    pub shape: Shape,
    pub size: Vec3,
    pub rgba: [f32; 4],
    pub material: Option<usize>,
    pub group: u32,
    pub(crate) contype: u32,
    pub(crate) conaffinity: u32,
    pub(crate) condim: u32,
    pub(crate) priority: i32,
    pub(crate) solmix: f64,
    pub(crate) gap: f64,
    pub(crate) friction: [f64; 3],
    pub(crate) collider: Option<SharedShape>,
    pub(crate) softness: Softness,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Softness {
    pub reference: [f64; 2],
    pub impedance: [f64; 5],
    pub margin: f64,
}

impl Softness {
    fn read(node: &Element, limit: bool) -> Result<Self, String> {
        let reference =
            node.partial_array(if limit { "solreflimit" } else { "solref" }, [0.02, 1.])?;
        let impedance = node.partial_array(
            if limit { "solimplimit" } else { "solimp" },
            [0.9, 0.95, 0.001, 0.5, 2.],
        )?;
        if (reference[0] > 0.) != (reference[1] > 0.) || impedance[2] < 0. || impedance[4] < 1. {
            return Err(format!("Invalid constraint parameters for <{}>", node.tag));
        }
        Ok(Self {
            reference,
            impedance,
            margin: node.number("margin", 0.)?,
        })
    }

    fn blend(self, other: Self, mix: f64) -> Self {
        let mean = |a, b| a * mix + b * (1. - mix);
        let reference = if self.reference[0] > 0. && other.reference[0] > 0. {
            std::array::from_fn(|i| mean(self.reference[i], other.reference[i]))
        } else {
            std::array::from_fn(|i| self.reference[i].min(other.reference[i]))
        };
        Self {
            reference,
            impedance: std::array::from_fn(|i| mean(self.impedance[i], other.impedance[i])),
            margin: self.margin + other.margin,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Joint {
    pub name: String,
    pub kind: JointKind,
    pub qpos: usize,
    pub dof: usize,
    pub pos: Vec3,
    pub axis: Unit<Vec3>,
    pub range: Option<[f64; 2]>,
    pub force_range: Option<[f64; 2]>,
    pub reference: f64,
    pub spring_reference: f64,
    pub damping: f64,
    pub friction_loss: f64,
    pub stiffness: f64,
    pub armature: f64,
    pub softness: Softness,
}

impl Joint {
    pub fn dofs(&self) -> std::ops::Range<usize> {
        self.dof..self.dof + self.kind.widths().1
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Inertia {
    pub mass: f64,
    pub center: Vec3,
    pub tensor: Matrix3<f64>,
    pub rotation: UnitQuaternion<f64>,
}

impl Inertia {
    fn from_tensor(mass: f64, center: Vec3, tensor: Matrix3<f64>) -> Self {
        Self {
            mass,
            center,
            tensor,
            rotation: principal_rotation(tensor),
        }
    }
}

fn principal_rotation(tensor: Matrix3<f64>) -> UnitQuaternion<f64> {
    let eigen = tensor.symmetric_eigen();
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| eigen.eigenvalues[b].total_cmp(&eigen.eigenvalues[a]));
    let mut axes = Matrix3::from_columns(&order.map(|i| eigen.eigenvectors.column(i).into_owned()));
    if axes.determinant() < 0. {
        axes.column_mut(2).neg_mut();
    }
    UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(axes))
}

impl Default for Inertia {
    fn default() -> Self {
        Self {
            mass: 0.,
            center: Vec3::zeros(),
            tensor: Matrix3::zeros(),
            rotation: UnitQuaternion::identity(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Body {
    pub name: String,
    pub parent: usize,
    pub pose: Pose,
    pub inertia: Inertia,
    pub joints: std::ops::Range<usize>,
    pub ancestors: Vec<usize>,
    pub weld: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct Actuator {
    pub name: String,
    pub transmission: Transmission,
    pub gear: f64,
    pub control_range: Option<[f64; 2]>,
    pub force_range: Option<[f64; 2]>,
    pub kp: f64,
    pub kv: f64,
    pub motor: bool,
    pub instance: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct Keyframe {
    pub name: String,
    pub time: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub ctrl: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct ScalarEquality {
    pub name: String,
    pub first: Transmission,
    pub second: Option<Transmission>,
    pub polynomial: [f64; 5],
    pub softness: Softness,
    pub active: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Integrator {
    Euler,
    RungeKutta,
    ImplicitFast,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    pub timestep: f64,
    pub geoms: Vec<Geom>,
    pub meshes: Vec<Mesh>,
    pub(crate) mesh_attributes: Vec<crate::MeshAttributes>,
    pub(crate) materials: Vec<crate::Material>,
    pub(crate) textures: Vec<crate::Texture>,
    pub(crate) heightfields: Vec<HeightField>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<Light>,
    pub(crate) bodies: Vec<Body>,
    pub(crate) joints: Vec<Joint>,
    pub(crate) qpos0: Vec<f64>,
    pub(crate) nv: usize,
    pub(crate) sites: Vec<Site>,
    pub(crate) actuators: Vec<Actuator>,
    pub(crate) tendons: Vec<Tendon>,
    pub(crate) controllers: Vec<Controller>,
    pub(crate) plugins: BTreeMap<String, PluginDefinition>,
    pub(crate) custom_text: BTreeMap<String, String>,
    pub(crate) keyframes: Vec<Keyframe>,
    pub(crate) scalar_equalities: Vec<ScalarEquality>,
    pub(crate) contacts: Contacts,
    pub(crate) sensors: Vec<Sensor>,
    pub(crate) sensor_values: usize,
    pub(crate) sensors_enabled: bool,
    pub(crate) gravity: Vec3,
    pub(crate) magnetic: Vec3,
    pub(crate) iterations: u32,
    pub(crate) tolerance: f64,
    pub(crate) integrator: Integrator,
}

impl Model {
    pub(crate) fn take_scene(&mut self) -> crate::scene::Scene {
        crate::scene::Scene {
            name: self.name.clone(),
            timestep: self.timestep,
            geoms: self
                .geoms
                .iter()
                .map(|g| crate::Geom {
                    name: g.name.clone(),
                    body: g.body,
                    pose: g.pose,
                    shape: g.shape,
                    size: g.size,
                    rgba: crate::scene::appearance(g.rgba, g.material.map(|id| &self.materials[id])),
                    group: g.group,
                    material: g.material,
                })
                .collect(),
            meshes: std::mem::take(&mut self.meshes),
            mesh_attributes: std::mem::take(&mut self.mesh_attributes),
            materials: self.materials.clone(),
            textures: std::mem::take(&mut self.textures),
            heightfields: self.heightfields.clone(),
            sites: self.sites.iter().cloned().map(|mut site| {
                site.rgba = crate::scene::appearance(site.rgba, site.material.map(|id| &self.materials[id]));
                site
            }).collect(),
            tendons: self
                .tendons
                .iter()
                .map(|tendon| crate::TendonInfo {
                    name: tendon.name.clone(),
                    width: tendon.width,
                    rgba: tendon.rgba,
                    group: tendon.group,
                })
                .collect(),
            cameras: self.cameras.clone(),
            lights: self.lights.clone(),
            bodies: self
                .bodies
                .iter()
                .map(|body| (body.name.clone(), !body.ancestors.is_empty()))
                .collect(),
            joints: self
                .joints
                .iter()
                .map(|joint| (joint.name.clone(), joint.kind, joint.qpos, joint.dof))
                .collect(),
            actuator_names: self
                .actuators
                .iter()
                .map(|actuator| actuator.name.clone())
                .collect(),
            controller_names: self
                .controllers
                .iter()
                .map(|controller| controller.name.clone())
                .collect(),
            keyframe_names: self.keyframes.iter().map(|key| key.name.clone()).collect(),
            sensors: self
                .sensors
                .iter()
                .map(|sensor| crate::SensorInfo {
                    name: sensor.name.clone(),
                    address: sensor.address,
                    dimension: sensor.dimension(),
                })
                .collect(),
            custom_text: std::mem::take(&mut self.custom_text),
        }
    }
    #[cfg(test)]
    pub fn from_xml(xml: &str, assets: &Assets) -> Result<Self, String> {
        Self::from_bytes("model.xml", xml.as_bytes(), assets)
    }

    pub fn from_bytes(entry: &str, bytes: &[u8], assets: &Assets) -> Result<Self, String> {
        let path = bundle_path("", entry)?;
        if path.to_ascii_lowercase().ends_with(".mjb") {
            return crate::mjb::read(bytes);
        }
        let xml = std::str::from_utf8(bytes).map_err(|e| format!("{entry}: {e}"))?;
        let mut root = parse(xml).map_err(|e| format!("{entry}: {e}"))?;
        if root.tag == "robot" {
            return urdf::compile(root, directory(&path), assets)
                .map_err(|error| format!("{entry}: {error}"));
        }
        if root.tag != "mujoco" {
            return Err(format!("{entry}: expected a <mujoco> or <robot> document"));
        }
        let model_dir = directory(&path);
        let mut included = BTreeSet::from([path.clone()]);
        expand_includes(&mut root, model_dir, model_dir, assets, &mut included, 0)?;
        Compiler::build(root, assets)
    }

    pub fn joint_id(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|item| item.name == name)
    }
    pub fn actuator_id(&self, name: &str) -> Option<usize> {
        self.actuators.iter().position(|item| item.name == name)
    }
    pub(crate) fn tendon_id(&self, name: &str) -> Option<usize> {
        self.tendons
            .iter()
            .position(|tendon| !name.is_empty() && tendon.name == name)
    }
    pub fn site_id(&self, name: &str) -> Option<usize> {
        self.sites.iter().position(|item| item.name == name)
    }
    pub fn camera_pose(&self, body_poses: &[Pose], index: usize) -> Pose {
        let camera = &self.cameras[index];
        body_poses[camera.body] * camera.pose
    }
}

type Defaults = BTreeMap<String, Attributes>;

fn apply_attributes(attributes: &mut Attributes, authored: &Attributes) {
    for (key, value) in authored {
        let mut merged = value.clone();
        if matches!(
            key.as_str(),
            "friction" | "solref" | "solimp" | "solreffriction" | "solreflimit" | "solimplimit"
        ) && let Some(inherited) = attributes.get(key)
            && !value.trim().is_empty()
        {
            for coordinate in inherited
                .split_whitespace()
                .skip(value.split_whitespace().count())
            {
                merged.push(' ');
                merged.push_str(coordinate);
            }
        }
        attributes.insert(key.clone(), merged);
    }
}

struct Compiler<'a> {
    model: Model,
    angle: f64,
    autolimits: bool,
    assets: &'a Assets,
    defaults: BTreeMap<String, Defaults>,
    meshes: BTreeMap<String, usize>,
    heightfields: BTreeMap<String, usize>,
    model_dir: String,
    mesh_dir: String,
    texture_dir: String,
    strip_path: bool,
    fuse_static: bool,
    balance_inertia: bool,
    materials: BTreeMap<String, usize>,
    textures: BTreeMap<String, usize>,
    hulls: BTreeMap<usize, SharedShape>,
    explicit_contact_geoms: BTreeSet<String>,
    inertia_groups: std::ops::RangeInclusive<u32>,
}

impl<'a> Compiler<'a> {
    fn build(root: Element, assets: &'a Assets) -> Result<Model, String> {
        root.check("model")?;
        let mut compiler = Self {
            model: Model {
                name: root.attr("model").unwrap_or("MuJoCo world").into(),
                timestep: 0.002,
                gravity: Vec3::new(0., 0., -9.81),
                magnetic: Vec3::new(0., -0.5, 0.),
                iterations: 100,
                tolerance: 1e-8,
                integrator: Integrator::Euler,
                bodies: vec![Body {
                    name: "world".into(),
                    parent: 0,
                    pose: Pose::identity(),
                    inertia: Inertia::default(),
                    joints: 0..0,
                    ancestors: vec![],
                    weld: 0,
                }],
                joints: vec![],
                qpos0: vec![],
                nv: 0,
                geoms: vec![],
                sites: vec![],
                meshes: vec![],
                mesh_attributes: vec![],
                materials: vec![],
                textures: vec![],
                heightfields: vec![],
                cameras: vec![],
                lights: vec![],
                actuators: vec![],
                tendons: vec![],
                controllers: vec![],
                plugins: BTreeMap::new(),
                custom_text: BTreeMap::new(),
                keyframes: vec![],
                scalar_equalities: vec![],
                contacts: Contacts::default(),
                sensors: vec![],
                sensor_values: 0,
                sensors_enabled: true,
            },
            defaults: BTreeMap::from([(String::new(), Defaults::new())]),
            meshes: BTreeMap::new(),
            heightfields: BTreeMap::new(),
            model_dir: root.directory.clone(),
            mesh_dir: String::new(),
            texture_dir: String::new(),
            strip_path: false,
            fuse_static: false,
            balance_inertia: false,
            materials: BTreeMap::new(),
            textures: BTreeMap::new(),
            hulls: BTreeMap::new(),
            explicit_contact_geoms: BTreeSet::new(),
            inertia_groups: 0..=5,
            angle: std::f64::consts::PI / 180.,
            autolimits: true,
            assets,
        };
        let mut plugins = BTreeMap::new();
        let mut sections = BTreeMap::new();
        for node in &root.children {
            if sections.insert(node.tag.as_str(), node).is_some() {
                return Err(format!("Duplicate MJCF section <{}>", node.tag));
            }
            match node.tag.as_str() {
                "compiler" => {
                    node.leaf("angle autolimits inertiagrouprange meshdir texturedir assetdir strippath fusestatic balanceinertia")?;
                    compiler.mesh_dir = node
                        .attr("meshdir")
                        .or_else(|| node.attr("assetdir"))
                        .unwrap_or_default()
                        .into();
                    compiler.texture_dir = node.attr("texturedir").or_else(|| node.attr("assetdir"))
                        .unwrap_or_default().into();
                    compiler.strip_path = node.boolean("strippath", false)?;
                    compiler.fuse_static = node.boolean("fusestatic", false)?;
                    compiler.balance_inertia = node.boolean("balanceinertia", false)?;
                    compiler.angle = match node.attr("angle").unwrap_or("degree") {
                        "degree" => std::f64::consts::PI / 180.,
                        "radian" => 1.,
                        value => return Err(format!("Unsupported compiler angle {value:?}")),
                    };
                    compiler.autolimits = node.boolean("autolimits", true)?;
                    let [lo, hi] = node.array("inertiagrouprange", [0., 5.])?;
                    if lo < 0.
                        || hi < lo
                        || hi > u32::MAX as f64
                        || lo.fract() != 0.
                        || hi.fract() != 0.
                    {
                        return Err("Invalid compiler inertiagrouprange".into());
                    }
                    compiler.inertia_groups = lo as u32..=hi as u32;
                }
                "option" => compiler.option(node)?,
                "default" => compiler.default_class(node, &Defaults::new())?,
                "extension" => plugins = Self::plugins(node)?,
                "custom" => {
                    node.check("")?;
                    for child in &node.children {
                        if child.tag != "text" {
                            return Err(format!("Unsupported MJCF custom <{}>", child.tag));
                        }
                        child.leaf("name data")?;
                        let name = child.required("name")?;
                        let data = child.required("data")?;
                        if name.is_empty() || name.contains('\0') || data.contains('\0') {
                            return Err("Invalid MJCF custom text".into());
                        }
                        if compiler
                            .model
                            .custom_text
                            .insert(name.into(), data.into())
                            .is_some()
                        {
                            return Err(format!("Duplicate custom text {name:?}"));
                        }
                    }
                }
                "asset" | "worldbody" | "actuator" | "keyframe" | "equality" | "sensor"
                | "contact" | "tendon" => {}
                _ => return Err(format!("Unsupported MJCF section <{}>", node.tag)),
            }
        }
        if let Some(node) = sections.get("asset") {
            compiler.asset(node)?;
        }
        if let Some(section) = sections.get("contact") {
            for pair in section.children.iter().filter(|entry| entry.tag == "pair") {
                compiler.explicit_contact_geoms.extend(
                    [pair.attr("geom1"), pair.attr("geom2")]
                        .into_iter()
                        .flatten()
                        .map(str::to_owned),
                );
            }
        }
        if let Some(node) = sections.get("worldbody") {
            compiler.body_children(node, 0, "")?;
        }
        if compiler.fuse_static {
            // Body and inertial frame sensors keep the bodies they reference.
            let mut kept = sections
                .get("sensor")
                .map_or_else(BTreeSet::new, |section| {
                    let mut bodies = BTreeSet::new();
                    for sensor in &section.children {
                        bodies.extend(sensor.attr("body"));
                        for (kind, name) in [("objtype", "objname"), ("reftype", "refname")] {
                            if matches!(sensor.attr(kind), Some("body" | "xbody")) {
                                bodies.extend(sensor.attr(name));
                            }
                        }
                    }
                    bodies
                });
            if let Some(section) = sections.get("contact") {
                for exclude in section
                    .children
                    .iter()
                    .filter(|entry| entry.tag == "exclude")
                {
                    kept.extend(
                        [exclude.attr("body1"), exclude.attr("body2")]
                            .into_iter()
                            .flatten(),
                    );
                }
            }
            compiler.fuse_static_bodies(&kept);
        }
        if let Some(section) = sections.get("contact") {
            compiler.contacts(section)?;
        }
        if let Some(section) = sections.get("tendon") {
            compiler.tendons(section)?;
        }
        if let Some(node) = sections.get("actuator") {
            node.check("")?;
            for actuator in &node.children {
                compiler.actuator(actuator)?;
            }
        }
        compiler.model.controllers = Controller::compile(&compiler.model, plugins.clone())?;
        compiler.model.plugins = plugins;
        if let Some(node) = sections.get("equality") {
            compiler.equalities(node)?;
        }
        if let Some(node) = sections.get("keyframe") {
            compiler.keyframes(node)?;
        }
        if let Some(node) = sections.get("sensor") {
            compiler.sensors(node)?;
        }
        compiler.validate()?;
        Ok(compiler.model)
    }

    fn option(&mut self, node: &Element) -> Result<(), String> {
        node.check(
            "timestep gravity magnetic integrator iterations tolerance solver jacobian cone impratio",
        )?;
        let model = &mut self.model;
        for child in &node.children {
            if child.tag != "flag" {
                return Err(format!("Unsupported option <{}>", child.tag));
            }
            child.leaf("sensor contact filterparent")?;
            for (flag, enabled) in [
                ("sensor", &mut model.sensors_enabled),
                ("contact", &mut model.contacts.enabled),
                ("filterparent", &mut model.contacts.filter_parent),
            ] {
                if let Some(value) = child.attr(flag) {
                    *enabled = match value {
                        "enable" => true,
                        "disable" => false,
                        _ => return Err(format!("Invalid {flag} flag {value:?}")),
                    };
                }
            }
        }
        model.contacts.impedance_ratio = node.number("impratio", 1.)?;
        model.timestep = node.number("timestep", model.timestep)?;
        if model.timestep <= 0. {
            return Err("MJCF timestep must be positive".into());
        }
        model.gravity = node.array("gravity", model.gravity.into())?.into();
        model.magnetic = node.array("magnetic", model.magnetic.into())?.into();
        model.iterations = node.integer("iterations", model.iterations)?;
        model.tolerance = node.number("tolerance", model.tolerance)?;
        model.integrator = match node.attr("integrator").unwrap_or("Euler") {
            "Euler" => Integrator::Euler,
            "RK4" => Integrator::RungeKutta,
            "implicitfast" => Integrator::ImplicitFast,
            value => return Err(format!("Unsupported MJCF integrator {value:?}")),
        };
        for (attribute, supported) in [("solver", "Newton"), ("cone", "pyramidal")] {
            if let Some(value) = node.attr(attribute)
                && value != supported
            {
                return Err(format!("Unsupported MJCF {attribute}={value}"));
            }
        }
        if let Some(value) = node.attr("jacobian")
            && !matches!(value, "auto" | "dense")
        {
            return Err(format!("Unsupported MJCF jacobian={value}"));
        }
        Ok(())
    }

    fn default_class(&mut self, node: &Element, inherited: &Defaults) -> Result<(), String> {
        node.check("class")?;
        let name = node.attr("class").unwrap_or_default().to_owned();
        let mut defaults = inherited.clone();
        for child in &node.children {
            match child.tag.as_str() {
                "default" => {}
                "joint" | "geom" | "position" | "motor" | "site" | "camera" | "pair" | "tendon" => {
                    if !child.children.is_empty() {
                        return Err("Nested MJCF default element".into());
                    }
                    apply_attributes(defaults.entry(child.tag.clone()).or_default(), &child.attrs);
                }
                tag => return Err(format!("Unsupported MJCF default <{tag}>")),
            }
        }
        if self
            .defaults
            .insert(name.clone(), defaults.clone())
            .is_some()
            && !name.is_empty()
        {
            return Err(format!("Duplicate MJCF class {name:?}"));
        }
        for child in &node.children {
            if child.tag == "default" {
                child.required("class")?;
                self.default_class(child, &defaults)?;
            }
        }
        Ok(())
    }

    fn with_defaults(&self, node: &Element, inherited: &str) -> Result<Element, String> {
        let class = node.attr("class").unwrap_or(inherited);
        let defaults = self
            .defaults
            .get(class)
            .ok_or_else(|| format!("Unknown MJCF class {class:?}"))?;
        let default_tag = if matches!(node.tag.as_str(), "fixed" | "spatial") {
            "tendon"
        } else {
            &node.tag
        };
        let mut attrs = defaults.get(default_tag).cloned().unwrap_or_default();
        apply_attributes(&mut attrs, &node.attrs);
        attrs.remove("class");
        Ok(Element {
            attrs,
            ..node.clone()
        })
    }

    fn plugins(section: &Element) -> Result<BTreeMap<String, PluginDefinition>, String> {
        section.check("")?;
        let mut plugins = BTreeMap::new();
        for plugin in &section.children {
            if plugin.tag != "plugin" {
                return Err(format!("Unsupported extension <{}>", plugin.tag));
            }
            plugin.check("plugin")?;
            let kind = plugin.required("plugin")?;
            if !matches!(
                kind,
                "mujoco_world.osc"
                    | "mujoco_world.parallel_gripper"
                    | "mujoco_world.kinematic_position"
            ) {
                return Err(format!("Unsupported MuJoCo plugin {kind:?}"));
            }
            for instance in &plugin.children {
                if instance.tag != "instance" {
                    return Err(format!("Unsupported plugin element <{}>", instance.tag));
                }
                instance.check("name")?;
                let name = instance.required("name")?;
                let mut config = BTreeMap::new();
                for entry in &instance.children {
                    if entry.tag != "config" {
                        return Err(format!("Unsupported plugin element <{}>", entry.tag));
                    }
                    entry.leaf("key value")?;
                    let key = entry.required("key")?.to_owned();
                    if config
                        .insert(key.clone(), entry.required("value")?.to_owned())
                        .is_some()
                    {
                        return Err(format!("Duplicate plugin config {key:?}"));
                    }
                }
                if plugins
                    .insert(
                        name.into(),
                        PluginDefinition {
                            kind: kind.into(),
                            config,
                        },
                    )
                    .is_some()
                {
                    return Err(format!("Duplicate plugin instance {name:?}"));
                }
            }
        }
        Ok(plugins)
    }

    fn asset(&mut self, node: &Element) -> Result<(), String> {
        node.check("")?;
        for child in node.children.iter().filter(|child| child.tag == "texture") {
            self.texture(child)?;
        }
        for child in &node.children {
            if child.tag == "texture" { continue; }
            if child.tag == "hfield" {
                self.heightfield(child)?;
                continue;
            }
            if child.tag == "material" {
                self.material(child)?;
                continue;
            }
            if child.tag != "mesh" {
                return Err(format!("Unsupported MJCF asset <{}>", child.tag));
            }
            self.mesh(child)?;
        }
        Ok(())
    }

    fn asset_path(&self, node: &Element, file: &str) -> Result<String, String> {
        self.asset_path_in(node, file, &self.mesh_dir)
    }

    fn asset_path_in(&self, node: &Element, file: &str, asset_dir: &str) -> Result<String, String> {
        let file = if self.strip_path {
            file.rsplit(['/', '\\']).next().unwrap()
        } else {
            file
        };
        let with_mesh_dir = |directory| -> Result<String, String> {
            let dir = bundle_path(directory, asset_dir)?;
            bundle_path(&dir, file)
        };
        with_mesh_dir(&self.model_dir)
            .into_iter()
            .chain(with_mesh_dir(&node.directory))
            .find(|path| self.assets.contains_key(path))
            .ok_or_else(|| format!("Missing MJCF asset {file:?}"))
    }

    fn body_children(
        &mut self,
        node: &Element,
        body: usize,
        inherited: &str,
    ) -> Result<(), String> {
        let class = node.attr("childclass").unwrap_or(inherited);
        let mut geom_inertia = Vec::new();
        let mut explicit = None;
        let infer = !node.children.iter().any(|child| child.tag == "inertial");
        let joint_start = self.model.joints.len();
        for child in node.children.iter().filter(|child| child.tag != "body") {
            let child = self.with_defaults(child, class)?;
            match child.tag.as_str() {
                "inertial" if body != 0 && explicit.is_none() => {
                    child.leaf("pos quat euler axisangle mass diaginertia fullinertia")?;
                    let pose = child.pose(self.angle)?;
                    let diagonal = child.array("diaginertia", [0.; 3])?;
                    let rotation = pose.rotation.to_rotation_matrix();
                    let mass = child.number("mass", 0.)?;
                    let mut tensor = Matrix3::from_diagonal(&diagonal.into());
                    if child.attr("fullinertia").is_some() {
                        if child.attr("diaginertia").is_some() {
                            return Err("Specify one inertial tensor".into());
                        }
                        let [xx, yy, zz, xy, xz, yz] = child.array("fullinertia", [0.; 6])?;
                        tensor = Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz);
                    }
                    let eigenvalues = tensor.symmetric_eigenvalues();
                    let trace = eigenvalues.sum();
                    if mass < 0.
                        || eigenvalues.min() < 0.
                        || trace != 0. && (mass == 0. || eigenvalues.min() == 0.)
                    {
                        return Err(
                            "An inertial tensor must have positive principal moments or be zero"
                                .into(),
                        );
                    }
                    if 2. * eigenvalues.max() > trace + 1e-12 * trace {
                        if !self.balance_inertia {
                            return Err(
                                "Inertial principal moments violate the triangle inequality".into(),
                            );
                        }
                        tensor = Matrix3::identity() * (trace / 3.);
                    }
                    explicit = Some(Inertia {
                        mass,
                        center: pose.translation.vector,
                        tensor: rotation.matrix() * tensor * rotation.matrix().transpose(),
                        rotation: if child.attr("fullinertia").is_some() {
                            pose.rotation * principal_rotation(tensor)
                        } else {
                            pose.rotation
                        },
                    });
                }
                "joint" if body != 0 => self.joint(&child)?,
                "freejoint" if body != 0 => {
                    child.leaf("name")?;
                    let mut joint = child;
                    joint.tag = "joint".into();
                    joint.attrs.insert("type".into(), "free".into());
                    self.joint(&joint)?;
                }
                "geom" => self.geom(&child, body, &mut geom_inertia, infer)?,
                "camera" => self.camera(&child, body)?,
                "site" => self.site(&child, body)?,
                "light" => self.light(&child, body)?,
                tag => return Err(format!("Unsupported MJCF <{tag}> in <{}>", node.tag)),
            }
        }
        if body != 0 {
            let parent = &self.model.bodies[self.model.bodies[body].parent];
            let can_fuse_parent = self.fuse_static && parent.weld == 0;
            let item = &mut self.model.bodies[body];
            item.joints = joint_start..self.model.joints.len();
            for joint in &self.model.joints[item.joints.clone()] {
                if matches!(joint.kind, JointKind::Free) {
                    if (item.parent != 0 && !can_fuse_parent) || item.joints.len() != 1 {
                        return Err("A free joint must be alone on a top-level body".into());
                    }
                    self.model.qpos0[joint.qpos..joint.qpos + 3]
                        .copy_from_slice(item.pose.translation.vector.as_slice());
                    let q = item.pose.rotation.quaternion();
                    self.model.qpos0[joint.qpos + 3..joint.qpos + 7]
                        .copy_from_slice(&[q.w, q.i, q.j, q.k]);
                }
                item.ancestors.extend(joint.dofs());
            }
            if !item.joints.is_empty() {
                item.weld = body;
            }
            item.inertia = explicit.unwrap_or_else(|| combine_inertia(&geom_inertia));
        } else {
            node.check("")?;
        }
        for child in node.children.iter().filter(|child| child.tag == "body") {
            child.check("name pos quat euler axisangle childclass")?;
            let id = self.model.bodies.len();
            let parent = &self.model.bodies[body];
            self.model.bodies.push(Body {
                name: child.name(),
                parent: body,
                pose: child.pose(self.angle)?,
                inertia: Inertia::default(),
                joints: 0..0,
                ancestors: parent.ancestors.clone(),
                weld: parent.weld,
            });
            self.body_children(child, id, class)?;
        }
        Ok(())
    }

    fn fuse_static_bodies(&mut self, kept: &BTreeSet<&str>) {
        let model = &mut self.model;
        let old = std::mem::take(&mut model.bodies);
        model.bodies.push(old[0].clone());
        let mut frames = vec![(0, Pose::identity()); old.len()];
        let mut inertias = vec![vec![]];
        for (id, mut body) in old.into_iter().enumerate().skip(1) {
            let (parent, transform) = frames[body.parent];
            let pose = transform * body.pose;
            if body.joints.is_empty() && !kept.contains(body.name.as_str()) {
                frames[id] = (parent, pose);
                if parent != 0 && body.inertia.mass > 0. {
                    let rotation = pose.rotation.to_rotation_matrix();
                    body.inertia.center = pose.transform_point(&body.inertia.center.into()).coords;
                    body.inertia.tensor =
                        rotation.matrix() * body.inertia.tensor * rotation.matrix().transpose();
                    body.inertia.rotation = pose.rotation * body.inertia.rotation;
                    inertias[parent].push(body.inertia);
                }
            } else {
                let index = model.bodies.len();
                frames[id] = (index, Pose::identity());
                body.pose = pose;
                body.parent = parent;
                body.weld = if body.joints.is_empty() {
                    model.bodies[parent].weld
                } else {
                    index
                };
                if let Some(joint) = model
                    .joints
                    .get(body.joints.start)
                    .filter(|_| !body.joints.is_empty())
                    && matches!(joint.kind, JointKind::Free)
                {
                    let q = joint.qpos;
                    let orientation = pose.rotation.quaternion();
                    model.qpos0[q..q + 3].copy_from_slice(pose.translation.vector.as_slice());
                    model.qpos0[q + 3..q + 7].copy_from_slice(&[
                        orientation.w,
                        orientation.i,
                        orientation.j,
                        orientation.k,
                    ]);
                }
                inertias.push(vec![body.inertia.clone()]);
                model.bodies.push(body);
            }
        }
        for (body, parts) in model.bodies.iter_mut().skip(1).zip(inertias.iter().skip(1)) {
            body.inertia = combine_inertia(parts);
        }
        for geom in &mut model.geoms {
            let (body, pose) = frames[geom.body];
            geom.body = body;
            geom.pose = pose * geom.pose;
        }
        model.geoms.sort_by_key(|geom| geom.body);
        for site in &mut model.sites {
            let (body, pose) = frames[site.body];
            site.body = body;
            site.pose = pose * site.pose;
        }
        model.sites.sort_by_key(|site| site.body);
        for camera in &mut model.cameras {
            let (body, pose) = frames[camera.body];
            camera.body = body;
            camera.pose = pose * camera.pose;
        }
        model.cameras.sort_by_key(|camera| camera.body);
        for light in &mut model.lights {
            let (body, pose) = frames[light.body];
            light.body = body;
            light.position = pose.transform_point(&light.position.into()).coords;
            light.direction = pose.rotation * light.direction;
        }
        model.lights.sort_by_key(|light| light.body);
    }

    fn range(
        &self,
        node: &Element,
        key: &str,
        limited: &str,
        allow_equal: bool,
    ) -> Result<Option<[f64; 2]>, String> {
        let present = node.attr(key).is_some();
        let enabled = match node.attr(limited).unwrap_or("auto") {
            "auto" if present && !self.autolimits => {
                return Err(format!("<{}> {key} requires {limited}", node.tag));
            }
            "auto" => present,
            "true" => true,
            "false" => false,
            value => return Err(format!("Unsupported {limited}={value:?}")),
        };
        let range = node.array(key, [0.; 2])?;
        if enabled && (!present || range[0] > range[1] || (!allow_equal && range[0] == range[1])) {
            return Err(format!("Invalid <{}> {key}", node.tag));
        }
        Ok(enabled.then_some(range))
    }

    fn joint(&mut self, node: &Element) -> Result<(), String> {
        node.leaf("name type pos axis limited range actuatorfrcrange actuatorfrclimited ref springref damping frictionloss stiffness armature margin solreflimit solimplimit")?;
        let (kind, scale) = match node.attr("type").unwrap_or("hinge") {
            "slide" => (JointKind::Slide, 1.),
            "hinge" => (JointKind::Hinge, self.angle),
            "ball" => (JointKind::Ball, self.angle),
            "free" => (JointKind::Free, 1.),
            value => return Err(format!("Unsupported MJCF joint type {value:?}")),
        };
        let range = self
            .range(node, "range", "limited", false)?
            .map(|range| range.map(|x| x * scale));
        match (kind, range) {
            (JointKind::Free, Some(_)) => return Err("A free joint cannot be limited".into()),
            (JointKind::Ball, Some([lo, _])) if lo != 0. => {
                return Err("A ball joint range must start at zero".into());
            }
            _ => {}
        }
        let mut softness = Softness::read(node, true)?;
        softness.margin *= scale;
        let joint = Joint {
            name: node.name(),
            kind,
            qpos: self.model.qpos0.len(),
            dof: self.model.nv,
            pos: node.array("pos", [0.; 3])?.into(),
            axis: match kind {
                JointKind::Slide | JointKind::Hinge => {
                    unit(node.array("axis", [0., 0., 1.])?.into())?
                }
                JointKind::Ball | JointKind::Free => Vec3::z_axis(),
            },
            range,
            force_range: if kind.widths().1 == 1 {
                self.range(node, "actuatorfrcrange", "actuatorfrclimited", false)?
            } else {
                None
            },
            reference: node.number("ref", 0.)? * scale,
            spring_reference: node.number("springref", 0.)? * scale,
            damping: node.number("damping", 0.)?,
            friction_loss: node.number("frictionloss", 0.)?,
            stiffness: node.number("stiffness", 0.)?,
            armature: node.number("armature", 0.)?,
            softness,
        };
        if joint.damping < 0.
            || joint.friction_loss < 0.
            || joint.stiffness < 0.
            || joint.armature < 0.
        {
            return Err(
                "Joint damping, frictionloss, stiffness and armature must be nonnegative".into(),
            );
        }
        match kind {
            JointKind::Slide | JointKind::Hinge => self.model.qpos0.push(joint.reference),
            JointKind::Ball => self.model.qpos0.extend([1., 0., 0., 0.]),
            JointKind::Free => self.model.qpos0.extend([0.; 7]),
        }
        self.model.nv += kind.widths().1;
        self.model.joints.push(joint);
        Ok(())
    }

    fn geom(
        &mut self,
        node: &Element,
        body: usize,
        inertias: &mut Vec<Inertia>,
        infer: bool,
    ) -> Result<(), String> {
        node.leaf("name type pos quat euler axisangle fromto size rgba material group contype conaffinity condim friction mass density mesh hfield margin gap priority solmix solref solimp")?;
        let shape = match node.attr("type").unwrap_or("sphere") {
            "plane" if body == 0 => Shape::Plane,
            "hfield" => {
                let name = node.required("hfield")?;
                Shape::HeightField(
                    *self
                        .heightfields
                        .get(name)
                        .ok_or_else(|| format!("Unknown heightfield {name:?}"))?,
                )
            }
            "sphere" => Shape::Sphere,
            "capsule" => Shape::Capsule,
            "ellipsoid" => Shape::Ellipsoid,
            "box" => Shape::Box,
            "cylinder" => Shape::Cylinder,
            "mesh" => {
                let name = node.required("mesh")?;
                Shape::Mesh(
                    *self
                        .meshes
                        .get(name)
                        .ok_or_else(|| format!("Unknown mesh {name:?}"))?,
                )
            }
            value => return Err(format!("Unsupported MJCF geom type {value:?}")),
        };
        if node.attr("hfield").is_some() && !matches!(shape, Shape::HeightField(_)) {
            return Err("A heightfield asset requires a geom of type hfield".into());
        }
        let (pose, mut size) = geometry_pose(node, shape, [0.; 3], self.angle)?;
        if let Shape::HeightField(id) = shape {
            let [x, y, top, base] = self.model.heightfields[id].size;
            size = [x, y, (0.5 * top + base) * 0.5];
        }
        let [x, y, z] = size;
        if (matches!(shape, Shape::Sphere) && x <= 0.)
            || (matches!(shape, Shape::Box | Shape::Ellipsoid) && x.min(y).min(z) <= 0.)
            || (shape == Shape::Cylinder && x.min(y) <= 0.)
            || (shape == Shape::Capsule && (x <= 0. || y < 0.))
            || (shape == Shape::Plane && (x.min(y) < 0. || z <= 0.))
        {
            return Err(format!("Invalid size of {:?} geom", node.name()));
        }
        let density = node.number("density", 1000.)?;
        let mass = node
            .attr("mass")
            .map(|_| node.number("mass", 0.))
            .transpose()?;
        if density < 0. || mass.is_some_and(|m| m < 0.) {
            return Err("Negative geom density or mass".into());
        }
        let group = node.integer("group", 0)?;
        if infer
            && body != 0
            && self.inertia_groups.contains(&group)
            && mass != Some(0.)
            && (mass.is_some() || density > 0.)
        {
            let mut inertia = match shape {
                Shape::Mesh(id) => self.model.meshes[id].inertia(density, mass)?,
                Shape::Sphere => {
                    let mass = mass.unwrap_or(density * 4. / 3. * std::f64::consts::PI * x.powi(3));
                    Inertia {
                        mass,
                        center: Vec3::zeros(),
                        tensor: Matrix3::identity() * (0.4 * mass * x * x),
                        rotation: UnitQuaternion::identity(),
                    }
                }
                Shape::Ellipsoid => {
                    let mass = mass.unwrap_or(density * 4. / 3. * std::f64::consts::PI * x * y * z);
                    Inertia {
                        mass,
                        center: Vec3::zeros(),
                        tensor: Matrix3::from_diagonal(&Vec3::new(
                            y * y + z * z,
                            x * x + z * z,
                            x * x + y * y,
                        )) * (mass / 5.),
                        rotation: UnitQuaternion::identity(),
                    }
                }
                Shape::Box | Shape::HeightField(_) => {
                    let mass = mass.unwrap_or(density * 8. * x * y * z);
                    Inertia {
                        mass,
                        center: Vec3::zeros(),
                        tensor: Matrix3::from_diagonal(&Vec3::new(
                            y * y + z * z,
                            x * x + z * z,
                            x * x + y * y,
                        )) * (mass / 3.),
                        rotation: UnitQuaternion::identity(),
                    }
                }
                Shape::Cylinder => {
                    let mass = mass.unwrap_or(density * std::f64::consts::PI * x * x * 2. * y);
                    let radial = mass * (x * x / 4. + y * y / 3.);
                    Inertia {
                        mass,
                        center: Vec3::zeros(),
                        tensor: Matrix3::from_diagonal(&Vec3::new(
                            radial,
                            radial,
                            mass * x * x / 2.,
                        )),
                        rotation: UnitQuaternion::identity(),
                    }
                }
                Shape::Capsule => {
                    let height = 2. * y;
                    let proportion = 4. * x / (4. * x + 3. * height);
                    let volume = std::f64::consts::PI * x * x * (height + 4. * x / 3.);
                    let mass = mass.unwrap_or(density * volume);
                    let sphere = mass * proportion;
                    let cylinder = mass - sphere;
                    let sphere_inertia = 0.4 * sphere * x * x;
                    let radial = cylinder * (3. * x * x + height * height) / 12.
                        + sphere_inertia
                        + sphere * height * (3. * x + 2. * height) / 8.;
                    Inertia {
                        mass,
                        center: Vec3::zeros(),
                        tensor: Matrix3::from_diagonal(&Vec3::new(
                            radial,
                            radial,
                            cylinder * x * x / 2. + sphere_inertia,
                        )),
                        rotation: UnitQuaternion::identity(),
                    }
                }
                Shape::Plane => unreachable!(),
            };
            inertia.center = pose.transform_point(&inertia.center.into()).coords;
            let rot = pose.rotation.to_rotation_matrix();
            inertia.tensor = rot.matrix() * inertia.tensor * rot.matrix().transpose();
            inertia.rotation = pose.rotation * inertia.rotation;
            inertias.push(inertia);
        }
        let contype = node.integer("contype", 1)?;
        let conaffinity = node.integer("conaffinity", 1)?;
        let collider = if matches!(shape, Shape::Ellipsoid | Shape::HeightField(_))
            || contype == 0
                && conaffinity == 0
                && !node
                    .attr("name")
                    .is_some_and(|name| self.explicit_contact_geoms.contains(name))
        {
            None
        } else {
            Some(match shape {
                Shape::Plane => SharedShape::halfspace(Vec3::z_axis()),
                Shape::Sphere => SharedShape::ball(x),
                Shape::Capsule => SharedShape::capsule_z(y, x),
                Shape::Box => SharedShape::cuboid(x, y, z),
                Shape::Cylinder => SharedShape::cylinder(y, x),
                Shape::Ellipsoid | Shape::HeightField(_) => unreachable!(),
                Shape::Mesh(id) => {
                    if let std::collections::btree_map::Entry::Vacant(entry) = self.hulls.entry(id)
                    {
                        let points: Vec<_> = self.model.meshes[id]
                            .vertices
                            .iter()
                            .copied()
                            .map(Into::into)
                            .collect();
                        entry.insert(SharedShape::convex_hull(&points).ok_or_else(|| {
                            format!("Cannot construct collision hull for geom {:?}", node.name())
                        })?);
                    }
                    self.hulls[&id].clone()
                }
            })
        };
        let condim = node.integer("condim", 3)?;
        if !valid_dimension(condim) {
            return Err(format!("Unsupported geom condim {condim}"));
        }
        let friction = node.partial_array("friction", [1., 0.005, 0.0001])?;
        if friction.iter().any(|coefficient| *coefficient < 0.) {
            return Err("Geom friction must be nonnegative".into());
        }
        let priority = node
            .attr("priority")
            .unwrap_or("0")
            .parse::<i32>()
            .map_err(|_| "Invalid geom priority")?;
        let solmix = node.number("solmix", 1.)?;
        let gap = node.number("gap", 0.)?;
        let softness = Softness::read(node, false)?;
        self.model.geoms.push(Geom {
            name: node.name(),
            body,
            pose,
            shape,
            size: size.into(),
            rgba: node.array("rgba", [0.5, 0.5, 0.5, 1.])?.map(|x| x as f32),
            material: self.material_id(node.attr("material"))?,
            group,
            contype,
            conaffinity,
            condim,
            priority,
            solmix,
            gap,
            friction,
            collider,
            softness,
        });
        Ok(())
    }

    fn site(&mut self, node: &Element, body: usize) -> Result<(), String> {
        node.leaf("name pos quat euler axisangle fromto size rgba group type material")?;
        let shape = match node.attr("type").unwrap_or("sphere") {
            "sphere" => Shape::Sphere,
            "capsule" => Shape::Capsule,
            "ellipsoid" => Shape::Ellipsoid,
            "cylinder" => Shape::Cylinder,
            "box" => Shape::Box,
            kind => return Err(format!("Unsupported site type {kind:?}")),
        };
        let (pose, size) = geometry_pose(node, shape, [0.005; 3], self.angle)?;
        let coordinates = match shape {
            Shape::Sphere => 1,
            Shape::Capsule | Shape::Cylinder => 2,
            _ => 3,
        };
        if size[..coordinates].iter().any(|&value| value <= 0.) {
            return Err("Invalid site size".into());
        }
        self.model.sites.push(Site {
            name: node.name(),
            body,
            pose,
            size: size.into(),
            shape,
            rgba: node.array("rgba", [0.5, 0.5, 0.5, 1.])?.map(|x| x as f32),
            material: self.material_id(node.attr("material"))?,
            group: node.integer("group", 0)?,
        });
        Ok(())
    }

    fn camera(&mut self, node: &Element, body: usize) -> Result<(), String> {
        node.leaf("name pos quat euler axisangle projection fovy mode")?;
        if node.attr("mode").is_some_and(|mode| mode != "fixed") {
            return Err("Only fixed MJCF cameras are supported".into());
        }
        let orthographic = match node.attr("projection").unwrap_or("perspective") {
            "perspective" => false,
            "orthographic" => true,
            value => return Err(format!("Unsupported camera projection {value:?}")),
        };
        let fovy = node.number("fovy", 45.)?;
        if fovy <= 0. || (!orthographic && fovy >= 180.) {
            return Err("Invalid camera fovy".into());
        }
        self.model.cameras.push(Camera {
            name: node.name(),
            body,
            pose: node.pose(self.angle)?,
            fovy,
            orthographic,
        });
        Ok(())
    }

    fn light(&mut self, node: &Element, body: usize) -> Result<(), String> {
        node.leaf("name pos dir directional ambient diffuse specular castshadow active")?;
        if !node.boolean("active", true)? {
            return Ok(());
        }
        if self.model.lights.len() == 8 {
            return Err("The browser renderer supports up to eight active MJCF lights".into());
        }
        self.model.lights.push(Light {
            body,
            position: node.array("pos", [0.; 3])?.into(),
            direction: unit(node.array("dir", [0., 0., -1.])?.into())?.into_inner(),
            directional: node.boolean("directional", false)?,
            ambient: node.array("ambient", [0.; 3])?.map(|x| x as f32),
            diffuse: node.array("diffuse", [0.7; 3])?.map(|x| x as f32),
        });
        Ok(())
    }

    fn actuator(&mut self, node: &Element) -> Result<(), String> {
        let node = self.with_defaults(node, "")?;
        let (motor, instance) = match node.tag.as_str() {
            "motor" => (true, None),
            "position" => (false, None),
            "plugin" => (false, Some(node.required("instance")?.into())),
            kind => return Err(format!("Unsupported MJCF actuator <{kind}>")),
        };
        node.leaf(
            "name joint tendon gear kp kv ctrlrange ctrllimited forcerange forcelimited instance",
        )?;
        let transmission = match (node.attr("joint"), node.attr("tendon")) {
            (Some(name), None) => self.scalar_target("joint", name)?,
            (None, Some(name)) if instance.is_none() => self.scalar_target("tendon", name)?,
            _ => return Err("Actuator requires exactly one supported transmission".into()),
        };
        self.model.actuators.push(Actuator {
            name: node.name(),
            transmission,
            gear: node.number("gear", 1.)?,
            control_range: self.range(&node, "ctrlrange", "ctrllimited", false)?,
            force_range: self.range(&node, "forcerange", "forcelimited", true)?,
            kp: node.number("kp", 1.)?,
            kv: node.number("kv", 0.)?,
            motor,
            instance,
        });
        Ok(())
    }

    fn keyframes(&mut self, section: &Element) -> Result<(), String> {
        section.check("")?;
        let mut names = BTreeSet::new();
        for key in &section.children {
            if key.tag != "key" {
                return Err(format!("Unsupported MJCF keyframe element <{}>", key.tag));
            }
            key.leaf("name time qpos qvel ctrl")?;
            let name = key.name();
            if !name.is_empty() && !names.insert(name.clone()) {
                return Err(format!("Duplicate keyframe {name:?}"));
            }
            let mut qpos = key_vector(key, "qpos", &self.model.qpos0)?;
            crate::dynamics::normalize_positions(&self.model, &mut qpos);
            let qvel = key_vector(key, "qvel", &vec![0.; self.model.nv])?;
            let ctrl = key_vector(key, "ctrl", &vec![0.; self.model.actuators.len()])?;
            self.model.keyframes.push(Keyframe {
                name,
                time: key.number("time", 0.)?,
                qpos,
                qvel,
                ctrl,
            });
        }
        Ok(())
    }

    fn equalities(&mut self, section: &Element) -> Result<(), String> {
        section.check("")?;
        let mut names = BTreeSet::new();
        for equality in &section.children {
            let (first_key, second_key) = match equality.tag.as_str() {
                "joint" => ("joint1", "joint2"),
                "tendon" => ("tendon1", "tendon2"),
                _ => return Err(format!("Unsupported equality <{}>", equality.tag)),
            };
            equality.leaf(&format!(
                "name {first_key} {second_key} polycoef active solref solimp"
            ))?;
            let name = equality.name();
            if !name.is_empty() && !names.insert(name.clone()) {
                return Err(format!("Duplicate equality {name:?}"));
            }
            let target = |name| self.scalar_target(&equality.tag, name);
            let first = target(equality.required(first_key)?)?;
            let second = equality.attr(second_key).map(target).transpose()?;
            if second == Some(first) {
                return Err("Equality cannot reference the same object twice".into());
            }
            self.model.scalar_equalities.push(ScalarEquality {
                name,
                first,
                second,
                polynomial: equality.partial_array("polycoef", [0., 1., 0., 0., 0.])?,
                softness: Softness::read(equality, false)?,
                active: equality.boolean("active", true)?,
            });
        }
        Ok(())
    }

    fn scalar_target(&self, kind: &str, name: &str) -> Result<Transmission, String> {
        if kind == "tendon" {
            self.model
                .tendon_id(name)
                .map(Transmission::Tendon)
                .ok_or_else(|| format!("Unknown fixed tendon {name:?}"))
        } else {
            self.model
                .joint_id(name)
                .filter(|&id| self.model.joints[id].dofs().len() == 1)
                .map(Transmission::Joint)
                .ok_or_else(|| format!("Expected a scalar joint, got {name:?}"))
        }
    }

    fn sensors(&mut self, section: &Element) -> Result<(), String> {
        section.check("")?;
        let mut names = BTreeSet::new();
        for node in &section.children {
            let kind = SensorKind::from_tag(&node.tag)
                .ok_or_else(|| format!("Unsupported sensor <{}>", node.tag))?;
            let meta = kind.metadata();
            let general = "name cutoff noise user nsample interval delay interp";
            let attributes = match meta.target {
                Target::Single(_, attribute) => format!("{general} {attribute}"),
                Target::Frame { reference: true } => {
                    format!("{general} objtype objname reftype refname")
                }
                Target::Frame { reference: false } => format!("{general} objtype objname"),
            };
            node.leaf(&attributes)?;
            if node.number("nsample", 0.)? != 0.
                || node.number("delay", 0.)? != 0.
                || node
                    .attr("interval")
                    .map(values)
                    .transpose()?
                    .is_some_and(|values| values.iter().any(|&v| v != 0.))
            {
                return Err(format!(
                    "Sensor sampling history is unsupported for <{}>",
                    node.tag
                ));
            }
            let object = |kind, name: &str| -> Result<Object, String> {
                use ObjectType::*;
                let id = match kind {
                    World => Some(usize::MAX),
                    Body | XBody => self.model.bodies.iter().position(|body| body.name == name),
                    Joint => self.model.joint_id(name),
                    Tendon => self.model.tendon_id(name),
                    Geom => self.model.geoms.iter().position(|geom| geom.name == name),
                    Site => self.model.site_id(name),
                    Camera => self
                        .model
                        .cameras
                        .iter()
                        .position(|camera| camera.name == name),
                    Actuator => self.model.actuator_id(name),
                };
                Ok(Object {
                    kind,
                    id: id.ok_or_else(|| format!("Unknown sensor object {name:?}"))?,
                })
            };
            let frame = |ty, name| -> Result<Object, String> {
                let kind = node.required(ty)?;
                let kind = Object::frame_type(kind)
                    .ok_or_else(|| format!("Invalid sensor frame type {kind:?}"))?;
                object(kind, node.required(name)?)
            };
            let target = match meta.target {
                Target::Single(ObjectType::World, _) => object(ObjectType::World, "")?,
                Target::Single(kind, attr) => object(kind, node.required(attr)?)?,
                Target::Frame { .. } => frame("objtype", "objname")?,
            };
            let reference = if node.attr("reftype").is_some() || node.attr("refname").is_some() {
                Some(frame("reftype", "refname")?)
            } else {
                None
            };
            let name = node.name();
            if !name.is_empty() && !names.insert(name.clone()) {
                return Err(format!("Duplicate sensor {name:?}"));
            }
            let sensor = Sensor {
                name,
                kind,
                object: target,
                reference,
                address: self.model.sensor_values,
                cutoff: node.number("cutoff", 0.)?,
                noise: node.number("noise", 0.)?,
                user: node
                    .attr("user")
                    .map(values)
                    .transpose()?
                    .unwrap_or_default(),
            };
            sensor.validate(&self.model)?;
            self.model.sensor_values += meta.dimension;
            self.model.sensors.push(sensor);
        }
        Ok(())
    }

    fn validate(&self) -> Result<(), String> {
        for body in &self.model.bodies {
            if body.parent != 0
                && self.model.joints[body.joints.clone()]
                    .iter()
                    .any(|joint| joint.kind == JointKind::Free)
            {
                return Err("A free joint must be on a top-level body".into());
            }
            if !body.joints.is_empty()
                && (body.inertia.mass <= 1e-15
                    || body.inertia.tensor.symmetric_eigenvalues().min() <= 1e-15)
            {
                return Err(format!(
                    "Moving body {:?} needs positive mass and inertia",
                    body.name
                ));
            }
        }
        for kind in ["body", "joint", "geom", "site", "camera", "actuator"] {
            let names = match kind {
                "body" => self
                    .model
                    .bodies
                    .iter()
                    .map(|item| &item.name)
                    .collect::<Vec<_>>(),
                "joint" => self.model.joints.iter().map(|item| &item.name).collect(),
                "geom" => self.model.geoms.iter().map(|item| &item.name).collect(),
                "site" => self.model.sites.iter().map(|item| &item.name).collect(),
                "camera" => self.model.cameras.iter().map(|item| &item.name).collect(),
                _ => self.model.actuators.iter().map(|item| &item.name).collect(),
            };
            let mut seen = std::collections::BTreeSet::new();
            for name in names {
                if !name.is_empty() && !seen.insert(name) {
                    return Err(format!("Duplicate {kind} {name:?}"));
                }
            }
        }
        Ok(())
    }
}

fn key_vector(key: &Element, attr: &str, default: &[f64]) -> Result<Vec<f64>, String> {
    let Some(value) = key.attr(attr) else {
        return Ok(default.to_vec());
    };
    let output = values(value)?;
    if output.len() != default.len() {
        return Err(format!("<key> {attr} needs {} values", default.len()));
    }
    Ok(output)
}

fn read_size(node: &Element, mut size: [f64; 3]) -> Result<[f64; 3], String> {
    if let Some(value) = node.attr("size") {
        let given = values(value)?;
        if given.is_empty() || given.len() > 3 {
            return Err(format!(
                "<{}> size needs one to three coordinates",
                node.tag
            ));
        }
        size[..given.len()].copy_from_slice(&given);
    }
    Ok(size)
}

fn geometry_pose(
    node: &Element,
    shape: Shape,
    defaults: [f64; 3],
    angle: f64,
) -> Result<(Pose, [f64; 3]), String> {
    let mut size = read_size(node, defaults)?;
    if node.attr("fromto").is_none() {
        return Ok((node.pose(angle)?, size));
    }
    if !matches!(
        shape,
        Shape::Capsule | Shape::Cylinder | Shape::Ellipsoid | Shape::Box
    ) {
        return Err(format!("<{}> shape does not support fromto", node.tag));
    }
    if node.array("pos", [0.; 3])? != [0.; 3] {
        return Err(format!("<{}> cannot specify both pos and fromto", node.tag));
    }
    let [x0, y0, z0, x1, y1, z1] = node.array("fromto", [0.; 6])?;
    let first = Vec3::new(x0, y0, z0);
    let second = Vec3::new(x1, y1, z1);
    // MuJoCo's compiled +Z axis points toward the first endpoint.
    let axis = first - second;
    let length = axis.norm();
    if length < 2e-15 || !length.is_finite() {
        return Err(format!("Invalid <{}> fromto endpoints", node.tag));
    }
    let rotation = rotation_from_z(Unit::new_unchecked(axis / length));
    if matches!(shape, Shape::Ellipsoid | Shape::Box) {
        size[1] = size[0];
        size[2] = length * 0.5;
    } else {
        size[1] = length * 0.5;
    }
    Ok((
        Pose::from_parts(Translation3::from(first * 0.5 + second * 0.5), rotation),
        size,
    ))
}

fn rotation_from_z(direction: Unit<Vec3>) -> UnitQuaternion<f64> {
    let cross = Vec3::z().cross(&direction);
    UnitQuaternion::from_axis_angle(
        &Unit::try_new(cross, 1e-10).unwrap_or_else(Vec3::x_axis),
        cross.norm().atan2(direction.z),
    )
}

fn combine_inertia(parts: &[Inertia]) -> Inertia {
    if let [only] = parts {
        return only.clone();
    }
    let mass = parts.iter().map(|part| part.mass).sum::<f64>();
    if mass == 0. {
        return Inertia::default();
    }
    let center = parts
        .iter()
        .map(|part| part.center * part.mass)
        .sum::<Vec3>()
        / mass;
    let tensor = parts
        .iter()
        .map(|part| {
            let delta = part.center - center;
            part.tensor
                + part.mass
                    * (Matrix3::identity() * delta.norm_squared() - delta * delta.transpose())
        })
        .sum();
    Inertia::from_tensor(mass, center, tensor)
}
