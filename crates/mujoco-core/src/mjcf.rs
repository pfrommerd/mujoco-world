//! Compiler for the supported subset of MuJoCo 4.0.1 MJCF.
use std::collections::BTreeMap;

use nalgebra::{Isometry3, Matrix3, Quaternion, Translation3, Unit, UnitQuaternion, Vector3};
use parry3d_f64::shape::SharedShape;
use quick_xml::{Reader, events::Event};

use crate::controllers::{Controller, PluginDefinition};

pub type Assets = BTreeMap<String, Vec<u8>>;
pub(crate) type Vec3 = Vector3<f64>;
pub(crate) type Pose = Isometry3<f64>;
type Attributes = BTreeMap<String, String>;

#[derive(Clone, Debug, Default)]
struct Element {
    tag: String,
    attrs: Attributes,
    children: Vec<Self>,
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
            Event::Text(t) if t.as_ref().iter().all(u8::is_ascii_whitespace) => {}
            Event::Decl(_) | Event::Comment(_) => {}
            Event::Eof => break,
            _ => return Err("Unexpected XML content in MJCF".into()),
        }
    }
    let mut document = stack.pop().unwrap();
    if !stack.is_empty() || document.children.len() != 1 || document.children[0].tag != "mujoco" {
        return Err("Expected one complete <mujoco> document".into());
    }
    Ok(document.children.remove(0))
}

#[derive(Clone, Debug)]
pub struct Mesh {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<[u32; 3]>,
}

impl Mesh {
    fn stl(bytes: &[u8], scale: Vec3) -> Result<Self, String> {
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
            vertices: Vec::with_capacity(count as usize * 3),
            faces: Vec::with_capacity(count as usize),
        };
        for triangle in faces.chunks_exact(50) {
            let start = mesh.vertices.len() as u32;
            for vertex in triangle[12..48].chunks_exact(12) {
                let point = Vec3::from_fn(|axis, _| {
                    let coordinate = vertex[4 * axis..4 * axis + 4].try_into().unwrap();
                    f32::from_le_bytes(coordinate) as f64 * scale[axis]
                });
                if !point.iter().all(|value| value.is_finite()) {
                    return Err("Nonfinite binary STL vertex".into());
                }
                mesh.vertices.push(point);
            }
            let mut face = [start, start + 1, start + 2];
            if scale.product() < 0. {
                face.swap(1, 2);
            }
            mesh.faces.push(face);
        }
        Ok(mesh)
    }

    fn obj(bytes: &[u8], scale: Vec3) -> Result<Self, String> {
        let mut mesh = Self {
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        for line in std::str::from_utf8(bytes)
            .map_err(|e| e.to_string())?
            .lines()
        {
            let line = line.split('#').next().unwrap();
            let mut words = line.split_ascii_whitespace();
            match words.next() {
                Some("v") => {
                    let numbers = values(&words.collect::<Vec<_>>().join(" "))?;
                    let [x, y, z] = numbers.as_slice() else {
                        return Err("OBJ vertex must have three coordinates".into());
                    };
                    mesh.vertices
                        .push(Vec3::new(*x, *y, *z).component_mul(&scale));
                }
                Some("f") => {
                    let indices = words
                        .map(|word| {
                            let index: i64 = word
                                .split('/')
                                .next()
                                .unwrap()
                                .parse()
                                .map_err(|_| "Invalid OBJ face index")?;
                            let index = if index < 0 {
                                mesh.vertices.len() as i64 + index
                            } else {
                                index - 1
                            };
                            if index < 0 || index as usize >= mesh.vertices.len() {
                                return Err("OBJ face index is out of range");
                            }
                            Ok(index as u32)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    if indices.len() < 3 {
                        return Err("OBJ face needs at least three vertices".into());
                    }
                    for pair in indices[1..].windows(2) {
                        mesh.faces.push([indices[0], pair[0], pair[1]]);
                    }
                }
                _ => {}
            }
        }
        if mesh.faces.is_empty() {
            return Err("OBJ has no faces".into());
        }
        if scale.product() < 0. {
            for face in &mut mesh.faces {
                face.swap(1, 2);
            }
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
        Ok(Inertia {
            mass,
            center: origin + center,
            tensor: mass * (Matrix3::identity() * covariance.trace() - covariance),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Plane,
    Sphere,
    Box,
    Mesh(usize),
    Cylinder,
}

#[derive(Clone, Debug)]
pub struct Geom {
    pub name: String,
    pub body: usize,
    pub pose: Pose,
    pub shape: Shape,
    pub size: Vec3,
    pub rgba: [f32; 4],
    pub group: u32,
    pub(crate) contype: u32,
    pub(crate) conaffinity: u32,
    pub(crate) condim: u32,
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
        let reference = node.array(if limit { "solreflimit" } else { "solref" }, [0.02, 1.])?;
        let impedance = node.array(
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

    pub(crate) fn blend(self, other: Self) -> Self {
        let mean = |a, b| (a + b) * 0.5;
        let reference = if self.reference[0] > 0. && other.reference[0] > 0. {
            std::array::from_fn(|i| mean(self.reference[i], other.reference[i]))
        } else {
            std::array::from_fn(|i| self.reference[i].min(other.reference[i]))
        };
        Self {
            reference,
            impedance: std::array::from_fn(|i| mean(self.impedance[i], other.impedance[i])),
            margin: self.margin.max(other.margin),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum JointKind {
    Slide,
    Hinge,
}

#[derive(Clone, Debug)]
pub(crate) struct Joint {
    pub name: String,
    pub kind: JointKind,
    pub pos: Vec3,
    pub axis: Unit<Vec3>,
    pub range: Option<[f64; 2]>,
    pub reference: f64,
    pub spring_reference: f64,
    pub damping: f64,
    pub friction_loss: f64,
    pub stiffness: f64,
    pub armature: f64,
    pub softness: Softness,
}

#[derive(Clone, Debug)]
pub(crate) struct Inertia {
    pub mass: f64,
    pub center: Vec3,
    pub tensor: Matrix3<f64>,
}

impl Default for Inertia {
    fn default() -> Self {
        Self {
            mass: 0.,
            center: Vec3::zeros(),
            tensor: Matrix3::zeros(),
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
pub(crate) struct Site {
    pub name: String,
    pub body: usize,
    pub pose: Pose,
    pub size: Vec3,
    pub shape: Shape,
    pub rgba: [f32; 4],
    pub group: u32,
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub name: String,
    pub body: usize,
    pub pose: Pose,
    pub fovy: f64,
    pub orthographic: bool,
}

#[derive(Clone, Debug)]
pub struct Light {
    pub body: usize,
    pub position: Vec3,
    pub direction: Vec3,
    pub directional: bool,
    pub ambient: [f32; 3],
    pub diffuse: [f32; 3],
}

#[derive(Clone, Debug)]
pub(crate) struct Actuator {
    pub name: String,
    pub joint: usize,
    pub gear: f64,
    pub control_range: Option<[f64; 2]>,
    pub force_range: Option<[f64; 2]>,
    pub kp: f64,
    pub kv: f64,
    pub motor: bool,
    pub instance: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    pub timestep: f64,
    pub geoms: Vec<Geom>,
    pub meshes: Vec<Mesh>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<Light>,
    pub(crate) bodies: Vec<Body>,
    pub(crate) joints: Vec<Joint>,
    pub(crate) sites: Vec<Site>,
    pub(crate) actuators: Vec<Actuator>,
    pub(crate) controllers: Vec<Controller>,
    pub(crate) gravity: Vec3,
    pub(crate) iterations: u32,
    pub(crate) tolerance: f64,
    pub(crate) implicit_fast: bool,
}

impl Model {
    pub fn from_xml(xml: &str, assets: &Assets) -> Result<Self, String> {
        Compiler::build(parse(xml)?, assets)
    }

    pub fn joint_id(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|item| item.name == name)
    }
    pub fn actuator_id(&self, name: &str) -> Option<usize> {
        self.actuators.iter().position(|item| item.name == name)
    }
    pub fn actuator_names(&self) -> impl Iterator<Item = &str> {
        self.actuators.iter().map(|item| item.name.as_str())
    }
    pub fn body_id(&self, name: &str) -> Option<usize> {
        self.bodies.iter().position(|item| item.name == name)
    }
    pub fn geom_id(&self, name: &str) -> Option<usize> {
        self.geoms.iter().position(|item| item.name == name)
    }
    pub fn site_id(&self, name: &str) -> Option<usize> {
        self.sites.iter().position(|item| item.name == name)
    }
    pub fn camera_id(&self, name: &str) -> Option<usize> {
        self.cameras.iter().position(|item| item.name == name)
    }
    pub fn body_can_move(&self, body: usize) -> bool {
        !self.bodies[body].ancestors.is_empty()
    }
    pub fn camera_pose(&self, body_poses: &[Pose], index: usize) -> Pose {
        let camera = &self.cameras[index];
        body_poses[camera.body] * camera.pose
    }
    pub fn sites(&self) -> impl Iterator<Item = (&Pose, usize, f64, [f32; 4], u32)> {
        self.sites
            .iter()
            .map(|s| (&s.pose, s.body, s.size.x, s.rgba, s.group))
    }
    pub fn site_shape(&self, index: usize) -> (Shape, Vec3) {
        let site = &self.sites[index];
        (site.shape, site.size)
    }
    pub fn controller_id(&self, name: &str) -> Option<usize> {
        self.controllers
            .iter()
            .position(|controller| controller.name == name)
    }
}

type Defaults = BTreeMap<String, Attributes>;

struct Compiler<'a> {
    model: Model,
    angle: f64,
    autolimits: bool,
    assets: &'a Assets,
    defaults: BTreeMap<String, Defaults>,
    meshes: BTreeMap<String, usize>,
    materials: BTreeMap<String, [f32; 4]>,
    hulls: BTreeMap<usize, SharedShape>,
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
                iterations: 100,
                tolerance: 1e-8,
                implicit_fast: false,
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
                geoms: vec![],
                sites: vec![],
                meshes: vec![],
                cameras: vec![],
                lights: vec![],
                actuators: vec![],
                controllers: vec![],
            },
            defaults: BTreeMap::from([(String::new(), Defaults::new())]),
            meshes: BTreeMap::new(),
            materials: BTreeMap::new(),
            hulls: BTreeMap::new(),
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
                    node.leaf("angle autolimits inertiagrouprange")?;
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
                "asset" | "worldbody" | "actuator" => {}
                _ => return Err(format!("Unsupported MJCF section <{}>", node.tag)),
            }
        }
        if let Some(node) = sections.get("asset") {
            compiler.asset(node)?;
        }
        if let Some(node) = sections.get("worldbody") {
            compiler.body_children(node, 0, "")?;
        }
        if let Some(node) = sections.get("actuator") {
            node.check("")?;
            for actuator in &node.children {
                compiler.actuator(actuator)?;
            }
        }
        compiler.model.controllers = Controller::compile(&compiler.model, plugins)?;
        compiler.validate()?;
        Ok(compiler.model)
    }

    fn option(&mut self, node: &Element) -> Result<(), String> {
        node.leaf("timestep gravity integrator iterations tolerance solver jacobian cone")?;
        let model = &mut self.model;
        model.timestep = node.number("timestep", model.timestep)?;
        if model.timestep <= 0. {
            return Err("MJCF timestep must be positive".into());
        }
        model.gravity = node.array("gravity", model.gravity.into())?.into();
        model.iterations = node.integer("iterations", model.iterations)?;
        model.tolerance = node.number("tolerance", model.tolerance)?;
        model.implicit_fast = match node.attr("integrator").unwrap_or("Euler") {
            "Euler" => false,
            "implicitfast" => true,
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
                "joint" | "geom" | "position" | "motor" | "site" | "camera" => {
                    if !child.children.is_empty() {
                        return Err("Nested MJCF default element".into());
                    }
                    defaults
                        .entry(child.tag.clone())
                        .or_default()
                        .extend(child.attrs.clone());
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
        let mut attrs = defaults.get(&node.tag).cloned().unwrap_or_default();
        attrs.extend(node.attrs.clone());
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
        let mut loaded = BTreeMap::new();
        for child in &node.children {
            if child.tag == "material" {
                child.leaf("name rgba specular shininess")?;
                let name = child.required("name")?;
                let rgba = child.array("rgba", [1.; 4])?.map(|value| value as f32);
                if self.materials.insert(name.into(), rgba).is_some() {
                    return Err(format!("Duplicate material {name:?}"));
                }
                continue;
            }
            if child.tag != "mesh" {
                return Err(format!("Unsupported MJCF asset <{}>", child.tag));
            }
            child.leaf("name file scale")?;
            let path = child.required("file")?;
            let bytes = self
                .assets
                .get(path)
                .ok_or_else(|| format!("Missing MJCF asset {path:?}"))?;
            let name = child.required("name")?;
            let scale = child.array("scale", [1.; 3])?;
            if scale.contains(&0.) {
                return Err(format!("Zero mesh scale for {name:?}"));
            }
            let key = (path, scale.map(f64::to_bits));
            let index = if let Some(&index) = loaded.get(&key) {
                index
            } else {
                let index = self.model.meshes.len();
                let mesh = match std::path::Path::new(path)
                    .extension()
                    .and_then(|ext| ext.to_str())
                {
                    Some(ext) if ext.eq_ignore_ascii_case("obj") => Mesh::obj(bytes, scale.into()),
                    Some(ext) if ext.eq_ignore_ascii_case("stl") => Mesh::stl(bytes, scale.into()),
                    _ => Err("Expected an OBJ or binary STL mesh".into()),
                }
                .map_err(|e| format!("{path}: {e}"))?;
                self.model.meshes.push(mesh);
                loaded.insert(key, index);
                index
            };
            if self.meshes.insert(name.into(), index).is_some() {
                return Err(format!("Duplicate mesh {name:?}"));
            }
        }
        Ok(())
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
                    child.leaf("pos quat euler axisangle mass diaginertia")?;
                    let pose = child.pose(self.angle)?;
                    let diagonal = child.array("diaginertia", [0.; 3])?;
                    let rotation = pose.rotation.to_rotation_matrix();
                    let mass = child.number("mass", 0.)?;
                    if !(mass > 0. && diagonal.iter().all(|x| *x > 0.)
                        || mass == 0. && diagonal == [0.; 3])
                    {
                        return Err(
                            "MJCF inertial mass and diaginertia must be positive or all zero"
                                .into(),
                        );
                    }
                    explicit = Some(Inertia {
                        mass,
                        center: pose.translation.vector,
                        tensor: rotation.matrix()
                            * Matrix3::from_diagonal(&diagonal.into())
                            * rotation.matrix().transpose(),
                    });
                }
                "joint" if body != 0 => self.joint(&child)?,
                "geom" => self.geom(&child, body, &mut geom_inertia, infer)?,
                "camera" => self.camera(&child, body)?,
                "site" => self.site(&child, body)?,
                "light" => self.light(&child, body)?,
                tag => return Err(format!("Unsupported MJCF <{tag}> in <{}>", node.tag)),
            }
        }
        if body != 0 {
            let item = &mut self.model.bodies[body];
            item.joints = joint_start..self.model.joints.len();
            item.ancestors.extend(item.joints.clone());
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
        node.leaf("name type pos axis limited range ref springref damping frictionloss stiffness armature margin solreflimit solimplimit")?;
        let (kind, scale) = match node.attr("type").unwrap_or("hinge") {
            "slide" => (JointKind::Slide, 1.),
            "hinge" => (JointKind::Hinge, self.angle),
            value => return Err(format!("Unsupported MJCF joint type {value:?}")),
        };
        let range = self
            .range(node, "range", "limited", false)?
            .map(|range| range.map(|x| x * scale));
        let mut softness = Softness::read(node, true)?;
        softness.margin *= scale;
        let joint = Joint {
            name: node.name(),
            kind,
            pos: node.array("pos", [0.; 3])?.into(),
            axis: unit(node.array("axis", [0., 0., 1.])?.into())?,
            range,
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
        node.leaf("name type pos quat euler axisangle size rgba material group contype conaffinity condim friction mass density mesh margin solref solimp")?;
        let shape = match node.attr("type").unwrap_or("sphere") {
            "plane" if body == 0 => Shape::Plane,
            "sphere" => Shape::Sphere,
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
        let size = read_size(node, [0.; 3])?;
        let [x, y, z] = size;
        if (matches!(shape, Shape::Sphere) && x <= 0.)
            || (shape == Shape::Box && x.min(y).min(z) <= 0.)
            || (shape == Shape::Cylinder && x.min(y) <= 0.)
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
        let pose = node.pose(self.angle)?;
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
                    }
                }
                Shape::Box => {
                    let mass = mass.unwrap_or(density * 8. * x * y * z);
                    Inertia {
                        mass,
                        center: Vec3::zeros(),
                        tensor: Matrix3::from_diagonal(&Vec3::new(
                            y * y + z * z,
                            x * x + z * z,
                            x * x + y * y,
                        )) * (mass / 3.),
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
                    }
                }
                Shape::Plane => unreachable!(),
            };
            inertia.center = pose.transform_point(&inertia.center.into()).coords;
            let rot = pose.rotation.to_rotation_matrix();
            inertia.tensor = rot.matrix() * inertia.tensor * rot.matrix().transpose();
            inertias.push(inertia);
        }
        let contype = node.integer("contype", 1)?;
        let conaffinity = node.integer("conaffinity", 1)?;
        let collider = if contype == 0 && conaffinity == 0 {
            None
        } else {
            Some(match shape {
                Shape::Plane => SharedShape::halfspace(Vec3::z_axis()),
                Shape::Sphere => SharedShape::ball(x),
                Shape::Box => SharedShape::cuboid(x, y, z),
                Shape::Cylinder => SharedShape::cylinder(y, x),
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
        if !matches!(condim, 1 | 3 | 4) {
            return Err(format!("Unsupported geom condim {condim}"));
        }
        let mut friction = [1., 0.005, 0.0001];
        if let Some(s) = node.attr("friction") {
            let given = values(s)?;
            if !(1..=3).contains(&given.len()) {
                return Err("Geom friction needs one to three coefficients".into());
            }
            friction[..given.len()].copy_from_slice(&given);
        }
        if friction.iter().any(|coefficient| *coefficient < 0.) {
            return Err("Geom friction must be nonnegative".into());
        }
        let mut rgba = [0.5, 0.5, 0.5, 1.];
        if let Some(material) = node.attr("material") {
            rgba = *self
                .materials
                .get(material)
                .ok_or_else(|| format!("Unknown material {material:?}"))?;
        }
        self.model.geoms.push(Geom {
            name: node.name(),
            body,
            pose,
            shape,
            size: size.into(),
            rgba: node.array("rgba", rgba.map(f64::from))?.map(|x| x as f32),
            group,
            contype,
            conaffinity,
            condim,
            friction,
            collider,
            softness: Softness::read(node, false)?,
        });
        Ok(())
    }

    fn site(&mut self, node: &Element, body: usize) -> Result<(), String> {
        node.leaf("name pos quat euler axisangle size rgba group type")?;
        let shape = match node.attr("type").unwrap_or("sphere") {
            "sphere" => Shape::Sphere,
            "cylinder" => Shape::Cylinder,
            kind => return Err(format!("Unsupported site type {kind:?}")),
        };
        let size = read_size(node, [0.005; 3])?;
        if size[0] <= 0. || shape == Shape::Cylinder && size[1] <= 0. {
            return Err("Invalid site size".into());
        }
        self.model.sites.push(Site {
            name: node.name(),
            body,
            pose: node.pose(self.angle)?,
            size: size.into(),
            shape,
            rgba: node.array("rgba", [0.5, 0.5, 0.5, 1.])?.map(|x| x as f32),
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
        node.leaf("name joint gear kp kv ctrlrange ctrllimited forcerange forcelimited instance")?;
        let joint_name = node.required("joint")?;
        let joint = self
            .model
            .joint_id(joint_name)
            .ok_or_else(|| format!("Unknown actuator joint {joint_name:?}"))?;
        self.model.actuators.push(Actuator {
            name: node.name(),
            joint,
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

    fn validate(&self) -> Result<(), String> {
        for body in &self.model.bodies {
            if !body.joints.is_empty() && body.inertia.mass <= 1e-15 {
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

fn combine_inertia(parts: &[Inertia]) -> Inertia {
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
    Inertia {
        mass,
        center,
        tensor,
    }
}
