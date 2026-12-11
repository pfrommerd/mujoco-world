//! Compiler for the supported subset of MuJoCo 4.0.1 MJCF.
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use nalgebra::{Isometry3, Matrix3, Quaternion, Translation3, Unit, UnitQuaternion, Vector3};
use parry3d_f64::shape::SharedShape;
use quick_xml::{Reader, events::Event};

use crate::{
    Assets, Camera, HeightField, JointKind, Light, LightKind, Mesh, SceneStatistics, Shape, Site,
    VisualSettings,
    bundle_path::join as bundle_path,
    controllers::{Controller, PluginDefinition},
    sampling::Sampling,
    sensor::{Object, ObjectType, Sensor, SensorKind, Target, UserSensorSpec},
    user_data::{ObjectUserData, UserKind},
};

const ACTUATOR_SHORTCUTS: &[&str] = &[
    "general",
    "motor",
    "position",
    "velocity",
    "intvelocity",
    "damper",
    "cylinder",
    "muscle",
    "adhesion",
    "orientation",
    "pid",
    "dcmotor",
];

mod actuator_defaults;
mod asset_instances;
mod visual_pruning;
use visual_pruning::{GeomUsage, VisualPruning};
mod arena;
mod attached_keyframe;
mod attachment;
mod bundle;
use bundle::Bundle;
mod contact;
mod custom;
pub(crate) mod dcmotor;
use asset_instances::AssetInstances;
mod flex;
mod frame;
use frame::{Containers, Frame, FramedChild, Scale};
mod fluid;
pub(crate) use fluid::{GeomFluid, fluid_semiaxes};
mod gmsh;
mod heightfield;
mod mass;
mod mesh;
pub(crate) mod muscle;
pub(crate) mod plugin_pid;
mod same_frame;
pub(crate) mod sdf;
pub(crate) mod touch_grid;
pub(crate) use same_frame::SameFrame;
mod scene_settings;
mod sleep;
pub(crate) use sleep::SleepPolicy;
mod skin;
pub(crate) use mesh::{
    MeshFrame, MeshPolygon, MeshRayNode, MeshRayNodeKind, MeshSdfNode, MeshSupport, mesh_bounds,
    mesh_sdf_distance, mesh_tangents,
};
mod tendon;
mod texture;
mod urdf;
mod user_data;
pub(crate) mod view;
pub(crate) use contact::{
    ContactExclude, ContactMaterial, ContactOverride, ContactParameters, Contacts, DISABLE_CONTACT,
    DISABLE_FILTER_PARENT, ENABLE_OVERRIDE, ExplicitPair, FlexContact, body_signature,
    valid_dimension,
};
pub(crate) use tendon::{SpatialWrap, Tendon, TendonPath, Transmission};
use view::{CameraPlacement, LightPlacement, Placement, ViewMode};

pub(crate) type Vec3 = Vector3<f64>;
pub(crate) type Pose = Isometry3<f64>;
type Attributes = BTreeMap<String, String>;

#[derive(Clone, Debug, Default)]
struct Element {
    tag: String,
    attrs: Attributes,
    children: Vec<Self>,
    directory: String,
    source_compiler: Option<std::rc::Rc<attachment::CompilerSettings>>,
    keyframe_target: Option<usize>,
    attached_keyframe: Option<attached_keyframe::AttachedKeyframe>,
    cut_cells: Option<std::rc::Rc<crate::mjb::CutCells>>,
    flex_frame_depth: usize,
    skin_from_file: bool,
}

const COMPILER_ATTRIBUTES: &str = "angle eulerseq autolimits inertiagrouprange meshdir texturedir assetdir strippath fusestatic alignfree fitaabb balanceinertia inertiafromgeom boundmass boundinertia settotalmass conflict coordinate usethread saveinertial savecompiled savecanonical passthrough discardvisual";
const OPTION_ATTRIBUTES: &str = "timestep gravity magnetic wind density viscosity integrator iterations tolerance ls_iterations ls_tolerance noslip_iterations noslip_tolerance ccd_iterations ccd_tolerance sdf_initpoints sdf_iterations sleep_tolerance solver jacobian cone impratio actuatorgroupdisable o_margin o_solref o_solimp o_friction";
const OPTION_FLAG_ATTRIBUTES: &str = "sensor contact filterparent gravity constraint equality frictionloss limit warmstart island spring damper eulerdamp autoreset midphase nativeccd multiccd actuation clampctrl refsafe override diagexact energy fwdinv invdiscrete sleep ipc speculative";
const SIZE_ATTRIBUTES: &str = "nuserdata nkey memory njmax nconmax nstack nuser_body nuser_jnt nuser_geom nuser_site nuser_cam nuser_tendon nuser_actuator nuser_sensor";
const ORIENTATION_ATTRIBUTES: [&str; 5] = ["quat", "euler", "axisangle", "xyaxes", "zaxis"];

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

    fn sampling(&self) -> Result<Sampling, String> {
        Ok(Sampling {
            samples: self
                .attr("nsample")
                .unwrap_or("0")
                .trim()
                .parse()
                .map_err(|_| format!("Invalid <{}> nsample", self.tag))?,
            interpolation: match self.attr("interp").unwrap_or("zoh") {
                "zoh" => 0,
                "linear" => 1,
                "cubic" => 2,
                other => return Err(format!("Invalid <{}> interpolation {other:?}", self.tag)),
            },
            delay: self.number("delay", 0.)?,
            interval: self.partial_array("interval", [0.; 2])?,
        })
    }

    fn integer(&self, key: &str, fallback: u32) -> Result<u32, String> {
        self.parse_integer(key, fallback)
    }

    fn collision_mask(&self, key: &str) -> Result<u32, String> {
        // MuJoCo exposes signed integers, with every bit usable as a mask.
        let Some(value) = self.attr(key) else {
            return Ok(1);
        };
        let value = value.trim();
        value
            .parse::<u32>()
            .or_else(|_| value.parse::<i32>().map(|mask| mask as u32))
            .map_err(|_| format!("Invalid <{}> {key}={value:?}", self.tag))
    }

    fn parse_integer<T: std::str::FromStr>(&self, key: &str, fallback: T) -> Result<T, String> {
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

    fn pose(&self, angle: f64, euler_sequence: [u8; 3]) -> Result<Pose, String> {
        let radians = |value: f64| {
            if angle == 1. {
                value
            } else {
                value / 180. * std::f64::consts::PI
            }
        };
        let mut orientations = ORIENTATION_ATTRIBUTES
            .into_iter()
            .filter(|key| self.attr(key).is_some());
        let orientation = orientations.next();
        if orientations.next().is_some() {
            return Err(format!("<{}> specifies several orientations", self.tag));
        }
        let rotation = match orientation {
            Some("quat") => {
                let [w, x, y, z] = self.array("quat", [1., 0., 0., 0.])?;
                let q = Quaternion::new(w, x, y, z);
                if q.norm_squared() < 1e-30 {
                    return Err("Zero MJCF quaternion".into());
                }
                frame::normalize_authored(q)
            }
            Some("euler") => {
                let angles = self.array("euler", [0.; 3])?;
                let mut orientation = UnitQuaternion::identity();
                for (axis, value) in euler_sequence.into_iter().zip(angles) {
                    let direction = match axis.to_ascii_lowercase() {
                        b'x' => Vec3::x_axis(),
                        b'y' => Vec3::y_axis(),
                        b'z' => Vec3::z_axis(),
                        _ => unreachable!("validated Euler sequence"),
                    };
                    let step = UnitQuaternion::from_axis_angle(&direction, radians(value));
                    if axis.is_ascii_lowercase() {
                        orientation = frame::compose_authored(orientation, step);
                    } else {
                        orientation = frame::compose_authored(step, orientation);
                    }
                }
                frame::normalize_authored(orientation.into_inner())
            }
            Some("axisangle") => {
                let [x, y, z, theta] = self.array("axisangle", [0.; 4])?;
                UnitQuaternion::from_axis_angle(&unit(Vec3::new(x, y, z))?, radians(theta))
            }
            Some("xyaxes") => {
                let [x1, x2, x3, y1, y2, y3] = self.array("xyaxes", [0.; 6])?;
                let x = unit(Vec3::new(x1, x2, x3))?.into_inner();
                let z = unit(x.cross(&Vec3::new(y1, y2, y3)))?.into_inner();
                let y = z.cross(&x);
                UnitQuaternion::from_matrix(&Matrix3::from_columns(&[x, y, z]))
            }
            Some("zaxis") => rotation_from_z(unit(self.array("zaxis", [0.; 3])?.into())?),
            None => UnitQuaternion::identity(),
            Some(_) => unreachable!(),
        };
        Ok(Pose::from_parts(
            Translation3::from(self.array("pos", [0.; 3])?),
            rotation,
        ))
    }
}

fn memory_size(value: &str) -> Result<Option<usize>, String> {
    let source = value.trim();
    if source == "-1" {
        return Ok(None);
    }
    let suffix = source.as_bytes().last().map(u8::to_ascii_uppercase);
    let exponent = suffix.and_then(|suffix| b"KMGTPE".iter().position(|&unit| unit == suffix));
    let (digits, multiplier) = exponent.map_or((source, 1_u64), |index| {
        (&source[..source.len() - 1], 1_u64 << (10 * (index + 1)))
    });
    digits
        .parse::<u64>()
        .ok()
        .and_then(|count| count.checked_mul(multiplier))
        .filter(|&bytes| bytes <= i64::MAX as u64)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .map(Some)
        .ok_or_else(|| format!("Invalid MuJoCo arena memory {value:?}"))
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

fn actuator_groups(value: &str) -> Result<u32, String> {
    let mut mask = 0;
    for group in value.split_ascii_whitespace() {
        let id = group
            .parse::<u32>()
            .ok()
            .filter(|id| *id < 31)
            .ok_or_else(|| {
                format!("Invalid disabled actuator group {group:?}, expected 0 through 30")
            })?;
        mask |= 1 << id;
    }
    Ok(mask)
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
                    if matches!(node.tag.as_str(), "geom" | "site")
                        && (matches!(key, "size" | "pos" | "rgba" | "fromto")
                            || ORIENTATION_ATTRIBUTES.contains(&key))
                        && value.trim().is_empty()
                    {
                        continue;
                    }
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
            Event::CData(data) if stack.last().is_some_and(|node| node.tag == "text") => {
                let text = stack.last_mut().unwrap();
                let data = data.decode().map_err(|error| error.to_string())?;
                if text
                    .attrs
                    .insert("data".into(), data.into_owned())
                    .is_some()
                {
                    return Err("Custom text must have one data attribute or CDATA section".into());
                }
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
    path.rfind(['/', '\\']).map_or("", |end| &path[..=end])
}

fn basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or_default()
}

fn qualified(path: &str) -> bool {
    path.starts_with(['/', '\\'])
        || path.contains("://")
        || matches!(path.as_bytes(), [letter, b':', ..] if letter.is_ascii_alphabetic())
}

fn bundle_resource<'a>(
    assets: &'a Bundle<'_>,
    file: &'a str,
    primary: Option<&'a str>,
    relative: Option<&'a str>,
) -> Result<Option<(&'a str, &'a str)>, String> {
    let mount = primary.and_then(|path| assets.archive_mount(path));
    for path in primary.into_iter().chain(relative) {
        if mount.is_none_or(|mount| assets.archive_mount(path) == Some(mount))
            && assets.contains_resource(path)?
        {
            return Ok(Some((path, path)));
        }
    }
    if mount.is_some() {
        return Ok(None);
    }
    // The VFS retains the requested path as the resource name after basename lookup.
    Ok(assets
        .basename_asset(file)
        .map(|key| (primary.or(relative).unwrap_or(file), key)))
}

fn bundle_asset_path(
    assets: &Bundle<'_>,
    model_dir: &str,
    declaration_dir: &str,
    asset_dir: &str,
    strip_path: bool,
    file: &str,
) -> Result<String, String> {
    find_bundle_asset_path(
        assets,
        model_dir,
        declaration_dir,
        asset_dir,
        strip_path,
        file,
    )?
    .ok_or_else(|| {
        let file = if strip_path { basename(file) } else { file };
        format!("Missing MJCF asset {file:?}")
    })
}

fn find_bundle_asset_path(
    assets: &Bundle<'_>,
    model_dir: &str,
    declaration_dir: &str,
    asset_dir: &str,
    strip_path: bool,
    file: &str,
) -> Result<Option<String>, String> {
    let file = if strip_path { basename(file) } else { file };
    if file.contains('\0') || asset_dir.contains('\0') || file.is_empty() {
        return Err(format!("Invalid MJCF asset path {file:?}"));
    }
    let in_asset_dir = |directory: &str| -> Result<String, String> {
        if qualified(file) {
            return Ok(file.to_owned());
        }
        if qualified(asset_dir) {
            let separator = if asset_dir.ends_with(['/', '\\']) {
                ""
            } else {
                "/"
            };
            return Ok(format!("{asset_dir}{separator}{file}"));
        }
        bundle_path(&bundle_path(directory, asset_dir)?, file)
    };
    let primary = in_asset_dir(model_dir).ok();
    let relative = in_asset_dir(declaration_dir).ok();
    Ok(
        bundle_resource(assets, file, primary.as_deref(), relative.as_deref())?
            .map(|(_, key)| key.to_owned()),
    )
}

fn expand_includes(
    node: &mut Element,
    model_dir: &str,
    source_dir: &str,
    assets: &Bundle<'_>,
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
            if file.is_empty() || file.contains('\0') {
                return Err(format!("Invalid MJCF include {file:?}"));
            }
            let (primary, relative) = if qualified(file) {
                (Some(file.to_owned()), None)
            } else {
                (
                    bundle_path(model_dir, file).ok(),
                    bundle_path(source_dir, file).ok(),
                )
            };
            if primary.is_none() && relative.is_none() {
                return Err(format!("Missing MJCF include {file:?}"));
            }
            let (path, key) =
                bundle_resource(assets, file, primary.as_deref(), relative.as_deref())?
                    .ok_or_else(|| format!("Missing MJCF include {file:?}"))?;
            if !included.insert(path.to_owned()) {
                return Err(format!("MJCF file {path:?} is already included"));
            }
            let mut document = {
                let bytes = assets.bytes(key);
                let xml = std::str::from_utf8(&bytes).map_err(|e| format!("{path}: {e}"))?;
                parse(xml).map_err(|e| format!("{path}: {e}"))?
            };
            if document.children.is_empty() {
                return Err(format!("Empty MJCF include {path:?}"));
            }
            expand_includes(
                &mut document,
                model_dir,
                directory(path),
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
        if !(1..=200_000).contains(&count) || faces.len() != count as usize * 50 {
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
                if point.iter().any(|value| value.abs() > (1_u32 << 30) as f32) {
                    return Err("Binary STL vertex exceeds maximum bounds".into());
                }
                let key = point.map(f32::to_bits);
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
}

#[derive(Clone, Debug)]
pub struct Geom {
    pub(crate) sdf: Option<sdf::Surface>,
    pub name: String,
    pub body: usize,
    pub pose: Pose,
    pub(crate) same_frame: SameFrame,
    pub shape: Shape,
    pub size: Vec3,
    pub rgba: [f32; 4],
    pub material: Option<usize>,
    pub group: u32,
    pub(crate) cast_shadow: bool,
    pub(crate) contype: u32,
    pub(crate) conaffinity: u32,
    pub(crate) condim: u32,
    pub(crate) priority: i32,
    pub(crate) solmix: f64,
    pub(crate) gap: f64,
    pub(crate) adhesion: f64,
    pub(crate) surface_velocity: [f64; 6],
    pub(crate) fluid: Option<GeomFluid>,
    pub(crate) friction: [f64; 3],
    pub(crate) collider: Option<SharedShape>,
    pub(crate) softness: Softness,
}
impl Geom {
    pub(crate) fn mujoco_type(&self) -> i32 {
        if self.sdf.is_some() {
            8
        } else {
            self.shape.mujoco_type()
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Softness {
    pub reference: [f64; 2],
    pub impedance: [f64; 5],
    pub margin: f64,
}

impl Softness {
    pub(crate) fn reference_is_mixed([first, second]: [f64; 2]) -> bool {
        (first > 0.) != (second > 0.)
    }

    pub(crate) fn effective_reference(self) -> [f64; 2] {
        if Self::reference_is_mixed(self.reference) {
            [0.02, 1.]
        } else {
            self.reference
        }
    }

    fn read(node: &Element, limit: bool) -> Result<Self, String> {
        let reference =
            node.partial_array(if limit { "solreflimit" } else { "solref" }, [0.02, 1.])?;
        let impedance = node.partial_array(
            if limit { "solimplimit" } else { "solimp" },
            [0.9, 0.95, 0.001, 0.5, 2.],
        )?;
        // The solver replaces mixed references and clamps impedance when
        // using it. Preserve the authored values in the compiled model.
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
    pub group: i32,
    pub kind: JointKind,
    pub qpos: usize,
    pub dof: usize,
    pub pos: Vec3,
    pub axis: Unit<Vec3>,
    pub range: Option<[f64; 2]>,
    pub force_range: Option<[f64; 2]>,
    pub inactive_range: [f64; 2],
    pub inactive_force_range: [f64; 2],
    pub actuator_gravity_compensation: bool,
    pub reference: f64,
    pub spring_yield: f64,
    pub plastic_address: Option<usize>,
    pub stiffness: [f64; 3],
    pub softness: Softness,
}

impl Joint {
    pub fn dofs(&self) -> std::ops::Range<usize> {
        self.dof..self.dof + self.kind.widths().1
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DofParameters {
    pub damping: [f64; 3],
    pub friction_loss: f64,
    pub friction: Softness,
    pub armature: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct Inertia {
    pub mass: f64,
    pub center: Vec3,
    pub tensor: Matrix3<f64>,
    pub rotation: UnitQuaternion<f64>,
    pub(crate) local_diagonal: Option<Vec3>,
}

impl Inertia {
    pub(crate) fn principal_axes(&self) -> (UnitQuaternion<f64>, Vec3) {
        self.local_diagonal.map_or_else(
            || mass::principal_axes(self.tensor, 0.),
            |moments| (self.rotation, moments),
        )
    }

    fn from_tensor(mass: f64, center: Vec3, tensor: Matrix3<f64>) -> Self {
        let (rotation, local_diagonal) = mass::principal_axes(tensor, 0.);
        Self {
            mass,
            center,
            tensor,
            rotation,
            local_diagonal: Some(local_diagonal),
        }
    }
}

impl Default for Inertia {
    fn default() -> Self {
        Self {
            mass: 0.,
            center: Vec3::zeros(),
            tensor: Matrix3::zeros(),
            rotation: UnitQuaternion::identity(),
            local_diagonal: None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Body {
    pub name: String,
    pub parent: usize,
    pub pose: Pose,
    pub inertia: Inertia,
    pub inertia_frame: SameFrame,
    pub gravity_compensation: f64,
    pub joints: std::ops::Range<usize>,
    pub ancestors: Vec<usize>,
    pub weld: usize,
    pub mocap_id: Option<usize>,
    pub simple: u8,
    pub sleep: SleepPolicy,
}

#[derive(Clone, Debug)]
pub(crate) struct Activation {
    pub index: usize,
    pub count: usize,
    pub kind: ActivationKind,
    pub parameters: [f64; 10],
    pub range: Option<[f64; 2]>,
    pub early: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum ActivationKind {
    Plugin = 0,
    Integrator = 1,
    Filter = 2,
    FilterExact = 3,
    Muscle = 4,
    DcMotor = 5,
    Pid = 6,
    User = 7,
}

impl Activation {
    pub fn state_count(kind: ActivationKind, parameters: &[f64; 10], gain: &[f64; 10]) -> usize {
        match kind {
            ActivationKind::Pid => usize::from(parameters[1] > 0.) + usize::from(gain[0] > 0.),
            ActivationKind::DcMotor => dcmotor::Slots::new(parameters, gain).count,
            _ => 1,
        }
    }

    pub fn rate(&self, state: f64, control: f64) -> f64 {
        match self.kind {
            ActivationKind::Integrator => control,
            ActivationKind::Muscle => muscle::activation_rate(control, state, &self.parameters),
            ActivationKind::User => 0.,
            _ => (control - state) / self.parameters[0].max(1e-15),
        }
    }

    pub fn advance(&self, state: f64, rate: f64, timestep: f64) -> f64 {
        let interval = if self.kind == ActivationKind::FilterExact {
            let tau = self.parameters[0].max(1e-15);
            tau * (1. - (-timestep / tau).exp())
        } else {
            timestep
        };
        let state = state + rate * interval;
        self.range
            .map_or(state, |[low, high]| state.clamp(low, high))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum GainKind {
    Fixed = 0,
    Affine = 1,
    Muscle = 2,
    DcMotor = 3,
    So3 = 4,
    Pid = 5,
    User = 6,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum BiasKind {
    None = 0,
    Affine = 1,
    Muscle = 2,
    DcMotor = 3,
    So3 = 4,
    User = 5,
}

#[derive(Clone, Debug)]
pub(crate) struct Actuator {
    pub name: String,
    pub group: i32,
    pub transmission: ActuatorTransmission,
    pub gear: [f64; 6],
    pub output_start: usize,
    pub control_start: usize,
    pub control_spec: i32,
    pub inactive_control_ranges: [[f64; 2]; 4],
    pub inactive_activation_range: [f64; 2],
    pub inactive_force_range: [f64; 2],
    pub control_limits: [Option<[f64; 2]>; 4],
    pub sampling: Sampling,
    pub force_range: Option<[f64; 2]>,
    pub activation: Option<Activation>,
    pub gain_kind: GainKind,
    pub gain: [f64; 10],
    pub bias_kind: BiasKind,
    pub bias: [f64; 10],
    pub damping: [f64; 3],
    pub armature: f64,
    pub length_ranges: [[f64; 2]; 3],
    pub reference_acceleration: Option<f64>,
    pub instance: Option<String>,
    pub plugin_pid: Option<plugin_pid::Pid>,
}

pub(crate) use crate::ActuatorTransmission;
impl ActuatorTransmission {
    pub(crate) fn output_count(self) -> usize {
        match self {
            Self::BallOrientation(_) | Self::SiteOrientation { .. } => 3,
            _ => 1,
        }
    }

    pub(crate) fn target(self) -> Option<Transmission> {
        match self {
            Self::Joint { id, .. } => Some(Transmission::Joint(id)),
            Self::Tendon(id) => Some(Transmission::Tendon(id)),
            _ => None,
        }
    }

    pub(crate) fn limit(self, model: &Model) -> Option<[f64; 2]> {
        match self.target()? {
            Transmission::Joint(id) => model.joints[id].range,
            Transmission::Tendon(id) => model.tendons[id].range,
        }
    }
}

impl Actuator {
    fn uses_damping_ratio(&self) -> bool {
        self.bias[2] > 0.
            && (self.gain_kind == GainKind::Pid
                || matches!(self.bias_kind, BiasKind::Affine | BiasKind::So3)
                    && self.gain[0] == -self.bias[1])
    }

    pub fn outputs(&self) -> std::ops::Range<usize> {
        self.output_start..self.output_start + self.transmission.output_count()
    }

    pub fn rotational_period(&self, model: &Model) -> f64 {
        let servo = self.gain_kind == GainKind::Fixed
            && self.bias_kind == BiasKind::Affine
            && self.gain[0] == -self.bias[1]
            && self.activation.as_ref().is_none_or(|state| {
                matches!(
                    state.kind,
                    ActivationKind::Integrator
                        | ActivationKind::Filter
                        | ActivationKind::FilterExact
                )
            });
        if !servo && self.gain_kind != GainKind::Pid {
            return 0.;
        }
        let angular = match self.transmission {
            ActuatorTransmission::Joint { id, .. } if model.joints[id].kind == JointKind::Ball => {
                &self.gear[..3]
            }
            ActuatorTransmission::Site {
                reference: Some(_), ..
            } if self.gear[..3] == [0.; 3] => &self.gear[3..],
            _ => return 0.,
        };
        std::f64::consts::TAU * Vec3::from_column_slice(angular).norm()
    }

    pub fn control_count(&self) -> usize {
        match self.gain_kind {
            GainKind::So3 => {
                if self.control_spec == 2 {
                    4
                } else {
                    3
                }
            }
            GainKind::Pid | GainKind::DcMotor => (self.control_spec & 15).count_ones() as usize,
            _ => 1,
        }
    }

    pub(crate) fn quaternion_input(&self) -> bool {
        self.gain_kind == GainKind::So3 && self.control_spec == 2
    }

    pub fn has_passive_properties(&self) -> bool {
        self.armature != 0. || self.damping != [0.; 3]
    }

    pub fn uses_muscle_curves(&self) -> bool {
        self.gain_kind == GainKind::Muscle || self.bias_kind == BiasKind::Muscle
    }
}
pub(crate) use crate::Keyframe;

#[derive(Clone, Debug)]
pub(crate) struct Equality {
    pub name: String,
    pub kind: EqualityKind,
    pub softness: Softness,
    pub active: bool,
}

#[derive(Clone, Debug)]
pub(crate) enum EqualityKind {
    Scalar {
        first: Transmission,
        second: Option<Transmission>,
        polynomial: [f64; 5],
    },
    Spatial {
        targets: EqualityTargets,
        weld: Option<Weld>,
    },
    FlexEdges(usize),
    FlexStrain {
        flex: usize,
        element: usize,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum EqualityTargets {
    Bodies { ids: [usize; 2], anchors: [Vec3; 2] },
    Sites([usize; 2]),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Weld {
    pub rotation: UnitQuaternion<f64>,
    pub torque_scale: f64,
    pub implicit_pose: bool,
}

pub(crate) const DISABLE_CONSTRAINT: i32 = 1;
pub(crate) const DISABLE_EQUALITY: i32 = 1 << 1;
pub(crate) const DISABLE_FRICTION_LOSS: i32 = 1 << 2;
pub(crate) const DISABLE_LIMIT: i32 = 1 << 3;
pub(crate) const DISABLE_SPRING: i32 = 1 << 5;
pub(crate) const DISABLE_DAMPER: i32 = 1 << 6;
pub(crate) const DISABLE_CLAMP_CONTROL: i32 = 1 << 8;
pub(crate) const DISABLE_WARMSTART: i32 = 1 << 9;
pub(crate) const DISABLE_ACTUATION: i32 = 1 << 11;
pub(crate) const DISABLE_REFSAFE: i32 = 1 << 12;
pub(crate) const DISABLE_MIDPHASE: i32 = 1 << 14;
pub(crate) const DISABLE_EULER_DAMPING: i32 = 1 << 15;
pub(crate) const DISABLE_AUTORESET: i32 = 1 << 16;
pub(crate) const DISABLE_NATIVECCD: i32 = 1 << 17;
pub(crate) const DISABLE_ISLAND: i32 = 1 << 18;
pub(crate) const DISABLE_MULTICCD: i32 = 1 << 19;
pub(crate) const ENABLE_ENERGY: i32 = 1 << 1;
pub(crate) const ENABLE_FWDINV: i32 = 1 << 2;
pub(crate) const ENABLE_INVDISCRETE: i32 = 1 << 3;
pub(crate) const ENABLE_SLEEP: i32 = 1 << 4;
pub(crate) const ENABLE_IPC: i32 = 1 << 6;
pub(crate) const ENABLE_SPECULATIVE: i32 = 1 << 7;
pub(crate) const ENABLE_DIAGEXACT: i32 = 1 << 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Integrator {
    Euler,
    RungeKutta,
    Implicit,
    ImplicitFast,
    Discrete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Solver {
    ProjectedGaussSeidel = 0,
    ConjugateGradient = 1,
    Newton = 2,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum JacobianMode {
    Dense = 0,
    Sparse = 1,
    Auto = 2,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LegacyArena {
    pub contacts: Option<usize>,
    pub constraint_rows: Option<usize>,
    pub stack_words: Option<usize>,
}

impl LegacyArena {
    fn parse(node: &Element) -> Result<Self, String> {
        let count = |field| {
            let value = node.attr(field).unwrap_or("-1").trim();
            match value.parse::<i32>() {
                Ok(-1) => Ok(None),
                Ok(size) if size >= 0 => Ok(Some(size as usize)),
                _ => Err(format!(
                    "Invalid {field} in <size>, expected an integer >= -1"
                )),
            }
        };
        Ok(Self {
            contacts: count("nconmax")?,
            constraint_rows: count("njmax")?,
            stack_words: count("nstack")?,
        })
    }

    pub(crate) fn bytes(self, model: &Model) -> Result<usize, String> {
        const CONTACT_BYTES: u128 = 608;
        const NUM: u128 = 8;
        const INT: u128 = 4;
        const MEGABYTE: u128 = 1 << 20;
        let contacts = self.contacts.unwrap_or(100) as u128;
        let rows = self.constraint_rows.unwrap_or(500) as u128;
        let nv = model.nv as u128;
        let [flex_dofs, colliding_dofs, hessian, factor] = if self.stack_words.is_none() {
            model.flex_arena_estimate(rows)
        } else {
            [0; 4]
        };
        let stack_words = self.stack_words.map_or_else(
            || {
                let wraps = model
                    .tendons
                    .iter()
                    .map(|tendon| match &tendon.path {
                        TendonPath::Fixed(path) => path.len() as u128,
                        TendonPath::Spatial(path) => path.len() as u128,
                    })
                    .sum::<u128>();
                let linear = [
                    model.qpos0.len(),
                    model.nv,
                    model.nu,
                    model.na,
                    model.bodies.len(),
                    model.joints.len(),
                    model.geoms.len(),
                    model.sites.len(),
                    model.equalities.len(),
                    model.tendons.len(),
                ]
                .into_iter()
                .map(|count| count as u128)
                .sum::<u128>()
                    + wraps;
                let quadratic = rows + model.equalities.len() as u128 + nv - flex_dofs;
                (5 * quadratic * quadratic + 20 * linear).max(1000)
            },
            |words| words as u128,
        );
        let workspace = contacts * CONTACT_BYTES
            + rows * (8 * INT + 14 * NUM)
            + nv * 3 * INT
            + rows * nv * (2 * INT + 2 * NUM)
            + rows * rows * (INT + NUM);
        let row_width = 2 * INT + 2 * NUM;
        let factor_values = if model.contacts.elliptic { 2 } else { 1 };
        let flex_bytes = hessian * (6 * INT + 5 * NUM) + factor * (3 * INT + factor_values * NUM);
        let extra = flex_bytes.saturating_sub(rows * flex_dofs * row_width)
            + flex_bytes / 2
            + (rows * colliding_dofs * row_width).min(64 * MEGABYTE);
        usize::try_from((stack_words * NUM + workspace + extra).next_multiple_of(MEGABYTE))
            .map_err(|_| "MuJoCo arena size exceeds the platform limit".into())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FluidOptions {
    pub wind: Vec3,
    pub density: f64,
    pub viscosity: f64,
}

impl FluidOptions {
    pub(crate) fn is_active(self) -> bool {
        self.density > 0. || self.viscosity > 0.
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BodyBvh {
    pub(crate) margin: f64,
    pub(crate) nodes: Vec<BodyBvhNode>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BodyBvhNode {
    pub(crate) bounds: [f64; 6],
    pub(crate) children: [Option<usize>; 2],
    pub(crate) geom: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    pub timestep: f64,
    pub(crate) visual: VisualSettings,
    pub(crate) statistics: SceneStatistics,
    pub geoms: Vec<Geom>,
    pub meshes: Rc<Vec<Mesh>>,
    pub(crate) mesh_frames: Vec<MeshFrame>,
    pub(crate) mesh_attributes: Vec<crate::MeshAttributes>,
    pub(crate) materials: Vec<crate::Material>,
    pub(crate) textures: Vec<crate::Texture>,
    pub(crate) heightfields: Vec<HeightField>,
    pub(crate) flexes: Vec<crate::mjb::EdgeFlex>,
    pub(crate) flex_factor_order: Option<Vec<i32>>,
    pub(crate) skins: Vec<crate::Skin>,
    pub cameras: Vec<Camera>,
    pub(crate) camera_placements: Vec<CameraPlacement>,
    pub lights: Vec<Light>,
    pub(crate) light_placements: Vec<LightPlacement>,
    pub(crate) bodies: Vec<Body>,
    pub(crate) body_bvh: Vec<BodyBvh>,
    pub(crate) imported_geom_bounds: Option<Vec<([f64; 6], f64)>>,
    pub(crate) joints: Vec<Joint>,
    pub(crate) dofs: Vec<DofParameters>,
    pub(crate) compiled_dof_m0: Option<Vec<f64>>,
    pub(crate) compiled_dof_invweight0: Option<Vec<f64>>,
    pub(crate) compiled_body_invweight0: Option<Vec<[f64; 2]>>,
    pub(crate) compiled_subtree_masses: Option<Vec<f64>>,
    pub(crate) qpos0: Vec<f64>,
    pub(crate) qpos_spring: Vec<f64>,
    pub(crate) nmocap: usize,
    pub(crate) nv: usize,
    pub(crate) na: usize,
    pub(crate) nu: usize,
    pub(crate) nplastic: usize,
    pub(crate) nuserdata: usize,
    pub(crate) arena_memory: Option<usize>,
    pub(crate) legacy_arena: LegacyArena,
    pub(crate) sites: Vec<Site>,
    pub(crate) site_frames: Vec<SameFrame>,
    pub(crate) actuators: Vec<Actuator>,
    pub(crate) tendons: Vec<Tendon>,
    pub(crate) controllers: Vec<Controller>,
    pub(crate) plugins: indexmap::IndexMap<String, PluginDefinition>,
    pub(crate) custom: crate::custom::CustomData,
    pub(crate) user_data: ObjectUserData,
    pub(crate) keyframes: Vec<Keyframe>,
    // Data instances share runtime edits while names remain immutable.
    pub(crate) keyframe_updates: std::cell::RefCell<BTreeMap<usize, Keyframe>>,
    pub(crate) equalities: Vec<Equality>,
    pub(crate) equalities_enabled: bool,
    pub(crate) constraints_enabled: bool,
    pub(crate) friction_loss_enabled: bool,
    pub(crate) limits_enabled: bool,
    pub(crate) warmstart_enabled: bool,
    pub(crate) islands_enabled: bool,
    pub(crate) springs_enabled: bool,
    pub(crate) dampers_enabled: bool,
    pub(crate) euler_damping_enabled: bool,
    pub(crate) autoreset_enabled: bool,
    pub(crate) midphase_enabled: bool,
    pub(crate) multiccd_enabled: bool,
    pub(crate) nativeccd_enabled: bool,
    pub(crate) actuation_enabled: bool,
    pub(crate) clamp_control: bool,
    pub(crate) reference_safety: bool,
    pub(crate) exact_constraint_diagonal: bool,
    pub(crate) energy_enabled: bool,
    pub(crate) forward_inverse_enabled: bool,
    pub(crate) discrete_inverse_enabled: bool,
    pub(crate) ipc: bool,
    pub(crate) speculative_enabled: bool,
    pub(crate) disabled_actuator_groups: u32,
    pub(crate) contacts: Contacts,
    pub(crate) sensors: Vec<Sensor>,
    pub(crate) sensor_values: usize,
    pub(crate) sensors_enabled: bool,
    pub(crate) gravity: Vec3,
    pub(crate) gravity_enabled: bool,
    pub(crate) has_gravity_compensation: bool,
    pub(crate) magnetic: Vec3,
    pub(crate) fluid: FluidOptions,
    pub(crate) iterations: u32,
    pub(crate) tolerance: f64,
    pub(crate) ls_tolerance: f64,
    pub(crate) ls_iterations: u32,
    pub(crate) noslip_iterations: u32,
    pub(crate) noslip_tolerance: f64,
    pub(crate) ccd_iterations: u32,
    pub(crate) ccd_tolerance: f64,
    pub(crate) sdf_initpoints: i32,
    pub(crate) sdf_iterations: i32,
    pub(crate) sleep: bool,
    pub(crate) sleep_tolerance: f64,
    pub(crate) dof_lengths: Vec<f64>,
    pub(crate) integrator: Integrator,
    pub(crate) solver: Solver,
    pub(crate) jacobian_mode: JacobianMode,
}

impl Model {
    #[cfg(test)]
    pub(crate) fn mesh_polygon_normals_trace(&self, mesh: usize) -> Vec<[f64; 3]> {
        self.mesh_frames[mesh]
            .polygons
            .iter()
            .map(|polygon| [polygon.normal.x, polygon.normal.y, polygon.normal.z])
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn mesh_vertex_polygons_trace(&self, mesh: usize) -> Vec<Vec<usize>> {
        let frame = &self.mesh_frames[mesh];
        let count = self.meshes[mesh].vertices.len();
        (0..count)
            .map(|vertex| {
                frame
                    .polygons
                    .iter()
                    .enumerate()
                    .filter_map(|(polygon, face)| {
                        face.vertices.contains(&vertex).then_some(polygon)
                    })
                    .collect()
            })
            .collect()
    }

    #[cfg(all(test, feature = "native-bindings"))]
    pub(crate) fn collision_mesh_trace(&self) -> Vec<u64> {
        let mut trace = Vec::new();
        let push_f64 = |trace: &mut Vec<u64>, value: f64| trace.push(value.to_bits());
        trace.push(self.meshes.len() as u64);
        for mesh in self.meshes.iter() {
            trace.push(mesh.vertices.len() as u64);
            for vertex in &mesh.vertices {
                for value in vertex.iter() {
                    push_f64(&mut trace, *value);
                }
            }
            trace.push(mesh.faces.len() as u64);
            for face in &mesh.faces {
                trace.extend(face.map(u64::from));
            }
        }
        trace.push(self.mesh_frames.len() as u64);
        for frame in &self.mesh_frames {
            for value in frame
                .pose
                .translation
                .vector
                .iter()
                .chain(frame.scale.iter())
            {
                push_f64(&mut trace, *value);
            }
            let q = frame.pose.rotation.quaternion();
            for value in [q.w, q.i, q.j, q.k] {
                push_f64(&mut trace, value);
            }
            trace.push(frame.polygons.len() as u64);
            for polygon in &frame.polygons {
                for value in polygon.normal.iter() {
                    push_f64(&mut trace, *value);
                }
                trace.push(polygon.vertices.len() as u64);
                trace.extend(polygon.vertices.iter().map(|&vertex| vertex as u64));
            }
            if let Some(support) = &frame.support {
                trace.push(1);
                trace.extend(support.graph.iter().map(|&value| value as u32 as u64));
                trace.extend(support.extrema.map(|value| value as u32 as u64));
            } else {
                trace.push(0);
            }
            trace.push(frame.octree.len() as u64);
            for node in frame.octree.iter() {
                trace.push(node.depth as u32 as u64);
                trace.extend(node.children.map(|value| value as u32 as u64));
                for value in node.bounds.into_iter().chain(node.coefficients) {
                    push_f64(&mut trace, value);
                }
            }
        }
        trace
    }

    pub(crate) fn disables_actuator(&self, actuator: &Actuator) -> bool {
        (0..31).contains(&actuator.group)
            && self.disabled_actuator_groups & (1 << actuator.group) != 0
    }

    pub(crate) fn output_count(&self) -> usize {
        self.actuators
            .last()
            .map_or(0, |actuator| actuator.outputs().end)
    }

    pub(crate) fn initial_mocap_state(&self) -> (Vec<f64>, Vec<f64>) {
        let mut positions = vec![0.; 3 * self.nmocap];
        let mut quaternions = vec![0.; 4 * self.nmocap];
        for body in &self.bodies {
            if let Some(id) = body.mocap_id {
                positions[3 * id..3 * id + 3]
                    .copy_from_slice(body.pose.translation.vector.as_slice());
                let q = body.pose.rotation.quaternion();
                quaternions[4 * id..4 * id + 4].copy_from_slice(&[q.w, q.i, q.j, q.k]);
            }
        }
        (positions, quaternions)
    }

    fn mark_simple_bodies(&mut self, disabled: &BTreeSet<usize>) {
        // MuJoCo omits off-diagonal inertia entries for isolated bodies with aligned frames.
        const FRAME_EPSILON: f64 = 1e-6;
        let at_origin = |position: Vec3| position.abs().max() < FRAME_EPSILON;
        for id in 0..self.bodies.len() {
            let body = &self.bodies[id];
            let parent = body.parent;
            let orientation = body.inertia.rotation.quaternion();
            let aligned = at_origin(body.inertia.center)
                && at_origin(orientation.vector().into_owned())
                && (orientation.w.abs() - 1.).abs() < FRAME_EPSILON;
            let isolated = parent == 0
                || (self.bodies[parent].parent == 0 && self.bodies[parent].joints.is_empty());
            let mut simple = u8::from(aligned && isolated && !disabled.contains(&id));
            let mut has_rotation = false;
            for joint in &self.joints[body.joints.clone()] {
                let scalar = matches!(joint.kind, JointKind::Hinge | JointKind::Slide);
                let aligned_axis = joint
                    .axis
                    .iter()
                    .filter(|value| value.abs() > 1e-14)
                    .count()
                    == 1;
                if has_rotation || !at_origin(joint.pos) || scalar && !aligned_axis {
                    simple = 0;
                    break;
                }
                has_rotation |= matches!(joint.kind, JointKind::Ball | JointKind::Hinge);
            }
            if simple != 0
                && !body.joints.is_empty()
                && self.joints[body.joints.clone()]
                    .iter()
                    .all(|joint| joint.kind == JointKind::Slide)
            {
                simple = 2;
            }
            self.bodies[id].simple = simple;
            if parent > 0 {
                self.bodies[parent].simple = 0;
            }
        }
        for (id, tendon) in self.tendons.iter().enumerate() {
            if tendon.armature == 0.
                && !self.actuators.iter().any(|actuator| {
                    actuator.transmission == ActuatorTransmission::Tendon(id)
                        && actuator.armature != 0.
                })
            {
                continue;
            }
            let columns = tendon.columns(self);
            for body in &mut self.bodies {
                if body.simple != 0
                    && self.joints[body.joints.clone()]
                        .iter()
                        .flat_map(Joint::dofs)
                        .any(|dof| columns.binary_search(&dof).is_ok())
                {
                    body.simple = 0;
                }
            }
        }
    }

    pub(crate) fn effective_gravity(&self) -> Vec3 {
        if self.gravity_enabled {
            self.gravity
        } else {
            Vec3::zeros()
        }
    }

    pub(crate) fn take_scene(&mut self) -> crate::scene::Scene {
        crate::scene::Scene {
            name: self.name.clone(),
            timestep: self.timestep,
            visual: self.visual,
            statistics: self.statistics,
            geoms: self
                .geoms
                .iter()
                .map(|g| crate::Geom {
                    name: g.name.clone(),
                    body: g.body,
                    pose: g.pose,
                    shape: g.shape,
                    size: g.size,
                    rgba: crate::scene::appearance(
                        g.rgba,
                        g.material.map(|id| &self.materials[id]),
                    ),
                    group: g.group,
                    material: g.material,
                    cast_shadow: g.cast_shadow,
                })
                .collect(),
            meshes: Rc::clone(&self.meshes),
            mesh_attributes: std::mem::take(&mut self.mesh_attributes),
            materials: self.materials.clone(),
            textures: std::mem::take(&mut self.textures),
            heightfields: self.heightfields.clone(),
            flexes: self.flexes.iter().map(|flex| flex.info.clone()).collect(),
            skins: std::mem::take(&mut self.skins),
            sites: self
                .sites
                .iter()
                .cloned()
                .map(|mut site| {
                    site.rgba = crate::scene::appearance(
                        site.rgba,
                        site.material.map(|id| &self.materials[id]),
                    );
                    site
                })
                .collect(),
            tendons: self
                .tendons
                .iter()
                .map(|tendon| crate::TendonInfo {
                    name: tendon.name.clone(),
                    width: tendon.width,
                    rgba: crate::scene::appearance(
                        tendon.rgba,
                        tendon.material.map(|id| &self.materials[id]),
                    ),
                    material: tendon.material,
                    group: tendon.group,
                })
                .collect(),
            cameras: self.cameras.clone(),
            lights: self
                .lights
                .iter()
                .zip(&self.light_placements)
                .filter(|(_, rig)| rig.active)
                .map(|(light, _)| light.clone())
                .collect(),
            bodies: self
                .bodies
                .iter()
                .map(|body| {
                    let moves =
                        !body.ancestors.is_empty() || self.bodies[body.weld].mocap_id.is_some();
                    (body.name.clone(), moves)
                })
                .collect(),
            body_mocap_ids: self
                .bodies
                .iter()
                .map(|body| self.bodies[body.weld].mocap_id)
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
            actuator_controls: self
                .actuators
                .iter()
                .map(|actuator| {
                    (
                        actuator.control_start..actuator.control_start + actuator.control_count(),
                        actuator.control_spec,
                    )
                })
                .collect(),
            actuator_outputs: self.actuators.iter().map(Actuator::outputs).collect(),
            equality_names: self
                .equalities
                .iter()
                .map(|equality| equality.name.clone())
                .collect(),
            controller_names: self
                .plugins
                .keys()
                .map(|name| crate::builtin_plugins::instance_name(name).to_owned())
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
            custom: std::mem::take(&mut self.custom),
            user_data: std::mem::take(&mut self.user_data),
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
        let assets = Bundle::new(assets);
        let root = Self::parse_document(entry, bytes)?;
        Self::compile_document(root, &path, &assets)
    }

    pub(crate) fn from_file(path: &std::path::Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        Self::from_file_document(path, &bytes, &Assets::new())
    }

    pub(crate) fn from_file_document(
        path: &std::path::Path,
        bytes: &[u8],
        supplied: &Assets,
    ) -> Result<Self, String> {
        let path = std::path::absolute(path).map_err(|error| error.to_string())?;
        let entry = path.to_str().ok_or("Expected a UTF-8 model filename")?;
        let entry = entry.replace('\\', "/");
        let assets = Bundle::new(supplied).with_filesystem();
        Self::compile_document(Self::parse_document(&entry, bytes)?, &entry, &assets)
    }

    pub(crate) fn from_archive(
        mount: &str,
        document: &str,
        xml: &[u8],
        bytes: &[u8],
        supplied: &Assets,
        aliases: &Assets,
    ) -> Result<Self, String> {
        let assets = Bundle::new(supplied).with_aliases(aliases);
        assets.mount(mount, bytes.to_vec())?;
        let root = Self::parse_document(document, xml)?;
        Self::compile_document(root, document, &assets)
    }

    fn parse_document(entry: &str, bytes: &[u8]) -> Result<Element, String> {
        let xml = std::str::from_utf8(bytes).map_err(|e| format!("{entry}: {e}"))?;
        parse(xml).map_err(|e| format!("{entry}: {e}"))
    }

    fn compile_document(
        mut root: Element,
        path: &str,
        assets: &Bundle<'_>,
    ) -> Result<Self, String> {
        if root.tag.eq_ignore_ascii_case("robot") {
            return urdf::lower(root, directory(path))
                .and_then(|root| Compiler::build(root, assets))
                .map_err(|error| format!("{path}: {error}"));
        }
        if root.tag != "mujoco" {
            return Err(format!("{path}: expected a <mujoco> or <robot> document"));
        }
        let model_dir = directory(path);
        let mut included = BTreeSet::from([path.to_owned()]);
        expand_includes(&mut root, model_dir, model_dir, assets, &mut included, 0)?;
        merge_sections(&mut root)?;
        attachment::expand(&mut root, path, assets)?;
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
}

fn merge_sections(root: &mut Element) -> Result<(), String> {
    let mut sections = BTreeMap::<String, usize>::new();
    for mut node in std::mem::take(&mut root.children) {
        if matches!(
            node.tag.as_str(),
            "asset"
                | "worldbody"
                | "actuator"
                | "equality"
                | "sensor"
                | "contact"
                | "tendon"
                | "deformable"
                | "keyframe"
                | "custom"
                | "extension"
                | "visual"
                | "compiler"
                | "option"
                | "size"
                | "statistic"
        ) {
            match node.tag.as_str() {
                "visual" => {
                    scene_settings::visual(&node)?;
                }
                "compiler" => {
                    node.check(COMPILER_ATTRIBUTES)?;
                    if node.attr("coordinate") == Some("global") {
                        return Err("Global model coordinates are no longer supported".into());
                    }
                    if let Some(directory) = node.attrs.remove("assetdir") {
                        node.attrs
                            .entry("meshdir".into())
                            .or_insert_with(|| directory.clone());
                        node.attrs.entry("texturedir".into()).or_insert(directory);
                    }
                    for range in &node.children {
                        if range.tag != "lengthrange" {
                            return Err(format!("Unsupported compiler <{}>", range.tag));
                        }
                        range.leaf(muscle::LENGTH_RANGE_ATTRIBUTES)?;
                    }
                }
                "option" => {
                    node.check(OPTION_ATTRIBUTES)?;
                    if let Some(flags) = attachment::option_flags(&node)? {
                        flags.leaf(OPTION_FLAG_ATTRIBUTES)?;
                    }
                    if let Some(groups) = node.attr("actuatorgroupdisable") {
                        if groups.split_ascii_whitespace().count() > 31 {
                            return Err(
                                "actuatorgroupdisable accepts at most 31 entries per option".into(),
                            );
                        }
                        actuator_groups(groups)?;
                    }
                }
                "size" => {
                    node.leaf(SIZE_ATTRIBUTES)?;
                    if node.attr("memory").is_some() {
                        for legacy in ["nstack", "njmax"] {
                            if node.attr(legacy).is_some() {
                                return Err(format!(
                                    "At most one of 'memory', '{legacy}' can be specified in <size>"
                                ));
                            }
                        }
                    }
                }
                "statistic" => node.leaf("meaninertia meanmass meansize extent center")?,
                _ => node.check("")?,
            }
            if let Some(&id) = sections.get(&node.tag) {
                let previous = &mut root.children[id];
                match node.tag.as_str() {
                    "visual" => scene_settings::merge_visual(previous, node),
                    "compiler" | "option" | "size" | "statistic" => {
                        for (key, mut value) in node.attrs {
                            if let Some(original) = previous.attrs.get(&key) {
                                if key == "actuatorgroupdisable" {
                                    value = format!("{original} {value}");
                                } else if matches!(
                                    key.as_str(),
                                    "o_solref" | "o_solimp" | "o_friction"
                                ) {
                                    let count = value.split_whitespace().count();
                                    value = value
                                        .split_whitespace()
                                        .chain(original.split_whitespace().skip(count))
                                        .collect::<Vec<_>>()
                                        .join(" ");
                                }
                            }
                            previous.attrs.insert(key, value);
                        }
                        for child in node.children {
                            if let Some(existing) = previous
                                .children
                                .iter_mut()
                                .find(|item| item.tag == child.tag)
                            {
                                existing.attrs.extend(child.attrs);
                            } else {
                                previous.children.push(child);
                            }
                        }
                    }
                    _ => previous.children.append(&mut node.children),
                }
                continue;
            }
            sections.insert(node.tag.clone(), root.children.len());
        }
        root.children.push(node);
    }
    Ok(())
}

#[derive(Clone, Default)]
struct Defaults {
    attributes: BTreeMap<String, Attributes>,
    material_layers: texture::MaterialLayers,
}

fn apply_attributes(attributes: &mut Attributes, authored: &Attributes) {
    for (key, alternative) in [("kv", "dampratio"), ("dampratio", "kv")] {
        if authored.contains_key(key) {
            attributes.remove(alternative);
        }
    }
    if ORIENTATION_ATTRIBUTES
        .iter()
        .any(|key| authored.contains_key(*key))
    {
        for key in ORIENTATION_ATTRIBUTES {
            attributes.remove(key);
        }
    }
    for (key, value) in authored {
        let mut merged = value.clone();
        if matches!(
            key.as_str(),
            "size"
                | "friction"
                | "solref"
                | "solimp"
                | "solreffriction"
                | "solreflimit"
                | "solimplimit"
                | "damping"
                | "stiffness"
                | "springdamper"
                | "dynprm"
                | "gainprm"
                | "gear"
                | "biasprm"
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

fn apply_light_attributes(attributes: &mut Attributes, node: &Element) -> Result<(), String> {
    if node.attr("type").is_some() || node.attr("directional").is_some() {
        node.boolean("directional", false)?;
        attributes.remove("type");
        attributes.remove("directional");
    }
    apply_attributes(attributes, &node.attrs);
    Ok(())
}

struct Compiler<'a> {
    model: Model,
    camera_targets: Vec<Option<String>>,
    light_targets: Vec<Option<String>>,
    angle: f64,
    euler_sequence: [u8; 3],
    autolimits: bool,
    assets: &'a Bundle<'a>,
    defaults: BTreeMap<String, Defaults>,
    meshes: BTreeMap<String, usize>,
    mesh_instances: AssetInstances,
    mesh_inertias: Vec<mesh::MeshInertia>,
    mesh_materials: Vec<Option<String>>,
    heightfields: BTreeMap<String, usize>,
    heightfield_instances: AssetInstances,
    model_dir: String,
    mesh_dir: String,
    texture_dir: String,
    texture_passthrough: bool,
    strip_path: bool,
    fuse_static: bool,
    no_body_fusion: BTreeSet<usize>,
    no_simple_bodies: BTreeSet<usize>,
    visual_pruning: Option<VisualPruning>,
    fit_aabb: bool,
    align_free: bool,
    free_alignment_overrides: BTreeMap<usize, bool>,
    mass_options: mass::MassOptions,
    adjusted_inertia: BTreeSet<usize>,
    materials: BTreeMap<String, usize>,
    textures: BTreeMap<String, usize>,
    hulls: BTreeMap<usize, SharedShape>,
    explicit_contact_geoms: BTreeSet<String>,
    inertia_groups: std::ops::RangeInclusive<i32>,
    slide_scales: BTreeMap<usize, f64>,
    joint_springdampers: Vec<(usize, [f64; 2])>,
    containers: Containers,
    body_containers: BTreeMap<String, usize>,
    joint_containers: Vec<usize>,
    geom_containers: BTreeMap<String, usize>,
    site_containers: BTreeMap<String, usize>,
    camera_containers: Vec<usize>,
    tendon_scales: Vec<(Scale, bool)>,
    actuator_input_scales: BTreeMap<usize, f64>,
    actuator_state_scales: BTreeMap<usize, f64>,
    free_frames: BTreeMap<usize, Frame>,
    mocap_frames: BTreeMap<usize, Frame>,
    keyframe_targets: BTreeMap<usize, attached_keyframe::Target>,
    authored_user: user_data::AuthoredUserData,
}

impl<'a> Compiler<'a> {
    fn build(root: Element, assets: &'a Bundle<'a>) -> Result<Model, String> {
        Self::build_compiler(root, assets, false).map(|compiler| compiler.model)
    }

    fn build_compiler(
        root: Element,
        assets: &'a Bundle<'a>,
        state_layout_only: bool,
    ) -> Result<Self, String> {
        root.check("model")?;
        let mut compiler = Self {
            model: Model {
                name: root.attr("model").unwrap_or("MuJoCo world").into(),
                timestep: 0.002,
                visual: VisualSettings::default(),
                statistics: SceneStatistics::default(),
                gravity: Vec3::new(0., 0., -9.81),
                gravity_enabled: true,
                has_gravity_compensation: false,
                magnetic: Vec3::new(0., -0.5, 0.),
                fluid: FluidOptions::default(),
                iterations: 100,
                tolerance: 1e-8,
                ls_tolerance: 0.01,
                ls_iterations: 50,
                noslip_iterations: 0,
                noslip_tolerance: 1e-6,
                ccd_iterations: 35,
                ccd_tolerance: 1e-6,
                sdf_initpoints: 40,
                sdf_iterations: 10,
                sleep: false,
                sleep_tolerance: 0.001,
                dof_lengths: vec![],
                integrator: Integrator::Euler,
                solver: Solver::Newton,
                jacobian_mode: JacobianMode::Auto,
                body_bvh: Vec::new(),
                imported_geom_bounds: None,
                bodies: vec![Body {
                    name: "world".into(),
                    parent: 0,
                    pose: Pose::identity(),
                    inertia: Inertia::default(),
                    inertia_frame: SameFrame::Body,
                    gravity_compensation: 0.,
                    joints: 0..0,
                    ancestors: vec![],
                    weld: 0,
                    mocap_id: None,
                    simple: 0,
                    sleep: SleepPolicy::Auto,
                }],
                joints: vec![],
                qpos0: vec![],
                qpos_spring: vec![],
                dofs: vec![],
                compiled_dof_m0: None,
                compiled_dof_invweight0: None,
                compiled_body_invweight0: None,
                compiled_subtree_masses: None,
                nmocap: 0,
                nv: 0,
                na: 0,
                nu: 0,
                nplastic: 0,
                nuserdata: 0,
                arena_memory: None,
                legacy_arena: LegacyArena::default(),
                geoms: vec![],
                sites: vec![],
                site_frames: vec![],
                meshes: Rc::default(),
                mesh_frames: vec![],
                mesh_attributes: vec![],
                materials: vec![],
                textures: vec![],
                heightfields: vec![],
                flexes: vec![],
                flex_factor_order: None,
                skins: vec![],
                cameras: vec![],
                camera_placements: vec![],
                lights: vec![],
                light_placements: vec![],
                actuators: vec![],
                tendons: vec![],
                controllers: vec![],
                plugins: indexmap::IndexMap::new(),
                custom: crate::custom::CustomData::default(),
                user_data: ObjectUserData::default(),
                keyframes: vec![],
                keyframe_updates: Default::default(),
                equalities: vec![],
                equalities_enabled: true,
                constraints_enabled: true,
                friction_loss_enabled: true,
                limits_enabled: true,
                warmstart_enabled: true,
                islands_enabled: true,
                springs_enabled: true,
                dampers_enabled: true,
                euler_damping_enabled: true,
                autoreset_enabled: true,
                midphase_enabled: true,
                multiccd_enabled: true,
                nativeccd_enabled: true,
                actuation_enabled: true,
                clamp_control: true,
                reference_safety: true,
                exact_constraint_diagonal: false,
                energy_enabled: false,
                forward_inverse_enabled: false,
                discrete_inverse_enabled: false,
                ipc: false,
                speculative_enabled: false,
                disabled_actuator_groups: 0,
                contacts: Contacts::default(),
                sensors: vec![],
                sensor_values: 0,
                sensors_enabled: true,
            },
            camera_targets: vec![],
            light_targets: vec![],
            defaults: BTreeMap::from([(String::new(), Defaults::default())]),
            meshes: BTreeMap::new(),
            mesh_instances: AssetInstances::default(),
            mesh_inertias: vec![],
            mesh_materials: vec![],
            heightfields: BTreeMap::new(),
            heightfield_instances: AssetInstances::default(),
            model_dir: root.directory.clone(),
            mesh_dir: String::new(),
            texture_dir: String::new(),
            texture_passthrough: false,
            strip_path: false,
            fuse_static: false,
            no_body_fusion: BTreeSet::new(),
            no_simple_bodies: BTreeSet::new(),
            visual_pruning: None,
            fit_aabb: false,
            align_free: false,
            free_alignment_overrides: BTreeMap::new(),
            mass_options: mass::MassOptions::default(),
            adjusted_inertia: BTreeSet::new(),
            materials: BTreeMap::new(),
            textures: BTreeMap::new(),
            hulls: BTreeMap::new(),
            explicit_contact_geoms: BTreeSet::new(),
            slide_scales: BTreeMap::new(),
            joint_springdampers: Vec::new(),
            containers: Containers::default(),
            body_containers: BTreeMap::new(),
            joint_containers: Vec::new(),
            geom_containers: BTreeMap::new(),
            site_containers: BTreeMap::new(),
            camera_containers: Vec::new(),
            tendon_scales: Vec::new(),
            actuator_input_scales: BTreeMap::new(),
            actuator_state_scales: BTreeMap::new(),
            free_frames: BTreeMap::new(),
            mocap_frames: BTreeMap::new(),
            keyframe_targets: BTreeMap::new(),
            authored_user: user_data::AuthoredUserData::new(),
            inertia_groups: 0..=5,
            angle: std::f64::consts::PI / 180.,
            euler_sequence: *b"xyz",
            autolimits: true,
            assets,
        };
        let mut plugins = indexmap::IndexMap::new();
        let mut length_range = muscle::LengthRangeOptions::default();
        let mut keyframe_slots = 0;
        let mut sections = BTreeMap::new();
        for node in &root.children {
            if node.tag != "default" && sections.insert(node.tag.as_str(), node).is_some() {
                return Err(format!("Duplicate MJCF section <{}>", node.tag));
            }
            match node.tag.as_str() {
                "compiler" => {
                    node.check(COMPILER_ATTRIBUTES)?;
                    attachment::validate_conflict(node.attr("conflict"))?;
                    match node.attr("coordinate").unwrap_or("local") {
                        "local" => {}
                        "global" => {
                            return Err("Global model coordinates are no longer supported".into());
                        }
                        value => return Err(format!("Invalid compiler coordinate {value:?}")),
                    }
                    // Native uses this flag for parallel mesh processing and length-range compilation.
                    node.boolean("usethread", true)?;
                    // These options control MJCF export rather than compiled models.
                    for (key, default) in [
                        ("saveinertial", false),
                        ("savecompiled", true),
                        ("savecanonical", true),
                    ] {
                        node.boolean(key, default)?;
                    }
                    // Assets supplied in a memory bundle are embedded under either policy.
                    if !matches!(node.attr("passthrough"), None | Some("none" | "textures")) {
                        return Err("Invalid compiler passthrough policy".into());
                    }
                    compiler.texture_passthrough = node.attr("passthrough") == Some("textures");
                    if let Some(sequence) = node.attr("eulerseq") {
                        let axes = sequence.as_bytes();
                        if axes.len() != 3 || !axes.iter().all(|axis| b"xyzXYZ".contains(axis)) {
                            return Err("MJCF eulerseq requires three axes from xyzXYZ".into());
                        }
                        compiler.euler_sequence.copy_from_slice(axes);
                    }
                    for child in &node.children {
                        if child.tag != "lengthrange" {
                            return Err(format!("Unsupported compiler <{}>", child.tag));
                        }
                        length_range = muscle::LengthRangeOptions::read(child)?;
                    }
                    compiler.mesh_dir = node
                        .attr("meshdir")
                        .or_else(|| node.attr("assetdir"))
                        .unwrap_or_default()
                        .into();
                    compiler.texture_dir = node
                        .attr("texturedir")
                        .or_else(|| node.attr("assetdir"))
                        .unwrap_or_default()
                        .into();
                    compiler.strip_path = node.boolean("strippath", false)?;
                    compiler.fuse_static = node.boolean("fusestatic", false)?;
                    compiler.fit_aabb = node.boolean("fitaabb", false)?;
                    compiler.align_free = node.boolean("alignfree", false)?;
                    compiler.mass_options = mass::MassOptions::read(node)?;
                    compiler.angle = match node.attr("angle").unwrap_or("degree") {
                        "degree" => std::f64::consts::PI / 180.,
                        "radian" => 1.,
                        value => return Err(format!("Unsupported compiler angle {value:?}")),
                    };
                    compiler.autolimits = node.boolean("autolimits", true)?;
                    compiler.inertia_groups = mass::MassOptions::groups(node)?;
                }
                "option" => compiler.option(node)?,
                "visual" => compiler.model.visual = scene_settings::visual(node)?,
                "statistic" => {}
                "size" => {
                    node.leaf(SIZE_ATTRIBUTES)?;
                    compiler.authored_user.read_widths(node)?;
                    compiler.model.legacy_arena = LegacyArena::parse(node)?;
                    if let Some(value) = node.attr("memory") {
                        let memory = memory_size(value)?;
                        if memory == Some(0) {
                            return Err("MuJoCo arena memory must be nonzero".into());
                        }
                        compiler.model.arena_memory = memory;
                    }
                    let count = node
                        .attr("nuserdata")
                        .unwrap_or("0")
                        .parse::<i32>()
                        .ok()
                        .and_then(|count| usize::try_from(count).ok())
                        .ok_or("Invalid nuserdata in <size>")?;
                    compiler.model.nuserdata = count;
                    keyframe_slots = node
                        .attr("nkey")
                        .unwrap_or("0")
                        .parse::<i32>()
                        .map_err(|_| "Invalid nkey in <size>")?
                        .max(0) as usize;
                }
                "default" => Self::root_defaults(&mut compiler.defaults, node)?,
                "extension" => plugins = Self::plugins(node)?,
                "asset" | "worldbody" | "actuator" | "keyframe" | "equality" | "sensor"
                | "contact" | "tendon" | "deformable" | "custom" => {}
                _ => return Err(format!("Unsupported MJCF section <{}>", node.tag)),
            }
        }
        compiler.model.plugins = plugins;
        if sections
            .get("compiler")
            .map_or(Ok(false), |node| node.boolean("discardvisual", false))?
        {
            compiler.configure_visual_pruning(&sections)?;
        }
        if let Some(section) = sections.get("contact") {
            for pair in section.children.iter().filter(|entry| entry.tag == "pair") {
                let pair = compiler.with_defaults(pair, "")?;
                compiler.explicit_contact_geoms.extend(
                    [pair.attr("geom1"), pair.attr("geom2")]
                        .into_iter()
                        .flatten()
                        .map(str::to_owned),
                );
            }
        }
        if let Some(node) = sections.get("asset") {
            compiler.asset(node, sections.get("worldbody").copied())?;
        }
        if let Some(node) = sections.get("worldbody") {
            compiler.bodies(node)?;
        }
        for geom in &compiler.model.geoms {
            let weld = compiler.model.bodies[geom.body].weld;
            if geom.shape == Shape::Plane
                && weld != 0
                && compiler.model.bodies[weld].mocap_id.is_none()
            {
                return Err(format!(
                    "Plane geom {:?} requires a static or mocap body",
                    geom.name
                ));
            }
        }
        compiler.discard_inertia_meshes();
        if compiler.fuse_static {
            // Body and inertial frame sensors keep the bodies they reference.
            let mut kept = sections
                .get("sensor")
                .map_or_else(BTreeSet::new, |section| {
                    let mut bodies = BTreeSet::new();
                    for sensor in &section.children {
                        bodies.extend(sensor.attr("body"));
                        if matches!(
                            sensor.tag.as_str(),
                            "contact" | "distance" | "normal" | "fromto"
                        ) {
                            bodies.extend(
                                ["body1", "body2", "subtree1", "subtree2"]
                                    .into_iter()
                                    .filter_map(|attribute| sensor.attr(attribute)),
                            );
                        }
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
            if let Some(section) = sections.get("equality") {
                for equality in &section.children {
                    kept.extend(
                        [equality.attr("body1"), equality.attr("body2")]
                            .into_iter()
                            .flatten(),
                    );
                }
            }
            if let Some(section) = sections.get("actuator") {
                kept.extend(
                    section
                        .children
                        .iter()
                        .filter_map(|actuator| actuator.attr("body")),
                );
            }
            if let Some(section) = sections.get("deformable") {
                for flex in &section.children {
                    if let Some(bodies) = flex.attr("body") {
                        kept.extend(bodies.split_whitespace());
                    }
                }
            }
            if let Some(section) = sections.get("custom") {
                for entry in section.children.iter().filter(|entry| entry.tag == "tuple") {
                    kept.extend(entry.children.iter().filter_map(|element| {
                        if matches!(element.attr("objtype"), Some("body" | "xbody")) {
                            element.attr("objname")
                        } else {
                            None
                        }
                    }));
                }
            }
            if let Some(section) = sections.get("asset") {
                kept.extend(
                    section
                        .children
                        .iter()
                        .filter(|node| node.tag == "skin")
                        .flat_map(|node| node.children.iter().filter_map(|bone| bone.attr("body"))),
                );
            }
            let targets: Vec<_> = compiler
                .camera_targets
                .iter()
                .chain(&compiler.light_targets)
                .flatten()
                .cloned()
                .collect();
            kept.extend(targets.iter().map(String::as_str));
            let kept_site_bodies = sections
                .get("sensor")
                .into_iter()
                .flat_map(|section| &section.children)
                .filter(|sensor| matches!(sensor.tag.as_str(), "force" | "torque"))
                .filter_map(|sensor| compiler.model.site_id(sensor.attr("site")?))
                .map(|site| compiler.model.sites[site].body)
                .collect();
            compiler.fuse_static_bodies(&kept, &kept_site_bodies);
        }
        compiler.align_free_frames();
        for joint in &compiler.model.joints {
            if joint.kind == JointKind::Free {
                let positions = joint.qpos..joint.qpos + joint.kind.widths().0;
                compiler.model.qpos_spring[positions.clone()]
                    .copy_from_slice(&compiler.model.qpos0[positions]);
            }
        }
        if let Some(section) = sections.get("asset") {
            compiler.skins(section)?;
        }
        if let Some(section) = sections.get("deformable") {
            compiler.flexes(section, sections.get("equality").copied())?;
        }
        if let Some(section) = sections.get("contact") {
            compiler.contacts(section)?;
        }
        if let Some(section) = sections.get("tendon") {
            compiler.tendons(section)?;
        }
        for flex in &mut compiler.model.flexes {
            let size = flex.plastic_size();
            if size > 0 {
                flex.elasticity.plastic_address = Some(compiler.model.nplastic);
                compiler.model.nplastic += size;
            }
        }
        if let Some(node) = sections.get("actuator") {
            node.check("")?;
            for actuator in &node.children {
                compiler.actuator(actuator)?;
            }
        }
        if state_layout_only {
            return Ok(compiler);
        }
        compiler.model.validate_tendon_armatures()?;
        compiler.model.validate_flex_options()?;
        compiler.model.controllers =
            Controller::compile(&compiler.model, compiler.model.plugins.clone())?;
        if let Some(node) = sections.get("equality") {
            compiler.equalities(node)?;
        }
        compiler.keyframes(sections.get("keyframe").copied(), keyframe_slots)?;
        if let Some(node) = sections.get("sensor") {
            compiler.sensors(node)?;
        }
        compiler.model.user_data = std::mem::take(&mut compiler.authored_user).compile()?;
        if let Some(node) = sections.get("custom") {
            compiler.custom_data(node)?;
        }
        if let Some(node) = sections.get("sensor") {
            compiler.resolve_user_sensor_targets(node)?;
        }
        compiler.validate()?;
        compiler.mass_options.rescale(&mut compiler.model.bodies)?;
        compiler.model.compile_same_frames();
        compiler.finish_placements()?;
        compiler.model.compile_sleep()?;
        // Upstream enables compensation if at least one body has a positive coefficient.
        compiler.model.has_gravity_compensation = compiler
            .model
            .bodies
            .iter()
            .any(|body| body.gravity_compensation > 0.);
        compiler
            .model
            .mark_simple_bodies(&compiler.no_simple_bodies);
        if compiler.model.nplastic > 0 && !compiler.model.keyframes.is_empty() {
            let reference = crate::dynamics::Data::new(&compiler.model).plastic;
            for key in &mut compiler.model.keyframes {
                for (value, &initial) in key.plastic.iter_mut().zip(&reference) {
                    if value.is_nan() {
                        *value = initial;
                    }
                }
                for joint in &compiler.model.joints {
                    if joint.kind == JointKind::Ball
                        && let Some(start) = joint.plastic_address
                    {
                        normalize_key_mocap(&mut key.plastic[start..start + 4]);
                    }
                }
            }
        }
        compiler.model.statistics = compiler
            .model
            .statistics(sections.get("statistic").copied())?;
        crate::dynamics::Data::initialize_rod_references(&mut compiler.model);
        crate::dynamics::Data::initialize_flex_weights(&mut compiler.model)?;
        length_range.compile(&mut compiler.model)?;
        if !compiler.joint_springdampers.is_empty()
            || compiler
                .model
                .actuators
                .iter()
                .any(Actuator::uses_damping_ratio)
        {
            let inertia = crate::dynamics::Data::reference_inertia(&compiler.model)?;
            for &(id, [time_constant, damping_ratio]) in &compiler.joint_springdampers {
                let joint = &mut compiler.model.joints[id];
                let dofs = joint.dofs();
                let weights = &inertia.inverse_weight[dofs.clone()];
                let mass = weights.len() as f64 / weights.iter().sum::<f64>().max(1e-15);
                joint.stiffness[0] = mass / (time_constant * damping_ratio).powi(2).max(1e-15);
                for parameters in &mut compiler.model.dofs[dofs] {
                    parameters.damping[0] = 2. * mass / time_constant.max(1e-15);
                }
            }
            for actuator in &mut compiler.model.actuators {
                if actuator.uses_damping_ratio() {
                    let outputs = actuator.outputs();
                    let inverse_mass = inertia.actuator_inverse_mass[outputs.clone()]
                        .iter()
                        .sum::<f64>()
                        / outputs.len() as f64;
                    let mass = if inverse_mass > 1e-15 {
                        1. / inverse_mass
                    } else {
                        0.
                    };
                    actuator.bias[2] *= -2. * (-actuator.bias[1] * mass).sqrt();
                }
            }
        }
        let model = &mut compiler.model;
        let arena = match model.arena_memory {
            Some(bytes) => bytes,
            None => model.legacy_arena.bytes(model)?,
        };
        if arena == 0 {
            return Err("Could not allocate MuJoCo data arena".into());
        }
        model.arena_memory = Some(arena);
        model.check_rne_workspace(0)?;
        model.body_bvh = crate::mjb::compile_body_bvhs(model);
        Ok(compiler)
    }

    fn root_defaults(
        classes: &mut BTreeMap<String, Defaults>,
        node: &Element,
    ) -> Result<(), String> {
        if !matches!(node.attr("class"), None | Some("" | "main")) {
            return Err("Top-level MJCF default class must be main".into());
        }
        let mut node = node.clone();
        node.attrs.remove("class");
        let inherited = classes[""].clone();
        Self::default_class(classes, &node, &inherited)
    }

    fn option(&mut self, node: &Element) -> Result<(), String> {
        node.check(OPTION_ATTRIBUTES)?;
        let model = &mut self.model;
        if let Some(child) = attachment::option_flags(node)? {
            child.leaf(OPTION_FLAG_ATTRIBUTES)?;
            for (flag, enabled) in [
                ("sensor", &mut model.sensors_enabled),
                ("equality", &mut model.equalities_enabled),
                ("constraint", &mut model.constraints_enabled),
                ("frictionloss", &mut model.friction_loss_enabled),
                ("limit", &mut model.limits_enabled),
                ("warmstart", &mut model.warmstart_enabled),
                ("island", &mut model.islands_enabled),
                ("spring", &mut model.springs_enabled),
                ("damper", &mut model.dampers_enabled),
                ("eulerdamp", &mut model.euler_damping_enabled),
                ("autoreset", &mut model.autoreset_enabled),
                ("midphase", &mut model.midphase_enabled),
                ("multiccd", &mut model.multiccd_enabled),
                ("nativeccd", &mut model.nativeccd_enabled),
                ("actuation", &mut model.actuation_enabled),
                ("clampctrl", &mut model.clamp_control),
                ("refsafe", &mut model.reference_safety),
                ("override", &mut model.contacts.overrides.enabled),
                ("diagexact", &mut model.exact_constraint_diagonal),
                ("energy", &mut model.energy_enabled),
                ("fwdinv", &mut model.forward_inverse_enabled),
                ("invdiscrete", &mut model.discrete_inverse_enabled),
                ("ipc", &mut model.ipc),
                ("sleep", &mut model.sleep),
                ("speculative", &mut model.speculative_enabled),
                ("contact", &mut model.contacts.enabled),
                ("filterparent", &mut model.contacts.filter_parent),
                ("gravity", &mut model.gravity_enabled),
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
        let overrides = &mut model.contacts.overrides;
        overrides.softness.margin = node.number("o_margin", overrides.softness.margin)?;
        overrides.softness.reference =
            node.partial_array("o_solref", overrides.softness.reference)?;
        overrides.softness.impedance =
            node.partial_array("o_solimp", overrides.softness.impedance)?;
        overrides.friction = node.partial_array("o_friction", overrides.friction)?;
        model.disabled_actuator_groups |=
            actuator_groups(node.attr("actuatorgroupdisable").unwrap_or(""))?;
        model.contacts.impedance_ratio = node.number("impratio", 1.)?;
        model.timestep = node.number("timestep", model.timestep)?;
        if model.timestep <= 0. {
            return Err("MJCF timestep must be positive".into());
        }
        model.gravity = node.array("gravity", model.gravity.into())?.into();
        model.magnetic = node.array("magnetic", model.magnetic.into())?.into();
        model.fluid.wind = node.array("wind", model.fluid.wind.into())?.into();
        model.fluid.density = node.number("density", model.fluid.density)?;
        model.fluid.viscosity = node.number("viscosity", model.fluid.viscosity)?;
        model.iterations = node.integer("iterations", model.iterations)?;
        model.tolerance = node.number("tolerance", model.tolerance)?;
        model.ls_iterations = node.integer("ls_iterations", model.ls_iterations)?;
        model.ls_tolerance = node.number("ls_tolerance", model.ls_tolerance)?;
        model.noslip_iterations = node.integer("noslip_iterations", model.noslip_iterations)?;
        model.noslip_tolerance = node.number("noslip_tolerance", model.noslip_tolerance)?;
        model.ccd_iterations = node.integer("ccd_iterations", model.ccd_iterations)?;
        model.ccd_tolerance = node.number("ccd_tolerance", model.ccd_tolerance)?;
        model.sdf_initpoints = node.parse_integer("sdf_initpoints", model.sdf_initpoints)?;
        model.sdf_iterations = node.parse_integer("sdf_iterations", model.sdf_iterations)?;
        model.sleep_tolerance = node.number("sleep_tolerance", model.sleep_tolerance)?;
        model.integrator = match node.attr("integrator").unwrap_or("Euler") {
            "Euler" => Integrator::Euler,
            "RK4" => Integrator::RungeKutta,
            "implicit" => Integrator::Implicit,
            "implicitfast" => Integrator::ImplicitFast,
            "discrete" => Integrator::Discrete,
            value => return Err(format!("Unsupported MJCF integrator {value:?}")),
        };
        model.solver = match node.attr("solver").unwrap_or("Newton") {
            "Newton" => Solver::Newton,
            "CG" => Solver::ConjugateGradient,
            "PGS" => Solver::ProjectedGaussSeidel,
            solver => return Err(format!("Unsupported MJCF solver={solver}")),
        };
        model.contacts.elliptic = match node.attr("cone").unwrap_or("pyramidal") {
            "pyramidal" => false,
            "elliptic" => true,
            value => return Err(format!("Invalid MJCF cone={value}")),
        };
        model.jacobian_mode = match node.attr("jacobian").unwrap_or("auto") {
            "dense" => JacobianMode::Dense,
            "sparse" => JacobianMode::Sparse,
            "auto" => JacobianMode::Auto,
            value => return Err(format!("Invalid MJCF jacobian={value:?}")),
        };
        Ok(())
    }

    fn default_class(
        classes: &mut BTreeMap<String, Defaults>,
        node: &Element,
        inherited: &Defaults,
    ) -> Result<(), String> {
        node.check("class")?;
        let name = node.attr("class").unwrap_or_default().to_owned();
        let mut defaults = inherited.clone();
        for child in &node.children {
            match child.tag.as_str() {
                "default" => {}
                "equality" => {
                    child.leaf("active solref solimp")?;
                    apply_attributes(
                        defaults.attributes.entry(child.tag.clone()).or_default(),
                        &child.attrs,
                    );
                }
                "mesh" => {
                    child.leaf("scale maxhullvert inertia")?;
                    apply_attributes(
                        defaults.attributes.entry(child.tag.clone()).or_default(),
                        &child.attrs,
                    );
                }
                "texture" => {
                    child.leaf(texture::TEXTURE_DEFAULT_ATTRIBUTES)?;
                    texture::apply_texture_attributes(
                        defaults.attributes.entry(child.tag.clone()).or_default(),
                        child,
                    )?;
                }
                "material" => {
                    child.check(texture::MATERIAL_ATTRIBUTES)?;
                    texture::apply_material_layers(&mut defaults.material_layers, child)?;
                    let attrs = defaults.attributes.entry(child.tag.clone()).or_default();
                    apply_attributes(attrs, &child.attrs);
                    attrs.remove("texture");
                }
                tag if ACTUATOR_SHORTCUTS.contains(&tag) => {
                    if !child.children.is_empty() {
                        return Err("Nested MJCF default element".into());
                    }
                    actuator_defaults::register(&mut defaults, inherited, child)?;
                }
                "joint" | "geom" | "site" | "camera" | "light" | "pair" | "tendon" => {
                    if !child.children.is_empty() {
                        return Err("Nested MJCF default element".into());
                    }
                    if child.tag == "camera" {
                        view::validate_camera_attributes(child)?;
                    }
                    let attributes = defaults.attributes.entry(child.tag.clone()).or_default();
                    if child.tag == "light" {
                        apply_light_attributes(attributes, child)?;
                    } else {
                        apply_attributes(attributes, &child.attrs);
                    }
                }
                tag => return Err(format!("Unsupported MJCF default <{tag}>")),
            }
        }
        if classes.insert(name.clone(), defaults.clone()).is_some() && !name.is_empty() {
            return Err(format!("Duplicate MJCF class {name:?}"));
        }
        for child in &node.children {
            if child.tag == "default" {
                child.required("class")?;
                if matches!(child.attr("class"), Some("" | "main")) {
                    return Err("Invalid nested MJCF default class name".into());
                }
                Self::default_class(classes, child, &defaults)?;
            }
        }
        Ok(())
    }

    fn with_defaults(&self, node: &Element, inherited: &str) -> Result<Element, String> {
        let default_tag = if matches!(node.tag.as_str(), "fixed" | "spatial") {
            "tendon"
        } else {
            &node.tag
        };
        self.with_defaults_for(node, inherited, default_tag)
    }

    fn with_defaults_for(
        &self,
        node: &Element,
        inherited: &str,
        default_tag: &str,
    ) -> Result<Element, String> {
        if node.source_compiler.is_some() {
            return Ok(node.clone());
        }
        Self::apply_defaults(&self.defaults, node, inherited, default_tag)
    }

    fn apply_defaults(
        classes: &BTreeMap<String, Defaults>,
        node: &Element,
        inherited: &str,
        default_tag: &str,
    ) -> Result<Element, String> {
        let default_tag = if default_tag == "plugin" {
            node.check(
                "class name group joint jointinparent tendon site body refsite cranksite slidersite cranklength gear ctrlrange ctrllimited forcerange forcelimited actrange lengthrange damping armature nsample delay interp user instance plugin dyntype dynprm actlimited actearly actdim",
            )?;
            "general"
        } else {
            default_tag
        };
        if default_tag == "camera" {
            view::validate_camera_attributes(node)?;
        }
        let class = node.attr("class").unwrap_or(inherited);
        let defaults = classes
            .get(if class == "main" { "" } else { class })
            .ok_or_else(|| format!("Unknown MJCF class {class:?}"))?;
        let mut attrs = defaults
            .attributes
            .get(default_tag)
            .cloned()
            .unwrap_or_default();
        if ACTUATOR_SHORTCUTS.contains(&default_tag)
            && let Some(common) = defaults.attributes.get("actuator")
        {
            attrs.extend(common.clone());
        }
        let mut resolved = node.clone();
        match default_tag {
            "texture" => texture::apply_texture_attributes(&mut attrs, node)?,
            "light" => apply_light_attributes(&mut attrs, node)?,
            tag if ACTUATOR_SHORTCUTS.contains(&tag) => actuator_defaults::merge(&mut attrs, node)?,
            _ => apply_attributes(&mut attrs, &node.attrs),
        }
        if default_tag == "material" {
            let mut layers = defaults.material_layers.clone();
            texture::apply_material_layers(&mut layers, node)?;
            attrs.remove("texture");
            resolved.children = texture::material_layer_nodes(layers);
        }
        attrs.remove("class");
        resolved.attrs = attrs;
        Ok(resolved)
    }

    fn plugins(section: &Element) -> Result<indexmap::IndexMap<String, PluginDefinition>, String> {
        section.check("")?;
        let mut plugins = indexmap::IndexMap::new();
        for plugin in &section.children {
            if plugin.tag != "plugin" {
                return Err(format!("Unsupported extension <{}>", plugin.tag));
            }
            plugin.check("plugin")?;
            let kind = plugin.required("plugin")?;
            crate::builtin_plugins::check(kind)?;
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

    fn asset(&mut self, node: &Element, worldbody: Option<&Element>) -> Result<(), String> {
        node.check("")?;
        let mut mesh_specs = Vec::new();
        for child in node.children.iter().filter(|child| child.tag == "texture") {
            let child = self.with_defaults(child, "")?;
            let name = texture::texture_name(&child);
            if self
                .visual_pruning
                .as_ref()
                .is_none_or(|pruning| name.is_some_and(|name| pruning.textures.contains(name)))
            {
                self.texture(&child)?;
            }
        }
        for child in &node.children {
            if matches!(child.tag.as_str(), "texture" | "skin") {
                continue;
            }
            if child.tag == "hfield" {
                self.heightfield(child)?;
                continue;
            }
            if child.tag == "material" {
                if self.visual_pruning.as_ref().is_none_or(|pruning| {
                    child
                        .attr("name")
                        .is_some_and(|name| pruning.materials.contains(name))
                }) {
                    self.material(&self.with_defaults(child, "")?)?;
                }
                continue;
            }
            if child.tag != "mesh" {
                return Err(format!("Unsupported MJCF asset <{}>", child.tag));
            }
            let name = mesh::mesh_name(child)?;
            if self
                .visual_pruning
                .as_ref()
                .is_some_and(|pruning| !pruning.needed_meshes.contains(name))
            {
                continue;
            }
            if self.meshes.insert(name.into(), mesh_specs.len()).is_some() {
                return Err(format!("Duplicate mesh {name:?}"));
            }
            mesh_specs.push(self.with_defaults(child, "")?);
        }
        self.compile_asset_instances(worldbody, mesh_specs)
    }

    fn asset_path(&self, node: &Element, file: &str) -> Result<String, String> {
        self.asset_path_in(node, file, &self.mesh_dir)
    }

    fn asset_path_in(&self, node: &Element, file: &str, asset_dir: &str) -> Result<String, String> {
        self.find_asset_path_in(node, file, asset_dir)?
            .ok_or_else(|| format!("Missing MJCF asset {file:?}"))
    }

    fn find_asset_path_in(
        &self,
        node: &Element,
        file: &str,
        asset_dir: &str,
    ) -> Result<Option<String>, String> {
        let (model_dir, asset_dir, strip_path) = node.source_compiler.as_ref().map_or(
            (self.model_dir.as_str(), asset_dir, self.strip_path),
            |source| {
                (
                    source.directory.as_str(),
                    if node.tag == "texture" {
                        &source.texture_dir
                    } else {
                        &source.mesh_dir
                    },
                    source.strip_path,
                )
            },
        );
        find_bundle_asset_path(
            self.assets,
            model_dir,
            &node.directory,
            asset_dir,
            strip_path,
            file,
        )
    }

    fn pose(&self, node: &Element) -> Result<Pose, String> {
        let (angle, sequence) = self.orientation_settings(node);
        node.pose(angle, sequence)
    }

    fn orientation_settings(&self, node: &Element) -> (f64, [u8; 3]) {
        node.source_compiler
            .as_ref()
            .map_or((self.angle, self.euler_sequence), |source| {
                (source.angle, source.euler_sequence)
            })
    }

    fn bodies(&mut self, world: &Element) -> Result<(), String> {
        let world = FramedChild {
            node: world,
            class: "",
            frame: Frame::default(),
            container: 0,
        };
        let mut pending: Vec<_> = self
            .body_children(world, 0)?
            .into_iter()
            .rev()
            .map(|child| (0, child))
            .collect();
        while let Some((parent, mut node)) = pending.pop() {
            let body = self.add_body(parent, &mut node)?;
            let children = self.body_children(node, body)?;
            pending.extend(children.into_iter().rev().map(|child| (body, child)));
        }
        Ok(())
    }

    fn body_children<'doc>(
        &mut self,
        element: FramedChild<'doc>,
        body: usize,
    ) -> Result<Vec<FramedChild<'doc>>, String> {
        let FramedChild {
            node,
            class,
            frame: body_frame,
            container,
        } = element;
        let class = node.attr("childclass").unwrap_or(class);
        let name = &self.model.bodies[body].name;
        if !name.is_empty() {
            self.body_containers.insert(name.clone(), container);
        }
        let framed = self.framed_children(node, class, self.containers.scale(container))?;
        let container_id = self.containers.append_frames(container, framed.containers);
        let mut children = framed.children;
        let mut geom_inertia = Vec::new();
        let mut explicit = None;
        let mass_options = node
            .source_compiler
            .as_ref()
            .map_or(self.mass_options, |options| options.mass);
        let inertia_groups = self.geom_inertia_groups(node, &children).cloned();
        let joint_start = self.model.joints.len();
        for child in children.iter().filter(|child| child.node.tag != "body") {
            let frame = child.frame;
            let container = container_id(child.container);
            let child = self.with_defaults(child.node, child.class)?;
            match child.tag.as_str() {
                "inertial" if body != 0 && explicit.is_none() => {
                    let mut inertia =
                        mass_options.inertial(&child, self.pose(&child)?, frame.scale)?;
                    inertia.transform(frame.pose);
                    explicit = Some(inertia);
                }
                "joint" if body != 0 => {
                    self.joint(&child, frame)?;
                    self.joint_containers.push(container);
                }
                "freejoint" if body != 0 => {
                    child.leaf("name group align")?;
                    let mut joint = child;
                    if let Some(align) = joint.attrs.remove("align") {
                        match align.as_str() {
                            "auto" => {}
                            "true" | "false" => {
                                self.free_alignment_overrides
                                    .insert(self.model.joints.len(), align == "true");
                            }
                            _ => return Err(format!("Invalid freejoint align={align:?}")),
                        }
                    }
                    joint.tag = "joint".into();
                    joint.attrs.insert("type".into(), "free".into());
                    self.joint(&joint, frame)?;
                    self.joint_containers.push(container);
                }
                "geom" => {
                    let usage = self.geom_usage(&child, inertia_groups.as_ref())?;
                    if usage == GeomUsage::Discard {
                        continue;
                    }
                    let before = geom_inertia.len();
                    self.geom(
                        &child,
                        body,
                        frame,
                        &mut geom_inertia,
                        inertia_groups.as_ref(),
                        usage == GeomUsage::InertiaOnly,
                    )?;
                    if usage == GeomUsage::InertiaOnly {
                        if mass_options.force_inference() && geom_inertia.len() != before {
                            return Err("Discarding visual geoms would change inertia with inertiafromgeom='true'".into());
                        }
                        continue;
                    }
                    if let Some(name) = child.attr("name").filter(|name| !name.is_empty()) {
                        self.geom_containers.insert(name.to_owned(), container);
                    }
                }
                "camera" => {
                    self.camera(&child, body, frame)?;
                    self.camera_containers.push(container);
                }
                "site" => {
                    self.site(&child, body, frame)?;
                    if let Some(name) = child.attr("name").filter(|name| !name.is_empty()) {
                        self.site_containers.insert(name.to_owned(), container);
                    }
                }
                "light" => self.light(&child, body, frame)?,
                tag => return Err(format!("Unsupported MJCF <{tag}> in <{}>", node.tag)),
            }
        }
        if body != 0 {
            // MuJoCo falls back to the authored body pose before composing
            // the enclosing frame when no inertia is supplied or inferred.
            let inertia = if !geom_inertia.is_empty() {
                combine_inertia(&geom_inertia)
            } else if let Some(inertia) = explicit {
                inertia
            } else {
                let pose = self.pose(node)?;
                Inertia {
                    center: body_frame.scale.point(pose.translation.vector),
                    rotation: pose.rotation,
                    ..Inertia::default()
                }
            };
            let parent = &self.model.bodies[self.model.bodies[body].parent];
            let can_fuse_parent = self.fuse_static && parent.weld == 0;
            let item = &mut self.model.bodies[body];
            item.joints = joint_start..self.model.joints.len();
            if item.sleep != SleepPolicy::Auto
                && (item.joints.is_empty() || !item.ancestors.is_empty())
            {
                return Err(
                    "MJCF sleep policy requires the moving root of a kinematic tree".into(),
                );
            }
            if item.mocap_id.is_some() && (item.parent != 0 || !item.joints.is_empty()) {
                return Err(format!(
                    "Mocap body {:?} must be a child of world without joints",
                    item.name
                ));
            }
            for joint_id in item.joints.clone() {
                let joint = &self.model.joints[joint_id];
                if matches!(joint.kind, JointKind::Free) {
                    if (item.parent != 0 && !can_fuse_parent) || item.joints.len() != 1 {
                        return Err("A free joint must be alone on a top-level body".into());
                    }
                    write_free_pose(&mut self.model.qpos0[joint.qpos..], &item.pose);
                    if body_frame.scale.has_stretch() {
                        self.free_frames.insert(joint_id, body_frame);
                    }
                }
                item.ancestors.extend(joint.dofs());
            }
            if !item.joints.is_empty() || item.mocap_id.is_some() {
                item.weld = body;
            }
            item.inertia = inertia;
            if mass_options.adjust(&mut item.inertia)? {
                self.adjusted_inertia.insert(body);
            }
        } else {
            node.check("")?;
        }
        children.retain(|child| child.node.tag == "body");
        for child in &mut children {
            child.container = container_id(child.container);
        }
        Ok(children)
    }

    fn add_body(
        &mut self,
        parent_id: usize,
        element: &mut FramedChild<'_>,
    ) -> Result<usize, String> {
        let child = element.node;
        child.check(
                "name pos quat euler axisangle xyaxes zaxis childclass gravcomp mocap sleep fuse simple user",
            )?;
        let mocap_id = child.boolean("mocap", false)?.then(|| {
            let id = self.model.nmocap;
            self.model.nmocap += 1;
            if let Some(target) = child.keyframe_target {
                self.keyframe_targets
                    .insert(target, attached_keyframe::Target::Mocap(id));
            }
            if element.frame.scale.has_stretch() {
                self.mocap_frames.insert(id, element.frame);
            }
            id
        });
        let id = self.model.bodies.len();
        for (attribute, disabled) in [
            ("fuse", &mut self.no_body_fusion),
            ("simple", &mut self.no_simple_bodies),
        ] {
            match child.attr(attribute).unwrap_or("auto") {
                "auto" => {}
                "false" => {
                    disabled.insert(id);
                }
                value => return Err(format!("Invalid <body> {attribute}={value:?}")),
            }
        }
        let parent = &self.model.bodies[parent_id];
        let pose = self.pose(child)?;
        self.model.bodies.push(Body {
            name: child.name(),
            parent: parent_id,
            pose: element.frame.place(pose),
            inertia: Inertia::default(),
            inertia_frame: SameFrame::None,
            gravity_compensation: child.number("gravcomp", 0.)?,
            joints: 0..0,
            ancestors: parent.ancestors.clone(),
            weld: parent.weld,
            mocap_id,
            simple: 0,
            sleep: SleepPolicy::parse(child.attr("sleep"))?,
        });
        self.authored_user.push(UserKind::Body, child)?;
        element.container = self.containers.add(
            element.container,
            element.frame.scale.rotated(pose.rotation),
        );
        Ok(id)
    }

    fn fuse_static_bodies(&mut self, kept: &BTreeSet<&str>, kept_ids: &BTreeSet<usize>) {
        let model = &mut self.model;
        let old = std::mem::take(&mut model.bodies);
        let body_user = &mut self.authored_user.rows[UserKind::Body as usize];
        let mut old_user = std::mem::take(body_user).into_iter();
        body_user.push(old_user.next().unwrap());
        model.bodies.push(old[0].clone());
        let mut frames = vec![(0, Pose::identity()); old.len()];
        let mut inertias = vec![vec![]];
        let mut has_geoms = vec![false; old.len()];
        let mut has_fluid_geoms = vec![false; old.len()];
        for geom in &model.geoms {
            has_geoms[geom.body] = true;
            has_fluid_geoms[geom.body] |= geom.fluid.is_some();
        }
        let fluid = model.fluid.density != 0. || model.fluid.viscosity != 0.;
        let mut no_simple_bodies = BTreeSet::new();
        let mut adjusted = vec![false];
        for ((id, mut body), row) in old.into_iter().enumerate().skip(1).zip(old_user) {
            let (parent, transform) = frames[body.parent];
            let pose = transform * body.pose;
            let inertia_adjusted = self.adjusted_inertia.contains(&id);
            let fuse_mass = parent != 0 && body.inertia.mass >= mass::MIN_INERTIA;
            let keep_for_inertia = self.mass_options.force_inference()
                && parent != 0
                && (inertia_adjusted || adjusted[parent])
                && (fuse_mass || has_geoms[id]);
            let keep_for_gravity =
                fuse_mass && body.gravity_compensation != model.bodies[parent].gravity_compensation;
            let keep_for_fluid = fluid && parent != 0 && (fuse_mass || has_fluid_geoms[id]);
            if body.joints.is_empty()
                && body.mocap_id.is_none()
                && !self.no_body_fusion.contains(&id)
                && !kept.contains(body.name.as_str())
                && !kept_ids.contains(&id)
                && !keep_for_inertia
                && !keep_for_gravity
                && !keep_for_fluid
            {
                frames[id] = (parent, pose);
                if fuse_mass {
                    body.inertia.transform(pose);
                    inertias[parent].push(body.inertia);
                    adjusted[parent] |= inertia_adjusted;
                }
            } else {
                let index = model.bodies.len();
                if self.no_simple_bodies.contains(&id) {
                    no_simple_bodies.insert(index);
                }
                frames[id] = (index, Pose::identity());
                body.pose = pose;
                body.parent = parent;
                body.weld = if body.joints.is_empty() && body.mocap_id.is_none() {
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
                    write_free_pose(&mut model.qpos0[joint.qpos..], &pose);
                }
                inertias.push(vec![body.inertia.clone()]);
                adjusted.push(inertia_adjusted);
                model.bodies.push(body);
                body_user.push(row);
            }
        }
        self.no_simple_bodies = no_simple_bodies;
        for (body, parts) in model.bodies.iter_mut().skip(1).zip(inertias.iter().skip(1)) {
            body.inertia = combine_inertia(parts);
        }
        for geom in &mut model.geoms {
            let (body, pose) = frames[geom.body];
            geom.body = body;
            geom.pose = pose * geom.pose;
        }
        let order = user_data::body_order(&model.geoms, |geom| geom.body);
        user_data::reorder(&mut model.geoms, &order);
        user_data::reorder(
            &mut self.authored_user.rows[UserKind::Geom as usize],
            &order,
        );
        for site in &mut model.sites {
            let (body, pose) = frames[site.body];
            site.body = body;
            site.pose = pose * site.pose;
        }
        let order = user_data::body_order(&model.sites, |site| site.body);
        user_data::reorder(&mut model.sites, &order);
        user_data::reorder(
            &mut self.authored_user.rows[UserKind::Site as usize],
            &order,
        );
        for camera in &mut model.cameras {
            let (body, pose) = frames[camera.body];
            camera.body = body;
            camera.pose = pose * camera.pose;
        }
        let order = user_data::body_order(&model.cameras, |camera| camera.body);
        user_data::reorder(&mut model.cameras, &order);
        user_data::reorder(&mut model.camera_placements, &order);
        user_data::reorder(&mut self.camera_targets, &order);
        user_data::reorder(
            &mut self.authored_user.rows[UserKind::Camera as usize],
            &order,
        );
        for light in &mut model.lights {
            let (body, pose) = frames[light.body];
            light.body = body;
            light.position = pose.transform_point(&light.position.into()).coords;
            light.direction = pose.rotation * light.direction;
        }
        let order = user_data::body_order(&model.lights, |light| light.body);
        user_data::reorder(&mut model.lights, &order);
        user_data::reorder(&mut model.light_placements, &order);
        user_data::reorder(&mut self.light_targets, &order);
    }

    fn range(&self, node: &Element, key: &str, limited: &str) -> Result<Option<[f64; 2]>, String> {
        let range = node.array(key, [0.; 2])?;
        let autolimits = node
            .source_compiler
            .as_ref()
            .map_or(self.autolimits, |options| options.autolimits);
        let enabled = match node.attr(limited).unwrap_or("auto") {
            "auto" if range != [0.; 2] && !autolimits => {
                return Err(format!("<{}> {key} requires {limited}", node.tag));
            }
            "auto" => range[0] < range[1],
            "true" => true,
            "false" => false,
            value => return Err(format!("Unsupported {limited}={value:?}")),
        };
        if enabled && range[0] >= range[1] {
            return Err(format!("Invalid <{}> {key}", node.tag));
        }
        Ok(enabled.then_some(range))
    }

    fn joint(&mut self, node: &Element, frame: Frame) -> Result<(), String> {
        node.leaf("name group type pos axis limited range actuatorfrcrange actuatorfrclimited actuatorgravcomp ref springref springyield springdamper damping frictionloss stiffness armature margin solreflimit solimplimit solreffriction solimpfriction user")?;
        let (angle, _) = self.orientation_settings(node);
        let (kind, scale) = match node.attr("type").unwrap_or("hinge") {
            "slide" => (JointKind::Slide, 1.),
            "hinge" => (JointKind::Hinge, angle),
            "ball" => (JointKind::Ball, angle),
            "free" => (JointKind::Free, 1.),
            value => return Err(format!("Unsupported MJCF joint type {value:?}")),
        };
        if kind == JointKind::Free
            && let Some(options) = &node.source_compiler
        {
            self.free_alignment_overrides
                .insert(self.model.joints.len(), options.align_free);
        }
        let axis = match kind {
            JointKind::Slide | JointKind::Hinge => unit(node.array("axis", [0., 0., 1.])?.into())?,
            JointKind::Ball | JointKind::Free => Vec3::z_axis(),
        };
        let axis_stretch = match kind {
            JointKind::Slide | JointKind::Hinge => frame.scale.axis_stretch(*axis)?,
            _ => 1.,
        };
        let coordinate_scale = if kind == JointKind::Slide {
            axis_stretch
        } else {
            1.
        };
        let (spring_scale, force_scale) = match kind {
            JointKind::Slide => (frame.scale.force(0), frame.scale.force(1)),
            JointKind::Hinge | JointKind::Ball => (frame.scale.force(2), frame.scale.force(2)),
            JointKind::Free => (1., 1.),
        };
        let coefficient_scales = match kind {
            JointKind::Slide => [spring_scale, frame.scale.force(-1), frame.scale.force(-2)],
            _ => [spring_scale; 3],
        };
        let scale_coefficients = |coefficients: [f64; 3]| {
            std::array::from_fn(|i| coefficients[i] * coefficient_scales[i])
        };
        let authored_range = node.array("range", [0.; 2])?;
        let range = match (kind, node.attr("limited")) {
            (JointKind::Free, None | Some("auto" | "true" | "false")) => None,
            (JointKind::Free, Some(value)) => return Err(format!("Unsupported limited={value:?}")),
            (JointKind::Ball, Some("true")) => Some(authored_range),
            _ => self.range(node, "range", "limited")?,
        };
        if kind == JointKind::Ball && range.is_some_and(|[lo, _]| lo != 0.) {
            return Err("A ball joint range must start at zero".into());
        }
        let range = range.map(|range| range.map(|x| x * scale * coordinate_scale));
        let mut softness = Softness::read(node, true)?;
        softness.margin *= scale * coordinate_scale;
        softness.impedance[2] *= coordinate_scale;
        let spring_yield = node.number("springyield", 0.)? * scale * coordinate_scale;
        if spring_yield < 0. || (spring_yield > 0. && kind == JointKind::Free) {
            return Err("Invalid springyield for joint".into());
        }
        let plastic_address = (spring_yield > 0.).then(|| {
            let offset = self.model.nplastic;
            self.model.nplastic += kind.widths().0;
            offset
        });
        let springdamper = node.partial_array("springdamper", [0.; 2])?;
        if springdamper != [0.; 2] {
            if springdamper.iter().any(|value| *value <= 0.) {
                return Err(
                    "Joint springdamper requires a positive time constant and damping ratio".into(),
                );
            }
            self.joint_springdampers
                .push((self.model.joints.len(), springdamper));
        }
        let joint = Joint {
            name: node.name(),
            group: node
                .attr("group")
                .unwrap_or("0")
                .parse()
                .map_err(|_| "Invalid joint group")?,
            kind,
            qpos: self.model.qpos0.len(),
            dof: self.model.nv,
            pos: if kind == JointKind::Free {
                Vec3::zeros()
            } else {
                frame.point(node.array("pos", [0.; 3])?.into())
            },
            axis: match kind {
                JointKind::Slide | JointKind::Hinge => frame.pose.rotation * axis,
                JointKind::Ball | JointKind::Free => Vec3::z_axis(),
            },
            range,
            force_range: if kind.widths().1 == 1 {
                self.range(node, "actuatorfrcrange", "actuatorfrclimited")?
                    .map(|range| range.map(|limit| limit * force_scale))
            } else {
                None
            },
            inactive_range: authored_range.map(|x| x * coordinate_scale),
            inactive_force_range: node
                .array("actuatorfrcrange", [0.; 2])?
                .map(|x| x * force_scale),
            actuator_gravity_compensation: node.boolean("actuatorgravcomp", false)?,
            reference: node.number("ref", 0.)? * scale * coordinate_scale,
            spring_yield,
            plastic_address,
            stiffness: scale_coefficients(node.partial_array("stiffness", [0.; 3])?),
            softness,
        };
        let dof_parameters = DofParameters {
            damping: scale_coefficients(node.partial_array("damping", [0.; 3])?),
            friction_loss: node.number("frictionloss", 0.)? * force_scale,
            friction: Softness {
                reference: node.partial_array("solreffriction", [0.02, 1.])?,
                impedance: node.partial_array("solimpfriction", [0.9, 0.95, 0.001, 0.5, 2.])?,
                margin: 0.,
            },
            armature: node.number("armature", 0.)? * spring_scale,
        };
        let spring_reference = node.number("springref", 0.)? * scale * coordinate_scale;
        match kind {
            JointKind::Slide | JointKind::Hinge => {
                self.model.qpos0.push(joint.reference);
                self.model.qpos_spring.push(spring_reference);
            }
            JointKind::Ball => {
                self.model.qpos0.extend([1., 0., 0., 0.]);
                self.model.qpos_spring.extend([1., 0., 0., 0.]);
            }
            JointKind::Free => {
                self.model.qpos0.extend([0.; 7]);
                self.model.qpos_spring.extend([0.; 7]);
            }
        }
        self.model
            .dofs
            .resize(self.model.nv + kind.widths().1, dof_parameters);
        self.model.nv += kind.widths().1;
        if coordinate_scale != 1. {
            self.slide_scales
                .insert(self.model.joints.len(), coordinate_scale);
        }
        if let Some(target) = node.keyframe_target {
            self.keyframe_targets.insert(
                target,
                attached_keyframe::Target::Joint(self.model.joints.len()),
            );
        }
        self.model.joints.push(joint);
        self.authored_user.push(UserKind::Joint, node)?;
        Ok(())
    }

    fn geom(
        &mut self,
        node: &Element,
        body: usize,
        frame: Frame,
        inertias: &mut Vec<Inertia>,
        inertia_groups: Option<&std::ops::RangeInclusive<i32>>,
        inertia_only: bool,
    ) -> Result<(), String> {
        let mut sdf = if node.attr("type") == Some("sdf") && !node.children.is_empty() {
            let (name, field) = self.field(node)?;
            Some(sdf::Surface::Plugin(name, field))
        } else {
            if !node.children.is_empty() {
                return Err("Unexpected geom child".into());
            }
            None
        };
        node.check("name type pos quat euler axisangle xyaxes zaxis fromto size rgba material group castshadow contype conaffinity condim friction mass density shellinertia mesh fitscale hfield margin gap priority solmix solref solimp adhesion surfacevel fluidshape fluidcoef user")?;
        let mesh = node
            .attr("mesh")
            .filter(|name| !name.is_empty())
            .map(|name| self.mesh_instance(name, node, frame))
            .transpose()?;
        let shape = match node.attr("type").unwrap_or("sphere") {
            "plane" => Shape::Plane,
            "hfield" => {
                let name = node.required("hfield")?;
                Shape::HeightField(self.heightfield_instance(name, node, frame)?)
            }
            "sphere" => Shape::Sphere,
            "capsule" => Shape::Capsule,
            "ellipsoid" => Shape::Ellipsoid,
            "box" => Shape::Box,
            "cylinder" => Shape::Cylinder,
            "mesh" | "sdf" => {
                let id = mesh.ok_or("A mesh geom requires a mesh asset")?;
                if node.attr("type") == Some("sdf") && sdf.is_none() {
                    let frame = &mut self.model.mesh_frames[id];
                    if frame.octree.is_empty() {
                        sdf::Surface::mesh(&self.model.meshes[id])?.build_octree(frame);
                    }
                    sdf = Some(sdf::Surface::Octree(frame.octree.clone()));
                }
                Shape::Mesh(id)
            }
            value => return Err(format!("Unsupported MJCF geom type {value:?}")),
        };
        if node.attr("hfield").is_some() && !matches!(shape, Shape::HeightField(_)) {
            return Err("A heightfield asset requires a geom of type hfield".into());
        }
        let scale = frame.scale;
        let authored_shape = if scale.is_uniform() {
            shape
        } else {
            mesh.map_or(shape, Shape::Mesh)
        };
        let (angle, euler_sequence) = self.orientation_settings(node);
        let (mut pose, mut size) = geometry_pose(
            node,
            authored_shape,
            [0.; 3],
            angle,
            euler_sequence,
            frame,
            false,
        )?;
        let authored_pose = pose;
        if let Shape::HeightField(id) = shape {
            let [x, y, top, base] = self.model.heightfields[id].size;
            size = [x, y, (0.5 * top + base) * 0.5];
        }
        if let Some(id) = mesh {
            if node.attr("fromto").is_some() {
                return Err("fromto cannot be used with a mesh geom".into());
            }
            let frame = &self.model.mesh_frames[id];
            // MuJoCo's mjuu_frameaccum transforms the mesh reference position
            // with its quaternion matrix before adding it to the geom origin.
            // Keep that arithmetic order here instead of Isometry3's generic
            // composition, which can move boundary contacts by a few ulps.
            pose.translation.vector +=
                frame::rotate_authored(pose.rotation, frame.pose.translation.vector);
            pose.rotation *= frame.pose.rotation;
            if matches!(shape, Shape::Mesh(_)) {
                size = frame.extent().into();
            } else {
                let (geometry_size, offset) =
                    self.fit_mesh(node, id, shape, size, node.number("fitscale", 1.)?)?;
                pose.translation.vector += pose.rotation * offset;
                size = geometry_size;
            }
        }
        let [x, y, z] = size;
        if (matches!(shape, Shape::Sphere) && x <= 0.)
            || (matches!(shape, Shape::Box | Shape::Ellipsoid) && x.min(y).min(z) <= 0.)
            || (matches!(shape, Shape::Cylinder | Shape::Capsule) && x.min(y) <= 0.)
            || (shape == Shape::Plane && z <= 0.)
        {
            return Err(format!("Invalid size of {:?} geom", node.name()));
        }
        let shell = node.boolean("shellinertia", false)?;
        if shell && matches!(shape, Shape::Mesh(_)) {
            return Err("A mesh geom's shell inertia must be specified on the mesh asset".into());
        }
        let density_exponent = match shape {
            Shape::Mesh(id) if self.mesh_inertias[id].shell => 2,
            _ if shell => 2,
            _ => 3,
        };
        let density =
            node.number("density", 1000.)? * scale.mass / scale.length.powi(density_exponent);
        let mass = node
            .attr("mass")
            .map(|_| node.number("mass", 0.))
            .transpose()?
            .map(|mass| mass * scale.mass);
        if density < 0. || mass.is_some_and(|m| m < 0.) {
            return Err("Negative geom density or mass".into());
        }
        let group = node.parse_integer("group", 0_i32)?;
        if body != 0
            && shape != Shape::Plane
            && inertia_groups.is_some_and(|groups| groups.contains(&group))
            && mass != Some(0.)
            && (mass.is_some() || density > 0.)
        {
            let mut inertia = match shape {
                Shape::Mesh(id) => self.mesh_inertias[id].with_mass(density, mass),
                _ if shell => mass::primitive_shell_inertia(shape, size, density, mass),
                Shape::Sphere => {
                    let volume = 4. * std::f64::consts::PI * x * x * x / 3.;
                    let mass = mass.unwrap_or(density * volume);
                    Inertia {
                        mass,
                        center: Vec3::zeros(),
                        tensor: Matrix3::identity() * (2. * mass * x * x / 5.),
                        rotation: UnitQuaternion::identity(),
                        local_diagonal: None,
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
                        local_diagonal: None,
                    }
                }
                Shape::Box | Shape::HeightField(_) => {
                    let mass = mass.unwrap_or(density * (x * y * z * 8.));
                    Inertia {
                        mass,
                        center: Vec3::zeros(),
                        tensor: Matrix3::from_diagonal(&Vec3::new(
                            mass * (y * y + z * z) / 3.,
                            mass * (x * x + z * z) / 3.,
                            mass * (x * x + y * y) / 3.,
                        )),
                        rotation: UnitQuaternion::identity(),
                        local_diagonal: None,
                    }
                }
                Shape::Cylinder => {
                    let height = 2. * y;
                    let volume = std::f64::consts::PI * x * x * height;
                    let mass = mass.unwrap_or(density * volume);
                    let radial = mass * (3. * x * x + height * height) / 12.;
                    Inertia {
                        mass,
                        center: Vec3::zeros(),
                        tensor: Matrix3::from_diagonal(&Vec3::new(
                            radial,
                            radial,
                            mass * x * x / 2.,
                        )),
                        rotation: UnitQuaternion::identity(),
                        local_diagonal: None,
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
                        local_diagonal: None,
                    }
                }
                Shape::Plane => unreachable!(),
            };
            inertia.local_diagonal = Some(inertia.tensor.diagonal().into_owned());
            inertia.center = pose.transform_point(&inertia.center.into()).coords;
            let rot = pose.rotation.to_rotation_matrix();
            inertia.tensor = rot.matrix() * inertia.tensor * rot.matrix().transpose();
            inertia.rotation = pose.rotation * inertia.rotation;
            if inertia.mass > mass::MIN_GEOM_MASS {
                inertias.push(inertia);
            }
        }
        if inertia_only {
            return Ok(());
        }
        let contype = node.collision_mask("contype")?;
        let conaffinity = node.collision_mask("conaffinity")?;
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
                        entry.insert(
                            self.model.mesh_frames[id]
                                .collision_hull(&self.model.meshes[id])
                                .ok_or_else(|| {
                                    format!(
                                        "Cannot construct collision hull for geom {:?}",
                                        node.name()
                                    )
                                })?,
                        );
                    }
                    self.hulls[&id].clone()
                }
            })
        };
        let condim = node.integer("condim", 3)?;
        if !valid_dimension(condim) {
            return Err(format!("Unsupported geom condim {condim}"));
        }
        let mut friction = node.partial_array("friction", [1., 0.005, 0.0001])?;
        friction[1] *= scale.length;
        friction[2] *= scale.length;
        if friction.iter().any(|coefficient| *coefficient < 0.) {
            return Err("Geom friction must be nonnegative".into());
        }
        let priority = node
            .attr("priority")
            .unwrap_or("0")
            .parse::<i32>()
            .map_err(|_| "Invalid geom priority")?;
        let solmix = node.number("solmix", 1.)?;
        let gap = node.number("gap", 0.)? * scale.length;
        let adhesion = node.number("adhesion", 0.)? * scale.force(1);
        let mut surface_velocity = node.partial_array("surfacevel", [0.; 6])?;
        if surface_velocity != [0.; 6] {
            let orientation = if !scale.is_uniform() && node.attr("fromto").is_some() {
                let [x0, y0, z0, x1, y1, z1] = node.array("fromto", [0.; 6])?;
                rotation_from_z(unit(Vec3::new(x0 - x1, y0 - y1, z0 - z1))?)
            } else {
                frame.pose.rotation.inverse() * authored_pose.rotation
            };
            let linear = scale
                .rotated(orientation)
                .point(Vec3::from_column_slice(&surface_velocity[..3]));
            let angular = Vec3::from_column_slice(&surface_velocity[3..]);
            // Internal mesh alignment can move and rotate the geom frame.
            let compiled_frame = authored_pose.inverse() * pose;
            let linear = compiled_frame.rotation.inverse_transform_vector(
                &(linear + angular.cross(&compiled_frame.translation.vector)),
            );
            let angular = compiled_frame.rotation.inverse_transform_vector(&angular);
            surface_velocity[..3].copy_from_slice(linear.as_slice());
            surface_velocity[3..].copy_from_slice(angular.as_slice());
        }
        let mut softness = Softness::read(node, false)?;
        softness.margin *= scale.length;
        softness.impedance[2] *= scale.length;
        self.model.geoms.push(Geom {
            sdf,
            name: node.name(),
            body,
            pose,
            same_frame: SameFrame::None,
            shape,
            size: size.into(),
            rgba: node.array("rgba", [0.5, 0.5, 0.5, 1.])?.map(|x| x as f32),
            material: self.shape_material(node.attr("material"), mesh)?,
            group: group as u32,
            cast_shadow: node.boolean("castshadow", true)?,
            contype,
            conaffinity,
            condim,
            priority,
            solmix,
            gap,
            adhesion,
            surface_velocity,
            fluid: GeomFluid::read(node, shape, size.into())?,
            friction,
            collider,
            softness,
        });
        self.authored_user.push(UserKind::Geom, node)?;
        Ok(())
    }

    fn site(&mut self, node: &Element, body: usize, frame: Frame) -> Result<(), String> {
        node.leaf(
            "name pos quat euler axisangle xyaxes zaxis fromto size rgba group type material mesh user",
        )?;
        let shape = match node.attr("type").unwrap_or("sphere") {
            "sphere" => Shape::Sphere,
            "capsule" => Shape::Capsule,
            "ellipsoid" => Shape::Ellipsoid,
            "cylinder" => Shape::Cylinder,
            "box" => Shape::Box,
            "mesh" => Shape::Mesh(self.mesh_instance(node.required("mesh")?, node, frame)?),
            kind => return Err(format!("Unsupported site type {kind:?}")),
        };
        if node.attr("mesh").is_some() && !matches!(shape, Shape::Mesh(_)) {
            return Err("Only mesh sites can reference a mesh asset".into());
        }
        let (angle, euler_sequence) = self.orientation_settings(node);
        let (pose, mut size) =
            geometry_pose(node, shape, [0.005; 3], angle, euler_sequence, frame, true)?;
        let coordinates = match shape {
            Shape::Mesh(id) => {
                size = self.model.mesh_frames[id].extent().into();
                0
            }
            Shape::Sphere => 1,
            Shape::Capsule | Shape::Cylinder => 2,
            _ => 3,
        };
        if size[..coordinates].iter().any(|&value| value <= 0.) {
            return Err("Invalid site size".into());
        }
        let mesh = if let Shape::Mesh(id) = shape {
            Some(id)
        } else {
            None
        };
        self.model.sites.push(Site {
            name: node.name(),
            body,
            pose,
            size: size.into(),
            shape,
            rgba: node.array("rgba", [0.5, 0.5, 0.5, 1.])?.map(|x| x as f32),
            material: self.shape_material(node.attr("material"), mesh)?,
            group: node.parse_integer("group", 0_i32)? as u32,
        });
        self.authored_user.push(UserKind::Site, node)?;
        Ok(())
    }

    fn camera(&mut self, node: &Element, body: usize, frame: Frame) -> Result<(), String> {
        node.leaf("name pos quat euler axisangle xyaxes zaxis projection fovy mode target user ipd resolution output sensorsize focal focalpixel principal principalpixel")?;
        let mode = ViewMode::parse(node.attr("mode"))?;
        self.model.cameras.push(view::compile_camera(
            node,
            body,
            frame.place(self.pose(node)?),
            frame.scale.length,
            self.model.visual.map.znear,
        )?);
        self.authored_user.push(UserKind::Camera, node)?;
        self.camera_targets.push(
            node.attr("target")
                .filter(|name| !name.is_empty())
                .map(str::to_owned),
        );
        self.model.camera_placements.push(CameraPlacement {
            placement: Placement {
                mode,
                ..Placement::default()
            },
            rotation0: UnitQuaternion::identity(),
        });
        Ok(())
    }

    fn light(&mut self, node: &Element, body: usize, frame: Frame) -> Result<(), String> {
        node.leaf("name pos dir directional type mode target texture ambient diffuse specular castshadow active attenuation cutoff softness exponent intensity range bulbradius")?;
        let mode = ViewMode::parse(node.attr("mode"))?;
        let kind = match node.attr("type") {
            Some("spot") => LightKind::Spot,
            Some("directional") => LightKind::Directional,
            Some("point") => LightKind::Point,
            Some("image") => LightKind::Image,
            None if node.boolean("directional", false)? => LightKind::Directional,
            None => LightKind::Spot,
            Some(kind) => return Err(format!("Unknown light type {kind:?}")),
        };
        let texture = node
            .attr("texture")
            .filter(|_| !self.detach_appearance())
            .filter(|name| !name.is_empty())
            .map(|name| {
                self.textures
                    .get(name)
                    .copied()
                    .ok_or_else(|| format!("Unknown light texture {name:?}"))
            })
            .transpose()?;
        let [constant, linear, quadratic] = node.array("attenuation", [1., 0., 0.])?;
        let length = frame.scale.length;
        self.model.lights.push(Light {
            name: node.name(),
            body,
            position: frame.point(node.array("pos", [0.; 3])?.into()),
            direction: unit(frame.pose.rotation * Vec3::from(node.array("dir", [0., 0., -1.])?))?
                .into_inner(),
            directional: kind == LightKind::Directional,
            kind,
            texture,
            cast_shadow: node.boolean("castshadow", true)?,
            ambient: node.array("ambient", [0.; 3])?.map(|x| x as f32),
            diffuse: node.array("diffuse", [0.7; 3])?.map(|x| x as f32),
            specular: node.array("specular", [0.3; 3])?.map(|x| x as f32),
            attenuation: [constant, linear / length, quadratic / length.powi(2)].map(|x| x as f32),
            cutoff: node.number("cutoff", 45.)? as f32,
            softness: node.number("softness", 0.2)? as f32,
            exponent: node.number("exponent", 10.)? as f32,
            intensity: node.number("intensity", 0.)? as f32,
            range: (node.number("range", 10.)? * length) as f32,
            bulb_radius: (node.number("bulbradius", 0.02)? * length) as f32,
        });
        self.light_targets.push(
            node.attr("target")
                .filter(|name| !name.is_empty())
                .map(str::to_owned),
        );
        self.model.light_placements.push(LightPlacement {
            active: node.boolean("active", true)?,
            placement: Placement {
                mode,
                ..Placement::default()
            },
            direction0: Vec3::zeros(),
        });
        Ok(())
    }

    fn plugin_instance(&mut self, node: &Element, kind: &str) -> Result<String, String> {
        if node.attr("plugin").is_some_and(|value| value != kind) {
            return Err(format!("Expected plugin {kind:?}"));
        }
        if let Some(name) = node.attr("instance") {
            if !node.children.is_empty()
                || !self
                    .model
                    .plugins
                    .get(name)
                    .is_some_and(|plugin| plugin.kind == kind)
            {
                return Err(format!("Invalid {kind} instance {name:?}"));
            }
            return Ok(name.to_owned());
        }
        if node.required("plugin")? != kind {
            return Err(format!("Expected {kind}"));
        }
        let mut anonymous = self
            .model
            .plugins
            .keys()
            .filter(|key| key.starts_with('\0'))
            .count();
        let name = crate::builtin_plugins::instance_key("", &mut anonymous);
        let mut config = BTreeMap::new();
        for child in &node.children {
            if child.tag != "config" {
                return Err("Invalid inline plugin element".into());
            }
            child.leaf("key value")?;
            if config
                .insert(
                    child.required("key")?.to_owned(),
                    child.required("value")?.to_owned(),
                )
                .is_some()
            {
                return Err("Duplicate plugin config".into());
            }
        }
        if self
            .model
            .plugins
            .insert(
                name.clone(),
                PluginDefinition {
                    kind: kind.into(),
                    config,
                },
            )
            .is_some()
        {
            return Err("Duplicate inline plugin name".into());
        }
        Ok(name)
    }

    fn actuator(&mut self, node: &Element) -> Result<(), String> {
        let mut node = self.with_defaults(node, "")?;
        let attributes = match node.tag.as_str() {
            "motor" => "kp kv",
            "position" => "kp kv dampratio timeconst inheritrange",
            "intvelocity" => "kp kv dampratio actrange actlimited inheritrange",
            "damper" => "kv",
            "cylinder" => "timeconst area diameter bias",
            "velocity" => "kv",
            "muscle" => "timeconst tausmooth range force scale lmin lmax vmax fpmax fvmax",
            "adhesion" => "gain",
            "orientation" => "kp kv dampratio input",
            "pid" => "kp ki kv dampratio imax slewmax input posrange velrange ffrange inheritrange",
            "dcmotor" => {
                "resistance motorconst nominal saturation inductance cogging controller thermal lugre input"
            }
            "general" => {
                "dyntype dynprm gaintype gainprm biastype biasprm actrange actlimited actearly actdim input inheritrange velrange ffrange"
            }
            "plugin" => {
                "instance plugin dyntype dynprm gaintype gainprm biastype biasprm actrange actlimited actearly actdim input inheritrange velrange ffrange"
            }
            kind => return Err(format!("Unsupported MJCF actuator <{kind}>")),
        };
        if node.tag == "plugin" && node.attr("plugin") == Some("mujoco.pid") {
            let name = self.plugin_instance(&node, "mujoco.pid")?;
            node.children.clear();
            node.attrs.insert("instance".into(), name);
        }
        node.leaf(&format!(
            "name group joint jointinparent tendon site body refsite cranksite slidersite cranklength gear ctrlrange ctrllimited forcerange forcelimited actrange lengthrange damping armature nsample delay interp user {attributes}"
        ))?;
        let sampling = node.sampling()?;
        sampling.validate()?;
        let instance = (node.tag == "plugin")
            .then(|| node.required("instance").map(String::from))
            .transpose()?;
        let plugin_pid = if let Some(name) = &instance {
            let definition = self
                .model
                .plugins
                .get(name)
                .ok_or_else(|| format!("Unknown plugin instance {name:?}"))?;
            if node
                .attr("plugin")
                .is_some_and(|kind| kind != definition.kind)
            {
                return Err("Actuator plugin kind does not match instance".into());
            }
            plugin_pid::Pid::parse(definition)?
        } else {
            None
        };
        let controller = instance.is_some() && plugin_pid.is_none();
        let site_id = |name: &str| {
            self.model
                .site_id(name)
                .filter(|_| !name.is_empty())
                .ok_or_else(|| format!("Unknown actuator site {name:?}"))
        };
        let mut transmission = match (
            node.attr("joint"),
            node.attr("jointinparent"),
            node.attr("tendon"),
            node.attr("site"),
            node.attr("cranksite"),
            node.attr("body"),
        ) {
            (Some(name), None, None, None, None, None)
            | (None, Some(name), None, None, None, None) => {
                let id = self
                    .model
                    .joint_id(name)
                    .ok_or_else(|| format!("Unknown actuator joint {name:?}"))?;
                if controller && self.model.joints[id].dofs().len() != 1 {
                    return Err("Plugin actuator requires a scalar joint".into());
                }
                ActuatorTransmission::Joint {
                    id,
                    parent: node.attr("jointinparent").is_some(),
                }
            }
            (None, None, Some(name), None, None, None) if !controller => {
                ActuatorTransmission::Tendon(self.scalar_target("tendon", name)?.index())
            }
            (None, None, None, Some(site), None, None) if !controller => {
                ActuatorTransmission::Site {
                    site: site_id(site)?,
                    reference: node.attr("refsite").map(site_id).transpose()?,
                }
            }
            (None, None, None, None, Some(crank), None) if !controller => {
                let length = node.number("cranklength", 0.)?;
                if length <= 0. {
                    return Err("Actuator cranklength must be positive".into());
                }
                ActuatorTransmission::SliderCrank {
                    crank: site_id(crank)?,
                    slider: site_id(node.required("slidersite")?)?,
                    length,
                }
            }
            (None, None, None, None, None, Some(body)) if !controller => {
                let id = self
                    .model
                    .bodies
                    .iter()
                    .position(|candidate| candidate.name == body)
                    .filter(|_| !body.is_empty())
                    .ok_or_else(|| format!("Unknown actuator body {body:?}"))?;
                ActuatorTransmission::Body(id)
            }
            _ => return Err("Actuator requires exactly one supported transmission".into()),
        };
        if (node.attr("refsite").is_some()
            && !matches!(transmission, ActuatorTransmission::Site { .. }))
            || ((node.attr("slidersite").is_some() || node.attr("cranklength").is_some())
                && !matches!(transmission, ActuatorTransmission::SliderCrank { .. }))
        {
            return Err("Actuator site attributes require the matching transmission".into());
        }
        if node.tag == "adhesion" && !matches!(transmission, ActuatorTransmission::Body(_)) {
            return Err("Adhesion actuator requires a body transmission".into());
        }
        let armature = node.number("armature", 0.)?;
        let actuator_defaults::Parameters {
            gain,
            bias,
            parameters,
            gain_kind,
            bias_kind,
            kind,
            damping,
            motor_force_range,
        } = actuator_defaults::Parameters::read(&node)?;
        if (damping != [0.; 3] || armature != 0.)
            && transmission.target().is_none()
            && gain_kind != GainKind::So3
        {
            return Err(
                "Actuator damping and armature require a joint or tendon transmission".into(),
            );
        }
        let mut control_spec = 0;
        let mut control_limits = [None; 4];
        let mut inherited_control_range = false;
        let mut inherited_activation_range = false;
        let inherit = node.number("inheritrange", 0.)?;
        if inherit > 0.
            && bias_kind == BiasKind::Affine
            && ((gain_kind == GainKind::Fixed && gain[0] == -bias[1]) || gain_kind == GainKind::Pid)
        {
            let key = match kind {
                None | Some(ActivationKind::FilterExact | ActivationKind::Pid) => {
                    inherited_control_range = true;
                    "ctrlrange"
                }
                Some(ActivationKind::Integrator) => {
                    inherited_activation_range = true;
                    "actrange"
                }
                _ => return Err("Unsupported dynamics for inheritrange".into()),
            };
            if node.tag != "general"
                && (node.array(key, [0.; 2])? != [0.; 2]
                    || node.array("posrange", [0.; 2])? != [0.; 2])
            {
                return Err(format!("{key} and inheritrange cannot both be defined"));
            }
            // A target may supply servo bounds while its own constraint is disabled.
            let [low, high] = match transmission {
                ActuatorTransmission::Joint { id, parent: false }
                    if matches!(
                        self.model.joints[id].kind,
                        JointKind::Slide | JointKind::Hinge
                    ) =>
                {
                    self.model.joints[id].inactive_range
                }
                ActuatorTransmission::Tendon(id) => self.model.tendons[id].inactive_range,
                _ => return Err("inheritrange requires a hinge, slide or tendon".into()),
            };
            if low == high {
                return Err("inheritrange requires a transmission range".into());
            }
            let center = (low + high) * 0.5;
            let radius = (high - low) * 0.5 * inherit;
            node.attrs.remove("posrange");
            node.attrs.insert(
                key.into(),
                format!("{} {}", center - radius, center + radius),
            );
        }
        let mut inactive_control_ranges = [node.array("ctrlrange", [0.; 2])?; 4];
        let input = node.attr("input").filter(|value| !value.trim().is_empty());
        let scalar_input = match input {
            Some("expmap") => Some("pos"),
            Some("quat") => Some("vel"),
            other => other.map(str::trim),
        };
        let control_count = if gain_kind == GainKind::So3 {
            transmission = match transmission {
                ActuatorTransmission::Joint { id, parent: false }
                    if self.model.joints[id].kind == JointKind::Ball =>
                {
                    ActuatorTransmission::BallOrientation(id)
                }
                ActuatorTransmission::Site {
                    site,
                    reference: Some(reference),
                } => ActuatorTransmission::SiteOrientation { site, reference },
                _ => return Err("Orientation requires a ball joint or a site and refsite".into()),
            };
            if bias_kind != BiasKind::So3 || gain[0] != -bias[1] {
                return Err("Orientation requires matching SO3 gain and bias parameters".into());
            }
            let (spec, count) = match (scalar_input.unwrap_or("pos"), kind) {
                ("pos", None | Some(ActivationKind::Integrator)) => (1, 3),
                ("vel", None) => (2, 4),
                _ => return Err("Invalid orientation actuator input or dynamics".into()),
            };
            control_spec = spec;
            control_limits.fill(self.range(&node, "ctrlrange", "ctrllimited")?);
            count
        } else if gain_kind == GainKind::Pid {
            let mut previous = 0;
            for input in input.unwrap_or("pos vel").split_whitespace() {
                let flag = match input {
                    "pos" => 1,
                    "vel" => 2,
                    "ff" => 4,
                    _ => return Err(format!("Unsupported PID input {input:?}")),
                };
                if flag <= previous {
                    return Err(
                        "PID inputs must be listed in canonical order [pos, vel, ff]".into(),
                    );
                }
                previous = flag;
                control_spec |= flag;
            }
            if control_spec == 0
                || bias_kind != BiasKind::Affine
                || kind.is_some_and(|kind| kind != ActivationKind::Pid)
                || (kind.is_none() && gain[0] != 0.)
                || (kind.is_some()
                    && (control_spec & 1 == 0 || parameters[0] < 0. || parameters[1] < 0.))
            {
                return Err("Invalid PID inputs, bias, or activation parameters".into());
            }
            if let Some(position) = node.attrs.get("posrange").cloned() {
                node.attrs.insert("ctrlrange".into(), position);
            }
            let position_limit = self.range(&node, "ctrlrange", "ctrllimited")?;
            let mut slot = 0;
            for (flag, range) in [(1, "ctrlrange"), (2, "velrange"), (4, "ffrange")] {
                if control_spec & flag == 0 {
                    continue;
                }
                let values = node.array(range, [0.; 2])?;
                inactive_control_ranges[slot] = values;
                control_limits[slot] = if flag == 1 {
                    position_limit
                } else {
                    (values[0] < values[1]).then_some(values)
                };
                slot += 1;
            }
            slot
        } else if gain_kind == GainKind::DcMotor {
            let input = input.unwrap_or("voltage");
            if input == "none" {
                control_spec = 16;
            } else {
                let mut previous = 0;
                for token in input.split_whitespace() {
                    let flag = match token {
                        "pos" => 1,
                        "vel" => 2,
                        "ff" => 4,
                        "voltage" => 8,
                        _ => return Err(format!("Unsupported DC motor input {token:?}")),
                    };
                    if flag <= previous {
                        return Err("DC motor inputs must be listed in canonical order [pos, vel, ff, voltage]".into());
                    }
                    control_spec |= flag;
                    previous = flag;
                }
            }
            if kind != Some(ActivationKind::DcMotor)
                || bias_kind != BiasKind::DcMotor
                || !dcmotor::valid_inputs(control_spec, &parameters, &gain)
            {
                return Err("Invalid DC motor parameters or inputs".into());
            }
            control_limits.fill(self.range(&node, "ctrlrange", "ctrllimited")?);
            (control_spec & 15).count_ones() as usize
        } else {
            if matches!(kind, Some(ActivationKind::Pid | ActivationKind::DcMotor))
                || matches!(bias_kind, BiasKind::DcMotor | BiasKind::So3)
                || (input.is_some() && !matches!(gain_kind, GainKind::Fixed | GainKind::Affine))
            {
                return Err("Unsupported actuator input signature or PID dynamics".into());
            }
            control_limits[0] = if matches!(node.tag.as_str(), "adhesion" | "damper") {
                let [lower, upper] = node.array("ctrlrange", [0.; 2])?;
                if lower < 0. || lower >= upper {
                    return Err(format!(
                        "{} requires a nonnegative increasing ctrlrange",
                        node.tag
                    ));
                }
                Some([lower, upper])
            } else {
                self.range(&node, "ctrlrange", "ctrllimited")?
            };
            control_spec = match node.tag.as_str() {
                "position" => 1,
                "velocity" | "intvelocity" => 2,
                "cylinder" => 32,
                "general" | "plugin" => match scalar_input {
                    None => 0,
                    Some("pos") => 1,
                    Some("vel") => 2,
                    Some("pressure") => 32,
                    Some(input) => return Err(format!("Invalid scalar actuator input {input:?}")),
                },
                _ => 0,
            };
            1
        };
        for params in [
            (gain_kind == GainKind::Muscle).then_some(&gain),
            (bias_kind == BiasKind::Muscle).then_some(&bias),
        ]
        .into_iter()
        .flatten()
        {
            if params[0] >= params[1]
                || params[4] >= 1.
                || params[5] <= 1.
                || [3, 6, 7, 8].into_iter().any(|i| params[i] <= 0.)
            {
                return Err("Invalid muscle force curve parameters".into());
            }
        }
        let actdim = node
            .attr("actdim")
            .unwrap_or("-1")
            .parse::<i32>()
            .map_err(|_| "Invalid actuator actdim")?;
        let inactive_activation_range = node.array("actrange", [0.; 2])?;
        // Shortcut conversion retains the range and assigns its own limit mode.
        match node.tag.as_str() {
            "dcmotor" => {
                node.attrs.insert("actlimited".into(), "false".into());
            }
            "general" | "plugin" => {}
            _ => {
                node.attrs.remove("actlimited");
            }
        }
        let range = if gain_kind == GainKind::So3
            && kind == Some(ActivationKind::Integrator)
            && inactive_activation_range == [0.; 2]
            && node.attr("actlimited") == Some("true")
        {
            None
        } else {
            self.range(&node, "actrange", "actlimited")?
        };
        let activation_count = if let Some(pid) = plugin_pid {
            pid.activation_count(kind)?
        } else {
            kind.map_or(0, |kind| {
                if gain_kind == GainKind::So3 {
                    3
                } else if kind == ActivationKind::User && actdim >= 0 {
                    actdim as usize
                } else {
                    Activation::state_count(kind, &parameters, &gain)
                }
            })
        };
        let kind = kind.or_else(|| (activation_count > 0).then_some(ActivationKind::Plugin));
        let allows_empty_activation = kind == Some(ActivationKind::DcMotor)
            || plugin_pid.is_some() && kind.is_some_and(plugin_pid::Pid::shares_target_slot);
        // Upstream derives these activation blocks before validating their dimensions.
        let inferred_actdim = actdim == 0
            && (kind == Some(ActivationKind::Pid)
                || (gain_kind == GainKind::So3 && kind == Some(ActivationKind::Integrator)));
        if (actdim >= 0 && !inferred_actdim && actdim != activation_count as i32)
            || (kind.is_some() && !allows_empty_activation && activation_count == 0)
            || (kind.is_none() && range.is_some())
        {
            return Err("Invalid actuator activation dimensions or range".into());
        }
        let early = node.boolean("actearly", node.tag == "dcmotor")?;
        if kind == Some(ActivationKind::DcMotor) && !early {
            return Err("DC motor requires actearly".into());
        }
        let activation = kind.map(|kind| {
            let index = self.model.na;
            self.model.na += activation_count;
            Activation {
                index,
                count: activation_count,
                kind,
                parameters,
                range,
                early,
            }
        });
        let control_start = self.model.nu;
        if control_count == 0 && (sampling.samples > 0 || sampling.delay > 0.) {
            return Err("Actuator history and delay require a control input".into());
        }
        self.model.nu += control_count;
        let force_range = if node.tag == "dcmotor" && node.attr("saturation").is_some() {
            motor_force_range
        } else {
            self.range(&node, "forcerange", "forcelimited")?
        };
        if gain_kind == GainKind::So3 && force_range.is_some_and(|[min, _]| min != 0.) {
            return Err("Orientation force range must start at zero".into());
        }
        let mut actuator = Actuator {
            plugin_pid,
            output_start: self.model.output_count(),
            name: node.name(),
            group: node
                .attr("group")
                .unwrap_or("0")
                .trim()
                .parse()
                .map_err(|_| "Invalid actuator group")?,
            transmission,
            gear: node.partial_array("gear", [1., 0., 0., 0., 0., 0.])?,
            control_start,
            control_spec,
            control_limits,
            inactive_control_ranges,
            inactive_activation_range,
            inactive_force_range: node.array("forcerange", [0.; 2])?,
            sampling,
            force_range,
            activation,
            gain_kind,
            gain,
            bias_kind,
            bias,
            damping,
            armature,
            length_ranges: [node.array("lengthrange", [0.; 2])?; 3],
            reference_acceleration: None,
            instance,
        };
        self.scale_actuator(
            &mut actuator,
            inherited_control_range,
            inherited_activation_range,
        )?;
        if let Some(target) = node.keyframe_target {
            self.keyframe_targets.insert(
                target,
                attached_keyframe::Target::Actuator(self.model.actuators.len()),
            );
        }
        self.model.actuators.push(actuator);
        self.authored_user.push(UserKind::Actuator, &node)?;
        Ok(())
    }

    fn scale_actuator(
        &mut self,
        actuator: &mut Actuator,
        inherited_control_range: bool,
        inherited_activation_range: bool,
    ) -> Result<(), String> {
        let has_linear_gear = actuator.gear[..3] != [0.; 3];
        let (scale, linear, coordinate, scale_rotational_gear) = match actuator.transmission {
            ActuatorTransmission::Joint { id, .. } | ActuatorTransmission::BallOrientation(id) => {
                let scale = self.containers.scale(self.joint_containers[id]);
                let kind = self.model.joints[id].kind;
                let free_linear = kind == JointKind::Free && has_linear_gear;
                let coordinate = if free_linear {
                    scale.length
                } else {
                    self.coordinate_scale(Transmission::Joint(id))
                };
                (
                    scale,
                    kind == JointKind::Slide || free_linear,
                    coordinate,
                    free_linear,
                )
            }
            ActuatorTransmission::Tendon(id) => {
                let (scale, linear) = self.tendon_scales[id];
                (
                    scale,
                    linear,
                    self.coordinate_scale(Transmission::Tendon(id)),
                    false,
                )
            }
            ActuatorTransmission::Body(id) => {
                let scale = self
                    .body_containers
                    .get(&self.model.bodies[id].name)
                    .map_or_else(Scale::default, |&container| {
                        self.containers.scale(container)
                    });
                (scale, true, 1., false)
            }
            ActuatorTransmission::Site { site, .. }
            | ActuatorTransmission::SiteOrientation { site, .. } => {
                let scale = self.site_scale(site);
                let coordinate = if has_linear_gear { scale.length } else { 1. };
                (scale, has_linear_gear, coordinate, has_linear_gear)
            }
            ActuatorTransmission::SliderCrank {
                crank,
                slider,
                length,
            } => {
                let scale = self.site_scale(crank).mean(self.site_scale(slider));
                actuator.transmission = ActuatorTransmission::SliderCrank {
                    crank,
                    slider,
                    length: length * scale.length,
                };
                (scale, true, scale.length, false)
            }
        };
        if scale.is_identity() {
            return Ok(());
        }
        if !scale.force_is_identity() {
            if actuator.gain_kind == GainKind::DcMotor {
                return Err("DC motor parameters require geometry-only frame scaling".into());
            }
            if actuator.instance.is_some() {
                return Err(
                    "Actuator plugin parameters require geometry-only frame scaling".into(),
                );
            }
            if actuator.gain_kind == GainKind::User
                || actuator.bias_kind == BiasKind::User
                || actuator
                    .activation
                    .as_ref()
                    .is_some_and(|act| act.kind == ActivationKind::User)
            {
                return Err("User actuator parameters require geometry-only frame scaling".into());
            }
        }
        let linear = i32::from(linear);
        let force_power = 2 - linear;
        let force = scale.force(force_power);
        let spring = scale.force(force_power - linear);
        if scale_rotational_gear {
            actuator.gear[3..]
                .iter_mut()
                .for_each(|gear| *gear *= scale.length);
        }
        actuator.inactive_force_range = actuator.inactive_force_range.map(|v| v * force);
        actuator.force_range = actuator.force_range.map(|range| range.map(|v| v * force));
        for (order, damping) in actuator.damping.iter_mut().enumerate() {
            *damping *= scale.force(force_power - (order as i32 + 1) * linear);
        }
        actuator.armature *= spring;
        for range in &mut actuator.length_ranges {
            *range = range.map(|v| v * coordinate);
        }
        if actuator.bias_kind == BiasKind::Affine
            && matches!(
                actuator.gain_kind,
                GainKind::Fixed | GainKind::Affine | GainKind::Pid
            )
        {
            actuator.bias[0] *= force;
            actuator.bias[1] *= spring;
            if actuator.bias[2] < 0. {
                actuator.bias[2] *= spring;
            }
        }
        let mut activation_factor = 1.;
        match actuator.gain_kind {
            GainKind::Fixed | GainKind::Affine => {
                // Pressure has dimensions mass / length / time². Geometry-only
                // scaling changes coordinate inputs but leaves pressure unchanged.
                let (input_scale, gain_scale) = match actuator.control_spec {
                    1 | 2 => (coordinate, spring),
                    32 => (
                        scale.force(-1),
                        scale.force(force_power + 1) / scale.force(0),
                    ),
                    _ => (1., force),
                };
                actuator.gain[0] *= gain_scale;
                if actuator.gain_kind == GainKind::Affine {
                    let factor = gain_scale * scale.force(-linear) / scale.force(0);
                    actuator.gain[1] *= factor;
                    actuator.gain[2] *= factor;
                }
                if input_scale != 1. {
                    if !inherited_control_range {
                        actuator.inactive_control_ranges[0] =
                            actuator.inactive_control_ranges[0].map(|v| v * input_scale);
                        let limit = &mut actuator.control_limits[0];
                        *limit = limit.map(|range| range.map(|v| v * input_scale));
                    }
                    self.actuator_input_scales
                        .insert(actuator.control_start, input_scale);
                    if let Some(activation) = &actuator.activation
                        && matches!(
                            activation.kind,
                            ActivationKind::Integrator
                                | ActivationKind::Filter
                                | ActivationKind::FilterExact
                        )
                    {
                        activation_factor = input_scale;
                    }
                }
            }
            GainKind::Muscle => {
                if actuator.gain[2] > 0. {
                    actuator.gain[2] *= force;
                }
                if actuator.bias_kind == BiasKind::Muscle && actuator.bias[2] > 0. {
                    actuator.bias[2] *= force;
                }
            }
            GainKind::So3 => {
                actuator.gain[0] *= scale.force(2);
                actuator.bias[1] *= scale.force(2);
                if actuator.bias[2] < 0. {
                    actuator.bias[2] *= scale.force(2);
                }
            }
            GainKind::Pid => {
                actuator.gain[0] *= spring;
                if let Some(activation) = &mut actuator.activation {
                    activation.parameters[0] *= coordinate;
                    activation.parameters[1] *= coordinate;
                }
                activation_factor = coordinate;
            }
            GainKind::DcMotor => {
                let activation = actuator.activation.as_mut().expect("DC motor dynamics");
                if actuator.control_spec & 3 != 0 {
                    activation.parameters[7] *= coordinate;
                }
                activation.parameters[8] *= coordinate;
                actuator.bias[1] /= coordinate;
                actuator.bias[5] *= coordinate;
            }
            GainKind::User => {}
        }
        if matches!(actuator.gain_kind, GainKind::Pid | GainKind::DcMotor) {
            let pid = actuator.gain_kind == GainKind::Pid;
            for (slot, flag) in [1, 2, 4, 8]
                .into_iter()
                .filter(|flag| actuator.control_spec & flag != 0)
                .enumerate()
            {
                let factor = match flag {
                    1 | 2 => coordinate,
                    4 if pid => force,
                    _ => 1.,
                };
                if factor != 1. {
                    self.actuator_input_scales
                        .insert(actuator.control_start + slot, factor);
                }
                let limit_factor = if pid {
                    if flag == 1 && inherited_control_range {
                        1.
                    } else {
                        factor
                    }
                } else if actuator.control_spec & 1 != 0 {
                    // DC motors share a compiled range across all inputs.
                    coordinate
                } else {
                    1.
                };
                actuator.inactive_control_ranges[slot] =
                    actuator.inactive_control_ranges[slot].map(|v| v * limit_factor);
                let limit = &mut actuator.control_limits[slot];
                *limit = limit.map(|range| range.map(|v| v * limit_factor));
            }
        }
        if activation_factor != 1.
            && let Some(activation) = &mut actuator.activation
        {
            if !inherited_activation_range {
                actuator.inactive_activation_range = actuator
                    .inactive_activation_range
                    .map(|v| v * activation_factor);
                activation.range = activation
                    .range
                    .map(|range| range.map(|v| v * activation_factor));
            }
            for index in activation.index..activation.index + activation.count {
                self.actuator_state_scales.insert(index, activation_factor);
            }
        }
        Ok(())
    }

    fn keyframes(&mut self, section: Option<&Element>, slots: usize) -> Result<(), String> {
        let keys = if let Some(section) = section {
            section.check("")?;
            section.children.as_slice()
        } else {
            &[]
        };
        let count = slots.max(keys.len());
        if count == 0 {
            return Ok(());
        }
        self.model
            .keyframes
            .try_reserve_exact(count)
            .map_err(|error| format!("Could not allocate MuJoCo keyframes: {error}"))?;
        let mut names = BTreeSet::new();
        let default = self.default_keyframe();
        let authored_qpos = self.authored_key_qpos()?;
        for key in keys {
            if key.tag != "key" {
                return Err(format!("Unsupported MJCF keyframe element <{}>", key.tag));
            }
            key.leaf("name time qpos qvel act ctrl mpos mquat plastic")?;
            let name = key.name();
            if !name.is_empty() && !names.insert(name.clone()) {
                return Err(format!("Duplicate keyframe {name:?}"));
            }
            if let Some(attached) = &key.attached_keyframe {
                let compiled = attached.compile(self, key, &default)?;
                self.model.keyframes.push(compiled);
                continue;
            }
            let mut qpos = if key.attr("qpos").is_some() {
                key_vector(key, "qpos", &authored_qpos)?
            } else {
                default.qpos.clone()
            };
            let mut qvel = key_vector(key, "qvel", &default.qvel)?;
            let mut plastic = key_plastic(key, &default.plastic)?.0;
            for (&id, &scale) in &self.slide_scales {
                let joint = &self.model.joints[id];
                if key.attr("qpos").is_some() {
                    qpos[joint.qpos] *= scale;
                }
                qvel[joint.dof] *= scale;
                if let Some(start) = joint.plastic_address {
                    plastic[start] *= scale;
                }
            }
            for (tendon, (scale, linear)) in self.model.tendons.iter().zip(&self.tendon_scales) {
                if let (Some(start), true) = (tendon.plastic_address, *linear) {
                    plastic[start..start + 2]
                        .iter_mut()
                        .for_each(|value| *value *= scale.length);
                }
            }
            for flex in &self.model.flexes {
                flex::scale_plastic(flex, &mut plastic);
            }
            for (&id, &frame) in &self.free_frames {
                let joint = &self.model.joints[id];
                if key.attr("qpos").is_some() {
                    let position = &mut qpos[joint.qpos..joint.qpos + 3];
                    let compiled = frame.world_point(Vec3::from_column_slice(position));
                    position.copy_from_slice(compiled.as_slice());
                }
                let velocity = &mut qvel[joint.dof..joint.dof + 3];
                let compiled = frame.world_vector(Vec3::from_column_slice(velocity));
                velocity.copy_from_slice(compiled.as_slice());
            }
            crate::dynamics::normalize_positions(&self.model, &mut qpos);
            let mut act = key_vector(key, "act", &default.act)?;
            let mut ctrl = key_vector(key, "ctrl", &default.ctrl)?;
            for (&index, &factor) in &self.actuator_state_scales {
                act[index] *= factor;
            }
            for (&index, &factor) in &self.actuator_input_scales {
                ctrl[index] *= factor;
            }
            let (mut mocap_pos, supplied) = key_blocks(key, "mpos", &default.mocap_pos, 3)?;
            for (&id, &frame) in &self.mocap_frames {
                if id * 3 < supplied {
                    let position = &mut mocap_pos[id * 3..id * 3 + 3];
                    let compiled = frame.world_point(Vec3::from_column_slice(position));
                    position.copy_from_slice(compiled.as_slice());
                }
            }
            let (mut mocap_quat, _) = key_blocks(key, "mquat", &default.mocap_quat, 4)?;
            normalize_key_mocap(&mut mocap_quat);
            self.model.keyframes.push(Keyframe {
                name,
                time: key.number("time", 0.)?,
                qpos,
                qvel,
                act,
                ctrl,
                mocap_pos,
                mocap_quat,
                plastic,
            });
        }
        self.model.keyframes.resize(count, default);
        Ok(())
    }

    fn equalities(&mut self, section: &Element) -> Result<(), String> {
        section.check("")?;
        let mut names = BTreeSet::new();
        let reference_poses = self.model.reference_body_poses();
        for equality in &section.children {
            let equality = self.with_defaults_for(equality, "", "equality")?;
            if equality.tag == "flexstrain" {
                self.flex_strain_equalities(&equality)?;
                continue;
            }
            let name = equality.name();
            if !name.is_empty() && !names.insert(name.clone()) {
                return Err(format!("Duplicate equality {name:?}"));
            }
            let (kind, width) = match equality.tag.as_str() {
                "flex" => self.flex_equality(&equality)?,
                "connect" | "weld" => self.spatial_equality(&equality, &reference_poses)?,
                "joint" | "tendon" => {
                    let target_type = &equality.tag;
                    let first_key = format!("{target_type}1");
                    let second_key = format!("{target_type}2");
                    equality.leaf(&format!(
                        "name {first_key} {second_key} polycoef active solref solimp"
                    ))?;
                    let target = |name| self.scalar_target(target_type, name);
                    let first = target(equality.required(&first_key)?)?;
                    let second = equality.attr(&second_key).map(target).transpose()?;
                    if second == Some(first) {
                        return Err("Equality cannot reference the same object twice".into());
                    }
                    let first_scale = self.coordinate_scale(first);
                    let second_scale = second.map_or(1., |target| self.coordinate_scale(target));
                    let polynomial = equality.partial_array("polycoef", [0., 1., 0., 0., 0.])?;
                    (
                        EqualityKind::Scalar {
                            first,
                            second,
                            polynomial: std::array::from_fn(|order| {
                                polynomial[order] * first_scale / second_scale.powi(order as i32)
                            }),
                        },
                        first_scale,
                    )
                }
                tag => return Err(format!("Unsupported equality <{tag}>")),
            };
            let mut softness = Softness::read(&equality, false)?;
            softness.impedance[2] *= width;
            self.model.equalities.push(Equality {
                name,
                kind,
                softness,
                active: equality.boolean("active", true)?,
            });
        }
        Ok(())
    }

    fn coordinate_scale(&self, target: Transmission) -> f64 {
        match target {
            Transmission::Joint(id) => self.slide_scales.get(&id).copied().unwrap_or(1.),
            Transmission::Tendon(id) => {
                let (scale, linear) = self.tendon_scales[id];
                if linear { scale.length } else { 1. }
            }
        }
    }

    fn site_scale(&self, id: usize) -> Scale {
        self.containers
            .scale(self.site_containers[&self.model.sites[id].name])
    }

    fn spatial_equality(
        &self,
        node: &Element,
        poses: &[Pose],
    ) -> Result<(EqualityKind, f64), String> {
        let is_weld = node.tag == "weld";
        let weld_attributes = if is_weld { "relpose torquescale" } else { "" };
        node.leaf(&format!(
            "name body1 body2 site1 site2 anchor active solref solimp {weld_attributes}"
        ))?;
        let torque_scale = node.number("torquescale", 1.)?;
        let mut weld = is_weld.then_some(Weld {
            rotation: UnitQuaternion::identity(),
            torque_scale,
            implicit_pose: false,
        });
        let (targets, width) = if let Some(first) = node.attr("body1") {
            if node.attr("site1").is_some() || node.attr("site2").is_some() {
                return Err("Equality requires body targets or site targets".into());
            }
            let body_id = |name: &str| {
                self.model
                    .bodies
                    .iter()
                    .position(|body| !name.is_empty() && body.name == name)
                    .ok_or_else(|| format!("Unknown equality body {name:?}"))
            };
            let ids = [
                body_id(first)?,
                body_id(node.attr("body2").unwrap_or("world"))?,
            ];
            if ids[0] == ids[1] {
                return Err("Equality cannot reference the same body twice".into());
            }
            if !is_weld {
                node.required("anchor")?;
            }
            let [first_scale, second_scale] = ids.map(|id| {
                self.containers
                    .scale(self.body_containers[&self.model.bodies[id].name])
            });
            let mut anchor = Vec3::from(node.array("anchor", [0.; 3])?);
            let anchors = if let Some(weld) = &mut weld {
                anchor = second_scale.point(anchor);
                weld.torque_scale *= first_scale.mean(second_scale).length;
                let [x, y, z, w, i, j, k] = node.array("relpose", [0.; 7])?;
                let quaternion = Quaternion::new(w, i, j, k);
                if quaternion.norm_squared() == 0. {
                    let relative = poses[ids[0]].inverse() * poses[ids[1]];
                    weld.implicit_pose = true;
                    weld.rotation = relative.rotation;
                    [relative.transform_point(&anchor.into()).coords, anchor]
                } else {
                    weld.rotation = UnitQuaternion::new_normalize(quaternion);
                    [first_scale.point(Vec3::new(x, y, z)), anchor]
                }
            } else {
                anchor = first_scale.point(anchor);
                let relative = poses[ids[1]].inverse() * poses[ids[0]];
                [anchor, relative.transform_point(&anchor.into()).coords]
            };
            let width = if is_weld {
                first_scale.mean(second_scale).length
            } else {
                first_scale.length
            };
            (EqualityTargets::Bodies { ids, anchors }, width)
        } else {
            if ["body2", "anchor", "relpose"]
                .into_iter()
                .any(|name| node.attr(name).is_some())
            {
                return Err("Site equality cannot specify body anchors or a relative pose".into());
            }
            let site_id = |name: &str| {
                self.model
                    .site_id(name)
                    .filter(|_| !name.is_empty())
                    .ok_or_else(|| format!("Unknown equality site {name:?}"))
            };
            let ids = [
                site_id(node.required("site1")?)?,
                site_id(node.required("site2")?)?,
            ];
            if ids[0] == ids[1] {
                return Err("Equality cannot reference the same site twice".into());
            }
            let width = self.site_scale(ids[0]).mean(self.site_scale(ids[1])).length;
            if let Some(weld) = &mut weld {
                weld.torque_scale *= width;
            }
            (EqualityTargets::Sites(ids), width)
        };
        Ok((EqualityKind::Spatial { targets, weld }, width))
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
            let general = if kind == SensorKind::Tactile {
                "name cutoff user nsample interval delay interp"
            } else {
                "name cutoff noise user nsample interval delay interp"
            };
            let attributes = match meta.target {
                Target::Single(_, attribute) => format!("{general} {attribute}"),
                Target::Pair((_, object), (_, reference)) => {
                    format!("{general} {object} {reference}")
                }
                Target::SiteOrCamera => format!("{general} site camera data"),
                Target::ContactFilter => format!(
                    "{general} geom1 geom2 body1 body2 subtree1 subtree2 site data reduce num"
                ),
                Target::InsideSite => format!("{general} objtype objname site enclosed"),
                Target::GeometryPair => format!("{general} geom1 geom2 body1 body2"),
                Target::Frame { reference: true } => {
                    format!("{general} objtype objname reftype refname")
                }
                Target::Frame { reference: false } => format!("{general} objtype objname"),
                Target::User => {
                    "name cutoff noise user objtype objname dim needstage datatype".into()
                }
            };
            let touch_grid = if kind == SensorKind::TouchGrid {
                node.check("name cutoff user objtype objname reftype refname plugin instance")?;
                if node.required("objtype")? != "site" {
                    return Err("Touch grid requires a site".into());
                }
                let name = self.plugin_instance(node, touch_grid::KIND)?;
                Some(touch_grid::TouchGrid::parse(
                    &name,
                    &self.model.plugins[&name],
                )?)
            } else {
                node.leaf(&attributes)?;
                None
            };
            let sampling = node.sampling()?;
            let object = |kind, name: &str| -> Result<Object, String> {
                use ObjectType::*;
                if kind != Unknown && name.is_empty() {
                    return Err(format!("Missing object name for <{}>", node.tag));
                }
                let id = match kind {
                    Unknown => Some(usize::MAX),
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
                    Mesh => Some(self.mesh_id(name)?),
                    Actuator => self.model.actuator_id(name),
                    _ => None,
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
            let contact_filter =
                |choices: &[(ObjectType, &str)]| -> Result<Option<Object>, String> {
                    let mut filters = choices
                        .iter()
                        .filter_map(|&(kind, key)| node.attr(key).map(|name| (kind, name)));
                    let filter = filters.next();
                    if filters.next().is_some() {
                        return Err("Specify at most one contact filter for each side".into());
                    }
                    filter.map(|(kind, name)| object(kind, name)).transpose()
                };
            let target = match meta.target {
                Target::Single(ObjectType::Unknown, _) | Target::User => Object::UNATTACHED,
                Target::Single(kind, attr) => object(kind, node.required(attr)?)?,
                Target::Pair((kind, attr), _) => object(kind, node.required(attr)?)?,
                Target::SiteOrCamera => match (node.attr("site"), node.attr("camera")) {
                    (Some(name), None) if !name.is_empty() => object(ObjectType::Site, name)?,
                    (None, Some(name)) if !name.is_empty() => object(ObjectType::Camera, name)?,
                    _ => return Err("Rangefinder requires exactly one of site and camera".into()),
                },
                Target::Frame { .. } | Target::InsideSite => frame("objtype", "objname")?,
                Target::GeometryPair => {
                    contact_filter(&[(ObjectType::Geom, "geom1"), (ObjectType::Body, "body1")])?
                        .ok_or("Distance sensor requires geom1 or body1")?
                }
                Target::ContactFilter => contact_filter(&[
                    (ObjectType::Geom, "geom1"),
                    (ObjectType::Body, "body1"),
                    (ObjectType::XBody, "subtree1"),
                    (ObjectType::Site, "site"),
                ])?
                .unwrap_or(Object::UNATTACHED),
            };
            let reference = if meta.target == Target::ContactFilter {
                contact_filter(&[
                    (ObjectType::Geom, "geom2"),
                    (ObjectType::Body, "body2"),
                    (ObjectType::XBody, "subtree2"),
                ])?
            } else if meta.target == Target::GeometryPair {
                Some(
                    contact_filter(&[(ObjectType::Geom, "geom2"), (ObjectType::Body, "body2")])?
                        .ok_or("Distance sensor requires geom2 or body2")?,
                )
            } else if meta.target == Target::InsideSite {
                Some(object(ObjectType::Site, node.required("site")?)?)
            } else if let Target::Pair(_, (kind, attr)) = meta.target {
                Some(object(kind, node.required(attr)?)?)
            } else if node.attr("reftype").is_some() || node.attr("refname").is_some() {
                Some(frame("reftype", "refname")?)
            } else {
                None
            };
            let name = node.name();
            if !name.is_empty() && !names.insert(name.clone()) {
                return Err(format!("Duplicate sensor {name:?}"));
            }
            let mut int_parameters = [0; 3];
            let mut output_scale = 1.;
            if kind == SensorKind::InsideSite {
                int_parameters[0] = i32::from(node.boolean("enclosed", false)?);
                if int_parameters[0] != 0 {
                    output_scale = self.sensor_length_scale(target, reference.unwrap());
                }
            } else if meta.target == Target::GeometryPair {
                output_scale = self.sensor_length_scale(target, reference.unwrap());
            } else if kind == SensorKind::Contact {
                let reduction = match node.attr("reduce").unwrap_or("none") {
                    "none" => 0,
                    "mindist" => 1,
                    "maxforce" => 2,
                    "netforce" => 3,
                    value => return Err(format!("Invalid contact reduction {value:?}")),
                };
                int_parameters = [
                    crate::sensor::ContactField::parse_mask(node.attr("data").unwrap_or_default())?,
                    reduction,
                    node.attr("num")
                        .unwrap_or("1")
                        .parse()
                        .map_err(|_| "Invalid contact slot count")?,
                ];
            } else if kind == SensorKind::Rangefinder {
                int_parameters[0] =
                    crate::sensor::RangeField::parse_mask(node.attr("data").unwrap_or_default())?;
                output_scale = if target.kind == ObjectType::Camera {
                    self.containers
                        .scale(self.camera_containers[target.id])
                        .length
                } else {
                    self.site_scale(target.id).length
                };
            } else if matches!(
                kind,
                SensorKind::Touch | SensorKind::Force | SensorKind::Torque
            ) {
                output_scale = self
                    .site_scale(target.id)
                    .force(if kind == SensorKind::Torque { 2 } else { 1 });
            }
            let (dimension, user_spec) = if let Some(grid) = &touch_grid {
                (grid.dimension(), None)
            } else if kind == SensorKind::User {
                let dimension = node
                    .required("dim")?
                    .parse::<i32>()
                    .ok()
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or("User sensor dimension must be a nonnegative integer")?;
                let stage = match node.attr("needstage").unwrap_or("acc") {
                    "none" => 0,
                    "pos" => 1,
                    "vel" => 2,
                    "acc" => 3,
                    value => return Err(format!("Invalid user sensor stage {value:?}")),
                };
                let datatype = match node.attr("datatype").unwrap_or("real") {
                    "real" => 0,
                    "positive" => 1,
                    "axis" => 2,
                    "quaternion" => 3,
                    value => return Err(format!("Invalid user sensor datatype {value:?}")),
                };
                (dimension, Some(UserSensorSpec { stage, datatype }))
            } else {
                let dimension = kind
                    .dimension(&self.model, target, int_parameters)
                    .ok_or_else(|| format!("Invalid sensor dimensions for <{}>", node.tag))?;
                (dimension, None)
            };
            let sensor = Sensor {
                touch_grid,
                name,
                kind,
                object: target,
                reference,
                address: self.model.sensor_values,
                dimension,
                cutoff: node.number("cutoff", 0.)? * output_scale,
                noise: node.number("noise", 0.)? * output_scale,
                sampling,
                int_parameters,
                user_spec,
            };
            sensor.validate(&self.model)?;
            self.model.sensor_values = self
                .model
                .sensor_values
                .checked_add(sensor.dimension)
                .filter(|&size| size <= i32::MAX as usize)
                .ok_or("Too many sensor measurements")?;
            self.model.sensors.push(sensor);
            self.authored_user.push(UserKind::Sensor, node)?;
        }
        Ok(())
    }

    fn resolve_user_sensor_targets(&mut self, section: &Element) -> Result<(), String> {
        for (index, node) in section
            .children
            .iter()
            .enumerate()
            .filter(|(_, node)| node.tag == "user")
        {
            let (tag, name) = match (node.attr("objtype"), node.attr("objname")) {
                (None, None) => continue,
                (Some(tag), Some(name)) => (tag, name),
                _ => return Err("User sensor requires objtype and objname together".into()),
            };
            let Some(kind) = ObjectType::from_tag(tag).filter(|kind| *kind != ObjectType::Unknown)
            else {
                continue;
            };
            let id = custom::object_index(&self.model, &self.model.custom, kind, name)
                .ok_or_else(|| format!("Unknown user sensor object {tag} {name:?}"))?;
            self.model.sensors[index].object = Object { kind, id };
        }
        Ok(())
    }

    fn sensor_length_scale(&self, first: Object, second: Object) -> f64 {
        let length = |object: Object| {
            let container = match object.kind {
                ObjectType::Site => self.site_containers.get(&self.model.sites[object.id].name),
                ObjectType::Geom => self.geom_containers.get(&self.model.geoms[object.id].name),
                ObjectType::Body | ObjectType::XBody => {
                    self.body_containers.get(&self.model.bodies[object.id].name)
                }
                _ => None,
            };
            container.map_or(1., |&id| self.containers.scale(id).length)
        };
        (length(first) * length(second)).sqrt()
    }

    fn validate(&self) -> Result<(), String> {
        let mut rigid_mass = vec![false; self.model.bodies.len()];
        for (id, body) in self.model.bodies.iter().enumerate().skip(1).rev() {
            rigid_mass[id] |= body.inertia.mass >= mass::MIN_INERTIA
                && body.inertia.tensor.symmetric_eigenvalues().min() >= mass::MIN_INERTIA;
            if body.parent != 0
                && self.model.joints[body.joints.clone()]
                    .iter()
                    .any(|joint| joint.kind == JointKind::Free)
            {
                return Err("A free joint must be on a top-level body".into());
            }
            if body.joints.is_empty() {
                rigid_mass[body.parent] |= rigid_mass[id];
            } else if !rigid_mass[id] {
                return Err(format!(
                    "Moving body {:?} needs positive mass and inertia",
                    body.name
                ));
            }
        }
        for geom in &self.model.geoms {
            if geom.shape == Shape::Plane && !self.model.bodies[geom.body].ancestors.is_empty() {
                return Err("Planes require bodies without joint degrees of freedom".into());
            }
        }
        for kind in [
            "body", "joint", "geom", "site", "camera", "light", "actuator",
        ] {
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
                "light" => self.model.lights.iter().map(|item| &item.name).collect(),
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
    key_blocks(key, attr, default, 1).map(|(values, _)| values)
}

fn key_plastic(key: &Element, default: &[f64]) -> Result<(Vec<f64>, usize), String> {
    let mut state = Vec::new();
    for word in key.attr("plastic").unwrap_or("").split_ascii_whitespace() {
        let value: f64 = word
            .parse()
            .map_err(|_| format!("Invalid keyframe plastic value {word:?}"))?;
        if value.is_infinite() {
            return Err(format!("Invalid keyframe plastic value {word:?}"));
        }
        state.push(value);
    }
    if state.is_empty() {
        Ok((default.to_vec(), 0))
    } else if state.len() == default.len() {
        Ok((state, default.len()))
    } else {
        Err(format!("<key> plastic requires {} values", default.len()))
    }
}

fn normalize_key_mocap(quaternions: &mut [f64]) {
    for quat in quaternions.chunks_exact_mut(4) {
        let norm_squared = quat.iter().map(|x| x * x).sum::<f64>();
        // Keyframe mocap and plastic rotations use the compiler's vector
        // normalization, which leaves near-zero and near-unit values intact.
        if norm_squared < 1e-14 {
            continue;
        }
        let norm = norm_squared.sqrt();
        if (norm - 1.).abs() > 1e-14 {
            quat.iter_mut().for_each(|x| *x /= norm);
        }
    }
}

fn key_blocks(
    key: &Element,
    attr: &str,
    default: &[f64],
    width: usize,
) -> Result<(Vec<f64>, usize), String> {
    let Some(value) = key.attr(attr) else {
        return Ok((default.to_vec(), 0));
    };
    let mut output = values(value)?;
    if output.len() > default.len() {
        return Err(format!(
            "<key> {attr} accepts at most {} values",
            default.len()
        ));
    }
    // An incomplete mocap position or quaternion uses the body's default pose component.
    output.truncate(output.len() / width * width);
    let supplied = output.len();
    output.extend_from_slice(&default[supplied..]);
    Ok((output, supplied))
}

fn write_free_pose(qpos: &mut [f64], pose: &Pose) {
    qpos[..3].copy_from_slice(pose.translation.vector.as_slice());
    let orientation = pose.rotation.quaternion();
    qpos[3..7].copy_from_slice(&[orientation.w, orientation.i, orientation.j, orientation.k]);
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
    euler_sequence: [u8; 3],
    frame: Frame,
    site: bool,
) -> Result<(Pose, [f64; 3]), String> {
    let mut size = read_size(node, defaults)?;
    if node.attr("fromto").is_none() {
        let pose = node.pose(angle, euler_sequence)?;
        frame.scale.size(&mut size, shape, pose.rotation, site)?;
        return Ok((frame.place(pose), size));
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
    let initial_axis = unit(first - second)?;
    frame.scale.size(
        &mut size,
        Shape::Cylinder,
        rotation_from_z(initial_axis),
        site,
    )?;
    let first = frame.scale.point(first);
    let second = frame.scale.point(second);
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
        frame.pose * Pose::from_parts(Translation3::from(first * 0.5 + second * 0.5), rotation),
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
    let mut mass = 0.;
    let mut center = [0.; 3];
    for part in parts {
        mass += part.mass;
        center[0] += part.mass * part.center.x;
        center[1] += part.mass * part.center.y;
        center[2] += part.mass * part.center.z;
    }
    if mass == 0. {
        return Inertia::default();
    }
    for coordinate in &mut center {
        *coordinate /= mass;
    }
    let center = Vec3::from(center);
    let mut total = [0.; 6];
    for part in parts {
        let local = if let Some(diagonal) = part.local_diagonal {
            let q = part.rotation.quaternion();
            let (w, x, y, z) = (q.w, q.i, q.j, q.k);
            let (q00, q01, q02, q03) = (w * w, w * x, w * y, w * z);
            let (q11, q12, q13) = (x * x, x * y, x * z);
            let (q22, q23, q33) = (y * y, y * z, z * z);
            let rotation = [
                q00 + q11 - q22 - q33,
                2. * (q12 - q03),
                2. * (q13 + q02),
                2. * (q12 + q03),
                q00 - q11 + q22 - q33,
                2. * (q23 - q01),
                2. * (q13 - q02),
                2. * (q23 + q01),
                q00 - q11 - q22 + q33,
            ];
            let tmp = [
                rotation[0] * diagonal.x,
                rotation[3] * diagonal.x,
                rotation[6] * diagonal.x,
                rotation[1] * diagonal.y,
                rotation[4] * diagonal.y,
                rotation[7] * diagonal.y,
                rotation[2] * diagonal.z,
                rotation[5] * diagonal.z,
                rotation[8] * diagonal.z,
            ];
            [
                rotation[0] * tmp[0] + rotation[1] * tmp[3] + rotation[2] * tmp[6],
                rotation[3] * tmp[1] + rotation[4] * tmp[4] + rotation[5] * tmp[7],
                rotation[6] * tmp[2] + rotation[7] * tmp[5] + rotation[8] * tmp[8],
                rotation[0] * tmp[1] + rotation[1] * tmp[4] + rotation[2] * tmp[7],
                rotation[0] * tmp[2] + rotation[1] * tmp[5] + rotation[2] * tmp[8],
                rotation[3] * tmp[2] + rotation[4] * tmp[5] + rotation[5] * tmp[8],
            ]
        } else {
            [
                part.tensor[(0, 0)],
                part.tensor[(1, 1)],
                part.tensor[(2, 2)],
                part.tensor[(0, 1)],
                part.tensor[(0, 2)],
                part.tensor[(1, 2)],
            ]
        };
        let delta = part.center - center;
        let correction = [
            part.mass * (delta.y * delta.y + delta.z * delta.z),
            part.mass * (delta.x * delta.x + delta.z * delta.z),
            part.mass * (delta.x * delta.x + delta.y * delta.y),
            -part.mass * delta.x * delta.y,
            -part.mass * delta.x * delta.z,
            -part.mass * delta.y * delta.z,
        ];
        for index in 0..6 {
            total[index] = total[index] + local[index] + correction[index];
        }
    }
    let tensor = Matrix3::new(
        total[0], total[3], total[4], total[3], total[1], total[5], total[4], total[5], total[2],
    );
    Inertia::from_tensor(mass, center, tensor)
}
