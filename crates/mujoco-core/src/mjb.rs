//! Decode the serial form emitted by MuJoCo 4.0.1's mj_saveModel.
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use nalgebra::{Matrix3, Quaternion, Translation3, Unit, UnitQuaternion};
use parry3d_f64::shape::SharedShape;

use crate::{
    Camera, HeightField, JointKind, Light, Mesh, MeshAttributes, Shape, Site,
    controllers::{Controller, PluginDefinition},
    mjb_layout::*,
    mjcf::{
        Actuator, Body, ContactExclude, ContactParameters, Contacts, DISABLE_CONTACT,
        DISABLE_FILTER_PARENT, ExplicitPair, Geom, Inertia, Integrator, Joint, Keyframe, Model,
        Pose, ScalarEquality, Softness, SpatialWrap, Tendon, TendonPath, Transmission, Vec3,
        body_signature, valid_dimension,
    },
    sensor::{DISABLE_SENSOR, Object, ObjectType, Sensor, SensorKind},
};

mod write;
pub(crate) use write::write;

const PLUGIN_TEXT: &str = "mujoco_world.plugins";

struct Image<'a> {
    sizes: BTreeMap<&'static str, usize>,
    arrays: BTreeMap<&'static str, &'a [u8]>,
    options: &'a [u8],
}

fn invalid(field: &str) -> String {
    format!("Invalid MuJoCo 4.0.1 MJB field {field}")
}

fn unsupported(field: &str) -> String {
    format!("The Rust engine does not support MJB {field}")
}

fn take<'a>(bytes: &mut &'a [u8], len: usize, field: &str) -> Result<&'a [u8], String> {
    let (head, tail) = bytes.split_at_checked(len).ok_or_else(|| invalid(field))?;
    *bytes = tail;
    Ok(head)
}

fn entry<const N: usize>(bytes: &[u8], index: usize, field: &str) -> Result<[u8; N], String> {
    let (offset, overflow) = index.overflowing_mul(N);
    if overflow {
        return Err(invalid(field));
    }
    bytes
        .get(offset..)
        .and_then(|slice| slice.first_chunk())
        .copied()
        .ok_or_else(|| invalid(field))
}

fn checked_range(start: i32, count: i32, len: usize, field: &str) -> Result<Range<usize>, String> {
    if count == 0 {
        return Ok(0..0);
    }
    let start = usize::try_from(start).map_err(|_| invalid(field))?;
    let count = usize::try_from(count).map_err(|_| invalid(field))?;
    let end = start
        .checked_add(count)
        .filter(|&end| end <= len)
        .ok_or_else(|| invalid(field))?;
    Ok(start..end)
}

impl<'a> Image<'a> {
    fn read(mut bytes: &'a [u8]) -> Result<Self, String> {
        for expected in [54321, 8, SIZES.len() as i32, 4_000_001, ARRAYS.len() as i32] {
            let value = i32::from_le_bytes(take(&mut bytes, 4, "header")?.try_into().unwrap());
            if value != expected {
                return Err(invalid("header"));
            }
        }
        let mut sizes = Vec::with_capacity(SIZES.len());
        for name in SIZES {
            let value = i64::from_le_bytes(take(&mut bytes, 8, name)?.try_into().unwrap());
            // File dimensions must fit the upstream signed integer indexing range.
            let size = if value == -1 && matches!(*name, "njmax" | "nconmax") {
                0
            } else {
                i32::try_from(value)
                    .ok()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| invalid(name))?
            };
            sizes.push(size);
        }
        let options = take(&mut bytes, RECORD_BYTES, "options")?;
        let mut arrays = BTreeMap::new();
        for &(name, width, rows, cols, col_size) in ARRAYS {
            let count = sizes[rows]
                .checked_mul(cols)
                .and_then(|size| size.checked_mul(col_size.map_or(1, |i| sizes[i])))
                .and_then(|size| size.checked_mul(width))
                .ok_or_else(|| invalid(name))?;
            arrays.insert(name, take(&mut bytes, count, name)?);
        }
        if !bytes.is_empty() {
            return Err(invalid("trailing bytes"));
        }
        Ok(Self {
            sizes: SIZES.iter().copied().zip(sizes).collect(),
            arrays,
            options,
        })
    }

    fn count(&self, field: &str) -> usize {
        self.sizes[field]
    }

    fn int(&self, field: &str, index: usize) -> Result<i32, String> {
        Ok(i32::from_le_bytes(entry(self.arrays[field], index, field)?))
    }

    fn flag(&self, field: &str, index: usize) -> Result<bool, String> {
        match entry(self.arrays[field], index, field)? {
            [0] => Ok(false),
            [1] => Ok(true),
            _ => Err(invalid(field)),
        }
    }

    fn double(&self, field: &str, index: usize) -> Result<f64, String> {
        let value = f64::from_le_bytes(entry(self.arrays[field], index, field)?);
        if !value.is_finite() {
            return Err(invalid(field));
        }
        Ok(value)
    }

    fn doubles<const N: usize>(&self, field: &str, row: usize) -> Result<[f64; N], String> {
        let mut values = [0.; N];
        for (i, value) in values.iter_mut().enumerate() {
            *value = self.double(field, row * N + i)?;
        }
        Ok(values)
    }

    fn floats<const N: usize>(&self, field: &str, row: usize) -> Result<[f32; N], String> {
        let mut values = [0.; N];
        for (i, value) in values.iter_mut().enumerate() {
            *value = f32::from_le_bytes(entry(self.arrays[field], row * N + i, field)?);
            if !value.is_finite() {
                return Err(invalid(field));
            }
        }
        Ok(values)
    }

    fn index(&self, field: &str, row: usize, size: usize) -> Result<usize, String> {
        let value = self.int(field, row)? as usize;
        if value >= size {
            return Err(invalid(field));
        }
        Ok(value)
    }

    fn text(&self, address: usize) -> Result<String, String> {
        let tail = self.arrays["names"]
            .get(address..)
            .ok_or_else(|| invalid("names"))?;
        let length = tail
            .iter()
            .position(|&value| value == 0)
            .ok_or_else(|| invalid("names"))?;
        Ok(String::from_utf8_lossy(&tail[..length]).into_owned())
    }

    fn name(&self, array: &str, index: usize) -> Result<String, String> {
        let address = self.int(array, index)?;
        if address == -1 {
            return Ok(String::new());
        }
        self.text(address as usize)
    }

    fn pose(&self, pos: &str, quat: &str, index: usize) -> Result<Pose, String> {
        let [w, x, y, z] = self.doubles(quat, index)?;
        let orientation = UnitQuaternion::try_new(Quaternion::new(w, x, y, z), 1e-15)
            .ok_or_else(|| invalid(quat))?;
        Ok(Pose::from_parts(
            Translation3::from(self.doubles(pos, index)?),
            orientation,
        ))
    }

    fn option_double(&self, offset: usize) -> f64 {
        f64::from_le_bytes(self.options[offset..offset + 8].try_into().unwrap())
    }

    fn option_int(&self, offset: usize) -> i32 {
        i32::from_le_bytes(self.options[offset..offset + 4].try_into().unwrap())
    }

    fn require_zero(&self, array: &str, row: usize) -> Result<(), String> {
        if self.double(array, row)? == 0. {
            Ok(())
        } else {
            Err(unsupported(array))
        }
    }

    fn custom_text(&self) -> Result<BTreeMap<String, String>, String> {
        let mut text = BTreeMap::new();
        let data = self.arrays["text_data"];
        for index in 0..self.count("ntext") {
            let name = self.name("name_textadr", index)?;
            let range = checked_range(
                self.int("text_adr", index)?,
                self.int("text_size", index)?,
                data.len(),
                "text_data",
            )?;
            let value = data[range]
                .strip_suffix(&[0])
                .filter(|data| !data.contains(&0))
                .ok_or_else(|| invalid("text_data"))?;
            let value = std::str::from_utf8(value).map_err(|_| invalid("text_data"))?;
            if name.is_empty() || text.insert(name, value.into()).is_some() {
                return Err(invalid("name_textadr"));
            }
        }
        Ok(text)
    }
}

pub(crate) fn read(bytes: &[u8]) -> Result<Model, String> {
    let image = Image::read(bytes)?;
    for i in 0..image.count("ntex") {
        if i64::from_le_bytes(entry(image.arrays["tex_adr"], i, "tex_adr")?) < 0 {
            return Err(unsupported(
                "texture references; embed assets before saving",
            ));
        }
    }
    for field in ["nflex", "na", "nmocap", "nplastic"] {
        if image.count(field) != 0 {
            return Err(unsupported(field));
        }
    }
    let integrator = match image.option_int(OPT_integrator) {
        0 => Integrator::Euler,
        1 => Integrator::RungeKutta,
        3 => Integrator::ImplicitFast,
        _ => return Err(unsupported("integrator")),
    };
    let jacobian = image.option_int(OPT_jacobian);
    let disable = image.option_int(OPT_disableflags);
    let nv = image.count("nv");
    if image.option_int(OPT_solver) != 2
        || image.option_int(OPT_cone) != 0
        || !(jacobian == 0 || jacobian == 2 && nv < 60)
        || disable & !(DISABLE_SENSOR | DISABLE_CONTACT | DISABLE_FILTER_PARENT) != 0
        || [OPT_enableflags, OPT_noslip_iterations, OPT_disableactuator]
            .into_iter()
            .any(|option| image.option_int(option) != 0)
        || [
            OPT_wind,
            OPT_wind + 8,
            OPT_wind + 16,
            OPT_density,
            OPT_viscosity,
        ]
        .into_iter()
        .any(|option| image.option_double(option) != 0.)
    {
        return Err(unsupported("simulation options"));
    }
    let timestep = image.option_double(OPT_timestep);
    let gravity = Vec3::from_fn(|i, _| image.option_double(OPT_gravity + 8 * i));
    let magnetic = Vec3::from_fn(|i, _| image.option_double(OPT_magnetic + 8 * i));
    let tolerance = image.option_double(OPT_tolerance);
    let iterations =
        u32::try_from(image.option_int(OPT_iterations)).map_err(|_| invalid("iterations"))?;
    if !timestep.is_finite()
        || timestep <= 0.
        || !tolerance.is_finite()
        || gravity.iter().any(|x| !x.is_finite())
        || magnetic.iter().any(|x| !x.is_finite())
    {
        return Err(invalid("simulation options"));
    }

    let qpos0 = (0..image.count("nq"))
        .map(|i| image.double("qpos0", i))
        .collect::<Result<Vec<_>, _>>()?;
    let joints = read_joints(&image, &qpos0)?;
    let tendons = read_tendons(&image, &joints)?;
    let scalar_equalities = (0..image.count("neq"))
        .map(|i| {
            let code = image.int("eq_type", i)?;
            let target = |id: i32| match code {
                2 if joints
                    .get(id as usize)
                    .is_some_and(|joint| joint.dofs().len() == 1) =>
                {
                    Ok(Transmission::Joint(id as usize))
                }
                3 if (id as usize) < tendons.len() => Ok(Transmission::Tendon(id as usize)),
                2 | 3 => Err(invalid("equality transmission")),
                _ => Err(unsupported("equality constraint type")),
            };
            let first = target(image.int("eq_obj1id", i)?)?;
            let second = match image.int("eq_obj2id", i)? {
                -1 => None,
                id => Some(target(id)?),
            };
            if second == Some(first) {
                return Err(invalid("equality transmission"));
            }
            let [a, b, c, d, e, ..] = image.doubles::<12>("eq_data", i)?;
            Ok(ScalarEquality {
                name: image.name("name_eqadr", i)?,
                first,
                second,
                polynomial: [a, b, c, d, e],
                active: image.flag("eq_active0", i)?,
                softness: Softness {
                    reference: image.doubles("eq_solref", i)?,
                    impedance: image.doubles("eq_solimp", i)?,
                    margin: 0.,
                },
            })
        })
        .collect::<Result<_, String>>()?;
    let bodies = read_bodies(&image, &joints)?;
    let (meshes, mesh_attributes) = read_meshes(&image)?;
    let heightfields = read_heightfields(&image)?;
    let geoms = read_geoms(&image, &meshes)?;
    let contacts = read_contacts(&image, &geoms)?;
    let custom_text = image.custom_text()?;
    let plugin_names = (0..image.count("nplugin"))
        .map(|i| image.name("name_pluginadr", i))
        .collect::<Result<Vec<_>, _>>()?;
    let plugins: BTreeMap<String, PluginDefinition> = if plugin_names.is_empty() {
        BTreeMap::new()
    } else {
        let text = custom_text
            .get(PLUGIN_TEXT)
            .ok_or_else(|| unsupported("plugins without mujoco_world.plugins custom text"))?;
        let plugins: BTreeMap<String, PluginDefinition> = serde_json::from_str(text)
            .map_err(|error| format!("Invalid {PLUGIN_TEXT}: {error}"))?;
        if plugins.len() != plugin_names.len()
            || plugin_names.iter().any(|name| !plugins.contains_key(name))
        {
            return Err(invalid("plugin names"));
        }
        plugins
    };
    let actuators = read_actuators(&image, &joints, tendons.len(), &plugin_names)?;
    let mut keyframes = Vec::new();
    for i in 0..image.count("nkey") {
        let values = |field, width| -> Result<Vec<f64>, String> {
            (0..width)
                .map(|j| image.double(field, i * width + j))
                .collect()
        };
        keyframes.push(Keyframe {
            name: image.name("name_keyadr", i)?,
            time: image.double("key_time", i)?,
            qpos: values("key_qpos", qpos0.len())?,
            qvel: values("key_qvel", nv)?,
            ctrl: values("key_ctrl", actuators.len())?,
        });
    }
    let sites = (0..image.count("nsite"))
        .map(|i| {
            Ok(Site {
                name: image.name("name_siteadr", i)?,
                body: image.index("site_bodyid", i, bodies.len())?,
                pose: image.pose("site_pos", "site_quat", i)?,
                size: image.doubles("site_size", i)?.into(),
                shape: read_shape(image.int("site_type", i)?, -1, 0, 0)?,
                rgba: image.floats("site_rgba", i)?,
                group: image.int("site_group", i)? as u32,
            })
        })
        .collect::<Result<_, String>>()?;
    let cameras = (0..image.count("ncam"))
        .map(|i| {
            if image.int("cam_mode", i)? != 0 {
                return Err(unsupported("camera mode"));
            }
            Ok(Camera {
                name: image.name("name_camadr", i)?,
                body: image.index("cam_bodyid", i, bodies.len())?,
                pose: image.pose("cam_pos", "cam_quat", i)?,
                fovy: image.double("cam_fovy", i)?,
                orthographic: image.int("cam_projection", i)? != 0,
            })
        })
        .collect::<Result<_, String>>()?;
    let mut lights = Vec::new();
    for i in 0..image.count("nlight") {
        if !image.flag("light_active", i)? {
            continue;
        }
        if image.int("light_mode", i)? != 0 {
            return Err(unsupported("light mode"));
        }
        lights.push(Light {
            body: image.index("light_bodyid", i, bodies.len())?,
            position: image.doubles("light_pos", i)?.into(),
            direction: image.doubles("light_dir", i)?.into(),
            directional: image.int("light_type", i)? == 1,
            ambient: image.floats("light_ambient", i)?,
            diffuse: image.floats("light_diffuse", i)?,
        });
    }
    let mut model = Model {
        name: image.text(0)?,
        timestep,
        geoms,
        meshes,
        mesh_attributes,
        heightfields,
        cameras,
        lights,
        bodies,
        joints,
        qpos0,
        nv,
        sites,
        actuators,
        tendons,
        controllers: vec![],
        plugins,
        custom_text,
        keyframes,
        scalar_equalities,
        contacts,
        sensors: vec![],
        sensor_values: image.count("nsensordata"),
        sensors_enabled: disable & DISABLE_SENSOR == 0,
        magnetic,
        gravity,
        iterations,
        tolerance,
        integrator,
    };
    model.sensors = read_sensors(&image, &model)?;
    model.controllers = Controller::compile(&model, model.plugins.clone())?;
    Ok(model)
}

fn read_sensors(image: &Image<'_>, model: &Model) -> Result<Vec<Sensor>, String> {
    let object = |kind, id| {
        let kind = Object::kind_from_code(kind).ok_or_else(|| invalid("sensor object type"))?;
        let id = match (kind, id) {
            (ObjectType::World, -1) => usize::MAX,
            (_, id) => usize::try_from(id).map_err(|_| invalid("sensor object id"))?,
        };
        Ok::<_, String>(Object { kind, id })
    };
    let mut address = 0;
    let mut sensors = Vec::with_capacity(image.count("nsensor"));
    let user_width = image.count("nuser_sensor");
    for i in 0..image.count("nsensor") {
        let code = image.int("sensor_type", i)?;
        let kind = SensorKind::from_code(code)
            .ok_or_else(|| unsupported(&format!("sensor type {code}")))?;
        let metadata = kind.metadata();
        if image.int("sensor_dim", i)? as usize != metadata.dimension
            || image.int("sensor_adr", i)? as usize != address
            || image.int("sensor_datatype", i)? != metadata.datatype
            || image.int("sensor_needstage", i)? != metadata.stage
        {
            return Err(invalid("sensor metadata"));
        }
        if image.int("sensor_plugin", i)? != -1
            || image.int("sensor_history", 2 * i)? != 0
            || image.int("sensor_history", 2 * i + 1)? != 0
            || image.int("sensor_historyadr", i)? != -1
            || image.double("sensor_delay", i)? != 0.
            || image.doubles::<2>("sensor_interval", i)? != [0.; 2]
        {
            return Err(unsupported("sensor plugin, history, delay or interval"));
        }
        let reference = match (
            image.int("sensor_reftype", i)?,
            image.int("sensor_refid", i)?,
        ) {
            (0, -1) => None,
            (kind, id) => Some(object(kind, id)?),
        };
        let sensor = Sensor {
            name: image.name("name_sensoradr", i)?,
            kind,
            object: object(
                image.int("sensor_objtype", i)?,
                image.int("sensor_objid", i)?,
            )?,
            reference,
            address,
            cutoff: image.double("sensor_cutoff", i)?,
            noise: image.double("sensor_noise", i)?,
            user: (0..user_width)
                .map(|column| image.double("sensor_user", i * user_width + column))
                .collect::<Result<_, _>>()?,
        };
        sensor.validate(model)?;
        address += metadata.dimension;
        sensors.push(sensor);
    }
    if address != model.sensor_values {
        return Err(invalid("nsensordata"));
    }
    Ok(sensors)
}

fn read_joints(image: &Image<'_>, qpos0: &[f64]) -> Result<Vec<Joint>, String> {
    let mut joints = Vec::with_capacity(image.count("njnt"));
    let (mut qpos, mut dof) = (0, 0);
    for i in 0..image.count("njnt") {
        let kind = match image.int("jnt_type", i)? {
            0 => JointKind::Free,
            1 => JointKind::Ball,
            2 => JointKind::Slide,
            3 => JointKind::Hinge,
            _ => return Err(invalid("jnt_type")),
        };
        let (nq, nv) = kind.widths();
        if qpos + nq > qpos0.len()
            || dof + nv > image.count("nv")
            || image.int("jnt_qposadr", i)? as usize != qpos
            || image.int("jnt_dofadr", i)? as usize != dof
        {
            return Err(invalid("joint addresses"));
        }
        if image.flag("jnt_actgravcomp", i)? {
            return Err(unsupported("joint actuator gravity compensation"));
        }
        let force_range = image
            .flag("jnt_actfrclimited", i)?
            .then(|| image.doubles::<2>("jnt_actfrcrange", i))
            .transpose()?;
        if force_range.is_some_and(|[lo, hi]| nv != 1 || lo >= hi) {
            return Err(invalid("joint actuator force range"));
        }
        let damping = image.double("dof_damping", dof)?;
        let armature = image.double("dof_armature", dof)?;
        let friction_loss = image.double("dof_frictionloss", dof)?;
        for v in dof..dof + nv {
            if image.double("dof_damping", v)? != damping
                || image.double("dof_armature", v)? != armature
                || image.double("dof_frictionloss", v)? != friction_loss
            {
                return Err(unsupported(
                    "nonuniform joint damping, armature, or friction loss",
                ));
            }
            for k in 0..2 {
                image.require_zero("dof_dampingpoly", 2 * v + k)?;
            }
        }
        for k in 0..2 {
            image.require_zero("jnt_stiffnesspoly", 2 * i + k)?;
        }
        let mut spring_reference = 0.;
        let reference = qpos0[qpos];
        if nv == 1 {
            spring_reference = image.double("qpos_spring", qpos)?;
        } else {
            for (offset, &coordinate) in qpos0[qpos..qpos + nq].iter().enumerate() {
                if image.double("qpos_spring", qpos + offset)? != coordinate {
                    return Err(unsupported("multi-DOF spring reference"));
                }
            }
        }
        let range = image
            .flag("jnt_limited", i)?
            .then(|| image.doubles("jnt_range", i))
            .transpose()?;
        joints.push(Joint {
            name: image.name("name_jntadr", i)?,
            kind,
            qpos,
            dof,
            pos: image.doubles("jnt_pos", i)?.into(),
            axis: Unit::try_new(Vec3::from(image.doubles("jnt_axis", i)?), 1e-15)
                .unwrap_or_else(Vec3::z_axis),
            range,
            force_range,
            reference,
            spring_reference,
            damping,
            friction_loss,
            stiffness: image.double("jnt_stiffness", i)?,
            armature,
            softness: Softness {
                reference: image.doubles("jnt_solref", i)?,
                impedance: image.doubles("jnt_solimp", i)?,
                margin: image.double("jnt_margin", i)?,
            },
        });
        qpos += nq;
        dof += nv;
    }
    if qpos != qpos0.len() || dof != image.count("nv") {
        return Err(invalid("joint dimensions"));
    }
    Ok(joints)
}

fn read_bodies(image: &Image<'_>, joints: &[Joint]) -> Result<Vec<Body>, String> {
    let count = image.count("nbody");
    if count == 0 {
        return Err(invalid("world body"));
    }
    let mut bodies = Vec::<Body>::with_capacity(count);
    let mut next_joint = 0;
    for i in 0..count {
        let parent = image.index("body_parentid", i, i.max(1))?;
        image.require_zero("body_gravcomp", i)?;
        let body_joints = checked_range(
            image.int("body_jntadr", i)?,
            image.int("body_jntnum", i)?,
            joints.len(),
            "body joints",
        )?;
        if !body_joints.is_empty() {
            if body_joints.start != next_joint || i == 0 {
                return Err(invalid("body joints"));
            }
            next_joint = body_joints.end;
            for id in body_joints.clone() {
                if image.int("jnt_bodyid", id)? as usize != i {
                    return Err(invalid("jnt_bodyid"));
                }
            }
            if body_joints
                .clone()
                .any(|id| matches!(joints[id].kind, JointKind::Free))
                && (parent != 0 || body_joints.len() != 1)
            {
                return Err(invalid("free joint body"));
            }
        }
        let pose = image.pose("body_pos", "body_quat", i)?;
        let inertial_pose = image.pose("body_ipos", "body_iquat", i)?;
        let rotation = inertial_pose.rotation.to_rotation_matrix();
        let mut ancestors = if i > 0 {
            bodies[parent].ancestors.clone()
        } else {
            vec![]
        };
        for joint in &joints[body_joints.clone()] {
            ancestors.extend(joint.dofs());
        }
        let weld = image.index("body_weldid", i, i + 1)?;
        bodies.push(Body {
            name: image.name("name_bodyadr", i)?,
            parent,
            pose,
            joints: body_joints,
            ancestors,
            weld,
            inertia: Inertia {
                mass: image.double("body_mass", i)?,
                center: inertial_pose.translation.vector,
                rotation: inertial_pose.rotation,
                tensor: rotation.matrix()
                    * Matrix3::from_diagonal(&image.doubles("body_inertia", i)?.into())
                    * rotation.matrix().transpose(),
            },
        });
    }
    if next_joint != joints.len() {
        return Err(invalid("body joints"));
    }
    Ok(bodies)
}

fn read_shape(kind: i32, data: i32, meshes: usize, heightfields: usize) -> Result<Shape, String> {
    match kind {
        0 => Ok(Shape::Plane),
        1 if (data as usize) < heightfields => Ok(Shape::HeightField(data as usize)),
        2 => Ok(Shape::Sphere),
        3 => Ok(Shape::Capsule),
        4 => Ok(Shape::Ellipsoid),
        5 => Ok(Shape::Cylinder),
        6 => Ok(Shape::Box),
        7 if (data as usize) < meshes => Ok(Shape::Mesh(data as usize)),
        _ => Err(unsupported(&format!("geometry type {kind}"))),
    }
}

fn read_heightfields(image: &Image<'_>) -> Result<Vec<HeightField>, String> {
    (0..image.count("nhfield"))
        .map(|i| {
            let size: [f64; 4] = image.doubles("hfield_size", i)?;
            let rows = image.int("hfield_nrow", i)? as usize;
            let cols = image.int("hfield_ncol", i)? as usize;
            let length = rows
                .checked_mul(cols)
                .filter(|_| rows >= 2 && cols >= 2 && size.iter().all(|&value| value > 0.))
                .ok_or_else(|| invalid("heightfield dimensions"))?;
            let address = image.int("hfield_adr", i)?;
            let length = i32::try_from(length).map_err(|_| invalid("heightfield dimensions"))?;
            let range = checked_range(address, length, image.count("nhfielddata"), "hfield_data")?;
            let mut elevations = Vec::with_capacity(range.len());
            for index in range {
                let [value] = image.floats("hfield_data", index)?;
                elevations.push(value);
            }
            Ok(HeightField {
                name: image.name("name_hfieldadr", i)?,
                rows,
                cols,
                size,
                elevations: elevations.into(),
            })
        })
        .collect()
}

fn read_meshes(image: &Image<'_>) -> Result<(Vec<Mesh>, Vec<MeshAttributes>), String> {
    (0..image.count("nmesh"))
        .map(|i| {
            let vertices = checked_range(
                image.int("mesh_vertadr", i)?,
                image.int("mesh_vertnum", i)?,
                image.count("nmeshvert"),
                "mesh vertices",
            )?
            .map(|i| {
                Ok(Vec3::from(
                    image.floats::<3>("mesh_vert", i)?.map(f64::from),
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
            let face_range = checked_range(
                image.int("mesh_faceadr", i)?,
                image.int("mesh_facenum", i)?,
                image.count("nmeshface"),
                "mesh faces",
            )?;
            let faces = face_range
                .clone()
                .map(|i| {
                    let mut face = [0; 3];
                    for (axis, vertex) in face.iter_mut().enumerate() {
                        *vertex = image.index("mesh_face", 3 * i + axis, vertices.len())? as u32;
                    }
                    Ok(face)
                })
                .collect::<Result<_, String>>()?;
            let normals = checked_range(
                image.int("mesh_normaladr", i)?,
                image.int("mesh_normalnum", i)?,
                image.count("nmeshnormal"),
                "mesh normals",
            )?
            .map(|i| image.floats("mesh_normal", i))
            .collect::<Result<Vec<_>, _>>()?;
            let texcoords = checked_range(
                image.int("mesh_texcoordadr", i)?,
                image.int("mesh_texcoordnum", i)?,
                image.count("nmeshtexcoord"),
                "mesh texture coordinates",
            )?
            .map(|i| image.floats("mesh_texcoord", i))
            .collect::<Result<Vec<_>, _>>()?;
            let corner_indices = |field, count| {
                face_range
                    .clone()
                    .map(|face| {
                        if count == 0 {
                            return Ok([-1; 3]);
                        }
                        let mut indices = [0; 3];
                        for (corner, index) in indices.iter_mut().enumerate() {
                            *index = image.int(field, 3 * face + corner)?;
                            if *index < -1 || (*index >= 0 && *index as usize >= count) {
                                return Err(invalid(field));
                            }
                        }
                        Ok(indices)
                    })
                    .collect::<Result<Vec<_>, String>>()
            };
            let face_normals = corner_indices("mesh_facenormal", normals.len())?;
            let face_texcoords = corner_indices("mesh_facetexcoord", texcoords.len())?;
            Ok((
                Mesh { vertices, faces },
                MeshAttributes {
                    normals,
                    texcoords,
                    face_normals,
                    face_texcoords,
                },
            ))
        })
        .collect::<Result<_, String>>()
}

fn read_geoms(image: &Image<'_>, meshes: &[Mesh]) -> Result<Vec<Geom>, String> {
    let mut hulls = BTreeMap::<usize, SharedShape>::new();
    let mut explicit_geoms = BTreeSet::new();
    for i in 0..image.count("npair") {
        explicit_geoms.insert(image.index("pair_geom1", i, image.count("ngeom"))?);
        explicit_geoms.insert(image.index("pair_geom2", i, image.count("ngeom"))?);
    }
    (0..image.count("ngeom"))
        .map(|i| {
            let body = image.index("geom_bodyid", i, image.count("nbody"))?;
            let shape = read_shape(
                image.int("geom_type", i)?,
                image.int("geom_dataid", i)?,
                meshes.len(),
                image.count("nhfield"),
            )?;
            let size = Vec3::from(image.doubles("geom_size", i)?);
            let condim = image.int("geom_condim", i)? as u32;
            if !valid_dimension(condim) {
                return Err(unsupported("contact dimensionality"));
            }
            image.require_zero("geom_adhesion", i)?;
            if image.doubles::<6>("geom_surfacevel", i)? != [0.; 6] {
                return Err(unsupported("geom surface velocity"));
            }
            let contype = image.int("geom_contype", i)? as u32;
            let conaffinity = image.int("geom_conaffinity", i)? as u32;
            if shape == Shape::Ellipsoid && size.min() <= 0. {
                return Err(invalid("ellipsoid dimensions"));
            }
            let collider = if matches!(shape, Shape::Ellipsoid | Shape::HeightField(_))
                || contype == 0 && conaffinity == 0 && !explicit_geoms.contains(&i)
            {
                None
            } else {
                Some(match shape {
                    Shape::Plane => SharedShape::halfspace(Vec3::z_axis()),
                    Shape::Sphere if size.x > 0. => SharedShape::ball(size.x),
                    Shape::Capsule if size.x > 0. && size.y >= 0. => {
                        SharedShape::capsule_z(size.y, size.x)
                    }
                    Shape::Cylinder if size.x > 0. && size.y > 0. => {
                        SharedShape::cylinder(size.y, size.x)
                    }
                    Shape::Box if size.min() > 0. => SharedShape::cuboid(size.x, size.y, size.z),
                    Shape::Mesh(id) => {
                        if let std::collections::btree_map::Entry::Vacant(entry) = hulls.entry(id) {
                            let points: Vec<_> = meshes[id]
                                .vertices
                                .iter()
                                .copied()
                                .map(Into::into)
                                .collect();
                            entry.insert(
                                SharedShape::convex_hull(&points)
                                    .ok_or_else(|| invalid("mesh hull"))?,
                            );
                        }
                        hulls[&id].clone()
                    }
                    _ => return Err(invalid("geom dimensions")),
                })
            };
            let material = image.int("geom_matid", i)?;
            let mut rgba = image.floats("geom_rgba", i)?;
            if material >= 0 && rgba == [0.5, 0.5, 0.5, 1.] {
                rgba = image.floats("mat_rgba", material as usize)?;
            }
            Ok(Geom {
                name: image.name("name_geomadr", i)?,
                body,
                pose: image.pose("geom_pos", "geom_quat", i)?,
                shape,
                size,
                rgba,
                group: image.int("geom_group", i)? as u32,
                contype,
                conaffinity,
                condim,
                priority: image.int("geom_priority", i)?,
                solmix: image.double("geom_solmix", i)?,
                gap: image.double("geom_gap", i)?,
                collider,
                friction: image.doubles("geom_friction", i)?,
                softness: Softness {
                    reference: image.doubles("geom_solref", i)?,
                    impedance: image.doubles("geom_solimp", i)?,
                    margin: image.double("geom_margin", i)?,
                },
            })
        })
        .collect()
}

fn read_contacts(image: &Image<'_>, geoms: &[Geom]) -> Result<Contacts, String> {
    let disable = image.option_int(OPT_disableflags);
    let impedance_ratio = image.option_double(OPT_impratio);
    if !impedance_ratio.is_finite() {
        return Err(invalid("impratio"));
    }
    let mut explicit = Vec::with_capacity(image.count("npair"));
    for i in 0..image.count("npair") {
        let geometries = [
            image.index("pair_geom1", i, geoms.len())?,
            image.index("pair_geom2", i, geoms.len())?,
        ];
        let [first, second] = geometries.map(|geom| geoms[geom].body);
        let dimension = image.int("pair_dim", i)? as u32;
        if !valid_dimension(dimension)
            || first > second
            || second > u16::MAX as usize
            || image.int("pair_signature", i)? as u32 != body_signature(first, second)
        {
            return Err(invalid("contact pair"));
        }
        image.require_zero("pair_adhesion", i)?;
        explicit.push(ExplicitPair {
            name: image.name("name_pairadr", i)?,
            geoms: geometries,
            friction_reference: image.doubles("pair_solreffriction", i)?,
            parameters: ContactParameters {
                dimension,
                softness: Softness {
                    reference: image.doubles("pair_solref", i)?,
                    impedance: image.doubles("pair_solimp", i)?,
                    margin: image.double("pair_margin", i)?,
                },
                friction: image.doubles("pair_friction", i)?,
                gap: image.double("pair_gap", i)?,
            },
        });
    }
    let mut excludes = Vec::with_capacity(image.count("nexclude"));
    for i in 0..image.count("nexclude") {
        let signature = image.int("exclude_signature", i)? as u32;
        let (first, second) = (signature >> 16, signature & 0xffff);
        if first > second || second as usize >= image.count("nbody") {
            return Err(invalid("exclude_signature"));
        }
        excludes.push(ContactExclude {
            name: image.name("name_excludeadr", i)?,
            signature,
        });
    }
    excludes.sort_by_key(|exclude| exclude.signature);
    Ok(Contacts {
        explicit,
        excludes,
        enabled: disable & DISABLE_CONTACT == 0,
        filter_parent: disable & DISABLE_FILTER_PARENT == 0,
        impedance_ratio,
    })
}

fn read_actuators(
    image: &Image<'_>,
    joints: &[Joint],
    tendons: usize,
    plugins: &[String],
) -> Result<Vec<Actuator>, String> {
    let count = image.count("nactuator");
    if count != image.count("nu") || count != image.count("nout") {
        return Err(unsupported("multi-input or multi-output actuators"));
    }
    (0..count)
        .map(|i| {
            if image.int("actuator_dyntype", i)? != 0
                || image.int("actuator_gaintype", i)? != 0
                || image.int("actuator_ctrladr", i)? as usize != i
                || image.int("actuator_outadr", i)? as usize != i
            {
                return Err(unsupported("actuator transmission or dynamics"));
            }
            let transmission = match image.int("actuator_trntype", i)? {
                0 => {
                    let joint = image.index("actuator_trnid", i * 2, joints.len())?;
                    if joints[joint].dofs().len() != 1 {
                        return Err(unsupported("multi-DOF joint actuators"));
                    }
                    Transmission::Joint(joint)
                }
                3 => Transmission::Tendon(image.index("actuator_trnid", i * 2, tendons)?),
                _ => return Err(unsupported("actuator transmission")),
            };
            let bias = image.int("actuator_biastype", i)?;
            let gain = image.double("actuator_gainprm", i * 10)?;
            let [_, position, velocity, ..] = image.doubles::<10>("actuator_biasprm", i)?;
            let motor = bias == 0 && gain == 1.;
            let position_servo =
                bias == 1 && position == -gain && image.double("actuator_biasprm", i * 10)? == 0.;
            let plugin = image.int("actuator_plugin", i)?;
            let instance = if plugin == -1 {
                None
            } else {
                Some(
                    plugins
                        .get(plugin as usize)
                        .ok_or_else(|| invalid("actuator_plugin"))?
                        .clone(),
                )
            };
            if instance.is_none() && !motor && !position_servo {
                return Err(unsupported("actuator gain or bias"));
            }
            let control_range = image
                .flag("actuator_ctrllimited", i)?
                .then(|| image.doubles::<2>("actuator_ctrlrange", i))
                .transpose()?;
            let force_range = image
                .flag("actuator_forcelimited", i)?
                .then(|| image.doubles::<2>("actuator_forcerange", i))
                .transpose()?;
            if [control_range, force_range]
                .into_iter()
                .flatten()
                .any(|[lo, hi]| lo > hi)
            {
                return Err(invalid("actuator range"));
            }
            Ok(Actuator {
                name: image.name("name_actuatoradr", i)?,
                transmission,
                gear: image.double("actuator_gear", i * 6)?,
                control_range,
                force_range,
                kp: gain,
                kv: -velocity,
                motor,
                instance,
            })
        })
        .collect()
}

fn read_tendons(image: &Image<'_>, joints: &[Joint]) -> Result<Vec<Tendon>, String> {
    let mut offset = 0;
    let mut tendons = Vec::with_capacity(image.count("ntendon"));
    let user_width = image.count("nuser_tendon");
    for i in 0..image.count("ntendon") {
        let length = image.int("tendon_num", i)? as usize;
        if image.int("tendon_adr", i)? as usize != offset
            || length == 0
            || length > image.count("nwrap").saturating_sub(offset)
        {
            return Err(invalid("tendon wraps"));
        }
        let rows = offset..offset + length;
        let path = match image.int("tendon_type", i)? {
            0 => {
                let mut terms = Vec::with_capacity(length);
                let mut seen = BTreeSet::new();
                for row in rows {
                    let id = image.index("wrap_objid", row, joints.len())?;
                    if image.int("wrap_type", row)? != 1
                        || joints[id].dofs().len() != 1
                        || !seen.insert(id)
                    {
                        return Err(invalid("fixed tendon joint"));
                    }
                    terms.push((id, image.double("wrap_prm", row)?));
                }
                TendonPath::Fixed(terms)
            }
            1 => TendonPath::Spatial(
                rows.map(|row| read_spatial_wrap(image, row))
                    .collect::<Result<_, _>>()?,
            ),
            _ => return Err(unsupported("tendon type")),
        };
        offset += length;
        image.require_zero("tendon_springyield", i)?;
        let range = |field, enabled| -> Result<Option<[f64; 2]>, String> {
            let values: [f64; 2] = image.doubles(field, i)?;
            if values[0] > values[1] && image.flag(enabled, i)? {
                return Err(invalid(field));
            }
            Ok(image.flag(enabled, i)?.then_some(values))
        };
        let spring_range: [f64; 2] = image.doubles("tendon_lengthspring", i)?;
        if spring_range[0] > spring_range[1] {
            return Err(invalid("tendon_lengthspring"));
        }
        let [k1, k2] = image.doubles("tendon_stiffnesspoly", i)?;
        let [b1, b2] = image.doubles("tendon_dampingpoly", i)?;
        let armature = image.double("tendon_armature", i)?;
        if armature < 0. {
            return Err(invalid("tendon_armature"));
        }
        path.validate(armature)?;
        tendons.push(Tendon {
            name: image.name("name_tendonadr", i)?,
            path,
            range: range("tendon_range", "tendon_limited")?,
            force_range: range("tendon_actfrcrange", "tendon_actfrclimited")?,
            stiffness: [image.double("tendon_stiffness", i)?, k1, k2],
            damping: [image.double("tendon_damping", i)?, b1, b2],
            armature,
            friction_loss: image.double("tendon_frictionloss", i)?,
            spring_range: Some(spring_range),
            limit: Softness {
                reference: image.doubles("tendon_solref_lim", i)?,
                impedance: image.doubles("tendon_solimp_lim", i)?,
                margin: image.double("tendon_margin", i)?,
            },
            friction: Softness {
                reference: image.doubles("tendon_solref_fri", i)?,
                impedance: image.doubles("tendon_solimp_fri", i)?,
                margin: 0.,
            },
            width: image.double("tendon_width", i)?,
            group: image.int("tendon_group", i)? as u32,
            rgba: image.floats("tendon_rgba", i)?,
            user: (0..user_width)
                .map(|column| image.double("tendon_user", i * user_width + column))
                .collect::<Result<_, _>>()?,
        });
    }
    if offset != image.count("nwrap") {
        return Err(invalid("nwrap"));
    }
    Ok(tendons)
}

fn read_spatial_wrap(image: &Image<'_>, row: usize) -> Result<SpatialWrap, String> {
    let parameter = image.double("wrap_prm", row)?;
    match image.int("wrap_type", row)? {
        2 => Ok(SpatialWrap::Pulley(parameter)),
        3 => Ok(SpatialWrap::Site(image.index(
            "wrap_objid",
            row,
            image.count("nsite"),
        )?)),
        code @ (4 | 5) => {
            let id = image.index("wrap_objid", row, image.count("ngeom"))?;
            let expected = if code == 4 { 2 } else { 5 };
            if image.int("geom_type", id)? != expected {
                return Err(invalid("wrapping geom type"));
            }
            let side = if parameter == -1. {
                None
            } else if parameter >= 0.
                && parameter.fract() == 0.
                && parameter < image.count("nsite") as f64
            {
                Some(parameter as usize)
            } else {
                return Err(invalid("tendon sidesite"));
            };
            Ok(SpatialWrap::Geom { id, side })
        }
        _ => Err(invalid("spatial tendon wrap")),
    }
}
