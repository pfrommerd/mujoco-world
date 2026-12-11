//! Decode the serial form emitted by MuJoCo 4.0.1's mj_saveModel.
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use nalgebra::{Matrix3, Quaternion, Translation3, Unit, UnitQuaternion};
use parry3d_f64::shape::SharedShape;

use crate::{
    Camera, HeightField, JointKind, Light, LightKind, Material, Mesh, MeshAttributes, Shape, Site,
    Texture, TextureColorSpace, TextureKind,
    controllers::{Controller, PluginDefinition},
    mjb_bundle::{File, PLUGIN_TEXT, entry, invalid},
    mjb_layout::*,
    mjcf::view::{CameraPlacement, LightPlacement, Placement, ViewMode},
    mjcf::{
        Activation, ActivationKind, Actuator, ActuatorTransmission, BiasKind, Body, ContactExclude,
        ContactOverride, ContactParameters, Contacts, DISABLE_ACTUATION, DISABLE_AUTORESET,
        DISABLE_CLAMP_CONTROL, DISABLE_CONSTRAINT, DISABLE_CONTACT, DISABLE_DAMPER,
        DISABLE_EQUALITY, DISABLE_EULER_DAMPING, DISABLE_FILTER_PARENT, DISABLE_FRICTION_LOSS,
        DISABLE_ISLAND, DISABLE_LIMIT, DISABLE_MIDPHASE, DISABLE_MULTICCD, DISABLE_REFSAFE,
        DISABLE_SPRING, DISABLE_WARMSTART, DofParameters, ENABLE_DIAGEXACT, ENABLE_ENERGY,
        ENABLE_FWDINV, ENABLE_INVDISCRETE, ENABLE_IPC, ENABLE_OVERRIDE, ENABLE_SLEEP,
        ENABLE_SPECULATIVE, Equality, EqualityKind, EqualityTargets, ExplicitPair, FluidOptions,
        GainKind, Geom, GeomFluid, Inertia, Integrator, JacobianMode, Joint, Keyframe, MeshFrame,
        MeshRayNode, MeshRayNodeKind,
        Model, Pose, SameFrame, SleepPolicy, Softness, Solver, SpatialWrap, Tendon, TendonPath,
        Transmission, Vec3, Weld, body_signature, mesh_bounds, valid_dimension,
    },
    sampling::Sampling,
    scene::is_ktx_file,
    sensor::{DISABLE_SENSOR, Object, ObjectType, Sensor, SensorKind, UserSensorSpec},
    user_data::{ObjectUserData, UserKind, UserRows},
};

mod flex;
pub(crate) mod flex_order;
mod skin;
pub(crate) use flex::{CutCells, FlexGrid, GridElement};
pub(crate) use flex::{
    EdgeFlex, FlexBvhNode, FlexEdge, FlexElasticity, FlexStretch, FlexTopology, RodBend, RodBendKind, RodChain,
    RodReference, ShellBend, StretchElement,
};
mod write;
pub(crate) use write::{compile_body_bvhs, geom_aabb, write};

const DISABLE_GRAVITY: i32 = 1 << 7;

type Image<'a> = File<'a>;

fn unsupported(field: &str) -> String {
    format!("The Rust engine does not support MJB {field}")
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

impl Image<'_> {
    fn flag(&self, field: &str, index: usize) -> Result<bool, String> {
        match entry(self.arrays[field], index, field)? {
            [0] => Ok(false),
            [1] => Ok(true),
            _ => Err(invalid(field)),
        }
    }

    fn double(&self, field: &str, index: usize) -> Result<f64, String> {
        let value = self.raw_double(field, index)?;
        if !value.is_finite() {
            return Err(invalid(field));
        }
        Ok(value)
    }

    fn raw_double(&self, field: &str, index: usize) -> Result<f64, String> {
        Ok(f64::from_le_bytes(entry(self.arrays[field], index, field)?))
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

    fn optional_index(
        &self,
        field: &str,
        row: usize,
        size: usize,
    ) -> Result<Option<usize>, String> {
        match self.int(field, row)? {
            -1 => Ok(None),
            value if (value as usize) < size => Ok(Some(value as usize)),
            _ => Err(invalid(field)),
        }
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
        let rotation = Quaternion::new(w, x, y, z);
        // Compiled quaternions already have unit length to floating-point
        // precision. Preserve their components for frame-sensitive queries.
        let orientation = if (rotation.norm_squared() - 1.).abs() <= 1e-12 {
            UnitQuaternion::new_unchecked(rotation)
        } else {
            UnitQuaternion::try_new(rotation, 1e-15).ok_or_else(|| invalid(quat))?
        };
        Ok(Pose::from_parts(
            Translation3::from(self.doubles(pos, index)?),
            orientation,
        ))
    }

    fn same_frame(&self, field: &str, index: usize) -> Result<SameFrame, String> {
        let [value] = entry(self.arrays[field], index, field)?;
        SameFrame::from_code(value).ok_or_else(|| invalid(field))
    }

    fn option_double(&self, offset: usize) -> f64 {
        f64::from_le_bytes(self.options[offset..offset + 8].try_into().unwrap())
    }

    fn option_int(&self, offset: usize) -> i32 {
        i32::from_le_bytes(self.options[offset..offset + 4].try_into().unwrap())
    }
}

mod custom;

pub(crate) fn read(bytes: &[u8]) -> Result<Model, String> {
    let image = Image::read(bytes)?;
    let integrator = match image.option_int(OPT_integrator) {
        0 => Integrator::Euler,
        1 => Integrator::RungeKutta,
        2 => Integrator::Implicit,
        3 => Integrator::ImplicitFast,
        4 => Integrator::Discrete,
        _ => return Err(unsupported("integrator")),
    };
    let jacobian_mode = match image.option_int(OPT_jacobian) {
        0 => JacobianMode::Dense,
        1 => JacobianMode::Sparse,
        2 => JacobianMode::Auto,
        _ => return Err(invalid("opt.jacobian")),
    };
    let disable = image.option_int(OPT_disableflags);
    let nv = image.count("nv");
    let solver = match image.option_int(OPT_solver) {
        0 => Solver::ProjectedGaussSeidel,
        1 => Solver::ConjugateGradient,
        2 => Solver::Newton,
        _ => return Err(unsupported("solver")),
    };
    if !matches!(image.option_int(OPT_cone), 0 | 1)
        || disable
            & !(DISABLE_SENSOR
                | DISABLE_CONTACT
                | DISABLE_CONSTRAINT
                | DISABLE_EQUALITY
                | DISABLE_FILTER_PARENT
                | DISABLE_FRICTION_LOSS
                | DISABLE_LIMIT
                | DISABLE_WARMSTART
                | DISABLE_ISLAND
                | DISABLE_SPRING
                | DISABLE_DAMPER
                | DISABLE_EULER_DAMPING
                | DISABLE_AUTORESET
                | DISABLE_MIDPHASE
                | DISABLE_MULTICCD
                | crate::mjcf::DISABLE_NATIVECCD
                | DISABLE_ACTUATION
                | DISABLE_CLAMP_CONTROL
                | DISABLE_REFSAFE
                | DISABLE_GRAVITY)
            != 0
        || image.option_int(OPT_enableflags)
            & !(ENABLE_OVERRIDE
                | ENABLE_DIAGEXACT
                | ENABLE_ENERGY
                | ENABLE_FWDINV
                | ENABLE_INVDISCRETE
                | ENABLE_IPC
                | ENABLE_SLEEP
                | ENABLE_SPECULATIVE)
            != 0
    {
        return Err(unsupported("simulation options"));
    }
    let timestep = image.option_double(OPT_timestep);
    let gravity = Vec3::from_fn(|i, _| image.option_double(OPT_gravity + 8 * i));
    let magnetic = Vec3::from_fn(|i, _| image.option_double(OPT_magnetic + 8 * i));
    let fluid = FluidOptions {
        wind: Vec3::from_fn(|i, _| image.option_double(OPT_wind + 8 * i)),
        density: image.option_double(OPT_density),
        viscosity: image.option_double(OPT_viscosity),
    };
    if !fluid.wind.iter().all(|value| value.is_finite())
        || !fluid.density.is_finite()
        || !fluid.viscosity.is_finite()
    {
        return Err(invalid("fluid options"));
    }
    let tolerance = image.option_double(OPT_tolerance);
    let ls_tolerance = image.option_double(OPT_ls_tolerance);
    let noslip_tolerance = image.option_double(OPT_noslip_tolerance);
    let ccd_tolerance = image.option_double(OPT_ccd_tolerance);
    let sleep_tolerance = image.option_double(OPT_sleep_tolerance);
    let ccd_iterations = u32::try_from(image.option_int(OPT_ccd_iterations))
        .map_err(|_| invalid("ccd_iterations"))?;
    let noslip_iterations = u32::try_from(image.option_int(OPT_noslip_iterations))
        .map_err(|_| invalid("noslip_iterations"))?;
    let ls_iterations =
        u32::try_from(image.option_int(OPT_ls_iterations)).map_err(|_| invalid("ls_iterations"))?;
    let iterations =
        u32::try_from(image.option_int(OPT_iterations)).map_err(|_| invalid("iterations"))?;
    if !timestep.is_finite()
        || timestep <= 0.
        || !tolerance.is_finite()
        || !ls_tolerance.is_finite()
        || !noslip_tolerance.is_finite()
        || !ccd_tolerance.is_finite()
        || !sleep_tolerance.is_finite()
        || gravity.iter().any(|x| !x.is_finite())
        || magnetic.iter().any(|x| !x.is_finite())
    {
        return Err(invalid("simulation options"));
    }

    let qpos0 = (0..image.count("nq"))
        .map(|i| image.double("qpos0", i))
        .collect::<Result<Vec<_>, _>>()?;
    let qpos_spring = (0..image.count("nq"))
        .map(|i| image.double("qpos_spring", i))
        .collect::<Result<Vec<_>, _>>()?;
    let mut nplastic = 0;
    let joints = read_joints(&image, &qpos0, &mut nplastic)?;
    let dofs = (0..image.count("nv"))
        .map(|dof| {
            let [quadratic, cubic] = image.doubles("dof_dampingpoly", dof)?;
            Ok(DofParameters {
                damping: [image.double("dof_damping", dof)?, quadratic, cubic],
                friction_loss: image.double("dof_frictionloss", dof)?,
                friction: Softness {
                    reference: image.doubles("dof_solref", dof)?,
                    impedance: image.doubles("dof_solimp", dof)?,
                    margin: 0.,
                },
                armature: image.double("dof_armature", dof)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let tendons = read_tendons(&image, &joints, &mut nplastic)?;
    let bodies = read_bodies(&image, &joints)?;
    let (meshes, mesh_attributes) = read_meshes(&image)?;
    let mesh_frames = meshes
        .iter()
        .enumerate()
        .map(|(id, mesh)| {
            let (min, max) = mesh_bounds(mesh);
            Ok(MeshFrame {
                name: image.name("name_meshadr", id)?,
                pose: image.pose("mesh_pos", "mesh_quat", id)?,
                scale: image.doubles("mesh_scale", id)?.into(),
                min,
                max,
                octree: read_mesh_octree(&image, id)?.into(),
                ray_bvh: read_mesh_bvh(&image, id, mesh.faces.len())?,
                tangents: crate::mjcf::mesh_tangents(mesh, &mesh_attributes[id]),
                polygons: read_mesh_polygons(&image, id, mesh.vertices.len())?,
                support: read_mesh_support(&image, id, mesh.vertices.len())?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let heightfields = read_heightfields(&image)?;
    let (textures, materials) = read_appearance(&image)?;
    let flexes = flex::read(
        &image,
        &materials,
        bodies.len(),
        joints.len(),
        &mut nplastic,
    )?;
    let equalities = read_equalities(&image, &joints, tendons.len(), &flexes)?;
    if nplastic != image.count("nplastic") {
        return Err(invalid("nplastic"));
    }
    let custom = custom::read(&image)?;
    let mut plugin_names = (0..image.count("nplugin"))
        .map(|i| image.name("name_pluginadr", i))
        .collect::<Result<Vec<_>, _>>()?;
    let mut anonymous = 0;
    for name in &mut plugin_names {
        if name.is_empty() {
            *name = crate::builtin_plugins::instance_key(name, &mut anonymous);
        }
    }
    let plugins: indexmap::IndexMap<String, PluginDefinition> = if plugin_names.is_empty() {
        indexmap::IndexMap::new()
    } else if !custom.text.iter().any(|(name, _)| name == PLUGIN_TEXT) {
        // Bare official 4.0.1 wheel MJBs use the distribution's plugin
        // slots and NUL-terminated attributes in registration order.
        let mut plugins = indexmap::IndexMap::new();
        let mut cursor = 0;
        let attributes = image.arrays["plugin_attr"];
        for (i, name) in plugin_names.iter().enumerate() {
            let slot = image.int("plugin", i)?;
            let (kind, keys) = crate::builtin_plugins::layout_at_slot(slot)
                .ok_or_else(|| unsupported("unknown plugin slot without plugin metadata"))?;
            if image.int("plugin_attradr", i)? as usize != cursor {
                return Err(invalid("plugin_attradr"));
            }
            let mut config = BTreeMap::new();
            for &key in keys {
                let value = std::ffi::CStr::from_bytes_until_nul(&attributes[cursor..])
                    .map_err(|_| invalid("plugin_attr"))?;
                cursor += value.to_bytes_with_nul().len();
                if !value.is_empty() {
                    config.insert(
                        key.into(),
                        value
                            .to_str()
                            .map_err(|_| invalid("plugin_attr"))?
                            .to_owned(),
                    );
                }
            }
            if plugins
                .insert(
                    name.clone(),
                    PluginDefinition {
                        kind: kind.into(),
                        config,
                    },
                )
                .is_some()
            {
                return Err(invalid("plugin names"));
            }
        }
        if cursor != attributes.len() {
            return Err(invalid("plugin_attr"));
        }
        plugins
    } else {
        let text = custom
            .text
            .iter()
            .find(|(name, _)| name == PLUGIN_TEXT)
            .map(|(_, text)| text)
            .ok_or_else(|| unsupported("plugins without mujoco_world.plugins custom text"))?;
        let mut plugins: indexmap::IndexMap<String, PluginDefinition> = serde_json::from_str(text)
            .map_err(|error| format!("Invalid {PLUGIN_TEXT}: {error}"))?;
        for plugin in plugins.values() {
            crate::builtin_plugins::check(&plugin.kind)?;
        }
        if plugins.len() != plugin_names.len()
            || plugin_names.iter().any(|name| !plugins.contains_key(name))
        {
            return Err(invalid("plugin names"));
        }
        // The compiled table determines IDs even when JSON metadata is reordered.
        plugin_names
            .iter()
            .map(|name| {
                plugins
                    .swap_remove_entry(name)
                    .ok_or_else(|| invalid("plugin names"))
            })
            .collect::<Result<_, _>>()?
    };
    let mut state_address = 0;
    for (id, plugin) in plugins.values().enumerate() {
        if image.int("plugin_stateadr", id)? as usize != state_address {
            return Err(invalid("plugin_stateadr"));
        }
        let count = crate::builtin_plugins::state_count(&plugin.kind, &plugin.config);
        if image.int("plugin_statenum", id)? as usize != count {
            return Err(invalid("plugin_statenum"));
        }
        state_address += count;
    }
    if state_address != image.count("npluginstate") {
        return Err(invalid("npluginstate"));
    }
    let geoms = read_geoms(&image, &meshes, &mesh_frames, &plugin_names, &plugins)?;
    let contacts = read_contacts(&image, &geoms)?;
    let (actuators, actuator_history_size) = read_actuators(
        &image,
        &joints,
        tendons.len(),
        image.count("nsite"),
        &plugin_names,
        &plugins,
    )?;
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
            act: values("key_act", image.count("na"))?,
            ctrl: values("key_ctrl", image.count("nu"))?,
            mocap_pos: values("key_mpos", 3 * image.count("nmocap"))?,
            mocap_quat: values("key_mquat", 4 * image.count("nmocap"))?,
            plastic: values("key_plastic", nplastic)?,
        });
    }
    let sites = (0..image.count("nsite"))
        .map(|i| {
            Ok(Site {
                name: image.name("name_siteadr", i)?,
                body: image.index("site_bodyid", i, bodies.len())?,
                pose: image.pose("site_pos", "site_quat", i)?,
                size: image.doubles("site_size", i)?.into(),
                shape: read_shape(
                    image.int("site_type", i)?,
                    image.int("site_dataid", i)?,
                    meshes.len(),
                    0,
                )?,
                rgba: image.floats("site_rgba", i)?,
                material: image.optional_index("site_matid", i, materials.len())?,
                group: image.int("site_group", i)? as u32,
            })
        })
        .collect::<Result<_, String>>()?;
    let cameras = (0..image.count("ncam"))
        .map(|i| {
            Ok(Camera {
                name: image.name("name_camadr", i)?,
                body: image.index("cam_bodyid", i, bodies.len())?,
                pose: image.pose("cam_pos", "cam_quat", i)?,
                fovy: image.double("cam_fovy", i)?,
                orthographic: image.int("cam_projection", i)? != 0,
                ipd: image.double("cam_ipd", i)?,
                resolution: [
                    image.int("cam_resolution", 2 * i)?,
                    image.int("cam_resolution", 2 * i + 1)?,
                ],
                output: image.int("cam_output", i)?,
                intrinsics: {
                    let [fx, fy, cx, cy] = image.floats("cam_intrinsic", i)?;
                    crate::CameraIntrinsics {
                        sensor_size: image.floats("cam_sensorsize", i)?,
                        focal_length: [fx, fy],
                        principal_point: [cx, cy],
                    }
                },
            })
        })
        .collect::<Result<_, String>>()?;
    let camera_placements = (0..image.count("ncam"))
        .map(|i| {
            let mode = ViewMode::from_code(image.int("cam_mode", i)?)
                .ok_or_else(|| invalid("camera mode"))?;
            let rotation0 = if matches!(mode, ViewMode::Track | ViewMode::TrackCom) {
                let matrix = Matrix3::from_row_slice(&image.doubles::<9>("cam_mat0", i)?);
                if (matrix.determinant() - 1.).abs() > 1e-6 {
                    return Err(invalid("camera reference rotation"));
                }
                UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(
                    matrix,
                ))
            } else {
                UnitQuaternion::identity()
            };
            Ok(CameraPlacement {
                placement: Placement {
                    mode,
                    target: image.optional_index("cam_targetbodyid", i, bodies.len())?,
                    offset: image.doubles("cam_pos0", i)?.into(),
                    offset_com: image.doubles("cam_poscom0", i)?.into(),
                },
                rotation0,
            })
        })
        .collect::<Result<_, String>>()?;
    let mut lights = Vec::new();
    let mut light_placements = Vec::new();
    for i in 0..image.count("nlight") {
        let mode = ViewMode::from_code(image.int("light_mode", i)?)
            .ok_or_else(|| invalid("light mode"))?;
        let kind = LightKind::from_code(image.int("light_type", i)?)
            .ok_or_else(|| invalid("light type"))?;
        let scalar = |field| image.floats::<1>(field, i).map(|[value]| value);
        lights.push(Light {
            name: image.name("name_lightadr", i)?,
            body: image.index("light_bodyid", i, bodies.len())?,
            position: image.doubles("light_pos", i)?.into(),
            direction: image.doubles("light_dir", i)?.into(),
            directional: kind == LightKind::Directional,
            kind,
            texture: image.optional_index("light_texid", i, image.count("ntex"))?,
            cast_shadow: image.flag("light_castshadow", i)?,
            ambient: image.floats("light_ambient", i)?,
            diffuse: image.floats("light_diffuse", i)?,
            specular: image.floats("light_specular", i)?,
            attenuation: image.floats("light_attenuation", i)?,
            cutoff: scalar("light_cutoff")?,
            softness: scalar("light_softness")?,
            exponent: scalar("light_exponent")?,
            intensity: scalar("light_intensity")?,
            range: scalar("light_range")?,
            bulb_radius: scalar("light_bulbradius")?,
        });
        light_placements.push(LightPlacement {
            active: image.flag("light_active", i)?,
            placement: Placement {
                mode,
                target: image.optional_index("light_targetbodyid", i, bodies.len())?,
                offset: image.doubles("light_pos0", i)?.into(),
                offset_com: image.doubles("light_poscom0", i)?.into(),
            },
            direction0: image.doubles("light_dir0", i)?.into(),
        });
    }
    let mut model = Model {
        name: image.text(0)?,
        timestep,
        imported_geom_bounds: Some(
            (0..geoms.len())
                .map(|id| {
                    Ok((image.doubles("geom_aabb", id)?, image.double("geom_rbound", id)?))
                })
                .collect::<Result<_, String>>()?,
        ),
        geoms,
        meshes: meshes.into(),
        mesh_frames,
        mesh_attributes,
        textures,
        materials,
        heightfields,
        flexes,
        flex_factor_order: Some(
            (0..image.count("nefmCvert"))
                .map(|index| image.int("efmC_perm", index))
                .collect::<Result<_, _>>()?,
        ),
        skins: skin::read(&image)?,
        cameras,
        camera_placements,
        lights,
        light_placements,
        body_bvh: read_body_bvh(&image)?,
        bodies,
        joints,
        qpos0,
        qpos_spring,
        dofs,
        compiled_dof_m0: Some(
            (0..nv)
                .map(|dof| image.double("dof_M0", dof))
                .collect::<Result<_, _>>()?,
        ),
        compiled_dof_invweight0: Some(
            (0..nv)
                .map(|dof| image.double("dof_invweight0", dof))
                .collect::<Result<_, _>>()?,
        ),
        compiled_body_invweight0: Some(
            (0..image.count("nbody"))
                .map(|body| image.doubles::<2>("body_invweight0", body))
                .collect::<Result<_, _>>()?,
        ),
        compiled_subtree_masses: Some(
            (0..image.count("nbody"))
                .map(|i| image.double("body_subtreemass", i))
                .collect::<Result<_, _>>()?,
        ),
        nmocap: image.count("nmocap"),
        nv,
        na: image.count("na"),
        nu: image.count("nu"),
        nplastic,
        nuserdata: image.count("nuserdata"),
        arena_memory: Some(image.count("narena")),
        legacy_arena: crate::mjcf::LegacyArena {
            contacts: image.legacy_size("nconmax"),
            constraint_rows: image.legacy_size("njmax"),
            stack_words: None,
        },
        visual: crate::VisualSettings::decode(
            &image.options[VISUAL_START..STATISTIC_START],
            u32::from_le_bytes,
        ),
        statistics: {
            let get = |word: usize| image.option_double(STATISTIC_START + 8 * word);
            crate::SceneStatistics {
                mean_inertia: get(0),
                mean_mass: get(1),
                mean_size: get(2),
                extent: get(3),
                center: [get(4), get(5), get(6)],
            }
        },
        sites,
        site_frames: (0..image.count("nsite"))
            .map(|id| image.same_frame("site_sameframe", id))
            .collect::<Result<_, _>>()?,
        actuators,
        tendons,
        controllers: vec![],
        plugins,
        custom,
        user_data: read_object_user_data(&image)?,
        keyframes,
        keyframe_updates: Default::default(),
        equalities,
        equalities_enabled: disable & DISABLE_EQUALITY == 0,
        constraints_enabled: disable & DISABLE_CONSTRAINT == 0,
        friction_loss_enabled: disable & DISABLE_FRICTION_LOSS == 0,
        limits_enabled: disable & DISABLE_LIMIT == 0,
        warmstart_enabled: disable & DISABLE_WARMSTART == 0,
        islands_enabled: disable & DISABLE_ISLAND == 0,
        springs_enabled: disable & DISABLE_SPRING == 0,
        dampers_enabled: disable & DISABLE_DAMPER == 0,
        euler_damping_enabled: disable & DISABLE_EULER_DAMPING == 0,
        autoreset_enabled: disable & DISABLE_AUTORESET == 0,
        midphase_enabled: disable & DISABLE_MIDPHASE == 0,
        multiccd_enabled: disable & DISABLE_MULTICCD == 0,
        nativeccd_enabled: disable & crate::mjcf::DISABLE_NATIVECCD == 0,
        actuation_enabled: disable & DISABLE_ACTUATION == 0,
        clamp_control: disable & DISABLE_CLAMP_CONTROL == 0,
        reference_safety: disable & DISABLE_REFSAFE == 0,
        exact_constraint_diagonal: image.option_int(OPT_enableflags) & ENABLE_DIAGEXACT != 0,
        energy_enabled: image.option_int(OPT_enableflags) & ENABLE_ENERGY != 0,
        forward_inverse_enabled: image.option_int(OPT_enableflags) & ENABLE_FWDINV != 0,
        discrete_inverse_enabled: image.option_int(OPT_enableflags) & ENABLE_INVDISCRETE != 0,
        ipc: image.option_int(OPT_enableflags) & ENABLE_IPC != 0,
        speculative_enabled: image.option_int(OPT_enableflags) & ENABLE_SPECULATIVE != 0,
        disabled_actuator_groups: image.option_int(OPT_disableactuator) as u32,
        contacts,
        sensors: vec![],
        sensor_values: image.count("nsensordata"),
        sensors_enabled: disable & DISABLE_SENSOR == 0,
        magnetic,
        fluid,
        gravity,
        gravity_enabled: disable & DISABLE_GRAVITY == 0,
        has_gravity_compensation: match image.options[FLG_GRAVCOMP] {
            0 => false,
            1 => true,
            _ => return Err(invalid("flg_gravcomp")),
        },
        iterations,
        tolerance,
        ls_tolerance,
        ls_iterations,
        noslip_iterations,
        noslip_tolerance,
        ccd_iterations,
        ccd_tolerance,
        sdf_initpoints: image.option_int(OPT_sdf_initpoints),
        sdf_iterations: image.option_int(OPT_sdf_iterations),
        sleep: image.option_int(OPT_enableflags) & ENABLE_SLEEP != 0,
        sleep_tolerance,
        dof_lengths: (0..image.count("nv"))
            .map(|dof| image.double("dof_length", dof))
            .collect::<Result<_, _>>()?,
        integrator,
        solver,
        jacobian_mode,
    };
    model.validate_tendon_armatures()?;
    model.validate_flex_options()?;
    model.sensors = read_sensors(&image, &model, actuator_history_size, &plugin_names)?;
    model.controllers = Controller::compile(&model, model.plugins.clone())?;
    crate::dynamics::Data::initialize_rod_references(&mut model);
    Ok(model)
}

fn read_equalities(
    image: &Image<'_>,
    joints: &[Joint],
    tendons: usize,
    flexes: &[EdgeFlex],
) -> Result<Vec<Equality>, String> {
    (0..image.count("neq"))
        .map(|i| {
            let code = image.int("eq_type", i)?;
            let first_id = image.int("eq_obj1id", i)?;
            let second_id = image.int("eq_obj2id", i)?;
            if first_id == second_id {
                return Err(invalid("equality targets"));
            }
            let objtype = image.int("eq_objtype", i)?;
            let data: [f64; 12] = image.doubles("eq_data", i)?;
            let kind = match code {
                0 | 1 => {
                    let [anchor0, anchor1] = [
                        Vec3::from_column_slice(&data[..3]),
                        Vec3::from_column_slice(&data[3..6]),
                    ];
                    let ids = [first_id as usize, second_id as usize];
                    let targets = match objtype {
                        1 if ids.iter().all(|&id| id < image.count("nbody")) => {
                            EqualityTargets::Bodies {
                                ids,
                                anchors: if code == 0 {
                                    [anchor0, anchor1]
                                } else {
                                    [anchor1, anchor0]
                                },
                            }
                        }
                        6 if ids.iter().all(|&id| id < image.count("nsite")) => {
                            EqualityTargets::Sites(ids)
                        }
                        _ => return Err(invalid("spatial equality targets")),
                    };
                    let weld = if code == 1 {
                        let rotation = if matches!(targets, EqualityTargets::Bodies { .. }) {
                            let [_, _, _, _, _, _, w, x, y, z, _, _] = data;
                            UnitQuaternion::try_new(Quaternion::new(w, x, y, z), 1e-15)
                                .ok_or_else(|| invalid("weld relative quaternion"))?
                        } else {
                            UnitQuaternion::identity()
                        };
                        Some(Weld {
                            rotation,
                            torque_scale: data[10],
                            implicit_pose: data[11] != 0.,
                        })
                    } else {
                        None
                    };
                    EqualityKind::Spatial { targets, weld }
                }
                2 | 3 => {
                    let target = |id: i32| match code {
                        2 if joints
                            .get(id as usize)
                            .is_some_and(|joint| joint.dofs().len() == 1) =>
                        {
                            Ok(Transmission::Joint(id as usize))
                        }
                        3 if (id as usize) < tendons => Ok(Transmission::Tendon(id as usize)),
                        _ => Err(invalid("equality transmission")),
                    };
                    let first = target(first_id)?;
                    let second = if second_id == -1 {
                        None
                    } else {
                        Some(target(second_id)?)
                    };
                    let [a, b, c, d, e, ..] = data;
                    EqualityKind::Scalar {
                        first,
                        second,
                        polynomial: [a, b, c, d, e],
                    }
                }
                4 if objtype == 0
                    && second_id == -1
                    && (first_id as usize) < image.count("nflex") =>
                {
                    if image.int("flex_edgeequality", first_id as usize)? != 1 {
                        return Err(unsupported("flex equality mode"));
                    }
                    EqualityKind::FlexEdges(first_id as usize)
                }
                6 if objtype == 0 && second_id == -1 => {
                    let flex = first_id as usize;
                    let [i, j, k, ..] = data;
                    let grid = flexes
                        .get(flex)
                        .and_then(|flex| flex.grid.as_ref())
                        .ok_or_else(|| invalid("flex strain target"))?;
                    if image.int("flex_edgeequality", flex)? != 3 {
                        return Err(invalid("flex strain mode"));
                    }
                    let element = grid
                        .strain_element([i, j, k])
                        .ok_or_else(|| invalid("flex strain element"))?;
                    EqualityKind::FlexStrain { flex, element }
                }
                _ => return Err(unsupported("equality constraint type")),
            };
            Ok(Equality {
                name: image.name("name_eqadr", i)?,
                kind,
                active: image.flag("eq_active0", i)?,
                softness: Softness {
                    reference: image.doubles("eq_solref", i)?,
                    impedance: image.doubles("eq_solimp", i)?,
                    margin: 0.,
                },
            })
        })
        .collect()
}

fn read_object_user_data(image: &Image<'_>) -> Result<ObjectUserData, String> {
    let mut data = ObjectUserData::default();
    for kind in UserKind::ALL {
        let (object_count, user_width, array) = kind.fields();
        let count = image.count(object_count);
        let width = image.count(user_width);
        let values = (0..image.arrays[array].len() / size_of::<f64>())
            .map(|index| image.raw_double(array, index))
            .collect::<Result<_, _>>()?;
        data.0[kind as usize] = UserRows {
            count,
            width,
            values,
        };
    }
    Ok(data)
}

fn read_mesh_polygons(
    image: &Image<'_>,
    id: usize,
    vertices: usize,
) -> Result<Vec<crate::mjcf::MeshPolygon>, String> {
    let count =
        usize::try_from(image.int("mesh_polynum", id)?).map_err(|_| invalid("mesh_polynum"))?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let start = image.index("mesh_polyadr", id, image.count("nmeshpoly"))?;
    if count > image.count("nmeshpoly") - start {
        return Err(invalid("mesh polygon range"));
    }
    (start..start + count)
        .map(|polygon| {
            let normal = image.doubles("mesh_polynormal", polygon)?.into();
            let total = image.count("nmeshpolyvert");
            let first = image.index("mesh_polyvertadr", polygon, total)?;
            let count = usize::try_from(image.int("mesh_polyvertnum", polygon)?)
                .map_err(|_| invalid("mesh_polyvertnum"))?;
            if count < 3 || count > total - first || count > vertices {
                return Err(invalid("mesh polygon vertex range"));
            }
            let vertices = (first..first + count)
                .map(|index| image.index("mesh_polyvert", index, vertices))
                .collect::<Result<_, _>>()?;
            Ok(crate::mjcf::MeshPolygon { normal, vertices })
        })
        .collect()
}

fn read_body_bvh(image: &Image<'_>) -> Result<Vec<crate::mjcf::BodyBvh>, String> {
    use crate::mjcf::{BodyBvh, BodyBvhNode};
    (0..image.count("nbody"))
        .map(|body| {
            let range = checked_range(
                image.int("body_bvhadr", body)?,
                image.int("body_bvhnum", body)?,
                image.count("nbvhstatic"),
                "body BVH",
            )?;
            let count = range.len();
            let mut has_parent = vec![false; count];
            let nodes = range
                .enumerate()
                .map(|(local, index)| {
                    let children = [
                        image.optional_index("bvh_child", 2 * index, count)?,
                        image.optional_index("bvh_child", 2 * index + 1, count)?,
                    ];
                    if children.into_iter().flatten().any(|child| {
                        child <= local || std::mem::replace(&mut has_parent[child], true)
                    }) {
                        return Err(invalid("body BVH topology"));
                    }
                    let geom = if children == [None; 2] {
                        let geom = image.index("bvh_nodeid", index, image.count("ngeom"))?;
                        if image.int("geom_bodyid", geom)? as usize != body {
                            return Err(invalid("body BVH geom"));
                        }
                        Some(geom)
                    } else {
                        None
                    };
                    Ok(BodyBvhNode { bounds: image.doubles("bvh_aabb", index)?, children, geom })
                })
                .collect::<Result<_, String>>()?;
            Ok(BodyBvh { margin: image.double("body_margin", body)?, nodes })
        })
        .collect()
}

fn read_mesh_bvh(image: &Image<'_>, id: usize, faces: usize) -> Result<Vec<MeshRayNode>, String> {
    let range = checked_range(
        image.int("mesh_bvhadr", id)?,
        image.int("mesh_bvhnum", id)?,
        image.count("nbvhstatic"),
        "mesh_bvh",
    )?;
    let count = range.len();
    let nodes = range
        .map(|index| {
            let [x, y, z, hx, hy, hz] = image.doubles("bvh_aabb", index)?;
            let center = Vec3::new(x, y, z);
            let half = Vec3::new(hx, hy, hz);
            let kind = match image.optional_index("bvh_nodeid", index, faces)? {
                Some(face) => MeshRayNodeKind::Face(face),
                None => MeshRayNodeKind::Branch([
                    image.optional_index("bvh_child", 2 * index, count)?,
                    image.optional_index("bvh_child", 2 * index + 1, count)?,
                ]),
            };
            Ok(MeshRayNode {
                min: center - half,
                max: center + half,
                kind,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    if count != 0 {
        let mut visited = vec![false; count];
        let mut stack = vec![0];
        while let Some(index) = stack.pop() {
            if std::mem::replace(&mut visited[index], true) {
                return Err(invalid("mesh_bvh topology"));
            }
            if let MeshRayNodeKind::Branch(children) = nodes[index].kind {
                stack.extend(children.into_iter().flatten());
            }
        }
    }
    Ok(nodes)
}

fn read_mesh_octree(image: &Image<'_>, id: usize) -> Result<Vec<crate::mjcf::MeshSdfNode>, String> {
    let size = image.int("mesh_octnum", id)? as usize;
    let start = image.optional_index("mesh_octadr", id, image.count("noct"))?;
    let start = match (start, size) {
        (None, 0) => return Ok(Vec::new()),
        (Some(start), size) if size != 0 && size <= image.count("noct") - start => start,
        _ => return Err(invalid("mesh SDF octree range")),
    };
    (0..size)
        .map(|index| {
            let address = start + index;
            let mut children = [0; 8];
            for (corner, child) in children.iter_mut().enumerate() {
                *child = image.int("oct_child", 8 * address + corner)?;
            }
            if children != [-1; 8]
                && children
                    .iter()
                    .any(|&child| (child as usize) <= index || child as usize >= size)
            {
                return Err(invalid("mesh SDF octree children"));
            }
            let bounds: [f64; 6] = image.doubles("oct_aabb", address)?;
            if bounds[3..].iter().any(|&half_size| half_size <= 0.) {
                return Err(invalid("mesh SDF octree bounds"));
            }
            Ok(crate::mjcf::MeshSdfNode {
                depth: image.int("oct_depth", address)?,
                children,
                bounds,
                coefficients: image.doubles("oct_coeff", address)?,
            })
        })
        .collect()
}

fn read_sensors(
    image: &Image<'_>,
    model: &Model,
    mut history_address: usize,
    plugin_names: &[String],
) -> Result<Vec<Sensor>, String> {
    let object = |kind, id| {
        let kind = ObjectType::from_code(kind).ok_or_else(|| invalid("sensor object type"))?;
        let id = match (kind, id) {
            (ObjectType::Unknown, -1) => usize::MAX,
            (kind, id)
                if kind
                    .count_field()
                    .is_some_and(|field| (id as usize) < image.count(field)) =>
            {
                id as usize
            }
            _ => return Err(invalid("sensor object id")),
        };
        Ok::<_, String>(Object { kind, id })
    };
    let mut address = 0;
    let mut sensors = Vec::with_capacity(image.count("nsensor"));
    for i in 0..image.count("nsensor") {
        let code = image.int("sensor_type", i)?;
        let kind = SensorKind::from_code(code)
            .ok_or_else(|| unsupported(&format!("sensor type {code}")))?;
        let target = object(
            image.int("sensor_objtype", i)?,
            image.int("sensor_objid", i)?,
        )?;
        let int_parameters = [
            image.int("sensor_intprm", 3 * i)?,
            image.int("sensor_intprm", 3 * i + 1)?,
            image.int("sensor_intprm", 3 * i + 2)?,
        ];
        let dimension = usize::try_from(image.int("sensor_dim", i)?)
            .map_err(|_| invalid("sensor dimension"))?;
        let user_spec = (kind == SensorKind::User).then_some(UserSensorSpec {
            stage: image.int("sensor_needstage", i)?,
            datatype: image.int("sensor_datatype", i)?,
        });
        let plugin = image.int("sensor_plugin", i)?;
        let touch_grid = if kind == SensorKind::TouchGrid {
            let name = plugin_names
                .get(plugin as usize)
                .ok_or_else(|| invalid("sensor_plugin"))?;
            Some(crate::mjcf::touch_grid::TouchGrid::parse(
                name,
                &model.plugins[name],
            )?)
        } else if plugin != -1 {
            return Err(invalid("sensor_plugin"));
        } else {
            None
        };
        let expected_dimension = touch_grid
            .as_ref()
            .map(|grid| grid.dimension())
            .or_else(|| kind.dimension(model, target, int_parameters));
        if image.int("sensor_adr", i)? as usize != address
            || (user_spec.is_none()
                && (expected_dimension != Some(dimension)
                    || image.int("sensor_datatype", i)? != kind.datatype(int_parameters)
                    || image.int("sensor_needstage", i)? != kind.stage(int_parameters)))
        {
            return Err(invalid("sensor metadata"));
        }

        let sampling = Sampling {
            samples: image.int("sensor_history", 2 * i)?,
            interpolation: image.int("sensor_history", 2 * i + 1)?,
            delay: image.double("sensor_delay", i)?,
            interval: image.doubles("sensor_interval", i)?,
        };
        let reference = match (
            image.int("sensor_reftype", i)?,
            image.int("sensor_refid", i)?,
        ) {
            (0, -1) => None,
            (kind, id) => Some(object(kind, id)?),
        };
        let sensor = Sensor {
            touch_grid,
            name: image.name("name_sensoradr", i)?,
            kind,
            object: target,
            reference,
            address,
            dimension,
            cutoff: image.double("sensor_cutoff", i)?,
            noise: image.double("sensor_noise", i)?,
            sampling,
            int_parameters,
            user_spec,
        };
        sensor.validate(model)?;
        let history_size = sampling.size(dimension);
        let expected_history_address = if history_size > 0 {
            i32::try_from(history_address).map_err(|_| invalid("sensor_historyadr"))?
        } else {
            -1
        };
        if image.int("sensor_historyadr", i)? != expected_history_address {
            return Err(invalid("sensor_historyadr"));
        }
        history_address = history_address
            .checked_add(history_size)
            .ok_or_else(|| invalid("nhistory"))?;
        address = address
            .checked_add(dimension)
            .filter(|&size| size <= model.sensor_values)
            .ok_or_else(|| invalid("sensor address"))?;
        sensors.push(sensor);
    }
    if address != model.sensor_values {
        return Err(invalid("nsensordata"));
    }
    if history_address != image.count("nhistory") {
        return Err(invalid("nhistory"));
    }
    Ok(sensors)
}

fn plastic_address(
    image: &Image<'_>,
    index: usize,
    field: &str,
    spring_yield: f64,
    width: usize,
    next: &mut usize,
) -> Result<Option<usize>, String> {
    if !spring_yield.is_finite() || spring_yield < 0. {
        return Err(invalid("springyield"));
    }
    let address = (spring_yield > 0.).then_some(*next);
    let expected = address.map_or(Ok(-1), |start| {
        i32::try_from(start).map_err(|_| invalid(field))
    })?;
    if image.int(field, index)? != expected {
        return Err(invalid(field));
    }
    if address.is_some() {
        *next = next.checked_add(width).ok_or_else(|| invalid("nplastic"))?;
    }
    Ok(address)
}

fn read_joints(
    image: &Image<'_>,
    qpos0: &[f64],
    nplastic: &mut usize,
) -> Result<Vec<Joint>, String> {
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
        let spring_yield = image.double("jnt_springyield", i)?;
        if kind == JointKind::Free && spring_yield > 0. {
            return Err(invalid("free joint springyield"));
        }
        let plastic_address =
            plastic_address(image, i, "jnt_plasticadr", spring_yield, nq, nplastic)?;
        if qpos + nq > qpos0.len()
            || dof + nv > image.count("nv")
            || image.int("jnt_qposadr", i)? as usize != qpos
            || image.int("jnt_dofadr", i)? as usize != dof
        {
            return Err(invalid("joint addresses"));
        }
        let force_range = image
            .flag("jnt_actfrclimited", i)?
            .then(|| image.doubles::<2>("jnt_actfrcrange", i))
            .transpose()?;
        if force_range.is_some_and(|[lo, hi]| nv != 1 || lo >= hi) {
            return Err(invalid("joint actuator force range"));
        }
        let [quadratic, cubic] = image.doubles("jnt_stiffnesspoly", i)?;
        let reference = qpos0[qpos];
        let range = image
            .flag("jnt_limited", i)?
            .then(|| image.doubles("jnt_range", i))
            .transpose()?;
        joints.push(Joint {
            name: image.name("name_jntadr", i)?,
            group: image.int("jnt_group", i)?,
            kind,
            qpos,
            dof,
            pos: image.doubles("jnt_pos", i)?.into(),
            axis: Unit::try_new(Vec3::from(image.doubles("jnt_axis", i)?), 1e-15)
                .unwrap_or_else(Vec3::z_axis),
            range,
            force_range,
            inactive_range: image.doubles("jnt_range", i)?,
            inactive_force_range: image.doubles("jnt_actfrcrange", i)?,
            actuator_gravity_compensation: image.flag("jnt_actgravcomp", i)?,
            reference,
            spring_yield,
            plastic_address,
            stiffness: [image.double("jnt_stiffness", i)?, quadratic, cubic],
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
    let nmocap = image.count("nmocap");
    if nmocap >= count {
        return Err(invalid("mocap body count"));
    }
    let mut mocap_ids = BTreeSet::new();
    let mut bodies = Vec::<Body>::with_capacity(count);
    let mut next_joint = 0;
    for i in 0..count {
        let parent = image.index("body_parentid", i, i.max(1))?;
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
        let inertia_diagonal: Vec3 = image.doubles("body_inertia", i)?.into();
        let mut ancestors = if i > 0 {
            bodies[parent].ancestors.clone()
        } else {
            vec![]
        };
        let sleep = if ancestors.is_empty() && !body_joints.is_empty() {
            let tree = image.index("body_treeid", i, image.count("ntree"))?;
            SleepPolicy::from_code(image.int("tree_sleep_policy", tree)?)?
        } else {
            SleepPolicy::Auto
        };
        for joint in &joints[body_joints.clone()] {
            ancestors.extend(joint.dofs());
        }
        let weld = image.index("body_weldid", i, i + 1)?;
        let mocap_id = image.optional_index("body_mocapid", i, nmocap)?;
        if let Some(id) = mocap_id
            && (i == 0
                || parent != 0
                || !body_joints.is_empty()
                || weld != i
                || !mocap_ids.insert(id))
        {
            return Err(invalid("mocap body"));
        }
        bodies.push(Body {
            name: image.name("name_bodyadr", i)?,
            parent,
            pose,
            inertia_frame: image.same_frame("body_sameframe", i)?,
            joints: body_joints,
            ancestors,
            weld,
            mocap_id,
            sleep,
            simple: match entry(image.arrays["body_simple"], i, "body_simple")? {
                [value @ 0..=2] => value,
                _ => return Err(invalid("body_simple")),
            },
            gravity_compensation: image.double("body_gravcomp", i)?,
            inertia: Inertia {
                mass: image.double("body_mass", i)?,
                center: inertial_pose.translation.vector,
                rotation: inertial_pose.rotation,
                tensor: rotation.matrix()
                    * Matrix3::from_diagonal(&inertia_diagonal)
                    * rotation.matrix().transpose(),
                local_diagonal: Some(inertia_diagonal),
            },
        });
    }
    if next_joint != joints.len() {
        return Err(invalid("body joints"));
    }
    if mocap_ids.len() != nmocap {
        return Err(invalid("mocap body count"));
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
        7 | 8 if (data as usize) < meshes => Ok(Shape::Mesh(data as usize)),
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
                .filter(|_| rows >= 1 && cols >= 1 && size.iter().all(|&value| value > 0.))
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

fn read_appearance(image: &Image<'_>) -> Result<(Vec<Texture>, Vec<Material>), String> {
    let textures = (0..image.count("ntex"))
        .map(|i| {
            let address = i64::from_le_bytes(entry(image.arrays["tex_adr"], i, "tex_adr")?);
            let width = image.int("tex_width", i)?;
            let height = image.int("tex_height", i)?;
            let channels = image.int("tex_nchannel", i)?;
            let kind = TextureKind::from_code(image.int("tex_type", i)?)
                .ok_or_else(|| invalid("tex_type"))?;
            let color_space = TextureColorSpace::from_code(image.int("tex_colorspace", i)?)
                .ok_or_else(|| invalid("tex_colorspace"))?;
            let path = image.path("tex_pathadr", i)?;
            let ktx = is_ktx_file(&image.path("tex_contenttypeadr", i)?, &path);
            let name = image.name("name_texadr", i)?;
            if address == -1 {
                if path.is_empty() || width != 0 || height != 0 || !(1..=4).contains(&channels) {
                    return Err(invalid("texture reference"));
                }
                return Ok(Texture {
                    name,
                    kind,
                    color_space,
                    width: 0,
                    height: 0,
                    channels: channels as u8,
                    pixels: Vec::new().into(),
                    ktx,
                });
            }
            let start = usize::try_from(address).map_err(|_| invalid("tex_adr"))?;
            if width <= 0 || height <= 0 || !(1..=4).contains(&channels) {
                return Err(invalid("texture dimensions"));
            }
            let length = (width as usize)
                .checked_mul(height as usize)
                .and_then(|size| size.checked_mul(channels as usize))
                .ok_or_else(|| invalid("texture dimensions"))?;
            let end = start
                .checked_add(length)
                .ok_or_else(|| invalid("tex_data"))?;
            let pixels = image.arrays["tex_data"]
                .get(start..end)
                .ok_or_else(|| invalid("tex_data"))?;
            if ktx && (height != 1 || channels != 1) {
                return Err(invalid("KTX texture dimensions"));
            }
            Ok(Texture {
                name,
                kind,
                color_space,
                width: width as u32,
                height: height as u32,
                channels: channels as u8,
                pixels: pixels.into(),
                ktx,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let materials = (0..image.count("nmat"))
        .map(|i| {
            let mut roles = [None; 10];
            for (role, texture) in roles.iter_mut().enumerate() {
                *texture = image.optional_index("mat_texid", 10 * i + role, textures.len())?;
            }
            Ok(Material {
                name: image.name("name_matadr", i)?,
                textures: roles,
                uniform: image.flag("mat_texuniform", i)?,
                repeat: image.floats("mat_texrepeat", i)?,
                rgba: image.floats("mat_rgba", i)?,
                emission: image.floats::<1>("mat_emission", i)?[0],
                specular: image.floats::<1>("mat_specular", i)?[0],
                shininess: image.floats::<1>("mat_shininess", i)?[0],
                reflectance: image.floats::<1>("mat_reflectance", i)?[0],
                metallic: image.floats::<1>("mat_metallic", i)?[0],
                roughness: image.floats::<1>("mat_roughness", i)?[0],
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((textures, materials))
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

fn read_mesh_support(
    image: &Image<'_>,
    id: usize,
    mesh_vertices: usize,
) -> Result<Option<crate::mjcf::MeshSupport>, String> {
    let address = image.int("mesh_graphadr", id)?;
    if address == -1 {
        return Ok(None);
    }
    let field = "mesh_graph";
    let address = usize::try_from(address).map_err(|_| invalid(field))?;
    let vertices = image.index(field, address, mesh_vertices + 1)?;
    let faces = image.index(field, address + 1, image.count("nmeshgraph"))?;
    // The graph stores counts, one edge offset and mesh vertex ID per hull
    // vertex, sentinel-terminated adjacency lists, and triangle vertex IDs.
    let end = vertices
        .checked_mul(3)
        .and_then(|size| faces.checked_mul(6)?.checked_add(size))
        .and_then(|size| address.checked_add(2)?.checked_add(size))
        .ok_or_else(|| invalid(field))?;
    if vertices < 4 || faces < 4 || end > image.count("nmeshgraph") {
        return Err(invalid(field));
    }
    let graph = (address..end)
        .map(|index| image.int(field, index))
        .collect::<Result<Vec<_>, _>>()?;
    let edges_start = 2 + 2 * vertices;
    let edges = &graph[edges_start..edges_start + vertices + 3 * faces];
    for (i, &offset) in graph[2..2 + vertices].iter().enumerate() {
        let start = offset as usize;
        let end = if i + 1 == vertices {
            edges.len()
        } else {
            graph[3 + i] as usize
        };
        let Some([neighbors @ .., -1]) = edges.get(start..end) else {
            return Err(invalid("mesh graph adjacency"));
        };
        if neighbors
            .iter()
            .any(|&neighbor| neighbor as usize >= vertices)
        {
            return Err(invalid("mesh graph neighbor"));
        }
    }
    if graph[2 + vertices..edges_start]
        .iter()
        .chain(&graph[edges_start + edges.len()..])
        .any(|&id| id as usize >= mesh_vertices)
    {
        return Err(invalid("mesh graph vertex"));
    }
    let mut extrema = [0; 27];
    for (i, seed) in extrema.iter_mut().enumerate() {
        *seed = image.index("mesh_extrema", 27 * id + i, vertices)? as i32;
    }
    Ok(Some(crate::mjcf::MeshSupport { graph, extrema }))
}

fn read_geoms(
    image: &Image<'_>,

    meshes: &[Mesh],
    frames: &[MeshFrame],
    names: &[String],
    plugins: &indexmap::IndexMap<String, PluginDefinition>,
) -> Result<Vec<Geom>, String> {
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
                            entry.insert(
                                frames[id]
                                    .collision_hull(&meshes[id])
                                    .ok_or_else(|| invalid("mesh hull"))?,
                            );
                        }
                        hulls[&id].clone()
                    }
                    _ => return Err(invalid("geom dimensions")),
                })
            };
            Ok(Geom {
                sdf: if image.int("geom_type", i)? == 8 {
                    use crate::mjcf::sdf::{Field, Surface};
                    let Shape::Mesh(id) = shape else {
                        return Err(invalid("geom_dataid"));
                    };
                    Some(if image.int("geom_plugin", i)? == -1 {
                        if frames[id].octree.is_empty() {
                            return Err(invalid("SDF geom has no mesh octree"));
                        }
                        Surface::Octree(frames[id].octree.clone())
                    } else {
                        let name = &names[image.index("geom_plugin", i, names.len())?];
                        Surface::Plugin(name.clone(), Field::parse(&plugins[name])?)
                    })
                } else {
                    None
                },
                name: image.name("name_geomadr", i)?,
                body,
                pose: image.pose("geom_pos", "geom_quat", i)?,
                same_frame: image.same_frame("geom_sameframe", i)?,
                shape,
                size,
                rgba: image.floats("geom_rgba", i)?,
                material: image.optional_index("geom_matid", i, image.count("nmat"))?,
                group: image.int("geom_group", i)? as u32,
                cast_shadow: image.flag("geom_castshadow", i)?,
                contype,
                conaffinity,
                condim,
                priority: image.int("geom_priority", i)?,
                solmix: image.double("geom_solmix", i)?,
                gap: image.double("geom_gap", i)?,
                adhesion: image.double("geom_adhesion", i)?,
                surface_velocity: image.doubles("geom_surfacevel", i)?,
                fluid: GeomFluid::from_mjb(image.doubles("geom_fluid", i)?),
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
                adhesion: image.double("pair_adhesion", i)?,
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
    let overrides = ContactOverride {
        enabled: image.option_int(OPT_enableflags) & ENABLE_OVERRIDE != 0,
        softness: Softness {
            reference: std::array::from_fn(|i| image.option_double(OPT_o_solref + 8 * i)),
            impedance: std::array::from_fn(|i| image.option_double(OPT_o_solimp + 8 * i)),
            margin: image.option_double(OPT_o_margin),
        },
        friction: std::array::from_fn(|i| image.option_double(OPT_o_friction + 8 * i)),
    };
    if !overrides.softness.margin.is_finite()
        || overrides
            .softness
            .reference
            .iter()
            .chain(&overrides.softness.impedance)
            .chain(&overrides.friction)
            .any(|value| !value.is_finite())
    {
        return Err(invalid("contact override"));
    }
    Ok(Contacts {
        explicit,
        excludes,
        enabled: disable & DISABLE_CONTACT == 0,
        filter_parent: disable & DISABLE_FILTER_PARENT == 0,
        impedance_ratio,
        elliptic: image.option_int(OPT_cone) == 1,
        overrides,
    })
}

fn read_actuators(
    image: &Image<'_>,
    joints: &[Joint],
    tendons: usize,
    sites: usize,
    plugins: &[String],
    definitions: &indexmap::IndexMap<String, PluginDefinition>,
) -> Result<(Vec<Actuator>, usize), String> {
    let count = image.count("nactuator");
    let mut next_output = 0;
    let mut next_activation = 0;
    let mut next_control = 0;
    let mut history_address = 0usize;
    let actuators = (0..count)
        .map(|i| {
            let transmission_type = image.int("actuator_trntype", i)?;
            let transmission = match transmission_type {
                0 | 1 => ActuatorTransmission::Joint {
                    id: image.index("actuator_trnid", i * 2, joints.len())?,
                    parent: transmission_type == 1,
                },
                2 => {
                    let length = image.double("actuator_cranklength", i)?;
                    if length <= 0. {
                        return Err(invalid("actuator_cranklength"));
                    }
                    ActuatorTransmission::SliderCrank {
                        crank: image.index("actuator_trnid", i * 2, sites)?,
                        slider: image.index("actuator_trnid", i * 2 + 1, sites)?,
                        length,
                    }
                }
                3 => ActuatorTransmission::Tendon(image.index("actuator_trnid", i * 2, tendons)?),
                4 => ActuatorTransmission::Site {
                    site: image.index("actuator_trnid", i * 2, sites)?,
                    reference: image.optional_index("actuator_trnid", i * 2 + 1, sites)?,
                },
                5 => ActuatorTransmission::Body(image.index("actuator_trnid", i * 2, image.count("nbody"))?),
                6 => {
                    if let Some(reference) = image.optional_index("actuator_trnid", i * 2 + 1, sites)? {
                        ActuatorTransmission::SiteOrientation {
                            site: image.index("actuator_trnid", i * 2, sites)?,
                            reference,
                        }
                    } else {
                        let id = image.index("actuator_trnid", i * 2, joints.len())?;
                        if joints[id].kind != JointKind::Ball {
                            return Err(invalid("orientation joint"));
                        }
                        ActuatorTransmission::BallOrientation(id)
                    }
                }
                _ => return Err(unsupported("actuator transmission")),
            };
            let output_start = image.int("actuator_outadr", i)? as usize;
            let outputs = transmission.output_count();
            if output_start != next_output
                || image.int("actuator_outnum", i)? as usize != outputs
                || next_output + outputs > image.count("nout")
            {
                return Err(invalid("actuator output block"));
            }
            next_output += outputs;
            let gain_kind = match image.int("actuator_gaintype", i)? {
                0 => GainKind::Fixed,
                1 => GainKind::Affine,
                2 => GainKind::Muscle,
                3 => GainKind::DcMotor,
                4 => GainKind::So3,
                5 => GainKind::Pid,
                6 => GainKind::User,
                _ => return Err(unsupported("actuator gain")),
            };
            let bias_kind = match image.int("actuator_biastype", i)? {
                0 => BiasKind::None,
                1 => BiasKind::Affine,
                2 => BiasKind::Muscle,
                3 => BiasKind::DcMotor,
                4 => BiasKind::So3,
                5 => BiasKind::User,
                _ => return Err(unsupported("actuator bias")),
            };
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
            let plugin_pid = instance.as_ref().map(|name| crate::mjcf::plugin_pid::Pid::parse(&definitions[name])).transpose()?.flatten();
            if instance.is_some() && plugin_pid.is_none()
                && !matches!(transmission, ActuatorTransmission::Joint { id, .. } if joints[id].dofs().len() == 1)
            {
                return Err(unsupported("multi-DOF plugin actuator"));
            }
            let kind = match image.int("actuator_dyntype", i)? {
                0 => None,
                1 => Some(ActivationKind::Integrator),
                2 => Some(ActivationKind::Filter),
                3 => Some(ActivationKind::FilterExact),
                4 => Some(ActivationKind::Muscle),
                5 => Some(ActivationKind::DcMotor),
                6 => Some(ActivationKind::Pid),
                7 => Some(ActivationKind::User),
                _ => return Err(unsupported("actuator dynamics")),
            };
            let gain = image.doubles("actuator_gainprm", i)?;
            let bias: [f64; 10] = image.doubles("actuator_biasprm", i)?;
            if (gain_kind == GainKind::So3) != (outputs == 3)
                || (bias_kind == BiasKind::So3) != (outputs == 3)
            {
                return Err(invalid("orientation transmission, gain, and bias"));
            }
            let parameters = image.doubles("actuator_dynprm", i)?;
            let control_spec = image.int("actuator_ctrlspec", i)?;
            let controls = if gain_kind == GainKind::So3 {
                if gain[0] != -bias[1] {
                    return Err(invalid("orientation gain and bias"));
                }
                match (control_spec, kind) {
                    (1, None | Some(ActivationKind::Integrator)) => 3,
                    (2, None) => 4,
                    _ => return Err(invalid("orientation actuator inputs or dynamics")),
                }
            } else if gain_kind == GainKind::Pid {
                if !(1..=7).contains(&control_spec)
                    || bias_kind != BiasKind::Affine
                    || kind.is_some_and(|kind| kind != ActivationKind::Pid)
                    || (kind.is_none() && gain[0] != 0.)
                    || (kind.is_some()
                        && (control_spec & 1 == 0 || parameters[0] < 0. || parameters[1] < 0.))
                {
                    return Err(invalid("PID actuator"));
                }
                control_spec.count_ones() as usize
            } else if gain_kind == GainKind::DcMotor {
                if kind != Some(ActivationKind::DcMotor)
                    || bias_kind != BiasKind::DcMotor
                    || !crate::mjcf::dcmotor::valid_inputs(control_spec, &parameters, &gain)
                {
                    return Err(invalid("DC motor actuator"));
                }
                (control_spec & 15).count_ones() as usize
            } else {
                if matches!(kind, Some(ActivationKind::Pid | ActivationKind::DcMotor))
                    || bias_kind == BiasKind::DcMotor
                {
                    return Err(invalid("actuator dynamics"));
                }
                1
            };
            let control_start = image.int("actuator_ctrladr", i)? as usize;
            if control_start != next_control
                || image.int("actuator_ctrlnum", i)? as usize != controls
                || next_control + controls > image.count("nu")
            {
                return Err(invalid("actuator control block"));
            }
            next_control += controls;
            let sampling = Sampling {
                samples: image.int("actuator_history", 2 * i)?,
                interpolation: image.int("actuator_history", 2 * i + 1)?,
                delay: image.double("actuator_delay", i)?,
                interval: [0.; 2],
            };
            sampling.validate()?;
            if controls == 0 && (sampling.samples > 0 || sampling.delay > 0.) {
                return Err(invalid("actuator history without controls"));
            }
            let history_size = sampling.size(controls);
            let expected_history_address = if history_size > 0 {
                i32::try_from(history_address).map_err(|_| invalid("actuator_historyadr"))?
            } else {
                -1
            };
            if image.int("actuator_historyadr", i)? != expected_history_address {
                return Err(invalid("actuator_historyadr"));
            }
            history_address = history_address.checked_add(history_size).ok_or_else(|| invalid("nhistory"))?;
            let address = image.int("actuator_actadr", i)?;
            let dimension = image.int("actuator_actnum", i)?;
            let range = image
                .flag("actuator_actlimited", i)?
                .then(|| image.doubles::<2>("actuator_actrange", i))
                .transpose()?;
            let plugin_states = plugin_pid.map(|pid| pid.activation_count(kind)).transpose()?;
            let kind = kind.or_else(|| (plugin_states.unwrap_or(0) > 0).then_some(ActivationKind::Plugin));
            let activation = if let Some(kind) = kind {
                let states = if let Some(states) = plugin_states {
                    states
                } else if gain_kind == GainKind::So3 {
                    3
                } else if kind == ActivationKind::User {
                    usize::try_from(dimension).map_err(|_| invalid("actuator_actnum"))?
                } else {
                    Activation::state_count(kind, &parameters, &gain)
                };
                let early = image.flag("actuator_actearly", i)?;
                let expected_address = if states == 0 {
                    -1
                } else {
                    next_activation as i32
                };
                let allows_empty_activation = kind == ActivationKind::DcMotor
                    || plugin_pid.is_some()
                        && crate::mjcf::plugin_pid::Pid::shares_target_slot(kind);
                if address != expected_address
                    || dimension as usize != states
                    || states == 0 && !allows_empty_activation
                    || next_activation + states > image.count("na")
                    || range.is_some_and(|[low, high]| low >= high)
                    || kind == ActivationKind::DcMotor && !early
                    || instance.is_some() && plugin_pid.is_none()
                {
                    return Err(invalid("actuator activation"));
                }
                let activation = Activation {
                    index: next_activation,
                    count: states,
                    kind,
                    parameters,
                    range,
                    early,
                };
                next_activation += states;
                Some(activation)
            } else {
                if address != -1 || dimension != 0 || range.is_some() {
                    return Err(invalid("stateless actuator activation"));
                }
                None
            };
            let mut control_limits = [None; 4];
            let mut inactive_control_ranges = [[0.; 2]; 4];
            for (index, slot) in (control_start..next_control).enumerate() {
                let range = image.doubles::<2>("actuator_ctrlrange", slot)?;
                inactive_control_ranges[index] = range;
                control_limits[index] = image.flag("actuator_ctrllimited", slot)?.then_some(range);
            }
            let inactive_force_range = image.doubles::<2>("actuator_forcerange", i)?;
            let force_range = image.flag("actuator_forcelimited", i)?.then_some(inactive_force_range);
            if control_limits
                .into_iter()
                .chain([force_range])
                .flatten()
                .any(|[lo, hi]| lo > hi)
            {
                return Err(invalid("actuator range"));
            }
            let [quadratic, cubic] = image.doubles("actuator_dampingpoly", i)?;
            let damping = [image.double("actuator_damping", i)?, quadratic, cubic];
            let armature = image.double("actuator_armature", i)?;
            if (damping != [0.; 3] || armature != 0.)
                && transmission.target().is_none()
                && gain_kind != GainKind::So3
            {
                return Err(invalid("actuator damping or armature transmission"));
            }
            if gain_kind == GainKind::So3 && force_range.is_some_and(|[min, _]| min != 0.) {
                return Err(invalid("orientation force range"));
            }
            let mut length_ranges = [[0.; 2]; 3];
            for (output, range) in (output_start..next_output).zip(&mut length_ranges) {
                *range = image.doubles("actuator_lengthrange", output)?;
            }
            Ok(Actuator {
                plugin_pid,
                name: image.name("name_actuatoradr", i)?,
                group: image.int("actuator_group", i)?,
                transmission,
                gear: image.doubles("actuator_gear", output_start)?,
                output_start,
                control_start,
                control_spec,
                control_limits,
                inactive_control_ranges,
                inactive_activation_range: image.doubles("actuator_actrange", i)?,
                inactive_force_range,
                sampling,
                force_range,
                activation,
                gain_kind,
                gain,
                bias_kind,
                bias,
                damping,
                armature,
                length_ranges,
                reference_acceleration: Some(image.double("actuator_acc0", output_start)?),
                instance,
            })
        })
        .collect::<Result<_, String>>()?;
    if next_activation != image.count("na")
        || next_control != image.count("nu")
        || next_output != image.count("nout")
    {
        return Err(invalid("actuator state dimensions"));
    }
    Ok((actuators, history_address))
}

fn read_tendons(
    image: &Image<'_>,
    joints: &[Joint],
    nplastic: &mut usize,
) -> Result<Vec<Tendon>, String> {
    let mut offset = 0;
    let mut tendons = Vec::with_capacity(image.count("ntendon"));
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
        let spring_yield = image.double("tendon_springyield", i)?;
        let plastic_address =
            plastic_address(image, i, "tendon_plasticadr", spring_yield, 2, nplastic)?;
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
        let row = checked_range(
            image.int("ten_J_rowadr", i)?,
            image.int("ten_J_rownnz", i)?,
            image.count("nJten"),
            "tendon Jacobian row",
        )?;
        let columns = row
            .map(|j| image.index("ten_J_colind", j, image.count("nv")))
            .collect::<Result<Vec<_>, _>>()?;
        if columns.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid("tendon Jacobian column order"));
        }
        let tree_count = image.int("tendon_treenum", i)? as usize;
        let tree_limit = image.count("ntree");
        let mut trees = [-1; 2];
        if tree_count > tree_limit {
            return Err(invalid("tendon tree count"));
        }
        for (slot, tree) in trees.iter_mut().enumerate().take(tree_count) {
            *tree = image.index("tendon_treeid", 2 * i + slot, tree_limit)? as i32;
        }
        tendons.push(Tendon {
            name: image.name("name_tendonadr", i)?,
            path,
            compiled_columns: Some(columns),
            compiled_trees: Some((tree_count, trees)),
            compiled_length: Some(image.double("tendon_length0", i)?),
            compiled_inverse_weight: Some(image.double("tendon_invweight0", i)?),
            range: range("tendon_range", "tendon_limited")?,
            inactive_range: image.doubles("tendon_range", i)?,
            force_range: range("tendon_actfrcrange", "tendon_actfrclimited")?,
            inactive_force_range: image.doubles("tendon_actfrcrange", i)?,
            stiffness: [image.double("tendon_stiffness", i)?, k1, k2],
            damping: [image.double("tendon_damping", i)?, b1, b2],
            armature,
            friction_loss: image.double("tendon_frictionloss", i)?,
            spring_range: Some(spring_range),
            spring_yield,
            plastic_address,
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
            material: image.optional_index("tendon_matid", i, image.count("nmat"))?,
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

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod compiled_dynamics_tests {
    use super::*;
    use crate::{Assets, State, native::Library};

    fn replace_doubles(bytes: &mut [u8], field: &str, values: &[f64]) {
        let image = Image::read(bytes).unwrap();
        let slot = image.arrays[field];
        let size = slot.len();
        assert_eq!(size, std::mem::size_of_val(values));
        let offset = slot.as_ptr().addr() - bytes.as_ptr().addr();
        for (bytes, &value) in bytes[offset..offset + size].chunks_exact_mut(8).zip(values) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
    }

    #[test]
    fn native_mjb_tendon_constants_drive_runtime_equality() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let model = library
            .load_bundle(
                "tendon.xml",
                br#"<mujoco>
                    <worldbody><body>
                        <joint name="slide" type="slide"/><geom size=".1" mass="1"/>
                    </body></worldbody>
                    <tendon><fixed name="rope"><joint joint="slide" coef="1"/></fixed></tendon>
                    <equality><tendon tendon1="rope"/></equality>
                </mujoco>"#,
                &Assets::new(),
            )
            .unwrap();
        let mut bytes = model.to_hermetic_mjb().unwrap();
        replace_doubles(&mut bytes, "tendon_length0", &[0.125]);
        replace_doubles(&mut bytes, "tendon_invweight0", &[3.]);
        let mut native = library.load_mjb(&bytes).unwrap().make_data().unwrap();
        let mut imported = read(&bytes).unwrap();
        let mut rust = crate::dynamics::Data::new(&imported);
        native.qpos_mut()[0] = 0.25;
        rust.qpos[0] = 0.25;
        native.forward();
        rust.forward(&imported).unwrap();
        assert!((native.qacc()[0] - rust.qacc[0]).abs() < 1e-9);
        let scene = imported.take_scene();
        let exported = write(&imported, &scene).unwrap();
        let source = File::read(&bytes).unwrap();
        let exported = File::read(&exported).unwrap();
        for field in ["tendon_length0", "tendon_invweight0"] {
            assert_eq!(source.arrays[field], exported.arrays[field], "{field}");
        }
    }

    #[test]
    fn native_mjb_reference_weights_survive_rust_import_and_reexport() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let source = library
            .load_bundle(
                "weights.xml",
                br#"<mujoco><worldbody>
                    <geom type="plane" size="0 0 .1"/>
                    <body pos="0 0 .12"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
                    <body pos=".3 0 0"><joint type="hinge" range="-1 1"/>
                        <geom type="sphere" size=".05"/></body>
                </worldbody></mujoco>"#,
                &Assets::new(),
            )
            .unwrap();
        let native_mjb = source.to_hermetic_mjb().unwrap();
        let reference = File::read(&native_mjb).unwrap();
        let decode = |field: &str| {
            reference.arrays[field]
                .chunks_exact(8)
                .map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let mut imported = read(&native_mjb).unwrap();
        assert_eq!(
            imported.compiled_dof_m0.as_deref(),
            Some(decode("dof_M0").as_slice())
        );
        assert_eq!(
            imported.compiled_dof_invweight0.as_deref(),
            Some(decode("dof_invweight0").as_slice())
        );
        assert_eq!(
            imported.compiled_body_invweight0.as_ref().map(|weights| {
                weights
                    .iter()
                    .flat_map(|weight| weight.iter().copied())
                    .collect::<Vec<_>>()
            }),
            Some(decode("body_invweight0"))
        );

        let data = crate::dynamics::Data::new(&imported);
        let (dof_weights, body_weights) = data.reference_weights_trace();
        assert_eq!(dof_weights, decode("dof_invweight0"));
        assert_eq!(body_weights, decode("body_invweight0"));

        let scene = imported.take_scene();
        let reexported = write(&imported, &scene).unwrap();
        let reexported = File::read(&reexported).unwrap();
        for field in ["dof_M0", "dof_invweight0", "body_invweight0"] {
            assert_eq!(reference.arrays[field], reexported.arrays[field], "{field}");
        }
    }

    #[test]
    fn native_flex_source_topology_survives_rust_mjb_roundtrip() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let source = library
            .load_bundle(
                "flex-roundtrip.xml",
                br#"<mujoco>
                    <worldbody>
                        <flexcomp name="shell" type="grid" dim="2"
                                  count="2 2 1" spacing=".1 .1 .1" mass="1"
                                  flatskin="true" rgba=".2 .4 .6 1">
                            <contact selfcollide="none"/>
                        </flexcomp>
                        <flexcomp name="textured" type="direct" dim="2" mass=".1"
                                  point="0 0 0  .1 0 0  0 .1 0  .1 .1 .02"
                                  element="0 1 2  1 3 2"
                                  texcoord="0 0  1 0  0 1  1 1"/>
                    </worldbody>
                </mujoco>"#,
                &Assets::new(),
            )
            .unwrap();
        let native_mjb = source.to_hermetic_mjb().unwrap();
        let reference = File::read(&native_mjb).unwrap();
        let imported = read(&native_mjb).unwrap();
        let reexported = write(&imported, &source.scene()).unwrap();
        let reexported = File::read(&reexported).unwrap();

        for field in [
            "flex_edge",
            "flex_elemedge",
            "flex_elem",
            "flex_shell",
            "flex_elemlayer",
            "flex_rgba",
            "flex_flatskin",
            "flex_texcoord",
            "flex_elemtexcoord",
        ] {
            assert_eq!(reference.arrays[field], reexported.arrays[field], "{field}");
        }
    }

    #[test]
    fn compiled_ball_and_free_spring_references_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for integrator in ["Euler", "discrete"] {
            let xml = format!(
                r#"<mujoco>
                    <option integrator="{integrator}" gravity="0 0 0" timestep=".002">
                        <flag energy="enable"/>
                    </option>
                    <worldbody>
                        <body pos=".1 -.2 .27" euler="3 -5 7">
                            <joint type="free" stiffness="17 -.2 1.4" damping=".08"/>
                            <inertial pos=".03 -.02 .04" mass="2" diaginertia=".19 .23 .28"/>
                        </body>
                        <body pos="0 .3 .6">
                            <joint type="ball" stiffness="11 .5 .8" springyield=".2"/>
                            <inertial pos="0 0 .1" mass="1" diaginertia=".09 .10 .12"/>
                        </body>
                    </worldbody>
                </mujoco>"#
            );
            let source = library
                .load_bundle("springs.xml", xml.as_bytes(), &assets)
                .unwrap();
            let mut bytes = source.to_hermetic_mjb().unwrap();
            let free_angle = 0.14_f64;
            let ball_angle = 0.19_f64;
            let target = [
                -0.07,
                -0.12,
                0.31,
                free_angle.cos(),
                0.,
                free_angle.sin(),
                0.,
                ball_angle.cos(),
                ball_angle.sin(),
                0.,
                0.,
            ];
            replace_doubles(&mut bytes, "qpos_spring", &target);
            let native_model = library.load_mjb(&bytes).unwrap();
            let rust_model = crate::Model::from_bytes("springs.mjb", &bytes, &assets).unwrap();
            let compiled = read(&bytes).unwrap();
            assert_eq!(compiled.qpos_spring, target);
            assert_ne!(compiled.qpos_spring, compiled.qpos0);
            let exported = write(&compiled, &native_model.scene()).unwrap();
            assert_eq!(read(&exported).unwrap().qpos_spring, target);
            let exported_model = library.load_mjb(&exported).unwrap();
            let mut native = native_model.make_data().unwrap();
            let mut exported = exported_model.make_data().unwrap();
            let mut rust = rust_model.make_data().unwrap();
            for dof in 0..native.qvel().len() {
                native.qvel_mut()[dof] = 0.03 * (dof as f64 - 4.);
            }
            exported.qvel_mut().copy_from_slice(native.qvel());
            rust.qvel_mut().copy_from_slice(native.qvel());
            assert_eq!(native.state(State::Plastic), target[7..]);
            assert_eq!(rust.state(State::Plastic), native.state(State::Plastic));
            let compare = |field: &str, actual: &[f64], expected: &[f64], step| {
                assert_eq!(actual.len(), expected.len());
                for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 2e-8,
                        "{integrator}, step {step}, {field}[{i}]: native {expected}, got {actual}"
                    );
                }
            };
            for step in 0..12 {
                native.forward();
                exported.forward();
                rust.forward().unwrap();
                compare("acceleration", rust.qacc(), native.qacc(), step);
                compare("energy", &rust.energy(), &native.energy(), step);
                compare(
                    "exported acceleration",
                    exported.qacc(),
                    native.qacc(),
                    step,
                );
                native.step();
                exported.step();
                rust.step().unwrap();
                compare("position", rust.qpos(), native.qpos(), step);
                compare("velocity", rust.qvel(), native.qvel(), step);
                compare("exported velocity", exported.qvel(), native.qvel(), step);
                compare(
                    "plastic reference",
                    &rust.state(State::Plastic),
                    &native.state(State::Plastic),
                    step,
                );
            }
            native.reset();
            rust.reset();
            assert_eq!(rust.state(State::Plastic), native.state(State::Plastic));
        }
    }

    #[test]
    fn compiled_joint_dofs_keep_independent_damping_armature_and_friction() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for integrator in ["Euler", "implicitfast", "discrete"] {
            let xml = format!(
                r#"<mujoco>
                    <option integrator="{integrator}" gravity="0 0 0" timestep=".002"
                            solver="Newton" tolerance="1e-12">
                        <flag diagexact="enable"/>
                    </option>
                    <worldbody>
                        <body pos=".1 -.2 .27">
                            <joint type="free"/>
                            <inertial pos="0 0 0" mass="2" diaginertia=".19 .23 .28"/>
                        </body>
                        <body pos="0 .3 .6">
                            <joint type="ball"/>
                            <inertial pos="0 0 0" mass="1" diaginertia=".09 .10 .12"/>
                        </body>
                    </worldbody>
                </mujoco>"#
            );
            let source = library
                .load_bundle("dofs.xml", xml.as_bytes(), &assets)
                .unwrap();
            let mut bytes = source.to_hermetic_mjb().unwrap();
            let damping = [0.03, 0.14, 0., 0.12, 0.16, 0.037, 0.057, 0.092, 0.071];
            let armature = [0.31, 0.29, 0.27, 0.02, 0.03, 0.017, 0.04, 0.02, 0.027];
            let friction = [0.09, 0., 0.05, 0.03, 0., 0.02, 0.011, 0.03, 0.04];
            let polynomials: Vec<_> = (0..9)
                .flat_map(|i| [0.009 * i as f64, 0.0014 * (9 - i) as f64])
                .collect();
            let solref: Vec<_> = (0..9)
                .flat_map(|i| [0.012 + 0.002 * i as f64, 1.])
                .collect();
            let solimp: Vec<_> = (0..9)
                .flat_map(|i| [0.45 + 0.04 * i as f64, 0.95, 0.001, 0.5, 2.])
                .collect();
            let fields: [(&str, &[f64]); 6] = [
                ("dof_armature", &armature),
                ("dof_damping", &damping),
                ("dof_dampingpoly", &polynomials),
                ("dof_frictionloss", &friction),
                ("dof_solref", &solref),
                ("dof_solimp", &solimp),
            ];
            for (name, values) in fields {
                replace_doubles(&mut bytes, name, values);
            }
            // Native uses the compiled inertia diagonal for simple DOFs.
            let image = Image::read(&bytes).unwrap();
            let diagonal: Vec<_> = armature
                .into_iter()
                .enumerate()
                .map(|(dof, armature)| image.double("dof_M0", dof).unwrap() + armature)
                .collect();
            replace_doubles(&mut bytes, "dof_M0", &diagonal);
            let native_model = library.load_mjb(&bytes).unwrap();
            let rust_model = crate::Model::from_bytes("dofs.mjb", &bytes, &assets).unwrap();
            let exported = write(&read(&bytes).unwrap(), &native_model.scene()).unwrap();
            let exported_image = Image::read(&exported).unwrap();
            let original_image = Image::read(&bytes).unwrap();
            for (field, _) in fields {
                assert_eq!(
                    exported_image.arrays[field], original_image.arrays[field],
                    "{field}"
                );
            }
            let exported_model = library.load_mjb(&exported).unwrap();
            let mut native = native_model.make_data().unwrap();
            let mut exported = exported_model.make_data().unwrap();
            let mut rust = rust_model.make_data().unwrap();
            let initial = [0.44, -0.22, 0.67, -0.42, 0.32, 0.23, -0.31, 0.17, 0.53];
            for velocity in [native.qvel_mut(), exported.qvel_mut(), rust.qvel_mut()] {
                velocity.copy_from_slice(&initial);
            }
            for step in 0..12 {
                native.step();
                exported.step();
                rust.step().unwrap();
                for (field, actual, expected) in [
                    ("position", rust.qpos(), native.qpos()),
                    ("velocity", rust.qvel(), native.qvel()),
                    ("acceleration", rust.qacc(), native.qacc()),
                    ("exported acceleration", exported.qacc(), native.qacc()),
                ] {
                    for (dof, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (actual - expected).abs() < 2e-8,
                            "{integrator}, step {step}, {field}[{dof}]: native {expected}, got {actual}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn user_actuators_without_callbacks_match_native_defaults() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for integrator in ["Euler", "RK4", "implicitfast", "discrete"] {
            let xml = format!(
                r#"<mujoco>
                    <option integrator="{integrator}" gravity="0 0 0" timestep=".002"/>
                    <worldbody>
                        <body><joint name="a" type="slide" axis="1 0 0"/>
                            <inertial pos="0 0 0" mass="2" diaginertia=".1 .1 .1"/></body>
                        <body><joint name="b" type="slide" axis="0 1 0"/>
                            <inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/></body>
                        <body><joint name="c" type="hinge"/>
                            <inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/></body>
                    </worldbody>
                    <actuator>
                        <general name="gain" joint="a" gaintype="user" gainprm="7 8 9"
                                 biastype="user" biasprm="3 4 5"/>
                        <general name="multi" joint="b" dyntype="user" actdim="3" dynprm=".06"
                                 actearly="true" actrange="-.4 .4"/>
                        <general name="scalar" joint="c" dyntype="user" dynprm=".04"
                                 gaintype="user" biastype="user" gainprm="8" biasprm="4"/>
                    </actuator>
                    <sensor>
                        <actuatorfrc actuator="gain"/><actuatorfrc actuator="multi"/>
                        <actuatorfrc actuator="scalar"/>
                    </sensor>
                </mujoco>"#
            );
            let native = library
                .load_bundle("actuators.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = crate::Model::from_xml(&xml, &assets).unwrap();
            let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let imported = crate::Model::from_bytes(
                "actuators.mjb",
                &native.to_hermetic_mjb().unwrap(),
                &assets,
            )
            .unwrap();
            for (case, native, rust) in [
                ("XML", &native, &rust),
                ("Rust MJB", &exported, &rust),
                ("native MJB", &native, &imported),
            ] {
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                let initial = [0.61, -0.3, -0.55, 0.22];
                native.set_state(State::Activation, &initial).unwrap();
                rust.set_state(State::Activation, &initial).unwrap();
                for step in 0..12 {
                    let command = 0.25 + 0.01 * f64::from(step);
                    let controls = [command, 0.65, -0.2];
                    native.set_state(State::Control, &controls).unwrap();
                    rust.set_state(State::Control, &controls).unwrap();
                    native.step();
                    rust.step().unwrap();
                    assert_eq!(native.state(State::Activation), [0.4, -0.3, -0.4, 0.22]);
                    assert_eq!(
                        rust.state(State::Activation),
                        native.state(State::Activation)
                    );
                    for (field, actual, expected) in [
                        ("position", rust.qpos(), native.qpos()),
                        ("velocity", rust.qvel(), native.qvel()),
                        ("force", rust.sensordata(), &[command, -0.4, 0.22]),
                    ] {
                        assert_eq!(actual.len(), expected.len());
                        for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                            assert!(
                                (actual - expected).abs() < 1e-9,
                                "{integrator}, {case}, step {step}, {field}[{i}]: expected {expected}, got {actual}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Preserve the original MJB byte layout, including fields unknown to the compiler.
pub(crate) fn export_with_keyframes(model: &Model, original: &[u8]) -> Result<Vec<u8>, String> {
    let mut bytes = original.to_vec();
    let updates = model.keyframe_updates.borrow();
    if updates.is_empty() {
        return Ok(bytes);
    }
    let image = File::read(original)?;
    for (&index, key) in updates.iter() {
        for (field, values) in key.fields() {
            if values.is_empty() {
                continue;
            }
            let array = image.arrays[field];
            let width = std::mem::size_of_val(values);
            if model.keyframes.len().checked_mul(width) != Some(array.len()) {
                return Err(invalid(field));
            }
            let start = array.as_ptr().addr() - original.as_ptr().addr() + index * width;
            for (slot, value) in bytes[start..start + width].chunks_exact_mut(8).zip(values) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    Ok(bytes)
}
