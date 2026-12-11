//! Encode the supported Rust model in the MuJoCo 4.0.1 MJB layout.
mod bvh;
mod flex;
mod flex_order;
mod mesh_polygons;
mod skin;

use std::collections::BTreeMap;

use nalgebra::UnitQuaternion;

use super::{DISABLE_GRAVITY, PLUGIN_TEXT, custom, invalid, unsupported};
use crate::{
    JointKind, Shape,
    dynamics::{Data, ReferenceInertia},
    mjb_layout::*,
    mjcf::{
        ActuatorTransmission, DISABLE_ACTUATION, DISABLE_AUTORESET, DISABLE_CLAMP_CONTROL,
        DISABLE_CONSTRAINT, DISABLE_CONTACT, DISABLE_DAMPER, DISABLE_EQUALITY,
        DISABLE_EULER_DAMPING, DISABLE_FILTER_PARENT, DISABLE_FRICTION_LOSS, DISABLE_ISLAND,
        DISABLE_LIMIT, DISABLE_MIDPHASE, DISABLE_MULTICCD, DISABLE_REFSAFE, DISABLE_SPRING,
        DISABLE_WARMSTART, ENABLE_DIAGEXACT, ENABLE_ENERGY, ENABLE_FWDINV, ENABLE_INVDISCRETE,
        ENABLE_IPC, ENABLE_OVERRIDE, ENABLE_SLEEP, ENABLE_SPECULATIVE, EqualityKind,
        EqualityTargets, Integrator, LegacyArena, Model, Pose, Softness, SpatialWrap, TendonPath,
        Transmission, Vec3, body_signature,
    },
    scene::{KTX_CONTENT_TYPE, Scene},
    sensor::DISABLE_SENSOR,
    user_data::UserKind,
};

#[derive(Default)]
struct Image {
    sizes: BTreeMap<&'static str, usize>,
    arrays: BTreeMap<&'static str, Vec<u8>>,
    names: Vec<u8>,
    name_map: Vec<i32>,
}

impl Image {
    fn count(&mut self, key: &'static str, size: usize) {
        self.sizes.insert(key, size);
    }

    fn bytes(&mut self, key: &'static str, bytes: &[u8]) {
        self.arrays.entry(key).or_default().extend_from_slice(bytes);
    }

    fn flag(&mut self, key: &'static str, flag: bool) {
        self.bytes(key, &[u8::from(flag)]);
    }

    fn integers(&mut self, key: &'static str, values: &[i32]) {
        let bytes = self.arrays.entry(key).or_default();
        bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    }

    fn int(&mut self, key: &'static str, value: i32) {
        self.integers(key, &[value]);
    }

    fn doubles(&mut self, key: &'static str, values: &[f64]) {
        let bytes = self.arrays.entry(key).or_default();
        bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    }

    fn floats(&mut self, key: &'static str, values: &[f32]) {
        let bytes = self.arrays.entry(key).or_default();
        bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    }

    fn pose(&mut self, position: &'static str, orientation: &'static str, pose: &Pose) {
        self.doubles(position, pose.translation.vector.as_slice());
        self.rotation(orientation, &pose.rotation);
    }

    fn rotation(&mut self, field: &'static str, orientation: &UnitQuaternion<f64>) {
        let q = orientation.quaternion();
        self.doubles(field, &[q.w, q.i, q.j, q.k]);
    }

    fn names<'a>(&mut self, field: &'static str, names: impl IntoIterator<Item = &'a str>) {
        let names: Vec<_> = names.into_iter().collect();
        let mut map = vec![-1; 2 * names.len()];
        for (index, name) in names.into_iter().enumerate() {
            self.int(field, self.names.len() as i32);
            self.names.extend_from_slice(name.as_bytes());
            self.names.push(0);
            if !name.is_empty() {
                // MuJoCo uses the xor variant of DJB2 and linear probing.
                let hash = name.bytes().fold(5381_u64, |hash, byte| {
                    hash.wrapping_mul(33) ^ byte as i8 as i64 as u64
                });
                let mut slot = (hash % map.len() as u64) as usize;
                while map[slot] != -1 {
                    slot = (slot + 1) % map.len();
                }
                map[slot] = index as i32;
            }
        }
        self.name_map.extend(map);
    }

    fn finish(mut self, model: &Model) -> Result<Vec<u8>, String> {
        self.count("nnames", self.names.len());
        self.count("nnames_map", self.name_map.len());
        let arena = match model.arena_memory {
            Some(bytes) => bytes,
            None => self.automatic_arena(model.legacy_arena)?,
        };
        self.count("narena", arena);
        self.arrays.insert("names", self.names);
        self.arrays.insert(
            "names_map",
            self.name_map
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        );
        let mut sizes: Vec<_> = SIZES
            .iter()
            .map(|name| self.sizes.get(name).copied().unwrap_or(0))
            .collect();
        let mut arena_bytes = 0_usize;
        let mut arrays = Vec::new();
        for &(name, width, rows, cols, dimension) in ARRAYS {
            let size = sizes[rows]
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(dimension.map_or(1, |i| sizes[i])))
                .and_then(|n| n.checked_mul(width))
                .ok_or_else(|| invalid(name))?;
            arena_bytes = arena_bytes
                .next_multiple_of(64)
                .checked_add(size)
                .ok_or_else(|| invalid("nbuffer"))?;
            if let Some(bytes) = self.arrays.remove(name) {
                if bytes.len() != size {
                    return Err(format!(
                        "Invalid output size for MJB {name}: {} != {size}",
                        bytes.len()
                    ));
                }
                arrays.extend(bytes);
            } else {
                arrays.resize(arrays.len() + size, 0);
            }
        }
        if let Some(name) = self.arrays.keys().next() {
            return Err(format!("Unknown output MJB field {name}"));
        }
        let mut output = Vec::new();
        for value in [54321, 8, SIZES.len() as i32, 4_000_001, ARRAYS.len() as i32] {
            output.extend_from_slice(&value.to_le_bytes());
        }
        *sizes.last_mut().unwrap() = arena_bytes + 63;
        for (name, size) in SIZES.iter().zip(sizes) {
            let value = match *name {
                "njmax" => model
                    .legacy_arena
                    .constraint_rows
                    .map_or(-1, |size| size as i64),
                "nconmax" => model.legacy_arena.contacts.map_or(-1, |size| size as i64),
                _ => i64::try_from(size).map_err(|_| invalid(name))?,
            };
            output.extend_from_slice(&value.to_le_bytes());
        }
        output.extend_from_slice(&options(model));
        output.extend(arrays);
        Ok(output)
    }

    fn automatic_arena(&self, legacy: LegacyArena) -> Result<usize, String> {
        // MuJoCo 4.0.1's arena heuristic with optional legacy workspace sizes.
        // The dense DOF estimate also reserves space for models with flexes.
        const CONTACT_BYTES: u128 = 608; // Double-precision mjContact.
        const NUM: u128 = 8;
        const INT: u128 = 4;
        const MEGABYTE: u128 = 1 << 20;
        let contacts = legacy.contacts.unwrap_or(100) as u128;
        let rows = legacy.constraint_rows.unwrap_or(500) as u128;
        let count = |key| self.sizes.get(key).copied().unwrap_or(0) as u128;
        let nv = count("nv");
        let quadratic = rows + count("neq") + nv;
        let linear: u128 = [
            "nq", "nv", "nu", "na", "nbody", "njnt", "ngeom", "nsite", "neq", "ntendon", "nwrap",
        ]
        .into_iter()
        .map(count)
        .sum();
        let words = legacy.stack_words.map_or_else(
            || (5 * quadratic * quadratic + 20 * linear).max(1000),
            |words| words as u128,
        );
        let workspace = contacts * CONTACT_BYTES
            + rows * (8 * INT + 14 * NUM)
            + nv * 3 * INT
            + rows * nv * (2 * INT + 2 * NUM)
            + rows * rows * (INT + NUM);
        usize::try_from((words * NUM + workspace).next_multiple_of(MEGABYTE))
            .map_err(|_| invalid("narena"))
    }
}

fn options(model: &Model) -> [u8; RECORD_BYTES] {
    let mut options = [0; RECORD_BYTES];
    options[FLG_GRAVCOMP] = u8::from(model.has_gravity_compensation);
    options[FLG_SURFACE_VELOCITY] = u8::from(
        model
            .geoms
            .iter()
            .any(|geom| geom.surface_velocity != [0.; 6]),
    );
    options[FLG_ADHESION] = u8::from(
        model.geoms.iter().any(|geom| geom.adhesion != 0.)
            || model
                .contacts
                .explicit
                .iter()
                .any(|pair| pair.parameters.adhesion != 0.),
    );
    let overrides = &model.contacts.overrides;
    for (index, value) in [
        model.timestep,
        model.contacts.impedance_ratio,
        model.tolerance,
        model.ls_tolerance,
        model.noslip_tolerance,
        model.ccd_tolerance,
        model.sleep_tolerance,
        model.gravity.x,
        model.gravity.y,
        model.gravity.z,
        model.fluid.wind.x,
        model.fluid.wind.y,
        model.fluid.wind.z,
        model.magnetic.x,
        model.magnetic.y,
        model.magnetic.z,
        model.fluid.density,
        model.fluid.viscosity,
        overrides.softness.margin,
    ]
    .into_iter()
    .chain(overrides.softness.reference)
    .chain(overrides.softness.impedance)
    .chain(overrides.friction)
    .enumerate()
    {
        options[8 * index..8 * index + 8].copy_from_slice(&value.to_le_bytes());
    }
    let integrator: i32 = match model.integrator {
        Integrator::Euler => 0,
        Integrator::RungeKutta => 1,
        Integrator::Implicit => 2,
        Integrator::ImplicitFast => 3,
        Integrator::Discrete => 4,
    };
    for (offset, value) in [
        (OPT_integrator, integrator),
        (OPT_jacobian, model.jacobian_mode as i32),
        (OPT_cone, i32::from(model.contacts.elliptic)),
        (OPT_solver, model.solver as i32),
        (OPT_iterations, model.iterations as i32),
        (OPT_ls_iterations, model.ls_iterations as i32),
        (OPT_noslip_iterations, model.noslip_iterations as i32),
        (OPT_disableactuator, model.disabled_actuator_groups as i32),
        (
            OPT_enableflags,
            i32::from(overrides.enabled) * ENABLE_OVERRIDE
                | i32::from(model.exact_constraint_diagonal) * ENABLE_DIAGEXACT
                | i32::from(model.energy_enabled) * ENABLE_ENERGY
                | i32::from(model.forward_inverse_enabled) * ENABLE_FWDINV
                | i32::from(model.discrete_inverse_enabled) * ENABLE_INVDISCRETE
                | i32::from(model.ipc) * ENABLE_IPC
                | i32::from(model.sleep) * ENABLE_SLEEP
                | i32::from(model.speculative_enabled) * ENABLE_SPECULATIVE,
        ),
        (OPT_ccd_iterations, model.ccd_iterations as i32),
        (
            OPT_disableflags,
            i32::from(!model.sensors_enabled) * DISABLE_SENSOR
                | i32::from(!model.contacts.enabled) * DISABLE_CONTACT
                | i32::from(!model.constraints_enabled) * DISABLE_CONSTRAINT
                | i32::from(!model.equalities_enabled) * DISABLE_EQUALITY
                | i32::from(!model.contacts.filter_parent) * DISABLE_FILTER_PARENT
                | i32::from(!model.friction_loss_enabled) * DISABLE_FRICTION_LOSS
                | i32::from(!model.limits_enabled) * DISABLE_LIMIT
                | i32::from(!model.warmstart_enabled) * DISABLE_WARMSTART
                | i32::from(!model.islands_enabled) * DISABLE_ISLAND
                | i32::from(!model.springs_enabled) * DISABLE_SPRING
                | i32::from(!model.dampers_enabled) * DISABLE_DAMPER
                | i32::from(!model.euler_damping_enabled) * DISABLE_EULER_DAMPING
                | i32::from(!model.autoreset_enabled) * DISABLE_AUTORESET
                | i32::from(!model.midphase_enabled) * DISABLE_MIDPHASE
                | i32::from(!model.multiccd_enabled) * DISABLE_MULTICCD
                | i32::from(!model.nativeccd_enabled) * crate::mjcf::DISABLE_NATIVECCD
                | i32::from(!model.actuation_enabled) * DISABLE_ACTUATION
                | i32::from(!model.clamp_control) * DISABLE_CLAMP_CONTROL
                | i32::from(!model.reference_safety) * DISABLE_REFSAFE
                | i32::from(!model.gravity_enabled) * DISABLE_GRAVITY,
        ),
        (OPT_sdf_initpoints, model.sdf_initpoints),
        (OPT_sdf_iterations, model.sdf_iterations),
    ] {
        options[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    model
        .visual
        .encode(&mut options[VISUAL_START..STATISTIC_START]);
    let statistics = model.statistics;
    let values = [
        statistics.mean_inertia,
        statistics.mean_mass,
        statistics.mean_size,
        statistics.extent,
    ]
    .into_iter()
    .chain(statistics.center);
    for (i, value) in values.enumerate() {
        let offset = STATISTIC_START + i * 8;
        options[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    options
}

fn joint_code(kind: JointKind) -> i32 {
    match kind {
        JointKind::Free => 0,
        JointKind::Ball => 1,
        JointKind::Slide => 2,
        JointKind::Hinge => 3,
    }
}

fn passive_actuator_id(model: &Model, transmission: Transmission) -> i32 {
    let mut ids = model
        .actuators
        .iter()
        .enumerate()
        .filter_map(|(id, actuator)| {
            (actuator.transmission.target() == Some(transmission)
                && actuator.has_passive_properties())
            .then_some(id)
        });
    match (ids.next(), ids.next()) {
        (Some(_), Some(_)) => -2,
        (Some(id), None) => id as i32,
        _ => -1,
    }
}

fn tree(image: &mut Image, model: &Model, inertia: &ReferenceInertia) -> Vec<i32> {
    image.count(
        "ngravcomp",
        model
            .bodies
            .iter()
            .filter(|body| body.gravity_compensation > 0.)
            .count(),
    );
    let mut roots = vec![0_usize; model.bodies.len()];
    let mut body_tree = vec![-1; model.bodies.len()];
    let mut trees = Vec::<(usize, usize, usize, usize)>::new();
    let subtree_mass = model.subtree_masses();
    let mut dof_parent = Vec::<i32>::new();
    let mut dof_trees = Vec::<i32>::new();
    for (id, body) in model.bodies.iter().enumerate() {
        if id != 0 {
            roots[id] = if body.parent == 0 {
                id
            } else {
                roots[body.parent]
            };
            body_tree[id] = body_tree[body.parent];
        }
        let dofs: Vec<_> = model.joints[body.joints.clone()]
            .iter()
            .flat_map(|joint| joint.dofs())
            .collect();
        if body_tree[id] < 0 && !dofs.is_empty() {
            body_tree[id] = trees.len() as i32;
            trees.push((id, 0, dofs[0], 0));
        }
        if body_tree[id] >= 0 {
            let tree = &mut trees[body_tree[id] as usize];
            tree.1 += 1;
            tree.3 += dofs.len();
        }
        let geoms: Vec<_> = model
            .geoms
            .iter()
            .enumerate()
            .filter(|(_, geom)| geom.body == id)
            .collect();
        image.int("body_parentid", body.parent as i32);
        image.bytes("body_simple", &[body.simple]);
        image.int("body_rootid", roots[id] as i32);
        image.int("body_weldid", body.weld as i32);
        image.int("body_mocapid", body.mocap_id.map_or(-1, |id| id as i32));
        image.int("body_jntnum", body.joints.len() as i32);
        image.int(
            "body_jntadr",
            if body.joints.is_empty() {
                -1
            } else {
                body.joints.start as i32
            },
        );
        image.int("body_dofnum", dofs.len() as i32);
        image.int(
            "body_dofadr",
            dofs.first().map_or(-1, |&first| first as i32),
        );
        image.int("body_treeid", body_tree[id]);
        image.int("body_geomnum", geoms.len() as i32);
        image.int("body_geomadr", geoms.first().map_or(-1, |&(i, _)| i as i32));
        image.int("body_plugin", -1);
        image.int(
            "body_contype",
            geoms.iter().fold(0, |mask, (_, geom)| mask | geom.contype) as i32,
        );
        image.int(
            "body_conaffinity",
            geoms
                .iter()
                .fold(0, |mask, (_, geom)| mask | geom.conaffinity) as i32,
        );
        image.pose("body_pos", "body_quat", &body.pose);
        image.bytes("body_sameframe", &[body.inertia_frame as u8]);
        image.doubles("body_ipos", body.inertia.center.as_slice());
        let rotation = body.inertia.rotation.to_rotation_matrix();
        let principal = rotation.matrix().transpose() * body.inertia.tensor * rotation.matrix();
        image.rotation("body_iquat", &body.inertia.rotation);
        image.doubles("body_inertia", principal.diagonal().as_slice());
        image.doubles("body_mass", &[body.inertia.mass]);
        image.doubles("body_gravcomp", &[body.gravity_compensation]);
        image.doubles("body_subtreemass", &[subtree_mass[id]]);
        image.doubles("body_invweight0", &inertia.body_weights[id]);

        let previous = body.ancestors.len().saturating_sub(dofs.len());
        let mut parent = if previous == 0 {
            -1
        } else {
            body.ancestors[previous - 1] as i32
        };
        for index in body.joints.clone() {
            let joint = &model.joints[index];
            image.int("jnt_type", joint_code(joint.kind));
            image.int("jnt_group", joint.group);
            image.int("jnt_qposadr", joint.qpos as i32);
            image.int("jnt_dofadr", joint.dof as i32);
            image.int("jnt_bodyid", id as i32);
            image.int(
                "jnt_actuatorid",
                passive_actuator_id(model, Transmission::Joint(index)),
            );
            image.int(
                "jnt_plasticadr",
                joint.plastic_address.map_or(-1, |start| start as i32),
            );
            image.doubles("jnt_springyield", &[joint.spring_yield]);
            image.flag("jnt_limited", joint.range.is_some());
            image.flag("jnt_actfrclimited", joint.force_range.is_some());
            image.flag("jnt_actgravcomp", joint.actuator_gravity_compensation);
            image.doubles(
                "jnt_actfrcrange",
                &joint.force_range.unwrap_or(joint.inactive_force_range),
            );
            image.doubles("jnt_pos", joint.pos.as_slice());
            image.doubles("jnt_axis", joint.axis.as_slice());
            image.doubles("jnt_stiffness", &joint.stiffness[..1]);
            image.doubles("jnt_stiffnesspoly", &joint.stiffness[1..]);
            image.doubles("jnt_range", &joint.range.unwrap_or(joint.inactive_range));
            image.doubles("jnt_solref", &joint.softness.reference);
            image.doubles("jnt_solimp", &joint.softness.impedance);
            image.doubles("jnt_margin", &[joint.softness.margin]);
            for dof in joint.dofs() {
                let parameters = model.dofs[dof];
                image.int("dof_bodyid", id as i32);
                image.int("dof_jntid", index as i32);
                image.int("dof_parentid", parent);
                image.int("dof_treeid", body_tree[id]);
                image.doubles("dof_length", &[model.dof_lengths[dof]]);
                image.doubles("dof_M0", &[inertia.diagonal[dof]]);
                image.doubles("dof_invweight0", &[inertia.inverse_weight[dof]]);
                image.doubles("dof_armature", &[parameters.armature]);
                image.doubles("dof_damping", &parameters.damping[..1]);
                image.doubles("dof_dampingpoly", &parameters.damping[1..]);
                image.doubles("dof_frictionloss", &[parameters.friction_loss]);
                image.doubles("dof_solref", &parameters.friction.reference);
                image.doubles("dof_solimp", &parameters.friction.impedance);
                dof_parent.push(parent);
                dof_trees.push(body_tree[id]);
                parent = dof as i32;
            }
        }
    }
    image.count("ntree", trees.len());
    for (body, body_count, dof, dof_count) in trees {
        image.int("tree_bodyadr", body as i32);
        image.int("tree_bodynum", body_count as i32);
        image.int("tree_dofadr", dof as i32);
        image.int("tree_dofnum", dof_count as i32);
        image.int("tree_sleep_policy", model.bodies[body].sleep as i32);
    }
    sparse(image, model, &dof_parent);
    dof_trees
}

fn sparse(image: &mut Image, model: &Model, parents: &[i32]) {
    let mut simple = vec![0; parents.len()];
    for body in &model.bodies {
        if body.simple != 0 {
            for dof in model.joints[body.joints.clone()]
                .iter()
                .flat_map(|joint| joint.dofs())
            {
                simple[dof] = 1;
            }
        }
    }
    let mut consecutive = 0;
    for value in simple.iter_mut().rev() {
        consecutive = if *value != 0 { consecutive + 1 } else { 0 };
        *value = consecutive;
    }
    image.integers("dof_simplenum", &simple);
    let mut lower_rows = Vec::new();
    let mut symmetric_rows = vec![Vec::new(); parents.len()];
    let mut lower_start = 0;
    let mut uncompressed_start = 0;
    for row in 0..parents.len() {
        let mut columns = vec![row as i32];
        let mut column = parents[row];
        while column >= 0 {
            columns.push(column);
            symmetric_rows[column as usize].push(row as i32);
            column = parents[column as usize];
        }
        image.int("dof_Madr", uncompressed_start);
        let uncompressed_width = columns.len() as i32;
        symmetric_rows[row].extend(columns.iter().copied());
        if simple[row] != 0 {
            columns.truncate(1);
        }
        image.int("M_rowadr", lower_start);
        image.int("M_rownnz", columns.len() as i32);
        columns.reverse();
        image.integers("M_colind", &columns);
        image.integers(
            "mapM2M",
            &(uncompressed_start..uncompressed_start + columns.len() as i32)
                .rev()
                .collect::<Vec<_>>(),
        );
        lower_rows.push((lower_start, columns));
        lower_start += lower_rows.last().unwrap().1.len() as i32;
        uncompressed_start += uncompressed_width;
    }
    image.count("nM", uncompressed_start as usize);
    image.count("nC", lower_start as usize);
    let mut symmetric_start = 0;
    for (row, columns) in symmetric_rows.iter_mut().enumerate() {
        columns.sort_unstable();
        image.int("D_rowadr", symmetric_start);
        image.int(
            "D_diag",
            columns.binary_search(&(row as i32)).unwrap() as i32,
        );
        image.int("D_rownnz", columns.len() as i32);
        image.integers("D_colind", columns);
        for (position, &column) in columns.iter().enumerate() {
            let upper = row.max(column as usize);
            let lower = row.min(column as usize);
            let (start, indices) = &lower_rows[upper];
            if let Ok(index) = indices.binary_search(&(lower as i32)) {
                image.int("mapM2D", start + index as i32);
                if column <= row as i32 {
                    image.int("mapD2M", symmetric_start + position as i32);
                }
            } else {
                image.int("mapM2D", -1);
            }
        }
        symmetric_start += columns.len() as i32;
    }
    image.count("nD", symmetric_start as usize);

    let mut body_columns = 0;
    for (id, body) in model.bodies.iter().enumerate() {
        let mut columns = body.ancestors.clone();
        for (child, item) in model.bodies.iter().enumerate().skip(id + 1) {
            let mut parent = child;
            while parent > id {
                parent = model.bodies[parent].parent;
            }
            if parent == id {
                columns.extend(
                    model.joints[item.joints.clone()]
                        .iter()
                        .flat_map(|joint| joint.dofs()),
                );
            }
        }
        image.int("B_rowadr", body_columns as i32);
        image.int("B_rownnz", columns.len() as i32);
        body_columns += columns.len();
        image.integers(
            "B_colind",
            &columns
                .into_iter()
                .map(|column| column as i32)
                .collect::<Vec<_>>(),
        );
    }
    image.count("nB", body_columns);
}

fn geom_aabb(model: &Model, geom: &crate::mjcf::Geom) -> [f64; 6] {
    let size = geom.size;
    match geom.shape {
        Shape::Plane => [0., 0., -5e9, 1e10, 1e10, 5e9],
        Shape::HeightField(id) => {
            let [x, y, top, base] = model.heightfields[id].size;
            [0., 0., (top - base) * 0.5, x, y, (top + base) * 0.5]
        }
        Shape::Mesh(id) => {
            let frame = &model.mesh_frames[id];
            let center = (frame.min + frame.max) * 0.5;
            let half = (frame.max - frame.min) * 0.5;
            [center.x, center.y, center.z, half.x, half.y, half.z]
        }
        Shape::Sphere => [0., 0., 0., size.x, size.x, size.x],
        Shape::Cylinder => [0., 0., 0., size.x, size.x, size.y],
        Shape::Capsule => [0., 0., 0., size.x, size.x, size.x + size.y],
        _ => [0., 0., 0., size.x, size.y, size.z],
    }
}

fn geometry(image: &mut Image, model: &Model, scene: &Scene) {
    let (mut vertices, mut faces, mut normals, mut texcoords) = (0, 0, 0, 0);
    let mut bvh_nodes = bvh::write_bodies(image, model);
    let mut octree_nodes = 0;
    let mut graph_words = 0;
    let mut polygons = mesh_polygons::Offsets::default();
    for ((mesh, attributes), frame) in scene
        .meshes
        .iter()
        .zip(&scene.mesh_attributes)
        .zip(&model.mesh_frames)
    {
        image.int("mesh_vertadr", vertices as i32);
        image.int("mesh_vertnum", mesh.vertices.len() as i32);
        image.int("mesh_faceadr", faces as i32);
        image.int("mesh_facenum", mesh.faces.len() as i32);
        image.int("mesh_normaladr", normals as i32);
        image.int("mesh_normalnum", attributes.normals.len() as i32);
        image.int(
            "mesh_texcoordadr",
            if attributes.texcoords.is_empty() {
                -1
            } else {
                texcoords as i32
            },
        );
        image.int("mesh_texcoordnum", attributes.texcoords.len() as i32);
        bvh_nodes += bvh::write_mesh(image, mesh, bvh_nodes);
        polygons.write(image, mesh.vertices.len(), &frame.polygons);
        image.int("mesh_pathadr", -1);
        if let Some(support) = &frame.support {
            image.int("mesh_graphadr", graph_words as i32);
            image.integers("mesh_graph", &support.graph);
            image.integers("mesh_extrema", &support.extrema);
            graph_words += support.graph.len();
        } else {
            image.int("mesh_graphadr", -1);
            image.integers("mesh_extrema", &[0; 27]);
        }
        image.int(
            "mesh_octadr",
            if frame.octree.is_empty() {
                -1
            } else {
                octree_nodes as i32
            },
        );
        image.int("mesh_octnum", frame.octree.len() as i32);
        for node in &frame.octree {
            image.int("oct_depth", node.depth);
            image.integers("oct_child", &node.children);
            image.doubles("oct_aabb", &node.bounds);
            image.doubles("oct_coeff", &node.coefficients);
        }
        octree_nodes += frame.octree.len();
        image.doubles("mesh_scale", frame.scale.as_slice());
        image.pose("mesh_pos", "mesh_quat", &frame.pose);
        for vertex in &mesh.vertices {
            image.floats("mesh_vert", vertex.cast::<f32>().as_slice());
        }
        for normal in &attributes.normals {
            image.floats("mesh_normal", normal);
        }
        for texcoord in &attributes.texcoords {
            image.floats("mesh_texcoord", texcoord);
        }
        for (index, face) in mesh.faces.iter().enumerate() {
            image.integers("mesh_face", &face.map(|index| index as i32));
            image.integers("mesh_facenormal", &attributes.face_normals[index]);
            image.integers("mesh_facetexcoord", &attributes.face_texcoords[index]);
        }
        vertices += mesh.vertices.len();
        faces += mesh.faces.len();
        normals += attributes.normals.len();
        texcoords += attributes.texcoords.len();
    }
    image.count("nmeshvert", vertices);
    image.count("nmeshface", faces);
    image.count("nmeshnormal", normals);
    image.count("nmeshtexcoord", texcoords);
    image.count("nbvh", bvh_nodes);
    image.count("nbvhstatic", bvh_nodes);
    image.count("noct", octree_nodes);
    image.count("nmeshgraph", graph_words);
    polygons.finish(image);
    let mut samples = 0;
    for field in &model.heightfields {
        image.doubles("hfield_size", &field.size);
        image.int("hfield_nrow", field.rows as i32);
        image.int("hfield_ncol", field.cols as i32);
        image.int("hfield_adr", samples as i32);
        image.int("hfield_pathadr", -1);
        image.floats("hfield_data", field.elevations());
        samples += field.elevations().len();
    }
    image.count("nhfielddata", samples);
    for geom in &model.geoms {
        let size = geom.size;
        let radius = model.geom_radius(geom);
        let data = match geom.shape {
            Shape::Mesh(id) | Shape::HeightField(id) => id as i32,
            _ => -1,
        };
        image.int("geom_type", geom.shape.mujoco_type());
        image.int("geom_bodyid", geom.body as i32);
        image.int("geom_dataid", data);
        image.int("geom_matid", geom.material.map_or(-1, |id| id as i32));
        image.int("geom_plugin", -1);
        image.int("geom_group", geom.group as i32);
        image.flag("geom_castshadow", geom.cast_shadow);
        image.int("geom_contype", geom.contype as i32);
        image.int("geom_conaffinity", geom.conaffinity as i32);
        image.int("geom_condim", geom.condim as i32);
        image.int("geom_priority", geom.priority);
        image.doubles("geom_size", size.as_slice());
        image.doubles("geom_rbound", &[radius]);
        image.doubles("geom_aabb", &geom_aabb(model, geom));
        image.pose("geom_pos", "geom_quat", &geom.pose);
        image.bytes("geom_sameframe", &[geom.same_frame as u8]);
        image.doubles("geom_friction", &geom.friction);
        let Softness {
            reference,
            impedance,
            margin,
        } = geom.softness;
        image.doubles("geom_solref", &reference);
        image.doubles("geom_solimp", &impedance);
        image.doubles("geom_margin", &[margin]);
        image.doubles("geom_solmix", &[geom.solmix]);
        image.doubles("geom_gap", &[geom.gap]);
        image.doubles("geom_adhesion", &[geom.adhesion]);
        image.doubles("geom_surfacevel", &geom.surface_velocity);
        image.doubles(
            "geom_fluid",
            &geom.fluid.map_or([0.; 12], |fluid| fluid.to_mjb()),
        );
        image.floats("geom_rgba", &geom.rgba);
    }
    for (id, site) in model.sites.iter().enumerate() {
        image.int("site_type", site.shape.mujoco_type());
        image.int(
            "site_dataid",
            match site.shape {
                Shape::Mesh(id) => id as i32,
                _ => -1,
            },
        );
        image.int("site_bodyid", site.body as i32);
        image.int("site_matid", site.material.map_or(-1, |id| id as i32));
        image.int("site_group", site.group as i32);
        image.pose("site_pos", "site_quat", &site.pose);
        image.bytes("site_sameframe", &[model.site_frames[id] as u8]);
        image.doubles("site_size", site.size.as_slice());
        image.floats("site_rgba", &site.rgba);
    }
    let mut offset = 0_i64;
    let ktx_content_type = if scene.textures.iter().any(|texture| texture.ktx) {
        image.bytes("paths", b"\0");
        image.bytes("paths", KTX_CONTENT_TYPE.as_bytes());
        image.bytes("paths", b"\0");
        image.count("npaths", KTX_CONTENT_TYPE.len() + 2);
        1
    } else {
        -1
    };
    for texture in &scene.textures {
        image.int("tex_type", texture.kind as i32);
        image.int("tex_colorspace", texture.color_space as i32);
        image.int("tex_width", texture.width as i32);
        image.int("tex_height", texture.height as i32);
        image.int("tex_nchannel", i32::from(texture.channels));
        image.int("tex_pathadr", -1);
        image.int(
            "tex_contenttypeadr",
            if texture.ktx { ktx_content_type } else { -1 },
        );
        image.bytes("tex_adr", &offset.to_le_bytes());
        image.bytes("tex_data", texture.pixels());
        offset += texture.pixels().len() as i64;
    }
    image.count("ntex", scene.textures.len());
    image.count("ntexdata", offset as usize);
    for material in &scene.materials {
        image.integers(
            "mat_texid",
            &material.textures.map(|id| id.map_or(-1, |id| id as i32)),
        );
        image.flag("mat_texuniform", material.uniform);
        image.floats("mat_texrepeat", &material.repeat);
        image.floats("mat_rgba", &material.rgba);
        image.floats("mat_emission", &[material.emission]);
        image.floats("mat_specular", &[material.specular]);
        image.floats("mat_shininess", &[material.shininess]);
        image.floats("mat_reflectance", &[material.reflectance]);
        image.floats("mat_metallic", &[material.metallic]);
        image.floats("mat_roughness", &[material.roughness]);
    }
    image.count("nmat", scene.materials.len());
    for (camera, rig) in model.cameras.iter().zip(&model.camera_placements) {
        let placement = &rig.placement;
        image.int("cam_mode", placement.mode as i32);
        image.int("cam_bodyid", camera.body as i32);
        image.int(
            "cam_targetbodyid",
            placement.target.map_or(-1, |id| id as i32),
        );
        image.pose("cam_pos", "cam_quat", &camera.pose);
        image.doubles("cam_pos0", placement.offset.as_slice());
        image.doubles("cam_poscom0", placement.offset_com.as_slice());
        let rotation = rig.rotation0.to_rotation_matrix();
        let row_major: [f64; 9] = std::array::from_fn(|i| rotation[(i / 3, i % 3)]);
        image.doubles("cam_mat0", &row_major);
        image.int("cam_projection", i32::from(camera.orthographic));
        image.doubles("cam_fovy", &[camera.fovy]);
        image.doubles("cam_ipd", &[camera.ipd]);
        image.integers("cam_resolution", &camera.resolution);
        image.int("cam_output", camera.output);
        image.floats("cam_sensorsize", &camera.intrinsics.sensor_size);
        let [fx, fy] = camera.intrinsics.focal_length;
        let [cx, cy] = camera.intrinsics.principal_point;
        image.floats("cam_intrinsic", &[fx, fy, cx, cy]);
    }
    for (light, rig) in model.lights.iter().zip(&model.light_placements) {
        let placement = &rig.placement;
        image.int("light_mode", placement.mode as i32);
        image.int("light_bodyid", light.body as i32);
        image.int(
            "light_targetbodyid",
            placement.target.map_or(-1, |id| id as i32),
        );
        image.int("light_texid", light.texture.map_or(-1, |id| id as i32));
        image.int("light_type", light.kind as i32);
        image.flag("light_active", rig.active);
        image.flag("light_castshadow", light.cast_shadow);
        image.doubles("light_pos", light.position.as_slice());
        image.doubles("light_dir", light.direction.as_slice());
        image.doubles("light_pos0", placement.offset.as_slice());
        image.doubles("light_poscom0", placement.offset_com.as_slice());
        image.doubles("light_dir0", rig.direction0.as_slice());
        image.floats("light_ambient", &light.ambient);
        image.floats("light_diffuse", &light.diffuse);
        image.floats("light_specular", &light.specular);
        image.floats("light_attenuation", &light.attenuation);
        image.floats("light_cutoff", &[light.cutoff]);
        image.floats("light_softness", &[light.softness]);
        image.floats("light_exponent", &[light.exponent]);
        image.floats("light_intensity", &[light.intensity]);
        image.floats("light_range", &[light.range]);
        image.floats("light_bulbradius", &[light.bulb_radius]);
    }
}

fn actuators(
    image: &mut Image,
    model: &Model,
    inertia: &ReferenceInertia,
) -> Result<usize, String> {
    // Match the three controllers' registration order in the standard 4.0.1 distribution.
    // The Rust loader uses the embedded definitions and does not depend on these slots.
    let mut plugin_state = 0;
    let mut attributes = Vec::new();
    for plugin in model.plugins.values() {
        let (slot, keys): (i32, &[&str]) = match plugin.kind.as_str() {
            "mujoco_world.osc" => (
                7,
                &[
                    "joints", "outputs", "controls", "site", "limits", "kp", "damping", "null_kp",
                    "coupled",
                ],
            ),
            "mujoco_world.parallel_gripper" => (
                8,
                &[
                    "joints", "outputs", "controls", "ranges", "kp", "kv", "force",
                ],
            ),
            "mujoco_world.kinematic_position" => (9, &["joints", "outputs", "kp", "kv"]),
            _ => return Err(unsupported("actuator plugin")),
        };
        let state_count = if slot == 7 {
            plugin.config["joints"].split_ascii_whitespace().count()
        } else {
            0
        };
        image.int("plugin", slot);
        image.int("plugin_stateadr", plugin_state as i32);
        image.int("plugin_statenum", state_count as i32);
        plugin_state += state_count;
        image.int("plugin_attradr", attributes.len() as i32);
        for key in keys {
            if let Some(value) = plugin.config.get(*key) {
                attributes.extend_from_slice(value.as_bytes());
            }
            attributes.push(0);
        }
    }
    image.count("npluginstate", plugin_state);
    image.count("npluginattr", attributes.len());
    image.bytes("plugin_attr", &attributes);

    let mut moments = 0;
    let mut history_address = 0usize;
    for actuator in &model.actuators {
        let instance = actuator.instance.as_ref().map_or(-1, |name| {
            model
                .plugins
                .keys()
                .position(|instance| instance == name)
                .unwrap() as i32
        });
        image.int("actuator_plugin", instance);
        image.int("actuator_ctrladr", actuator.control_start as i32);
        image.int("actuator_ctrlnum", actuator.control_count() as i32);
        image.int("actuator_ctrlspec", actuator.control_spec);
        image.int("actuator_outadr", actuator.output_start as i32);
        image.int("actuator_outnum", actuator.outputs().len() as i32);
        let activation = actuator.activation.as_ref();
        image.int(
            "actuator_actadr",
            activation
                .filter(|state| state.count > 0)
                .map_or(-1, |state| state.index as i32),
        );
        image.int(
            "actuator_actnum",
            activation.map_or(0, |state| state.count as i32),
        );
        image.int(
            "actuator_dyntype",
            activation.map_or(0, |state| state.kind as i32),
        );
        let mut default_parameters = [0.; 10];
        if actuator.gain_kind != crate::mjcf::GainKind::Pid {
            default_parameters[0] = 1.;
        }
        image.doubles(
            "actuator_dynprm",
            activation.map_or(&default_parameters, |state| &state.parameters),
        );
        let range = activation.and_then(|state| state.range);
        image.flag("actuator_actlimited", range.is_some());
        image.doubles("actuator_actrange", &range.unwrap_or([0.; 2]));
        image.flag(
            "actuator_actearly",
            activation.is_some_and(|state| state.early),
        );
        let sampling = actuator.sampling;
        let history_size = sampling.size(actuator.control_count());
        image.integers(
            "actuator_history",
            &[sampling.samples, sampling.interpolation],
        );
        image.int(
            "actuator_historyadr",
            if history_size > 0 {
                i32::try_from(history_address).map_err(|_| invalid("actuator_historyadr"))?
            } else {
                -1
            },
        );
        image.doubles("actuator_delay", &[sampling.delay]);
        history_address = history_address
            .checked_add(history_size)
            .ok_or_else(|| invalid("nhistory"))?;
        let chain = |site: usize| model.bodies[model.sites[site].body].ancestors.as_slice();
        let (code, first, second, crank_length, width) = match actuator.transmission {
            ActuatorTransmission::Joint { id, parent } => (
                i32::from(parent),
                id,
                None,
                0.,
                model.joints[id].dofs().len(),
            ),
            ActuatorTransmission::Tendon(id) => {
                (3, id, None, 0., model.tendons[id].path.columns(model).len())
            }
            ActuatorTransmission::Body(id) => (5, id, None, 0., model.nv),
            ActuatorTransmission::BallOrientation(id) => (6, id, None, 0., 3),
            ActuatorTransmission::SiteOrientation { site, reference } => {
                (6, site, Some(reference), 0., 3 * model.nv)
            }
            ActuatorTransmission::Site { site, reference } => {
                let first = chain(site);
                let other = reference.map_or(&[][..], chain);
                let common = first
                    .iter()
                    .filter(|dof| other.binary_search(dof).is_ok())
                    .count();
                (
                    4,
                    site,
                    reference,
                    0.,
                    first.len() + other.len() - 2 * common,
                )
            }
            ActuatorTransmission::SliderCrank {
                crank,
                slider,
                length,
            } => {
                let first = chain(crank);
                let other = chain(slider);
                let extra = other
                    .iter()
                    .filter(|dof| first.binary_search(dof).is_err())
                    .count();
                (2, crank, Some(slider), length, first.len() + extra)
            }
        };
        moments += width;
        image.int("actuator_trntype", code);
        image.int("actuator_group", actuator.group);
        image.integers(
            "actuator_trnid",
            &[first as i32, second.map_or(-1, |id| id as i32)],
        );
        image.doubles("actuator_cranklength", &[crank_length]);
        for (row, output) in actuator.outputs().enumerate() {
            image.doubles("actuator_length0", &[inertia.actuator_length[output]]);
            let acceleration = if row == 0 {
                actuator
                    .reference_acceleration
                    .unwrap_or(inertia.actuator_acceleration[output])
            } else {
                inertia.actuator_acceleration[output]
            };
            image.doubles("actuator_acc0", &[acceleration]);
            image.doubles("actuator_lengthrange", &actuator.length_ranges[row]);
            image.doubles("actuator_gear", &actuator.gear);
        }
        for limit in &actuator.control_limits[..actuator.control_count()] {
            image.flag("actuator_ctrllimited", limit.is_some());
            image.doubles("actuator_ctrlrange", &limit.unwrap_or([0.; 2]));
        }
        image.flag("actuator_forcelimited", actuator.force_range.is_some());
        image.doubles(
            "actuator_forcerange",
            &actuator.force_range.unwrap_or([0.; 2]),
        );
        image.int("actuator_gaintype", actuator.gain_kind as i32);
        image.int("actuator_biastype", actuator.bias_kind as i32);
        image.doubles("actuator_gainprm", &actuator.gain);
        image.doubles("actuator_biasprm", &actuator.bias);
        image.doubles("actuator_damping", &actuator.damping[..1]);
        image.doubles("actuator_dampingpoly", &actuator.damping[1..]);
        image.doubles("actuator_armature", &[actuator.armature]);
    }
    image.count("nJmom", moments);
    Ok(history_address)
}

fn tendons(image: &mut Image, model: &Model, inertia: &ReferenceInertia, dof_trees: &[i32]) {
    image.count("ntendon", model.tendons.len());
    let mut wrap_offset = 0;
    let mut jacobian_offset = 0;
    for (id, tendon) in model.tendons.iter().enumerate() {
        let mut trees = Vec::new();
        let mut add_tree = |tree| {
            if tree >= 0 && !trees.contains(&tree) {
                trees.push(tree);
            }
        };
        image.int("tendon_adr", wrap_offset);
        let wraps = match &tendon.path {
            TendonPath::Fixed(terms) => {
                image.int("tendon_type", 0);
                for &(joint, coefficient) in terms {
                    image.int("wrap_type", 1);
                    image.int("wrap_objid", joint as i32);
                    image.doubles("wrap_prm", &[coefficient]);
                    add_tree(dof_trees[model.joints[joint].dof]);
                }
                terms.len()
            }
            TendonPath::Spatial(path) => {
                image.int("tendon_type", 1);
                for &wrap in path {
                    let (code, target, parameter) = match wrap {
                        SpatialWrap::Pulley(divisor) => (2, -1, divisor),
                        SpatialWrap::Site(site) => (3, site as i32, 0.),
                        SpatialWrap::Geom { id, side } => (
                            if model.geoms[id].shape == Shape::Sphere {
                                4
                            } else {
                                5
                            },
                            id as i32,
                            side.map_or(-1., |site| site as f64),
                        ),
                    };
                    image.int("wrap_type", code);
                    image.int("wrap_objid", target);
                    image.doubles("wrap_prm", &[parameter]);
                }
                for body in tendon.path.body_ids(model) {
                    if let Some(&dof) = model.bodies[body].ancestors.first() {
                        add_tree(dof_trees[dof]);
                    }
                }
                path.len()
            }
        };
        image.int("tendon_num", wraps as i32);
        wrap_offset += wraps as i32;
        let columns: Vec<_> = tendon
            .path
            .columns(model)
            .into_iter()
            .map(|dof| dof as i32)
            .collect();
        image.int("ten_J_rowadr", jacobian_offset);
        image.int("ten_J_rownnz", columns.len() as i32);
        image.integers("ten_J_colind", &columns);
        jacobian_offset += columns.len() as i32;
        image.int("tendon_matid", tendon.material.map_or(-1, |id| id as i32));
        image.int(
            "tendon_actuatorid",
            passive_actuator_id(model, Transmission::Tendon(id)),
        );
        image.int(
            "tendon_plasticadr",
            tendon.plastic_address.map_or(-1, |start| start as i32),
        );
        image.doubles("tendon_springyield", &[tendon.spring_yield]);
        image.int("tendon_group", tendon.group as i32);
        image.int("tendon_treenum", trees.len() as i32);
        image.integers(
            "tendon_treeid",
            &[
                trees.first().copied().unwrap_or(-1),
                trees.get(1).copied().unwrap_or(-1),
            ],
        );
        image.flag("tendon_limited", tendon.range.is_some());
        image.flag("tendon_actfrclimited", tendon.force_range.is_some());
        image.doubles("tendon_range", &tendon.range.unwrap_or([0.; 2]));
        image.doubles("tendon_actfrcrange", &tendon.force_range.unwrap_or([0.; 2]));
        image.doubles("tendon_solref_lim", &tendon.limit.reference);
        image.doubles("tendon_solimp_lim", &tendon.limit.impedance);
        image.doubles("tendon_solref_fri", &tendon.friction.reference);
        image.doubles("tendon_solimp_fri", &tendon.friction.impedance);
        image.doubles("tendon_margin", &[tendon.limit.margin]);
        image.doubles("tendon_stiffness", &tendon.stiffness[..1]);
        image.doubles("tendon_stiffnesspoly", &tendon.stiffness[1..]);
        image.doubles("tendon_damping", &tendon.damping[..1]);
        image.doubles("tendon_dampingpoly", &tendon.damping[1..]);
        image.doubles("tendon_frictionloss", &[tendon.friction_loss]);
        image.doubles("tendon_armature", &[tendon.armature]);
        image.doubles("tendon_lengthspring", &inertia.tendons[id].spring_range);
        image.doubles("tendon_length0", &[inertia.tendons[id].length]);
        image.doubles("tendon_invweight0", &[inertia.tendons[id].weight]);
        image.doubles("tendon_width", &[tendon.width]);
        image.floats("tendon_rgba", &tendon.rgba);
    }
    image.count("nJten", jacobian_offset as usize);
    image.count("nwrap", wrap_offset as usize);
}

fn sensors(image: &mut Image, model: &Model, mut history_address: usize) -> Result<(), String> {
    image.count("nsensor", model.sensors.len());
    image.count("nsensordata", model.sensor_values);
    for sensor in &model.sensors {
        let metadata = sensor.kind.metadata();
        image.int("sensor_type", metadata.code);
        image.int("sensor_datatype", sensor.datatype());
        image.int("sensor_needstage", sensor.stage());
        image.int("sensor_objtype", sensor.object.kind as i32);
        image.int("sensor_objid", sensor.object.id as i32);
        image.int(
            "sensor_reftype",
            sensor.reference.map_or(0, |object| object.kind as i32),
        );
        image.int(
            "sensor_refid",
            sensor.reference.map_or(-1, |object| object.id as i32),
        );
        image.int("sensor_dim", sensor.dimension() as i32);
        image.integers("sensor_intprm", &sensor.int_parameters);
        image.int("sensor_adr", sensor.address as i32);
        image.doubles("sensor_cutoff", &[sensor.cutoff]);
        image.doubles("sensor_noise", &[sensor.noise]);
        let sampling = sensor.sampling;
        let history_size = sampling.size(sensor.dimension());
        image.integers(
            "sensor_history",
            &[sampling.samples, sampling.interpolation],
        );
        image.int(
            "sensor_historyadr",
            if history_size > 0 {
                i32::try_from(history_address).map_err(|_| invalid("sensor_historyadr"))?
            } else {
                -1
            },
        );
        image.doubles("sensor_delay", &[sampling.delay]);
        image.doubles("sensor_interval", &sampling.interval);
        history_address = history_address
            .checked_add(history_size)
            .ok_or_else(|| invalid("nhistory"))?;
        image.int("sensor_plugin", -1);
    }
    image.count("nhistory", history_address);
    Ok(())
}

pub(crate) fn write(model: &Model, scene: &Scene) -> Result<Vec<u8>, String> {
    let mut image = Image::default();
    let mut custom_text = scene.custom.text.clone();
    if !model.plugins.is_empty() {
        let metadata = serde_json::to_string(&model.plugins).map_err(|e| e.to_string())?;
        if let Some((_, text)) = custom_text.iter_mut().find(|(name, _)| name == PLUGIN_TEXT) {
            *text = metadata;
        } else {
            custom_text.push((PLUGIN_TEXT.into(), metadata));
        }
    }
    for (field, count) in [
        ("nq", model.qpos0.len()),
        ("nv", model.nv),
        ("nbody", model.bodies.len()),
        ("nmocap", model.nmocap),
        ("njnt", model.joints.len()),
        ("ngeom", model.geoms.len()),
        ("nsite", model.sites.len()),
        ("ncam", model.cameras.len()),
        ("nlight", model.lights.len()),
        ("nmesh", scene.meshes.len()),
        ("nhfield", model.heightfields.len()),
        ("nu", model.nu),
        ("na", model.na),
        ("nuserdata", model.nuserdata),
        ("nactuator", model.actuators.len()),
        ("nout", model.output_count()),
        ("nkey", model.keyframes.len()),
        ("neq", model.equalities.len()),
        ("npair", model.contacts.explicit.len()),
        ("nexclude", model.contacts.excludes.len()),
        (
            "nemax",
            model
                .equalities
                .iter()
                .map(|equality| match equality.kind {
                    EqualityKind::Scalar { .. } => 1,
                    EqualityKind::Spatial { weld: None, .. } => 3,
                    EqualityKind::Spatial { weld: Some(_), .. } => 7,
                    EqualityKind::FlexEdges(id) => model.flexes[id].active_edges.len(),
                    EqualityKind::FlexStrain { flex, element } => {
                        let grid = model.flexes[flex].grid.as_ref().unwrap();
                        let element = &grid.elements[element];
                        element.strain_modes.len() / (3 * element.nodes.len())
                    }
                })
                .sum(),
        ),
        ("nplugin", model.plugins.len()),
        ("npaths", 1),
        ("nplastic", model.nplastic),
    ] {
        image.count(field, count);
    }
    image.doubles("qpos0", &model.qpos0);
    image.doubles("qpos_spring", &model.qpos_spring);
    let inertia = Data::reference_inertia(model)?;
    let dof_trees = tree(&mut image, model, &inertia);
    geometry(&mut image, model, scene);
    flex::write(&mut image, model)?;
    flex_order::write(&mut image, model);
    skin::write(&mut image, &scene.skins)?;
    tendons(&mut image, model, &inertia, &dof_trees);
    let actuator_history_size = actuators(&mut image, model, &inertia)?;
    sensors(&mut image, model, actuator_history_size)?;
    for kind in UserKind::ALL {
        let (object_count, width, array) = kind.fields();
        let rows = &scene.user_data.0[kind as usize];
        if image.sizes.get(object_count).copied().unwrap_or(0) != rows.count {
            return Err(invalid(array));
        }
        image.count(width, rows.width);
        image.doubles(array, &rows.values);
    }
    for pair in &model.contacts.explicit {
        let [first, second] = pair.geoms;
        let parameters = pair.parameters;
        image.int("pair_dim", parameters.dimension as i32);
        image.int("pair_geom1", first as i32);
        image.int("pair_geom2", second as i32);
        image.int(
            "pair_signature",
            body_signature(model.geoms[first].body, model.geoms[second].body) as i32,
        );
        image.doubles("pair_solref", &parameters.softness.reference);
        image.doubles("pair_solreffriction", &pair.friction_reference);
        image.doubles("pair_solimp", &parameters.softness.impedance);
        image.doubles("pair_margin", &[parameters.softness.margin]);
        image.doubles("pair_gap", &[parameters.gap]);
        image.doubles("pair_adhesion", &[parameters.adhesion]);
        image.doubles("pair_friction", &parameters.friction);
    }
    for exclude in &model.contacts.excludes {
        image.int("exclude_signature", exclude.signature as i32);
    }
    for equality in &model.equalities {
        let mut data = [0.; 12];
        data[10] = 1.;
        let (code, object_type, first, second) = match equality.kind {
            EqualityKind::Scalar {
                first,
                second,
                polynomial,
            } => {
                data[..5].copy_from_slice(&polynomial);
                let code = if matches!(first, Transmission::Joint(_)) {
                    2
                } else {
                    3
                };
                (
                    code,
                    0,
                    first.index() as i32,
                    second.map_or(-1, |target| target.index() as i32),
                )
            }
            EqualityKind::FlexEdges(id) => {
                data[1] = 1.;
                (4, 0, id as i32, -1)
            }
            EqualityKind::FlexStrain { flex, element } => {
                let grid = model.flexes[flex].grid.as_ref().unwrap();
                data[..3].copy_from_slice(&grid.strain_coordinates(element));
                (6, 0, flex as i32, -1)
            }
            EqualityKind::Spatial { targets, weld } => {
                let (object_type, ids) = match targets {
                    EqualityTargets::Bodies { ids, anchors } => {
                        let [first, second] = if weld.is_some() {
                            [anchors[1], anchors[0]]
                        } else {
                            anchors
                        };
                        data[..3].copy_from_slice(first.as_slice());
                        data[3..6].copy_from_slice(second.as_slice());
                        if let Some(weld) = weld {
                            let q = weld.rotation.quaternion();
                            data[6..10].copy_from_slice(&[q.w, q.i, q.j, q.k]);
                            data[11] = f64::from(weld.implicit_pose);
                        }
                        (1, ids)
                    }
                    EqualityTargets::Sites(ids) => {
                        if weld.is_some() {
                            data[1] = 1.;
                        } else {
                            data[10] = 0.;
                        }
                        (6, ids)
                    }
                };
                if let Some(weld) = weld {
                    data[10] = weld.torque_scale;
                }
                (
                    i32::from(weld.is_some()),
                    object_type,
                    ids[0] as i32,
                    ids[1] as i32,
                )
            }
        };
        image.int("eq_type", code);
        image.int("eq_objtype", object_type);
        image.int("eq_obj1id", first);
        image.int("eq_obj2id", second);
        image.flag("eq_active0", equality.active);
        image.doubles("eq_solref", &equality.softness.reference);
        image.doubles("eq_solimp", &equality.softness.impedance);
        image.doubles("eq_data", &data);
    }
    for keyframe in &model.keyframes {
        image.doubles("key_time", &[keyframe.time]);
        image.doubles("key_qpos", &keyframe.qpos);
        image.doubles("key_qvel", &keyframe.qvel);
        image.doubles("key_act", &keyframe.act);
        image.doubles("key_ctrl", &keyframe.ctrl);
        image.doubles("key_mpos", &keyframe.mocap_pos);
        image.doubles("key_mquat", &keyframe.mocap_quat);
        image.doubles("key_plastic", &keyframe.plastic);
    }
    image.names.extend_from_slice(model.name.as_bytes());
    image.names.push(0);
    image.names(
        "name_bodyadr",
        model.bodies.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_jntadr",
        model.joints.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_geomadr",
        model.geoms.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_siteadr",
        model.sites.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_camadr",
        model.cameras.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_lightadr",
        model.lights.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_flexadr",
        model.flexes.iter().map(|item| item.info.name.as_str()),
    );
    image.names(
        "name_meshadr",
        model.mesh_frames.iter().map(|frame| frame.name.as_str()),
    );
    image.names(
        "name_skinadr",
        scene.skins.iter().map(|value| value.name.as_str()),
    );
    image.names(
        "name_hfieldadr",
        model.heightfields.iter().map(|field| field.name.as_str()),
    );
    image.names(
        "name_texadr",
        scene.textures.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_matadr",
        scene.materials.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_pairadr",
        model
            .contacts
            .explicit
            .iter()
            .map(|pair| pair.name.as_str()),
    );
    image.names(
        "name_excludeadr",
        model
            .contacts
            .excludes
            .iter()
            .map(|exclude| exclude.name.as_str()),
    );
    image.names(
        "name_eqadr",
        model.equalities.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_tendonadr",
        model.tendons.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_actuatoradr",
        model.actuators.iter().map(|item| item.name.as_str()),
    );
    image.names(
        "name_sensoradr",
        model.sensors.iter().map(|item| item.name.as_str()),
    );
    image.custom_records(&scene.custom.numeric, &custom::NUMERIC, |image, values| {
        image.doubles("numeric_data", values);
        Ok(values.len())
    })?;
    image.custom_records(&custom_text, &custom::TEXT, |image, text| {
        if text.contains('\0') {
            return Err(invalid("text_data"));
        }
        image.bytes("text_data", text.as_bytes());
        image.bytes("text_data", &[0]);
        Ok(text.len() + 1)
    })?;
    image.custom_records(&scene.custom.tuples, &custom::TUPLE, |image, elements| {
        for element in elements {
            image.int("tuple_objtype", element.object_type as i32);
            image.int("tuple_objid", element.object_id);
            image.doubles("tuple_objprm", &[element.parameter]);
        }
        Ok(elements.len())
    })?;
    image.names(
        "name_keyadr",
        model.keyframes.iter().map(|item| item.name.as_str()),
    );
    image.names("name_pluginadr", model.plugins.keys().map(String::as_str));
    image.finish(model)
}

impl Image {
    fn custom_records<T>(
        &mut self,
        records: &[(String, T)],
        table: &custom::Table,
        mut write: impl FnMut(&mut Self, &T) -> Result<usize, String>,
    ) -> Result<(), String> {
        let mut offset = 0_i32;
        for (_, record) in records {
            let length = i32::try_from(write(self, record)?).map_err(|_| invalid(table.sizes))?;
            self.int(table.addresses, offset);
            self.int(table.sizes, length);
            offset = offset
                .checked_add(length)
                .ok_or_else(|| invalid(table.data_count))?;
        }
        self.count(table.count, records.len());
        self.count(table.data_count, offset as usize);
        self.names(table.names, records.iter().map(|(name, _)| name.as_str()));
        Ok(())
    }
}
