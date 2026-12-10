//! Encode the supported Rust model in the MuJoCo 4.0.1 MJB layout.
use std::collections::BTreeMap;

use nalgebra::UnitQuaternion;

use super::{PLUGIN_TEXT, invalid, unsupported};
use crate::{
    JointKind, Shape,
    dynamics::{Data, ReferenceInertia},
    mjb_layout::*,
    mjcf::{
        DISABLE_CONTACT, DISABLE_FILTER_PARENT, Integrator, Model, Pose, Softness, SpatialWrap,
        TendonPath, Transmission, Vec3, body_signature,
    },
    scene::Scene,
    sensor::DISABLE_SENSOR,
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
        self.count("narena", 13 * 1024 * 1024);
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
            let value = if matches!(*name, "njmax" | "nconmax") {
                -1_i64
            } else {
                i64::try_from(size).map_err(|_| invalid(name))?
            };
            output.extend_from_slice(&value.to_le_bytes());
        }
        output.extend_from_slice(&options(model));
        output.extend(arrays);
        Ok(output)
    }
}

fn options(model: &Model) -> [u8; RECORD_BYTES] {
    let mut options = [0; RECORD_BYTES];
    for (index, value) in [
        model.timestep,
        model.contacts.impedance_ratio,
        model.tolerance,
        0.01,
        1e-6,
        1e-6,
        0.001,
        model.gravity.x,
        model.gravity.y,
        model.gravity.z,
        0.,
        0.,
        0.,
        model.magnetic.x,
        model.magnetic.y,
        model.magnetic.z,
        0.,
        0.,
        0.,
        0.02,
        1.,
        0.9,
        0.95,
        0.001,
        0.5,
        2.,
        1.,
        1.,
        0.005,
        0.0001,
        0.0001,
    ]
    .into_iter()
    .enumerate()
    {
        options[8 * index..8 * index + 8].copy_from_slice(&value.to_le_bytes());
    }
    let integrator: i32 = match model.integrator {
        Integrator::Euler => 0,
        Integrator::RungeKutta => 1,
        Integrator::ImplicitFast => 3,
    };
    for (offset, value) in [
        (OPT_integrator, integrator),
        (OPT_jacobian, 0),
        (OPT_cone, 0),
        (OPT_solver, 2),
        (OPT_iterations, model.iterations as i32),
        (268, 50),
        (276, 35),
        (
            OPT_disableflags,
            i32::from(!model.sensors_enabled) * DISABLE_SENSOR
                | i32::from(!model.contacts.enabled) * DISABLE_CONTACT
                | i32::from(!model.contacts.filter_parent) * DISABLE_FILTER_PARENT,
        ),
        (292, 40),
        (296, 10),
        (304, -1),
    ] {
        options[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    options
}

fn shape_code(shape: Shape) -> i32 {
    match shape {
        Shape::Plane => 0,
        Shape::HeightField(_) => 1,
        Shape::Sphere => 2,
        Shape::Capsule => 3,
        Shape::Ellipsoid => 4,
        Shape::Cylinder => 5,
        Shape::Box => 6,
        Shape::Mesh(_) => 7,
    }
}

fn joint_code(kind: JointKind) -> i32 {
    match kind {
        JointKind::Free => 0,
        JointKind::Ball => 1,
        JointKind::Slide => 2,
        JointKind::Hinge => 3,
    }
}

fn tree(image: &mut Image, model: &Model, inertia: &ReferenceInertia) -> Vec<i32> {
    let mut roots = vec![0_usize; model.bodies.len()];
    let mut body_tree = vec![-1; model.bodies.len()];
    let mut trees = Vec::<(usize, usize, usize, usize)>::new();
    let mut subtree_mass: Vec<_> = model.bodies.iter().map(|body| body.inertia.mass).collect();
    for (id, body) in model.bodies.iter().enumerate().skip(1).rev() {
        subtree_mass[body.parent] += subtree_mass[id];
    }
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
        image.int("body_rootid", roots[id] as i32);
        image.int("body_weldid", body.weld as i32);
        image.int("body_mocapid", -1);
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
        image.int("body_bvhadr", -1);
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
        image.doubles("body_ipos", body.inertia.center.as_slice());
        let rotation = body.inertia.rotation.to_rotation_matrix();
        let principal = rotation.matrix().transpose() * body.inertia.tensor * rotation.matrix();
        image.rotation("body_iquat", &body.inertia.rotation);
        image.doubles("body_inertia", principal.diagonal().as_slice());
        image.doubles("body_mass", &[body.inertia.mass]);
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
            image.int("jnt_qposadr", joint.qpos as i32);
            image.int("jnt_dofadr", joint.dof as i32);
            image.int("jnt_bodyid", id as i32);
            image.int("jnt_actuatorid", -1);
            image.int("jnt_plasticadr", -1);
            image.flag("jnt_limited", joint.range.is_some());
            image.flag("jnt_actfrclimited", joint.force_range.is_some());
            image.doubles("jnt_actfrcrange", &joint.force_range.unwrap_or([0.; 2]));
            image.doubles("jnt_pos", joint.pos.as_slice());
            image.doubles("jnt_axis", joint.axis.as_slice());
            image.doubles("jnt_stiffness", &[joint.stiffness]);
            image.doubles("jnt_range", &joint.range.unwrap_or([0.; 2]));
            image.doubles("jnt_solref", &joint.softness.reference);
            image.doubles("jnt_solimp", &joint.softness.impedance);
            image.doubles("jnt_margin", &[joint.softness.margin]);
            for dof in joint.dofs() {
                image.int("dof_bodyid", id as i32);
                image.int("dof_jntid", index as i32);
                image.int("dof_parentid", parent);
                image.int("dof_treeid", body_tree[id]);
                image.doubles("dof_M0", &[inertia.diagonal[dof]]);
                image.doubles("dof_invweight0", &[inertia.inverse_weight[dof]]);
                image.doubles("dof_armature", &[joint.armature]);
                image.doubles("dof_damping", &[joint.damping]);
                image.doubles("dof_frictionloss", &[joint.friction_loss]);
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
    }
    sparse(image, model, &dof_parent);
    dof_trees
}

fn sparse(image: &mut Image, model: &Model, parents: &[i32]) {
    let mut lower_rows = Vec::new();
    let mut symmetric_rows = vec![Vec::new(); parents.len()];
    let mut lower_start = 0;
    for row in 0..parents.len() {
        let mut columns = vec![row as i32];
        let mut column = parents[row];
        while column >= 0 {
            columns.push(column);
            symmetric_rows[column as usize].push(row as i32);
            column = parents[column as usize];
        }
        image.int("dof_Madr", lower_start);
        image.int("M_rowadr", lower_start);
        image.int("M_rownnz", columns.len() as i32);
        columns.reverse();
        image.integers("M_colind", &columns);
        image.integers(
            "mapM2M",
            &(lower_start..lower_start + columns.len() as i32)
                .rev()
                .collect::<Vec<_>>(),
        );
        symmetric_rows[row].extend(columns.iter().copied());
        lower_rows.push((lower_start, columns));
        lower_start += lower_rows.last().unwrap().1.len() as i32;
    }
    image.count("nM", lower_start as usize);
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
            let index = indices.binary_search(&(lower as i32)).unwrap() as i32;
            image.int("mapM2D", start + index);
            if column <= row as i32 {
                image.int("mapD2M", symmetric_start + position as i32);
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

fn geometry(image: &mut Image, model: &Model, scene: &Scene) {
    let (mut vertices, mut faces, mut normals, mut texcoords) = (0, 0, 0, 0);
    for (mesh, attributes) in scene.meshes.iter().zip(&scene.mesh_attributes) {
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
        for field in [
            "mesh_bvhadr",
            "mesh_octadr",
            "mesh_graphadr",
            "mesh_pathadr",
        ] {
            image.int(field, -1);
        }
        image.doubles("mesh_scale", &[1.; 3]);
        image.rotation("mesh_quat", &UnitQuaternion::identity());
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
        let (size, radius, data) = match geom.shape {
            Shape::Plane => (geom.size, 0., -1),
            Shape::HeightField(id) => {
                let [x, y, top, base] = model.heightfields[id].size;
                (geom.size, Vec3::new(x, y, top.max(base)).norm(), id as i32)
            }
            Shape::Sphere => (geom.size, geom.size.x, -1),
            Shape::Capsule => (geom.size, geom.size.x + geom.size.y, -1),
            Shape::Ellipsoid => (geom.size, geom.size.max(), -1),
            Shape::Cylinder => (geom.size, geom.size.x.hypot(geom.size.y), -1),
            Shape::Box => (geom.size, geom.size.norm(), -1),
            Shape::Mesh(id) => {
                let mut extent = Vec3::zeros();
                let mut radius: f64 = 0.;
                for vertex in &scene.meshes[id].vertices {
                    extent = extent.sup(&vertex.abs());
                    radius = radius.max(vertex.norm());
                }
                (extent, radius, id as i32)
            }
        };
        image.int("geom_type", shape_code(geom.shape));
        image.int("geom_bodyid", geom.body as i32);
        image.int("geom_dataid", data);
        image.int("geom_matid", -1);
        image.int("geom_plugin", -1);
        image.int("geom_group", geom.group as i32);
        image.int("geom_contype", geom.contype as i32);
        image.int("geom_conaffinity", geom.conaffinity as i32);
        image.int("geom_condim", geom.condim as i32);
        image.int("geom_priority", geom.priority);
        image.doubles("geom_size", size.as_slice());
        image.doubles("geom_rbound", &[radius]);
        let bounds = match geom.shape {
            Shape::Sphere => Vec3::repeat(size.x),
            Shape::Cylinder => Vec3::new(size.x, size.x, size.y),
            Shape::Capsule => Vec3::new(size.x, size.x, size.x + size.y),
            _ => size,
        };
        let aabb = match geom.shape {
            Shape::HeightField(id) => {
                let [x, y, top, base] = model.heightfields[id].size;
                [0., 0., (top - base) * 0.5, x, y, (top + base) * 0.5]
            }
            _ => [0., 0., 0., bounds.x, bounds.y, bounds.z],
        };
        image.doubles("geom_aabb", &aabb);
        image.pose("geom_pos", "geom_quat", &geom.pose);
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
        image.floats("geom_rgba", &geom.rgba);
    }
    for site in &model.sites {
        image.int("site_type", shape_code(site.shape));
        image.int("site_bodyid", site.body as i32);
        image.int("site_matid", -1);
        image.int("site_group", site.group as i32);
        image.pose("site_pos", "site_quat", &site.pose);
        image.doubles("site_size", site.size.as_slice());
        image.floats("site_rgba", &site.rgba);
    }
    for camera in &model.cameras {
        image.int("cam_bodyid", camera.body as i32);
        image.int("cam_targetbodyid", -1);
        image.pose("cam_pos", "cam_quat", &camera.pose);
        image.int("cam_projection", i32::from(camera.orthographic));
        image.doubles("cam_fovy", &[camera.fovy]);
    }
    for light in &model.lights {
        image.int("light_bodyid", light.body as i32);
        image.int("light_targetbodyid", -1);
        image.int("light_texid", -1);
        image.int("light_type", i32::from(light.directional));
        image.flag("light_active", true);
        image.doubles("light_pos", light.position.as_slice());
        image.doubles("light_dir", light.direction.as_slice());
        image.floats("light_ambient", &light.ambient);
        image.floats("light_diffuse", &light.diffuse);
        image.floats("light_intensity", &[1.]);
        image.floats("light_attenuation", &[1., 0., 0.]);
    }
}

fn actuators(image: &mut Image, model: &Model, inertia: &ReferenceInertia) -> Result<(), String> {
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
    for (id, actuator) in model.actuators.iter().enumerate() {
        let instance = actuator.instance.as_ref().map_or(-1, |name| {
            model
                .plugins
                .keys()
                .position(|instance| instance == name)
                .unwrap() as i32
        });
        image.int("actuator_plugin", instance);
        image.int("actuator_ctrladr", id as i32);
        image.int("actuator_ctrlnum", 1);
        image.int("actuator_outadr", id as i32);
        image.int("actuator_outnum", 1);
        image.int("actuator_actadr", -1);
        image.int("actuator_historyadr", -1);
        let (code, width) = match actuator.transmission {
            Transmission::Joint(_) => (0, 1),
            Transmission::Tendon(id) => (3, model.tendons[id].path.columns(model).len()),
        };
        moments += width;
        image.int("actuator_trntype", code);
        image.integers(
            "actuator_trnid",
            &[actuator.transmission.index() as i32, -1],
        );
        image.doubles("actuator_length0", &[inertia.actuator_length[id]]);
        image.doubles("actuator_acc0", &[inertia.actuator_acceleration[id]]);
        image.flag("actuator_ctrllimited", actuator.control_range.is_some());
        image.flag("actuator_forcelimited", actuator.force_range.is_some());
        image.doubles(
            "actuator_ctrlrange",
            &actuator.control_range.unwrap_or([0.; 2]),
        );
        image.doubles(
            "actuator_forcerange",
            &actuator.force_range.unwrap_or([0.; 2]),
        );
        image.doubles("actuator_gear", &[actuator.gear, 0., 0., 0., 0., 0.]);
        let servo = !actuator.motor && instance < 0;
        image.int("actuator_biastype", i32::from(servo));
        let gain = if servo { actuator.kp } else { 1. };
        let mut params = [0.; 10];
        params[0] = gain;
        image.doubles("actuator_gainprm", &params);
        params[0] = 0.;
        if servo {
            params[1] = -gain;
            params[2] = -actuator.kv;
        }
        image.doubles("actuator_biasprm", &params);
    }
    image.count("nJmom", moments);
    Ok(())
}

fn tendons(image: &mut Image, model: &Model, inertia: &ReferenceInertia, dof_trees: &[i32]) {
    let user_width = model
        .tendons
        .iter()
        .map(|tendon| tendon.user.len())
        .max()
        .unwrap_or(0);
    image.count("ntendon", model.tendons.len());
    image.count("nuser_tendon", user_width);
    let mut user = vec![0.; user_width];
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
        image.int("tendon_matid", -1);
        image.int("tendon_actuatorid", -1);
        image.int("tendon_plasticadr", -1);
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
        user.fill(0.);
        user[..tendon.user.len()].copy_from_slice(&tendon.user);
        image.doubles("tendon_user", &user);
    }
    image.count("nJten", jacobian_offset as usize);
    image.count("nwrap", wrap_offset as usize);
}

fn sensors(image: &mut Image, model: &Model) {
    let user_width = model
        .sensors
        .iter()
        .map(|sensor| sensor.user.len())
        .max()
        .unwrap_or(0);
    image.count("nsensor", model.sensors.len());
    image.count("nsensordata", model.sensor_values);
    image.count("nuser_sensor", user_width);
    let mut user_row = vec![0.; user_width];
    for sensor in &model.sensors {
        let metadata = sensor.kind.metadata();
        image.int("sensor_type", metadata.code);
        image.int("sensor_datatype", metadata.datatype);
        image.int("sensor_needstage", metadata.stage);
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
        image.int("sensor_dim", metadata.dimension as i32);
        image.int("sensor_adr", sensor.address as i32);
        image.doubles("sensor_cutoff", &[sensor.cutoff]);
        image.doubles("sensor_noise", &[sensor.noise]);
        image.int("sensor_historyadr", -1);
        image.int("sensor_plugin", -1);
        user_row.fill(0.);
        user_row[..sensor.user.len()].copy_from_slice(&sensor.user);
        image.doubles("sensor_user", &user_row);
    }
}

pub(crate) fn write(model: &Model, scene: &Scene) -> Result<Vec<u8>, String> {
    let mut image = Image::default();
    let mut custom_text = scene.custom_text.clone();
    if !model.plugins.is_empty() {
        custom_text.insert(
            PLUGIN_TEXT.into(),
            serde_json::to_string(&model.plugins).map_err(|e| e.to_string())?,
        );
    }
    for (field, count) in [
        ("nq", model.qpos0.len()),
        ("nv", model.nv),
        ("nbody", model.bodies.len()),
        ("njnt", model.joints.len()),
        ("ngeom", model.geoms.len()),
        ("nsite", model.sites.len()),
        ("ncam", model.cameras.len()),
        ("nlight", model.lights.len()),
        ("nmesh", scene.meshes.len()),
        ("nhfield", model.heightfields.len()),
        ("nu", model.actuators.len()),
        ("nactuator", model.actuators.len()),
        ("nout", model.actuators.len()),
        ("nkey", model.keyframes.len()),
        ("neq", model.scalar_equalities.len()),
        ("npair", model.contacts.explicit.len()),
        ("nexclude", model.contacts.excludes.len()),
        ("nemax", model.scalar_equalities.len()),
        ("ntext", custom_text.len()),
        ("nplugin", model.plugins.len()),
        ("npaths", 1),
    ] {
        image.count(field, count);
    }
    image.doubles("qpos0", &model.qpos0);
    let mut spring = model.qpos0.clone();
    for joint in &model.joints {
        if joint.dofs().len() == 1 {
            spring[joint.qpos] = joint.spring_reference;
        }
    }
    image.doubles("qpos_spring", &spring);
    let inertia = Data::reference_inertia(model)?;
    let dof_trees = tree(&mut image, model, &inertia);
    geometry(&mut image, model, scene);
    tendons(&mut image, model, &inertia, &dof_trees);
    actuators(&mut image, model, &inertia)?;
    sensors(&mut image, model);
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
        image.doubles("pair_friction", &parameters.friction);
    }
    for exclude in &model.contacts.excludes {
        image.int("exclude_signature", exclude.signature as i32);
    }
    for equality in &model.scalar_equalities {
        image.int(
            "eq_type",
            if matches!(equality.first, Transmission::Joint(_)) {
                2
            } else {
                3
            },
        );
        image.int("eq_obj1id", equality.first.index() as i32);
        image.int(
            "eq_obj2id",
            equality.second.map_or(-1, |target| target.index() as i32),
        );
        image.flag("eq_active0", equality.active);
        image.doubles("eq_solref", &equality.softness.reference);
        image.doubles("eq_solimp", &equality.softness.impedance);
        let mut data = [0.; 12];
        data[..5].copy_from_slice(&equality.polynomial);
        data[10] = 1.;
        image.doubles("eq_data", &data);
    }
    for keyframe in &model.keyframes {
        image.doubles("key_time", &[keyframe.time]);
        image.doubles("key_qpos", &keyframe.qpos);
        image.doubles("key_qvel", &keyframe.qvel);
        image.doubles("key_ctrl", &keyframe.ctrl);
    }
    let mut offset = 0;
    for text in custom_text.values() {
        if text.contains('\0') {
            return Err(invalid("text_data"));
        }
        let length = text.len() + 1;
        image.int("text_adr", offset);
        image.int("text_size", length as i32);
        image.bytes("text_data", text.as_bytes());
        image.bytes("text_data", &[0]);
        offset += length as i32;
    }
    image.count("ntextdata", offset as usize);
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
    image.names("name_lightadr", model.lights.iter().map(|_| ""));
    image.names("name_meshadr", scene.meshes.iter().map(|_| ""));
    image.names(
        "name_hfieldadr",
        model.heightfields.iter().map(|field| field.name.as_str()),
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
        model
            .scalar_equalities
            .iter()
            .map(|item| item.name.as_str()),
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
    image.names("name_textadr", custom_text.keys().map(String::as_str));
    image.names(
        "name_keyadr",
        model.keyframes.iter().map(|item| item.name.as_str()),
    );
    image.names("name_pluginadr", model.plugins.keys().map(String::as_str));
    image.finish(model)
}
