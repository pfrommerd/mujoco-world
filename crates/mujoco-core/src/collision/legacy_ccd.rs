//! Convex collision when MuJoCo's native CCD flag is disabled.

use std::cell::Cell;

use crate::collision_heightfield::Prism;
use crate::mjcf::Model;

use super::{Contact, Geom, Pose, Shape, Vec3, mpr};

pub(crate) fn collide(
    model: &Model,
    mut ids: [usize; 2],
    mut poses: [Pose; 2],
    margin: f64,
    mut emit: impl FnMut(Contact),
) -> bool {
    let [a, b] = ids.map(|id| model.geoms[id].shape);
    let flip = a.mujoco_type() > b.mujoco_type();
    let types = if flip { (b, a) } else { (a, b) };
    use Shape::*;
    if matches!(
        types,
        (Plane, _)
            | (HeightField(_), HeightField(_))
            | (Sphere, Sphere | Capsule | Cylinder | Box)
            | (Capsule, Capsule | Box)
            | (Box, Box)
    ) {
        return false;
    }
    if flip {
        ids.swap(0, 1);
        poses.swap(0, 1);
    }
    let geoms = ids.map(|id| &model.geoms[id]);
    if let HeightField(field) = types.0 {
        terrain_contacts(model, field, ids[1], poses, margin, |mut contact| {
            if flip {
                contact.normal = -contact.normal;
            }
            emit(contact);
        });
        return true;
    }
    let vertices = [Cell::new(0), Cell::new(0)];
    let support = |direction: Vec3| {
        std::array::from_fn(|i| {
            let dir = if i == 0 { direction } else { -direction };
            geom_support(model, geoms[i], &poses[i], dir, margin, &vertices[i])
        })
    };
    if let Some(mut contact) = mpr::penetration(
        poses.map(|pose| pose.translation.vector),
        support,
        margin,
        model.ccd_tolerance,
        model.ccd_iterations,
    ) {
        contact.normal = fix_legacy_normal(geoms, &poses, contact.point, contact.normal);
        if flip {
            contact.normal = -contact.normal;
        }
        emit(contact);
    }
    true
}

fn terrain_contacts(
    model: &Model,
    field: usize,
    geom: usize,
    [terrain, object]: [Pose; 2],
    margin: f64,
    mut emit: impl FnMut(Contact),
) {
    let pose = terrain.inv_mul(&object);
    let field = &model.heightfields[field];
    let radius = model.geom_bounds(geom).1 + margin;
    if !crate::collision_heightfield::overlaps_geom_bound(field, pose.translation.vector, radius) {
        return;
    }
    let geom = &model.geoms[geom];
    let cache = Cell::new(0);
    let min = Vec3::from_fn(|axis, _| {
        geom_support(model, geom, &pose, -Vec3::ith(axis, 1.), 0., &cache)[axis] - margin
    });
    let max = Vec3::from_fn(|axis, _| {
        geom_support(model, geom, &pose, Vec3::ith(axis, 1.), 0., &cache)[axis] + margin
    });
    cache.set(0);
    crate::collision_heightfield::collide_prisms(
        field,
        &terrain,
        min,
        max,
        |prism| {
            prism_contact(model, prism, pose.translation.vector, margin, |direction| {
                geom_support(model, geom, &pose, direction, margin, &cache)
            })
        },
        |mut contact| {
            if let Some(normal) = surface_normal(geom, &object, contact.point, -contact.normal) {
                contact.normal = -normal;
            }
            emit(contact);
        },
    );
}

pub(crate) fn prism_contact(
    model: &Model,
    prism: &Prism,
    other_center: Vec3,
    margin: f64,
    mut support: impl FnMut(Vec3) -> Vec3,
) -> Option<Contact> {
    let points = prism.ccd_vertices();
    let center = points.iter().map(|point| point * (1. / 6.)).sum::<Vec3>();
    mpr::penetration(
        [center, other_center],
        |direction| {
            let face = if direction.z < 0. {
                &points[..3]
            } else {
                &points[3..]
            };
            let padding = 0.5 * margin * direction;
            [furthest(face, direction) + padding, support(-direction)]
        },
        margin,
        model.ccd_tolerance,
        model.ccd_iterations,
    )
}

pub(crate) fn geom_element_contact(
    model: &Model,
    geom: &Geom,
    pose: &Pose,
    vertices: &[Vec3],
    center: Vec3,
    radius: f64,
    margin: f64,
) -> Option<Contact> {
    let cache = Cell::new(0);
    mpr::penetration(
        [pose.translation.vector, center],
        |direction| {
            [
                geom_support(model, geom, pose, direction, margin, &cache),
                rounded_element_support(vertices, radius + 0.5 * margin, -direction),
            ]
        },
        margin,
        model.ccd_tolerance,
        model.ccd_iterations,
    )
}

pub(crate) fn element_pair_contact(
    model: &Model,
    [a, b]: [&[Vec3]; 2],
    centers: [Vec3; 2],
    [ra, rb]: [f64; 2],
    margin: f64,
) -> Option<Contact> {
    mpr::penetration(
        centers,
        |direction| {
            [
                rounded_element_support(a, ra + 0.5 * margin, direction),
                rounded_element_support(b, rb + 0.5 * margin, -direction),
            ]
        },
        margin,
        model.ccd_tolerance,
        model.ccd_iterations,
    )
}

pub(crate) fn rounded_element_support(vertices: &[Vec3], radius: f64, direction: Vec3) -> Vec3 {
    furthest(vertices, direction) + radius * direction
}

fn furthest(vertices: &[Vec3], direction: Vec3) -> Vec3 {
    let mut best = vertices[0];
    let mut projection = direction.dot(&best);
    for &point in &vertices[1..] {
        let candidate = direction.dot(&point);
        if candidate > projection {
            best = point;
            projection = candidate;
        }
    }
    best
}

pub(crate) fn geom_support(
    model: &Model,
    geom: &Geom,
    pose: &Pose,
    direction: Vec3,
    margin: f64,
    vertex: &Cell<usize>,
) -> Vec3 {
    let rotation = super::geometry_query::rotation_matrix(pose);
    let local = Vec3::new(
        rotation[(0, 0)] * direction.x
            + rotation[(1, 0)] * direction.y
            + rotation[(2, 0)] * direction.z,
        rotation[(0, 1)] * direction.x
            + rotation[(1, 1)] * direction.y
            + rotation[(2, 1)] * direction.z,
        rotation[(0, 2)] * direction.x
            + rotation[(1, 2)] * direction.y
            + rotation[(2, 2)] * direction.z,
    );
    let size = geom.size;
    let sign = |value: f64| f64::from(i32::from(value > 0.) - i32::from(value < 0.));
    let offset = match geom.shape {
        Shape::Sphere => size.x * local,
        Shape::Capsule => size.x * local + sign(local.z) * size.y * Vec3::z(),
        Shape::Ellipsoid => size.component_mul(&size.component_mul(&local).normalize()),
        Shape::Cylinder => {
            let radial_norm = (local.x * local.x + local.y * local.y).sqrt();
            let radial = if radial_norm > 1e-15 {
                Vec3::new(
                    local.x / radial_norm * size.x,
                    local.y / radial_norm * size.x,
                    0.,
                )
            } else {
                Vec3::zeros()
            };
            radial + sign(local.z) * size.y * Vec3::z()
        }
        Shape::Box => size.component_mul(&local.map(sign)),
        Shape::Mesh(id) => {
            let points = &model.meshes[id].vertices;
            if let Some(hull) = model.mesh_frames[id].support_graph(points.len()) {
                let best = hull.hillclimb(points, local, vertex.get());
                vertex.set(best);
                points[hull.vertex_ids()[best] as usize]
            } else {
                furthest(points, local)
            }
        }
        _ => unreachable!("MPR requires two bounded convex shapes"),
    };
    let offset = offset + local * (0.5 * margin);
    let world = Vec3::new(
        rotation[(0, 0)] * offset.x + rotation[(0, 1)] * offset.y + rotation[(0, 2)] * offset.z,
        rotation[(1, 0)] * offset.x + rotation[(1, 1)] * offset.y + rotation[(1, 2)] * offset.z,
        rotation[(2, 0)] * offset.x + rotation[(2, 1)] * offset.y + rotation[(2, 2)] * offset.z,
    );
    pose.translation.vector + world
}

fn surface_normal(geom: &Geom, pose: &Pose, point: Vec3, normal: Vec3) -> Option<Vec3> {
    let rotation = super::geometry_query::rotation_matrix(pose);
    let relative = point - pose.translation.vector;
    let local = Vec3::new(
        rotation[(0, 0)] * relative.x
            + rotation[(1, 0)] * relative.y
            + rotation[(2, 0)] * relative.z,
        rotation[(0, 1)] * relative.x
            + rotation[(1, 1)] * relative.y
            + rotation[(2, 1)] * relative.z,
        rotation[(0, 2)] * relative.x
            + rotation[(1, 2)] * relative.y
            + rotation[(2, 2)] * relative.z,
    );
    let size = geom.size;
    let local_normal = match geom.shape {
        Shape::Sphere => local,
        Shape::Capsule => local - local.z.clamp(-size.y, size.y) * Vec3::z(),
        Shape::Cylinder
            if local.z.abs() <= 0.95 * size.y
                && size.y - local.z.abs() >= 0.25 * (size.x - local.xy().norm()).abs() =>
        {
            Vec3::new(local.x, local.y, 0.)
        }
        Shape::Ellipsoid => {
            ellipsoid_normal(local, size, pose.rotation.inverse_transform_vector(&normal))?
        }
        _ => return None,
    };
    let local_normal = normalize_legacy(local_normal).unwrap_or_else(Vec3::x);
    Some(Vec3::new(
        rotation[(0, 0)] * local_normal.x
            + rotation[(0, 1)] * local_normal.y
            + rotation[(0, 2)] * local_normal.z,
        rotation[(1, 0)] * local_normal.x
            + rotation[(1, 1)] * local_normal.y
            + rotation[(1, 2)] * local_normal.z,
        rotation[(2, 0)] * local_normal.x
            + rotation[(2, 1)] * local_normal.y
            + rotation[(2, 2)] * local_normal.z,
    ))
}

fn fix_legacy_normal(geoms: [&Geom; 2], poses: &[Pose; 2], point: Vec3, normal: Vec3) -> Vec3 {
    let mut fixed = [normal, -normal];
    let mut processed = [false; 2];
    for index in 0..2 {
        if let Some(surface) = surface_normal(geoms[index], &poses[index], point, fixed[index]) {
            fixed[index] = surface;
            processed[index] = true;
        }
    }
    match processed {
        [true, true] => normalize_legacy(fixed[0] - fixed[1]).unwrap_or(normal),
        [true, false] => fixed[0],
        [false, true] => -fixed[1],
        [false, false] => normal,
    }
}

fn normalize_legacy(vector: Vec3) -> Option<Vec3> {
    let mut norm_squared = vector.x * vector.x;
    norm_squared += vector.y * vector.y;
    norm_squared += vector.z * vector.z;
    let norm = norm_squared.sqrt();
    if norm <= 1e-15 {
        return None;
    }
    let inverse = 1. / norm;
    Some(Vec3::new(
        vector.x * inverse,
        vector.y * inverse,
        vector.z * inverse,
    ))
}

fn ellipsoid_normal(point: Vec3, axes: Vec3, normal: Vec3) -> Option<Vec3> {
    if axes.min() < 1e-15 {
        return None;
    }
    let squares = axes.component_mul(&axes);
    let inverse = squares.map(f64::recip);
    let radial = point.component_mul(&inverse).dot(&point) - 1.;
    if radial <= 0. {
        let mut normal = normal.try_normalize(1e-15)?;
        for iteration in 0..30 {
            let scaled = inverse.component_mul(&normal);
            let (a, b) = (normal.dot(&scaled), point.dot(&scaled));
            let determinant = b * b - a * radial;
            if determinant < 1e-15 || a < 1e-15 {
                return (iteration > 0).then_some(normal);
            }
            let t = (determinant.sqrt() - b) / a;
            if t < 0. {
                return (iteration > 0).then_some(normal);
            }
            let next = inverse
                .component_mul(&(point + t * normal))
                .try_normalize(1e-15)?;
            let change = (normal - next).norm();
            normal = next;
            if change < 1e-6 {
                break;
            }
        }
        Some(normal)
    } else {
        let weighted = point.component_mul(&point).component_mul(&squares);
        let mut lambda = 0.;
        for _ in 0..30 {
            let inverse = squares.map(|axis| (axis + lambda).recip());
            let terms = weighted.component_mul(&inverse.component_mul(&inverse));
            let residual = terms.sum() - 1.;
            let derivative = -2. * terms.dot(&inverse);
            if residual < 1e-6 || derivative > -1e-15 {
                break;
            }
            let update = -residual / derivative;
            if update < 1e-6 {
                break;
            }
            lambda += update;
        }
        Some(point.component_div(&squares.map(|axis| axis + lambda)))
    }
}

#[cfg(all(test, feature = "native-bindings"))]
mod tests {
    use super::*;
    use crate::{Assets, Model, native::Library};

    #[test]
    fn zero_support_direction_selects_center() {
        let model = crate::mjcf::Model::from_xml(
            r#"<mujoco><worldbody>
                <geom type="capsule" size=".1 .2"/>
                <geom type="cylinder" size=".1 .2"/>
                <geom type="box" size=".1 .2 .3"/>
            </worldbody></mujoco>"#,
            &Assets::new(),
        )
        .unwrap();
        let pose = Pose::identity();
        let cache = Cell::new(0);
        let direction = Vec3::zeros();
        assert_eq!(
            geom_support(&model, &model.geoms[0], &pose, direction, 0., &cache),
            Vec3::zeros()
        );
        assert_eq!(
            geom_support(&model, &model.geoms[1], &pose, direction, 0., &cache),
            Vec3::zeros()
        );
        assert_eq!(
            geom_support(&model, &model.geoms[2], &pose, direction, 0., &cache),
            Vec3::zeros()
        );
    }

    #[test]
    fn urdf_geom_attached_to_mjcf_matches_native_legacy_flex_contact() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let urdf = br#"<robot name="tool">
            <link name="mount">
                <collision name="probe"><geometry><cylinder radius=".04" length=".11"/></geometry></collision>
            </link>
        </robot>"#;
        let assets = Assets::from([("tool.urdf".into(), urdf.to_vec())]);
        let xml = r#"<mujoco>
            <option gravity="0 0 0" timestep=".001" ccd_tolerance="1e-10">
                <flag nativeccd="disable"/>
            </option>
            <asset><model file="tool.urdf"/></asset>
            <worldbody>
                <frame pos=".046 .024 .06" quat=".932 .062 .35 .063">
                    <attach model="tool" prefix="tool/"/>
                </frame>
                <body name="a" pos="-.12 0 0">
                    <joint type="slide" axis="0 0 1" armature=".15"/>
                    <geom size=".02" mass=".8" contype="0" conaffinity="0"/>
                </body>
                <body name="b" pos=".13 0 0">
                    <joint type="slide" axis="0 0 1" armature=".21"/>
                    <geom size=".02" mass=".8" contype="0" conaffinity="0"/>
                </body>
            </worldbody>
            <deformable>
                <flex name="sheet" dim="2" radius=".014" body="a b world"
                    vertex="0 0 0  0 0 0  .01 .14 0" element="0 1 2"/>
            </deformable>
            <sensor><contact body1="a" geom2="tool/probe" data="found dist pos normal"/></sensor>
        </mujoco>"#;
        let native = library
            .load_bundle("attach.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let imported = Model::from_bytes(
            "attach.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &Assets::new(),
        )
        .unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let mut native = native.make_data().unwrap();
        let mut exported = exported.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        let mut imported = imported.make_data().unwrap();
        for step in 0..5 {
            native.step();
            exported.step();
            rust.step().unwrap();
            imported.step().unwrap();
            for (label, actual, expected) in [
                ("Rust qpos", rust.qpos(), native.qpos()),
                ("Rust qvel", rust.qvel(), native.qvel()),
                ("Rust qacc", rust.qacc(), native.qacc()),
                ("imported Rust qpos", imported.qpos(), native.qpos()),
                ("imported Rust qvel", imported.qvel(), native.qvel()),
                ("imported Rust qacc", imported.qacc(), native.qacc()),
                ("exported native qpos", exported.qpos(), native.qpos()),
                ("exported native qvel", exported.qvel(), native.qvel()),
                ("exported native qacc", exported.qacc(), native.qacc()),
            ] {
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 1e-8,
                        "step {step} {label}[{index}]: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn legacy_convex_witnesses_and_dynamics_match_native_through_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for (fixed, moving, position, rotation, count) in [
            (
                r#"type="box" size=".2 .18 .05""#,
                r#"type="ellipsoid" size=".08 .075 .06""#,
                ".03 .075 .096",
                ".2 -.31 .42",
                1.,
            ),
            (
                r#"type="capsule" size=".075 .13""#,
                r#"type="cylinder" size=".055 .082""#,
                ".11 -.02 .1",
                ".27 .51 .11",
                1.,
            ),
            (
                r#"type="box" size=".2 .18 .05""#,
                r#"type="cylinder" size=".052 .08""#,
                ".175 .04 .104",
                ".14 -.26 .11",
                1.,
            ),
            (
                r#"type="box" size=".2 .18 .05""#,
                r#"type="cylinder" size=".052 .08""#,
                ".175 .04 .19",
                ".14 -.26 .11",
                0.,
            ),
            (
                r#"type="mesh" mesh="prism""#,
                r#"type="sphere" size=".06""#,
                ".067 .032 .101",
                "0 0 0",
                1.,
            ),
            (
                r#"type="hfield" hfield="terrain""#,
                r#"type="sphere" size=".06""#,
                ".13 .31 .09",
                "0 0 0",
                1.,
            ),
        ] {
            let xml = format!(
                r#"<mujoco>
                <compiler angle="radian"/>
                <option gravity=".1 -.2 -3" tolerance="1e-13" ccd_tolerance="1e-10">
                    <flag nativeccd="disable"/>
                </option>
                <asset>
                    <mesh name="prism" vertex="-.18 -.11 -.05 .18 -.11 -.05 .18 .11 -.05 -.18 .11 -.05 -.18 -.11 .05 .18 -.11 .05 .18 .11 .05 -.18 .11 .05"/>
                    <hfield name="terrain" size=".4 .5 .12 .1" nrow="3" ncol="3" elevation="0 .1 .3 .05 .25 .33 .4 .55 .8"/>
                </asset>
                <worldbody>
                    <geom name="fixed" {fixed} margin=".002"/>
                    <body pos="{position}" euler="{rotation}">
                        <freejoint/><geom name="moving" {moving} mass="1.2"/>
                    </body>
                </worldbody>
                <sensor><contact geom1="fixed" geom2="moving" num="2" data="found dist pos normal"/></sensor>
            </mujoco>"#
            );
            let native = library
                .load_bundle("legacy.xml", xml.as_bytes(), &assets)
                .unwrap();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let imported =
                Model::from_bytes("legacy.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
            let mut reference = native.make_data().unwrap();
            let mut reloaded = exported.make_data().unwrap();
            reference.forward();
            reloaded.forward();
            let label = format!("{fixed}/{moving} at {position}");
            assert_eq!(reference.sensordata()[0], count, "{label}");
            for model in [&model, &imported] {
                let mut data = model.make_data().unwrap();
                data.forward().unwrap();
                let terrain = fixed.contains("hfield");
                let witness_tolerance = if terrain { 3e-5 } else { 2e-7 };
                let acceleration_tolerance = if terrain { 5e-3 } else { 2e-7 };
                for (actual, expected, tolerance) in [
                    (data.sensordata(), reference.sensordata(), witness_tolerance),
                    (data.sensordata(), reloaded.sensordata(), witness_tolerance),
                    (data.qacc(), reference.qacc(), acceleration_tolerance),
                ] {
                    for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (actual - expected).abs() < tolerance,
                            "{label} channel {i}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn urdf_legacy_ccd_matches_native_after_mjb_transfer() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let urdf = br#"<robot name="legacy">
            <mujoco><option gravity=".1 -.2 -3" ccd_tolerance="1e-10" tolerance="1e-13">
                <flag filterparent="disable" nativeccd="disable" speculative="enable"/>
            </option></mujoco>
            <link name="world">
                <collision><geometry><capsule radius=".075" length=".26"/></geometry></collision>
            </link>
            <link name="moving">
                <collision><geometry><cylinder radius=".055" length=".164"/></geometry></collision>
            </link>
            <joint type="floating" name="free"><parent link="world"/><child link="moving"/>
                <origin xyz=".11 -.02 .1" rpy=".27 .51 .11"/>
            </joint>
        </robot>"#;
        let native_model = library.load_bundle("legacy.urdf", urdf, &assets).unwrap();
        let rust_model = Model::from_bytes("legacy.urdf", urdf, &assets).unwrap();
        let imported_model = Model::from_bytes(
            "legacy.mjb",
            &native_model.to_hermetic_mjb().unwrap(),
            &assets,
        )
        .unwrap();
        let exported_model = library
            .load_mjb(&rust_model.to_hermetic_mjb().unwrap())
            .unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut exported = exported_model.make_data().unwrap();
        let mut rust = rust_model.make_data().unwrap();
        let mut imported = imported_model.make_data().unwrap();
        let mut native_probe = native_model.make_data().unwrap();
        let mut rust_probe = rust_model.make_data().unwrap();
        let signature = crate::StateMask::PHYSICS
            | crate::State::Warmstart
            | crate::State::Time
            | crate::State::Control;
        let max_delta = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max)
        };
        let mut same_state_force_drift = Vec::new();
        for step in 0..6 {
            let input = native.state(signature);
            let rust_rollout_input = rust.state(signature);
            native.step();
            native_probe.set_state(signature, &input).unwrap();
            rust_probe
                .set_state(signature, &rust_rollout_input)
                .unwrap();
            native_probe.forward();
            rust_probe.forward().unwrap();
            let native_rollout_contacts = native_probe.contact_trace();
            let rust_rollout_contacts = rust_probe.contact_trace();
            assert_eq!(
                native_rollout_contacts.len(),
                rust_rollout_contacts.len(),
                "step {step}: native contacts {native_rollout_contacts:?}; Rust contacts {rust_rollout_contacts:?}; distance witnesses {:?}/{:?}; native collision {:?}/{:?}, type/size {:?}/{:?}, bodies {:?}; qpos {:?}, positions {:?}/{:?}; Rust type/size {:?}/{:?}, qpos {:?}, positions {:?}/{:?}",
                native_probe.narrowphase_witness_trace([0, 1]),
                rust_probe.narrowphase_witness_trace([0, 1]),
                native_model.geom_collision(0),
                native_model.geom_collision(1),
                unsafe {
                    (
                        *native_model.raw().geom_type,
                        std::slice::from_raw_parts(native_model.raw().geom_size, 3).to_vec(),
                    )
                },
                unsafe {
                    (
                        *native_model.raw().geom_type.add(1),
                        std::slice::from_raw_parts(native_model.raw().geom_size.add(3), 3).to_vec(),
                    )
                },
                unsafe {
                    (
                        *native_model.raw().geom_bodyid,
                        *native_model.raw().geom_bodyid.add(1),
                    )
                },
                native_probe.state(crate::State::Position),
                native_probe.geom_world_position_trace(0),
                native_probe.geom_world_position_trace(1),
                (rust_model.geoms()[0].shape, rust_model.geoms()[0].size),
                (rust_model.geoms()[1].shape, rust_model.geoms()[1].size),
                rust_probe.state(crate::State::Position),
                rust_probe.geom_world_position_trace(0),
                rust_probe.geom_world_position_trace(1),
            );
            let rollout_contact_delta = native_rollout_contacts
                .iter()
                .flatten()
                .zip(rust_rollout_contacts.iter().flatten())
                .map(|(native, rust)| (native - rust).abs())
                .fold(0.0_f64, f64::max);
            native_probe.set_state(signature, &input).unwrap();
            rust_probe.set_state(signature, &input).unwrap();
            native_probe.forward();
            rust_probe.forward().unwrap();
            let same_state_qacc_delta = max_delta(native_probe.qacc(), rust_probe.qacc());
            let same_state_smooth_delta = max_delta(
                native_probe.smooth_acceleration_trace(),
                rust_probe.smooth_acceleration_trace(),
            );
            let same_state_constraint_force_delta = max_delta(
                native_probe.constraint_force_trace(),
                rust_probe.constraint_force_trace(),
            );
            let native_force = native_probe.constraint_force_trace();
            let rust_force = rust_probe.constraint_force_trace();
            let native_constraint_metadata = native_probe.constraint_metadata_trace();
            let native_residual = native_probe.constraint_residual_trace();
            let rust_residual = rust_probe.constraint_residual_trace();
            let (force_row, force_delta) = native_force
                .iter()
                .zip(rust_force)
                .enumerate()
                .map(|(index, (native, rust))| (index, (native - rust).abs()))
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .unwrap_or((usize::MAX, 0.));
            let (residual_row, residual_delta) = native_residual
                .iter()
                .zip(&rust_residual)
                .enumerate()
                .map(|(index, (native, rust))| (index, (native - rust).abs()))
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .unwrap_or((usize::MAX, 0.));
            same_state_force_drift.push(format!(
                "step {step} force row {force_row} delta {force_delta:e} residual row {residual_row} delta {residual_delta:e} metadata {:?}",
                native_constraint_metadata.get(residual_row)
            ));
            let nv = native_probe.qacc().len();
            let mass = native_probe.mass_matrix_trace();
            assert_eq!(
                mass,
                rust_probe.mass_matrix_trace(),
                "step {step} simple mass"
            );
            let jacobian = native_probe.constraint_jacobian_trace();
            let diagonal = native_probe.constraint_diagonal_trace();
            let mut native_hessian = vec![0.; nv * nv];
            for row in 0..nv {
                for column in 0..nv {
                    for constraint in 0..diagonal.len() {
                        native_hessian[row * nv + column] += diagonal[constraint]
                            * jacobian[constraint * nv + row]
                            * jacobian[constraint * nv + column];
                    }
                    native_hessian[row * nv + column] += mass[row * nv + column];
                }
            }
            let rust_hessian = rust_probe.primal_hessian_trace();
            // The Newton-matrix trace is only allocated when contact rows exist.
            if step == 0 && !native_rollout_contacts.is_empty() {
                assert_eq!(rust_hessian.len(), nv * nv);
                let mut native_gradient_probe = native_model.make_data().unwrap();
                native_gradient_probe.set_state(signature, &input).unwrap();
                native_gradient_probe.forward();
                let smooth_acceleration =
                    native_gradient_probe.smooth_acceleration_trace().to_vec();
                let smooth_components = native_gradient_probe.smooth_force_components_trace();
                let rust_smooth_components = rust_probe.smooth_force_components_trace();
                let smooth_force = (0..nv)
                    .map(|dof| {
                        smooth_components[nv + dof] - smooth_components[dof]
                            + smooth_components[2 * nv + dof]
                            + smooth_components[3 * nv + dof]
                    })
                    .collect::<Vec<_>>();
                let mut native_smooth_residual =
                    native_gradient_probe.mul_jac_vec(&smooth_acceleration);
                for (residual, reference) in native_smooth_residual
                    .iter_mut()
                    .zip(native_gradient_probe.constraint_reference_trace())
                {
                    *residual -= reference;
                }
                native_gradient_probe.update_constraints_for_trace(&native_smooth_residual);
                let smooth_constraint_force =
                    native_gradient_probe.constraint_force_trace().to_vec();
                let smooth_momentum =
                    native_gradient_probe.mass_product_trace(&smooth_acceleration);
                let constraint_gradient =
                    native_gradient_probe.mul_jac_t_vec(&smooth_constraint_force);
                let native_constraint_gradient = constraint_gradient
                    .iter()
                    .map(|value| -*value)
                    .collect::<Vec<_>>();
                let rust_momentum = rust_probe.newton_momentum_trace();
                let rust_constraint_gradient = rust_probe.newton_constraint_gradient_trace();
                let native_row_gradient = smooth_constraint_force
                    .iter()
                    .map(|value| -*value)
                    .collect::<Vec<_>>();
                let rust_row_gradient = rust_probe.newton_row_gradient_trace();
                let mut native_gradient = vec![0.; nv];
                for dof in 0..nv {
                    native_gradient[dof] =
                        smooth_momentum[dof] - smooth_force[dof] - constraint_gradient[dof];
                }
                assert!(
                    max_delta(&rust_momentum, &smooth_momentum) < 1e-12,
                    "initial Newton momentum product"
                );
                assert!(
                    max_delta(&rust_constraint_gradient, &native_constraint_gradient) == 0.,
                    "initial Newton constraint gradient"
                );
                assert!(
                    max_delta(&rust_row_gradient, &native_row_gradient) < 1e-12,
                    "initial Newton row gradient"
                );
                assert!(
                    max_delta(&rust_smooth_components, &smooth_components) < 1e-12,
                    "initial Newton smooth force components"
                );
                assert!(
                    max_delta(&rust_probe.newton_gradient_trace(), &native_gradient) < 1e-12,
                    "initial Newton gradient assembly"
                );
                let native_lower = native_hessian
                    .iter()
                    .enumerate()
                    .map(|(index, value)| {
                        let row = index / nv;
                        let column = index % nv;
                        if row >= column { *value } else { 0. }
                    })
                    .collect::<Vec<_>>();
                assert!(
                    max_delta(&rust_hessian, &native_lower) < 1e-12,
                    "initial Newton Hessian assembly"
                );
                let mut native_factor = native_hessian.clone();
                assert!(library.chol_factor(&mut native_factor, nv) <= nv as i32);
                let mut native_factor_lower = Vec::new();
                for row in 0..nv {
                    for column in 0..=row {
                        native_factor_lower.push(native_factor[row * nv + column]);
                    }
                }
                let factor_delta = rust_probe
                    .newton_factor_trace()
                    .iter()
                    .zip(&native_factor_lower)
                    .map(|(rust, native)| (rust - native).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    factor_delta < 1e-14,
                    "initial Newton factor delta {factor_delta:e}"
                );
                let rhs = rust_probe
                    .newton_gradient_trace()
                    .iter()
                    .map(|gradient| -gradient)
                    .collect::<Vec<_>>();
                let native_direction = library.chol_solve(&native_factor, &rhs);
                let rust_direction = rust_probe.newton_direction_trace();
                let direction_delta = native_direction
                    .iter()
                    .zip(&rust_direction)
                    .map(|(native, rust)| (native - rust).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    direction_delta < 1e-14,
                    "initial Newton direction delta {direction_delta:e}"
                );
            }
            assert_eq!(
                rust_probe.body_inverse_weight_trace(),
                native_probe.body_inverse_weight_trace(),
                "step {step} body reference inverse weights"
            );
            assert_eq!(
                rust_probe.constraint_regularizer_trace(),
                native_probe.constraint_regularizer_trace(),
                "step {step} same-state constraint regularizer"
            );
            assert!(
                max_delta(rust_probe.qacc(), native_probe.qacc()) < 1e-10,
                "step {step} same-state qacc"
            );
            assert!(
                max_delta(
                    rust_probe.constraint_force_trace(),
                    native_probe.constraint_force_trace()
                ) < 1e-10,
                "step {step} same-state constraint force"
            );
            assert!(
                max_delta(
                    rust_probe.generalized_constraint_force_trace(),
                    native_probe.generalized_constraint_force_trace()
                ) < 1e-10,
                "step {step} same-state generalized constraint force"
            );
            let rust_residual = rust_probe.constraint_residual_trace();
            native_probe.update_constraints_for_trace(&rust_residual);
            assert_eq!(
                rust_probe.constraint_force_trace(),
                native_probe.constraint_force_trace(),
                "step {step} constraint update for identical residual"
            );
            let rust_contacts = rust_probe.contact_trace();
            let native_contacts = native_probe.contact_trace();
            assert_eq!(rust_contacts.len(), native_contacts.len());
            for (rust_contact, native_contact) in rust_contacts
                .iter()
                .flatten()
                .zip(native_contacts.iter().flatten())
            {
                assert!(
                    (rust_contact - native_contact).abs() < 5e-15,
                    "step {step} same-state contact mismatch: {rust_contact} vs {native_contact}"
                );
            }
            native_probe.set_state(signature, &input).unwrap();
            rust_probe.set_state(signature, &input).unwrap();
            native_probe.step();
            rust_probe.step().unwrap();
            assert!(
                max_delta(rust_probe.qpos(), native.qpos()) < 1e-12,
                "step {step} same-state one-step qpos"
            );
            assert!(
                max_delta(rust_probe.qvel(), native.qvel()) < 1e-10,
                "step {step} same-state one-step qvel"
            );
            let rust_input = rust.state(signature);
            native_probe.set_state(signature, &rust_input).unwrap();
            rust_probe.set_state(signature, &rust_input).unwrap();
            native_probe.forward();
            rust_probe.forward().unwrap();
            assert_eq!(
                rust_probe.solver_iterations_trace(),
                native_probe.solver_iterations_trace(),
                "step {step} Rust-state solver iterations"
            );
            assert!(
                max_delta(rust_probe.qacc(), native_probe.qacc()) < 1e-10,
                "step {step} Rust-state qacc"
            );
            let mut state_offset = 0;
            let mut rollout_state_drift = (crate::State::Time, 0, 0.0_f64, 0.0_f64, 0.0_f64);
            for component in signature.components() {
                let actual = rust.state(component);
                for (index, value) in actual.iter().copied().enumerate() {
                    let expected = input[state_offset + index];
                    let delta = (value - expected).abs();
                    if delta > rollout_state_drift.2 {
                        rollout_state_drift = (component, index, delta, value, expected);
                    }
                }
                state_offset += actual.len();
            }
            exported.step();
            rust.step().unwrap();
            imported.step().unwrap();
            for (label, actual, expected) in [
                ("Rust qpos", rust.qpos(), native.qpos()),
                ("Rust qacc", rust.qacc(), native.qacc()),
                ("imported Rust qacc", imported.qacc(), native.qacc()),
                ("exported native qacc", exported.qacc(), native.qacc()),
            ] {
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 5e-7,
                        "step {step} {label}[{index}]: {actual} vs {expected}; pre-step state {:?}[{}] delta {:e} ({:e} vs {:e}); same-state qacc/smooth/constraint deltas {:e}/{:e}/{:e}; rollout contact delta {:e}; same-state force drift {:?}",
                        rollout_state_drift.0,
                        rollout_state_drift.1,
                        rollout_state_drift.2,
                        rollout_state_drift.3,
                        rollout_state_drift.4,
                        same_state_qacc_delta,
                        same_state_smooth_delta,
                        same_state_constraint_force_delta,
                        rollout_contact_delta,
                        same_state_force_drift
                    );
                }
            }
        }
    }

    #[test]
    fn capsule_cylinder_legacy_mpr_matches_native_from_mjcf() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option ccd_tolerance="1e-10" tolerance="1e-13">
                <flag nativeccd="disable" filterparent="disable"/>
            </option>
            <worldbody>
                <body>
                    <freejoint/>
                    <geom type="capsule" size=".075 .13"/>
                </body>
                <body pos=".11 -.02 .1" quat=".9592752364842044 .11630083118588876 .25673184151833345 .018812200409589912">
                    <freejoint/>
                    <geom type="cylinder" size=".055 .082"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let library = Library::open_installed().unwrap();
        let native_model = library
            .load_bundle("legacy-mpr.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust_model = Model::from_bytes("legacy-mpr.xml", xml.as_bytes(), &assets).unwrap();
        let compiled = native_model.raw();
        assert_ne!(
            compiled.opt.disableflags & crate::mjcf::DISABLE_NATIVECCD,
            0
        );
        assert_ne!(
            compiled.opt.disableflags & (1 << 10),
            0,
            "filterparent must be disabled"
        );
        assert_eq!(compiled.ngeom, 2);
        unsafe {
            assert_eq!(*compiled.geom_contype, 1);
            assert_eq!(*compiled.geom_conaffinity, 1);
            assert_eq!(*compiled.geom_contype.add(1), 1);
            assert_eq!(*compiled.geom_conaffinity.add(1), 1);
        }
        let mut native = native_model.make_data().unwrap();
        let mut rust = rust_model.make_data().unwrap();
        native.forward();
        rust.forward().unwrap();
        let directions = [
            Vec3::x(),
            -Vec3::x(),
            Vec3::y(),
            -Vec3::y(),
            Vec3::z(),
            -Vec3::z(),
            Vec3::new(0.3, -0.4, 0.5).normalize(),
            Vec3::new(-0.7, 0.2, 0.6).normalize(),
        ];
        for geom in 0..2 {
            let rust_rotation = rust.geom_world_rotation_trace(geom);
            let native_rotation = native.geom_world_rotation_trace(geom);
            let delta = rust_rotation
                .iter()
                .zip(native_rotation)
                .map(|(rust, native)| (rust - native).abs())
                .fold(0.0_f64, f64::max);
            assert!(delta < 2e-15, "geom {geom} rotation delta {delta:e}");
            let rust_support = rust.geom_support_trace(geom, &directions);
            let native_support = native.geom_support_trace(geom, &directions);
            for (index, (rust, native)) in rust_support.iter().zip(&native_support).enumerate() {
                assert!(
                    (rust - native).abs() < 2e-15,
                    "geom {geom} support[{index}] differs: Rust {rust:.17e}, native {native:.17e}; Rust={rust_support:?}; native={native_support:?}"
                );
            }
        }
        assert_eq!(
            rust.contact_trace(),
            native.contact_trace(),
            "qpos {:?}; geom positions {:?}/{:?}; rotations {:?}/{:?}",
            rust.qpos(),
            rust.geom_world_position_trace(0),
            rust.geom_world_position_trace(1),
            rust.geom_world_rotation_trace(0),
            rust.geom_world_rotation_trace(1)
        );
    }
}
