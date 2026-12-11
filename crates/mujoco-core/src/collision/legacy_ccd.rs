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
        terrain_contacts(model, field, geoms[1], poses, margin, |mut contact| {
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
            geom_support(model, geoms[i], &poses[i], dir, &vertices[i]) + 0.5 * margin * dir
        })
    };
    if let Some(mut contact) = mpr::penetration(
        poses.map(|pose| pose.translation.vector),
        support,
        margin,
        model.ccd_tolerance,
        model.ccd_iterations,
    ) {
        let first = surface_normal(geoms[0], &poses[0], contact.point, contact.normal);
        let second = surface_normal(geoms[1], &poses[1], contact.point, -contact.normal);
        contact.normal = match (first, second) {
            (Some(a), Some(b)) => (a - b).try_normalize(1e-15).unwrap_or(contact.normal),
            (Some(a), None) => a,
            (None, Some(b)) => -b,
            (None, None) => contact.normal,
        };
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
    geom: &Geom,
    [terrain, object]: [Pose; 2],
    margin: f64,
    mut emit: impl FnMut(Contact),
) {
    let pose = terrain.inv_mul(&object);
    let cache = Cell::new(0);
    let min = Vec3::from_fn(|axis, _| {
        geom_support(model, geom, &pose, -Vec3::ith(axis, 1.), &cache)[axis] - margin
    });
    let max = Vec3::from_fn(|axis, _| {
        geom_support(model, geom, &pose, Vec3::ith(axis, 1.), &cache)[axis] + margin
    });
    cache.set(0);
    crate::collision_heightfield::collide_prisms(
        &model.heightfields[field],
        &terrain,
        min,
        max,
        |prism| {
            prism_contact(model, prism, pose.translation.vector, margin, |direction| {
                geom_support(model, geom, &pose, direction, &cache) + 0.5 * margin * direction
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
    let points = prism.legacy_vertices();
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
                geom_support(model, geom, pose, direction, &cache) + 0.5 * margin * direction,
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

fn geom_support(
    model: &Model,
    geom: &Geom,
    pose: &Pose,
    direction: Vec3,
    vertex: &Cell<usize>,
) -> Vec3 {
    let local = pose.rotation.inverse_transform_vector(&direction);
    let size = geom.size;
    let sign = |value: f64| f64::from(i32::from(value > 0.) - i32::from(value < 0.));
    let offset = match geom.shape {
        Shape::Sphere => size.x * local,
        Shape::Capsule => size.x * local + sign(local.z) * size.y * Vec3::z(),
        Shape::Ellipsoid => size.component_mul(&size.component_mul(&local).normalize()),
        Shape::Cylinder => {
            let radial = Vec3::new(local.x, local.y, 0.);
            size.x * radial.try_normalize(1e-15).unwrap_or_default()
                + sign(local.z) * size.y * Vec3::z()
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
    pose.translation.vector + pose.rotation * offset
}

fn surface_normal(geom: &Geom, pose: &Pose, point: Vec3, normal: Vec3) -> Option<Vec3> {
    let local = pose
        .rotation
        .inverse_transform_vector(&(point - pose.translation.vector));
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
    Some(pose.rotation * local_normal.try_normalize(1e-15).unwrap_or_else(Vec3::x))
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
    use crate::{Assets, Model, native::Library};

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
            if step == 0 {
                assert_eq!(native.contact_count(), 1);
            }
            for (actual, expected) in [(&rust, &native), (&imported, &exported)] {
                assert_eq!(actual.qacc().len(), expected.qacc().len());
                for (actual, expected) in actual.qacc().iter().zip(expected.qacc()) {
                    assert!(
                        (actual - expected).abs() < 2e-4,
                        "step {step}: {actual} vs {expected}"
                    );
                }
                assert_eq!(actual.sensordata()[0], 1.);
                for (actual, expected) in actual.sensordata().iter().zip(expected.sensordata()) {
                    assert!(
                        (actual - expected).abs() < 1e-6,
                        "step {step}: contact {actual} vs {expected}"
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
                <flag nativeccd="disable" speculative="enable"/>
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
        let native = library.load_bundle("legacy.urdf", urdf, &assets).unwrap();
        let model = Model::from_bytes("legacy.urdf", urdf, &assets).unwrap();
        let imported =
            Model::from_bytes("legacy.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
        let mut reference = native.make_data().unwrap();
        let mut reloaded = exported.make_data().unwrap();
        let mut rust = model.make_data().unwrap();
        let mut rust_imported = imported.make_data().unwrap();
        for step in 0..6 {
            reference.step();
            reloaded.step();
            rust.step().unwrap();
            rust_imported.step().unwrap();
            for (actual, expected) in [
                (rust.qacc(), reference.qacc()),
                (rust_imported.qacc(), reference.qacc()),
                (reloaded.qpos(), reference.qpos()),
                (rust.qpos(), reference.qpos()),
            ] {
                for (actual, expected) in actual.iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() < 5e-7,
                        "step {step}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
}
