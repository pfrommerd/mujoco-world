//! Contacts following MuJoCo's signed-distance and normal conventions.
use nalgebra::{Point3, UnitQuaternion};
use parry3d_f64::{
    bounding_volume::{Aabb, BoundingVolume},
    query,
    shape::SupportMap,
};

use crate::{
    HeightField, Shape, collision_heightfield,
    mjcf::{Geom, Pose, Vec3},
};

pub(crate) mod capsule;
mod capsule_box;
pub(crate) mod convex_manifold;
pub(crate) mod geometry_query;
pub(crate) mod legacy_ccd;
mod mpr;
mod plane_mesh;
mod round;

pub(crate) use capsule_box::box_segment;
pub(crate) use plane_mesh::plane_mesh;

#[derive(Clone, Copy)]
pub(crate) struct Contact {
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f64,
}

pub(crate) fn collide(
    a: &Geom,
    b: &Geom,
    p: &Pose,
    q: &Pose,
    fields: &[HeightField],
    margin: f64,
    mut add: impl FnMut(Contact),
) {
    let mut emit = |point, normal, distance| {
        if distance < margin {
            add(Contact {
                point,
                normal,
                distance,
            });
        }
    };
    match (a.shape, b.shape) {
        (Shape::HeightField(_), Shape::Plane | Shape::HeightField(_))
        | (Shape::Plane, Shape::HeightField(_)) => {}
        (Shape::HeightField(id), _) => {
            collision_heightfield::collide(&fields[id], b, p, q, margin, emit)
        }
        (_, Shape::HeightField(id)) => collision_heightfield::collide(
            &fields[id],
            a,
            q,
            p,
            margin,
            |point, normal, distance| emit(point, -normal, distance),
        ),
        (
            Shape::Plane,
            Shape::Sphere | Shape::Box | Shape::Capsule | Shape::Ellipsoid | Shape::Cylinder,
        ) => plane(b, p, q, margin, add),
        (
            Shape::Sphere | Shape::Box | Shape::Capsule | Shape::Ellipsoid | Shape::Cylinder,
            Shape::Plane,
        ) => plane(a, q, p, margin, |mut contact| {
            contact.normal = -contact.normal;
            add(contact);
        }),
        (Shape::Sphere, Shape::Sphere) => {
            let fallback = (p.rotation * Vec3::z()).cross(&(q.rotation * Vec3::z()));
            if let Some(contact) = capsule::round_contact(
                p.translation.vector,
                q.translation.vector,
                [a.size.x, b.size.x],
                margin,
                fallback,
            ) {
                add(contact);
            }
        }
        (Shape::Sphere, Shape::Box) => sphere_box(a.size.x, b.size, p, q, margin)
            .into_iter()
            .for_each(add),
        (Shape::Box, Shape::Sphere) => {
            if let Some(mut contact) = sphere_box(b.size.x, a.size, q, p, margin) {
                contact.normal = -contact.normal;
                add(contact);
            }
        }
        (Shape::Sphere, Shape::Capsule | Shape::Cylinder) => {
            if let Some(contact) = round::sphere_axial(a.size.x, b, p, q, margin) {
                add(contact);
            }
        }
        (Shape::Capsule | Shape::Cylinder, Shape::Sphere) => {
            if let Some(mut contact) = round::sphere_axial(b.size.x, a, q, p, margin) {
                contact.normal = -contact.normal;
                add(contact);
            }
        }
        (Shape::Capsule, Shape::Capsule) => {
            round::capsules(a.size, b.size, p, q, margin, add);
        }
        (Shape::Capsule, Shape::Box) | (Shape::Box, Shape::Capsule) => {
            let (capsule, capsule_pose, cuboid, box_pose, sign) = if a.shape == Shape::Capsule {
                (a, p, b, q, 1.)
            } else {
                (b, q, a, p, -1.)
            };
            let half_axis = capsule_pose
                .rotation
                .to_rotation_matrix()
                .matrix()
                .column(2)
                * capsule.size.y;
            capsule_box::capsule_box(
                capsule_pose.translation.vector,
                half_axis,
                capsule.size.x,
                box_pose,
                cuboid.size,
                margin,
                |mut contact| {
                    contact.normal *= sign;
                    add(contact);
                },
            );
        }
        (Shape::Box, Shape::Box) => {
            box_box(a.size, b.size, p, q, margin, |point, normal, distance| {
                if distance <= margin {
                    add(Contact {
                        point,
                        normal,
                        distance,
                    });
                }
            })
        }
        (Shape::Ellipsoid, _) | (_, Shape::Ellipsoid) => {
            ellipsoid_contact(a, b, p, q, margin, emit);
        }
        (Shape::Mesh(_) | Shape::Cylinder | Shape::Capsule, _)
        | (_, Shape::Mesh(_) | Shape::Cylinder) => {
            convex(a, b, p, q, margin, emit);
        }
        (Shape::Plane, Shape::Plane) => {}
    }
}

pub(crate) struct Ellipsoid(pub(crate) Vec3);

impl SupportMap for Ellipsoid {
    fn local_support_point(&self, direction: &Vec3) -> Point3<f64> {
        self.0
            .component_mul(
                &self
                    .0
                    .component_mul(direction)
                    .try_normalize(0.)
                    .unwrap_or_else(Vec3::x),
            )
            .into()
    }
}

pub(crate) fn collider_pose(geom: &Geom, mut pose: Pose) -> Pose {
    if geom.shape == Shape::Cylinder {
        // Parry's cylinder is Y-aligned, whereas MJCF uses local Z.
        pose.rotation *=
            UnitQuaternion::from_axis_angle(&Vec3::x_axis(), std::f64::consts::FRAC_PI_2);
    }
    pose
}

pub(crate) fn convex_geom_support<'a>(
    geom: &'a Geom,
    ellipsoid: &'a Ellipsoid,
    pose: &Pose,
) -> Option<(&'a dyn SupportMap, Aabb)> {
    if geom.shape == Shape::Ellipsoid {
        let axes = pose.rotation.to_rotation_matrix().matrix()
            * nalgebra::Matrix3::from_diagonal(&ellipsoid.0);
        let half_extents = Vec3::from_fn(|i, _| axes.row(i).norm());
        Some((
            ellipsoid,
            Aabb::from_half_extents(pose.translation.vector.into(), half_extents),
        ))
    } else {
        let collider = geom.collider.as_ref()?;
        Some((collider.as_support_map()?, collider.compute_aabb(pose)))
    }
}

fn ellipsoid_contact(
    a: &Geom,
    b: &Geom,
    p: &Pose,
    q: &Pose,
    margin: f64,
    mut add: impl FnMut(Vec3, Vec3, f64),
) {
    let (p, q) = (collider_pose(a, *p), collider_pose(b, *q));
    let (first, second) = (Ellipsoid(a.size), Ellipsoid(b.size));
    let (Some((left, left_bounds)), Some((right, right_bounds))) = (
        convex_geom_support(a, &first, &p),
        convex_geom_support(b, &second, &q),
    ) else {
        return;
    };
    let prediction = margin.max(0.);
    if !left_bounds.loosened(prediction).intersects(&right_bounds) {
        return;
    }
    if let Some(mut contact) =
        query::details::contact_support_map_support_map(&p.inv_mul(&q), left, right, prediction)
    {
        contact.transform_by_mut(&p, &q);
        add(
            (contact.point1.coords + contact.point2.coords) * 0.5,
            *contact.normal1,
            contact.dist,
        );
    }
}

fn convex(
    a: &Geom,
    b: &Geom,
    p: &Pose,
    q: &Pose,
    margin: f64,
    mut add: impl FnMut(Vec3, Vec3, f64),
) {
    if let Some(contact) = convex_contact(a, b, p, q, margin) {
        add(
            (contact.point1.coords + contact.point2.coords) * 0.5,
            *contact.normal1,
            contact.dist,
        );
    }
}

fn convex_contact(a: &Geom, b: &Geom, p: &Pose, q: &Pose, margin: f64) -> Option<query::Contact> {
    let (Some(left), Some(right)) = (&a.collider, &b.collider) else {
        return None;
    };
    let p = collider_pose(a, *p);
    let q = collider_pose(b, *q);
    let prediction = margin.max(0.);
    if a.shape != Shape::Plane
        && b.shape != Shape::Plane
        && !left
            .compute_aabb(&p)
            .loosened(prediction)
            .intersects(&right.compute_aabb(&q))
    {
        return None;
    }
    query::contact(&p, left.as_ref(), &q, right.as_ref(), prediction)
        .ok()
        .flatten()
}

fn plane(b: &Geom, p: &Pose, q: &Pose, margin: f64, mut add: impl FnMut(Contact)) {
    let normal = p.rotation * Vec3::z();
    let origin = p.translation.vector;
    let mut emit = |point, distance| {
        add(Contact {
            point,
            normal,
            distance,
        });
    };
    if b.shape == Shape::Cylinder {
        plane_cylinder(b.size, origin, normal, q, |point, distance| {
            if distance <= margin {
                emit(point, distance);
            }
        });
        return;
    }
    if b.shape == Shape::Ellipsoid {
        let point = Ellipsoid(b.size).support_point(q, &-normal).coords;
        let distance = (point - origin).dot(&normal);
        if distance <= margin {
            emit(point - distance * 0.5 * normal, distance);
        }
        return;
    }
    if matches!(b.shape, Shape::Sphere | Shape::Capsule) {
        let mut sphere = |center: Vec3| {
            let center_distance = (center - origin).dot(&normal);
            if center_distance <= margin + b.size.x {
                let distance = center_distance - b.size.x;
                emit(center - (b.size.x + distance * 0.5) * normal, distance);
            }
        };
        let center = q.translation.vector;
        if b.shape == Shape::Capsule {
            let offset = q.rotation * (Vec3::z() * b.size.y);
            sphere(center + offset);
            sphere(center - offset);
        } else {
            sphere(center);
        }
        return;
    }
    let center = q.translation.vector;
    let center_distance = (center - origin).dot(&normal);
    let mut count = 0;
    // MuJoCo keeps the first four eligible corners in vertex index order.
    for local in box_vertices(b.size) {
        let corner = q.rotation * local;
        let offset = corner.dot(&normal);
        let distance = center_distance + offset;
        if offset <= 0. && distance <= margin {
            emit(center + corner - distance * 0.5 * normal, distance);
            count += 1;
            if count == 4 {
                break;
            }
        }
    }
}

fn plane_cylinder(
    size: Vec3,
    origin: Vec3,
    normal: Vec3,
    pose: &Pose,
    mut add: impl FnMut(Vec3, f64),
) {
    let center = pose.translation.vector;
    let mut axis = pose.rotation * Vec3::z();
    if normal.dot(&axis) > 0. {
        axis = -axis;
    }
    let axial_projection = normal.dot(&axis);
    let radial = (axial_projection * axis - normal)
        .try_normalize(1e-15)
        .unwrap_or_else(|| pose.rotation * Vec3::x())
        * size.x;
    let center_distance = (center - origin).dot(&normal);
    let radial_projection = radial.dot(&normal);
    let axial_offset = size.y * axis;
    let axial_distance = size.y * axial_projection;
    let near = center + axial_offset;
    let far = center - axial_offset;
    let extra = radial
        .cross(&axial_offset)
        .try_normalize(1e-15)
        .unwrap_or_else(Vec3::x)
        * (size.x * 0.5 * 3_f64.sqrt());
    let near_rim = near - 0.5 * radial;
    for (point, distance) in [
        (
            near + radial,
            center_distance + axial_distance + radial_projection,
        ),
        (
            far + radial,
            center_distance - axial_distance + radial_projection,
        ),
        (
            near_rim + extra,
            center_distance + axial_distance - 0.5 * radial_projection,
        ),
        (
            near_rim - extra,
            center_distance + axial_distance - 0.5 * radial_projection,
        ),
    ] {
        add(point - 0.5 * distance * normal, distance);
    }
}

pub(crate) fn collide_rod_box(
    shape: Shape,
    pose: &Pose,
    size: Vec3,
    rod: &crate::FlexBox,
    margin: f64,
    mut add: impl FnMut(Contact),
) {
    let emit = |point, normal, distance| {
        if distance <= margin {
            add(Contact {
                point,
                normal,
                distance,
            });
        }
    };
    match shape {
        Shape::Sphere => sphere_box(size.x, rod.half_size, pose, &rod.pose, margin)
            .into_iter()
            .for_each(add),
        Shape::Box => box_box(size, rod.half_size, pose, &rod.pose, margin, emit),
        Shape::Capsule => capsule_box::capsule_box(
            pose.translation.vector,
            pose.rotation * (size.y * Vec3::z()),
            size.x,
            &rod.pose,
            rod.half_size,
            margin,
            add,
        ),
        _ => unreachable!("rod box contacts use sphere, box, or capsule primitives"),
    }
}

fn sphere_box(radius: f64, size: Vec3, p: &Pose, q: &Pose, margin: f64) -> Option<Contact> {
    let center = q
        .inverse_transform_point(&p.translation.vector.into())
        .coords;
    let contact = sphere_box_local(center, radius, size, margin)?;
    Some(Contact {
        point: q.transform_point(&contact.point.into()).coords,
        normal: q.rotation * contact.normal,
        distance: contact.distance,
    })
}

fn sphere_box_local(center: Vec3, radius: f64, size: Vec3, margin: f64) -> Option<Contact> {
    let near = center.zip_map(&size, |x, r| x.clamp(-r, r));
    let delta = near - center;
    let separation = delta.norm();
    if separation - radius > margin {
        return None;
    }
    if separation > 1e-15 {
        let normal = delta / separation;
        return Some(Contact {
            point: 0.5 * near + 0.5 * (center + radius * normal),
            normal,
            distance: separation - radius,
        });
    }
    // A center on or inside the box uses the nearest face, with negative
    // faces winning ties on each axis.
    let mut closest = f64::INFINITY;
    let mut normal = Vec3::zeros();
    for axis in 0..3 {
        for side in [-1., 1.] {
            let distance = (side * size[axis] - center[axis]).abs();
            if distance < closest {
                closest = distance;
                normal = Vec3::ith(axis, -side);
            }
        }
    }
    Some(Contact {
        point: center + 0.5 * (radius - closest) * normal,
        normal,
        distance: -closest - radius,
    })
}

fn box_vertices(size: Vec3) -> [Vec3; 8] {
    std::array::from_fn(|i| {
        Vec3::from_fn(|axis, _| {
            if i & (1 << axis) == 0 {
                -size[axis]
            } else {
                size[axis]
            }
        })
    })
}

fn box_box(
    a: Vec3,
    b: Vec3,
    p: &Pose,
    q: &Pose,
    margin: f64,
    mut add: impl FnMut(Vec3, Vec3, f64),
) {
    let axes = |pose: &Pose| {
        [
            pose.rotation * Vec3::x(),
            pose.rotation * Vec3::y(),
            pose.rotation * Vec3::z(),
        ]
    };
    let u = axes(p);
    let v = axes(q);
    let offset = q.translation.vector - p.translation.vector;
    let radius = |n: Vec3, axes: [Vec3; 3], size: Vec3| {
        (0..3).map(|i| size[i] * n.dot(&axes[i]).abs()).sum::<f64>()
    };
    let mut best = (f64::NEG_INFINITY, Vec3::x(), 0);
    let mut face = best;
    let separation_limit = margin + 1e-13 * (a.sum() + b.sum());
    for (i, axis) in u
        .into_iter()
        .chain(v)
        .chain(u.into_iter().flat_map(|x| v.map(|y| x.cross(&y))))
        .enumerate()
    {
        let axis = if i < 6 {
            axis
        } else {
            let length_squared = axis.norm_squared();
            if length_squared < 1e-16 {
                continue;
            }
            axis / length_squared.sqrt()
        };
        let projection = axis.dot(&offset);
        let distance = projection.abs() - radius(axis, u, a) - radius(axis, v, b);
        if distance > separation_limit {
            return;
        }
        let normal = if projection < 0. || (projection == 0. && (3..6).contains(&i)) {
            -axis
        } else {
            axis
        };
        if i < 6 && distance > best.0 {
            best = (distance, normal, i);
            face = best;
        } else if i >= 6 && distance - 1e-6 * distance.abs() > best.0 && distance > face.0 {
            best = (distance, normal, i);
        }
    }
    // A nearly parallel edge normal needs a clear advantage over the face.
    if best.2 >= 6
        && best.1.dot(&face.1).abs() > 0.99
        && best.0 < face.0 + 0.05 * face.0.abs() + 1e-15
    {
        best = face;
    }
    let (_, normal, feature) = best;
    if feature < 6 {
        let reference_a = feature < 3;
        let (reference, incident, rsize, isize, raxis, outward) = if reference_a {
            (p, q, a, b, feature, normal)
        } else {
            (q, p, b, a, feature - 3, -normal)
        };
        let incident_axes = axes(incident);
        let mut index = 0;
        for axis in 1..3 {
            if incident_axes[axis].dot(&outward).abs() > incident_axes[index].dot(&outward).abs() {
                index = axis;
            }
        }
        let mut face = Vec3::zeros();
        face[index] = if incident_axes[index].dot(&outward) > 0. {
            -isize[index]
        } else {
            isize[index]
        };
        let mut polygon = [Vec3::zeros(); 12];
        for (i, (x, y)) in [(1., 1.), (-1., 1.), (-1., -1.), (1., -1.)]
            .into_iter()
            .enumerate()
        {
            face[(index + 1) % 3] = x * isize[(index + 1) % 3];
            face[(index + 2) % 3] = y * isize[(index + 2) % 3];
            polygon[i] = reference
                .inverse_transform_point(&incident.transform_point(&face.into()))
                .coords;
        }
        let axes = [(raxis + 1) % 3, (raxis + 2) % 3];
        let mut len = 4;
        for axis in axes {
            for side in [1., -1.] {
                len = clip(&mut polygon, len, axis, side, rsize[axis]);
            }
        }
        let [x, y] = axes;
        let duplicate_distance = 1e-14 * (rsize[x].powi(2) + rsize[y].powi(2));
        let side = if reference_a {
            if offset.dot(&u[raxis]) < 0. { -1. } else { 1. }
        } else if (-offset).dot(&v[raxis]) < 0. {
            -1.
        } else {
            1.
        };
        let mut accepted = [Vec3::zeros(); 12];
        let mut count = 0;
        for &point in &polygon[..len] {
            let separation = side * point[raxis] - rsize[raxis];
            if separation > margin
                || accepted[..count].iter().any(|prior| {
                    (point[x] - prior[x]).powi(2) + (point[y] - prior[y]).powi(2)
                        < duplicate_distance
                })
            {
                continue;
            }
            accepted[count] = point;
            count += 1;
            let world =
                reference.transform_point(&point.into()).coords - outward * separation * 0.5;
            add(world, normal, separation);
        }
        return;
    }

    let [i, j] = [(feature - 6) / 3, (feature - 6) % 3];
    let edges1 = box_edge_centers(p, a, i, normal);
    let edges2 = box_edge_centers(q, b, j, -normal);
    let (left, right) = (u[i], v[j]);
    let alignment = left.dot(&right);
    let denominator = 1. - alignment * alignment;
    let mut nearest = (f64::INFINITY, Vec3::zeros(), Vec3::zeros());
    for origin1 in edges1.into_iter().flatten() {
        for origin2 in edges2.into_iter().flatten() {
            let offset = origin2 - origin1;
            let x = left.dot(&offset);
            let y = right.dot(&offset);
            let s = if denominator < 1e-15 {
                0.
            } else {
                (x - alignment * y) / denominator
            };
            let s = s.clamp(-a[i], a[i]);
            let t = (alignment * s - y).clamp(-b[j], b[j]);
            let s = (x + alignment * t).clamp(-a[i], a[i]);
            let one = origin1 + s * left;
            let two = origin2 + t * right;
            let squared = (two - one).norm_squared();
            if squared < nearest.0 {
                nearest = (squared, one, two);
            }
        }
    }
    let (_, one, two) = nearest;
    let distance = (two - one).dot(&normal);
    if distance <= separation_limit {
        add((one + two) * 0.5, normal, distance);
    }
}

fn box_edge_centers(pose: &Pose, size: Vec3, axis: usize, direction: Vec3) -> [Option<Vec3>; 2] {
    let local = pose.rotation.inverse_transform_vector(&direction);
    let transverse = [(axis + 1) % 3, (axis + 2) % 3];
    let mut center = Vec3::zeros();
    for i in transverse {
        center[i] = if local[i] >= 0. { size[i] } else { -size[i] };
    }
    let world = |center| pose.transform_point(&center).coords;
    let first = world(center.into());
    let second = transverse
        .into_iter()
        .find(|&i| local[i].abs() < 1e-9)
        .map(|i| {
            center[i] = -center[i];
            world(center.into())
        });
    [Some(first), second]
}

fn clip(points: &mut [Vec3; 12], len: usize, axis: usize, side: f64, limit: f64) -> usize {
    let mut output = [Vec3::zeros(); 12];
    let mut count = 0;
    for i in 0..len {
        let a = points[i];
        let b = points[(i + 1) % len];
        let da = side * a[axis] - limit;
        let db = side * b[axis] - limit;
        if da <= 0. {
            output[count] = a;
            count += 1;
        }
        if (da < 0. && db > 0.) || (da > 0. && db < 0.) {
            output[count] = a + (da / (da - db)) * (b - a);
            count += 1;
        }
    }
    *points = output;
    count
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "native-bindings")]
    #[test]
    fn cylinder_plane_contact_manifolds_match_native_and_hermetic_mjb() {
        use crate::{Assets, Model, native::Library};

        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for (angle, height, count) in [
            (0., 0.124, 3),
            (0., 0.13, 3),
            (0.43, 0.148, 1),
            (1.55, 0.075, 2),
            (0.43, 0.18, 0),
        ] {
            let xml = format!(
                r#"<mujoco>
                    <compiler angle="radian"/>
                    <option timestep=".001" gravity=".1 -.2 -3" tolerance="1e-13"/>
                    <worldbody>
                        <geom name="ground" type="plane" size="1 1 .02" friction=".7 .02 .005"/>
                        <body pos=".13 -.18 {height}" euler="0 {angle} 0">
                            <freejoint/>
                            <geom name="cylinder" type="cylinder" size=".08 .13" mass="1.4"/>
                        </body>
                    </worldbody>
                    <sensor>
                        <contact geom1="ground" geom2="cylinder" num="4" data="found dist pos normal"/>
                        <contact geom1="cylinder" geom2="ground" num="4" data="found force pos"/>
                    </sensor>
                </mujoco>"#
            );
            let upstream = library
                .load_bundle("cylinder.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let from_native = Model::from_bytes(
                "cylinder.mjb",
                &upstream.to_hermetic_mjb().unwrap(),
                &assets,
            )
            .unwrap();
            let from_rust = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let mut native = [
                upstream.make_data().unwrap(),
                from_rust.make_data().unwrap(),
            ];
            let mut rust = [rust.make_data().unwrap(), from_native.make_data().unwrap()];
            let velocity = [0.08, -0.05, -0.11, 0.14, -0.17, 0.12];
            for data in &mut native {
                data.qvel_mut().copy_from_slice(&velocity);
            }
            for data in &mut rust {
                data.qvel_mut().copy_from_slice(&velocity);
            }
            for step in 0..6 {
                native.iter_mut().for_each(|data| data.step());
                rust.iter_mut().for_each(|data| data.step().unwrap());
                if step == 0 {
                    assert_eq!(native[0].sensordata()[0], f64::from(count));
                }
                for (actual, expected) in [
                    (rust[0].sensordata(), native[0].sensordata()),
                    (rust[1].sensordata(), native[0].sensordata()),
                    (native[1].sensordata(), native[0].sensordata()),
                    (rust[0].qacc(), native[0].qacc()),
                    (rust[1].qacc(), native[0].qacc()),
                ] {
                    assert_eq!(actual.len(), expected.len());
                    for (channel, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (actual - expected).abs() < 1e-7,
                            "angle {angle}, height {height}, step {step}, channel {channel}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    use super::*;
    use crate::{Assets, mjcf::Model};

    #[cfg(feature = "native-bindings")]
    #[test]
    fn sphere_and_capsule_box_boundary_contacts_match_native_after_mjb_transfer() {
        use crate::{Model, native::Library};

        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::from([(
            "fixture.urdf".into(),
            br#"<robot name="fixture">
                <link name="base">
                    <collision name="box"><geometry><box size=".5 .75 1"/></geometry></collision>
                </link>
            </robot>"#
                .to_vec(),
        )]);
        for (geometry, position, count) in [
            (r#"type="sphere" size=".125""#, ".40625 0 0", 1),
            (r#"type="sphere" size=".125""#, ".406251 0 0", 0),
            (r#"type="sphere" size=".125""#, "1e-20 0 0", 1),
            (
                r#"type="sphere" size=".125""#,
                ".2500000000000002 .3750000000000006 0",
                1,
            ),
            (
                r#"type="capsule" size=".125" fromto="0 -.07 0 0 .07 0""#,
                ".40625 0 0",
                2,
            ),
        ] {
            let xml = format!(
                r#"<mujoco>
                    <option timestep=".0005" gravity=".1 -.2 -3" tolerance="1e-13"/>
                    <asset><model name="fixture" file="fixture.urdf"/></asset>
                    <worldbody>
                        <attach model="fixture" prefix="fixture/"/>
                        <body pos="{position}">
                            <freejoint/>
                            <geom name="object" {geometry} mass="1.4" margin=".03125"/>
                        </body>
                    </worldbody>
                    <sensor>
                        <contact geom1="object" geom2="fixture/box" num="2" data="found dist pos normal"/>
                        <fromto geom1="fixture/box" geom2="object" cutoff=".08"/>
                    </sensor>
                </mujoco>"#
            );
            let native = library
                .load_bundle("box.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let native_mjb = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let rust_mjb = Model::from_bytes(
                "box.mjb",
                &native.to_hermetic_mjb().unwrap(),
                &Assets::new(),
            )
            .unwrap();
            let mut native = [native.make_data().unwrap(), native_mjb.make_data().unwrap()];
            let mut rust = [rust.make_data().unwrap(), rust_mjb.make_data().unwrap()];
            let velocity = [-0.08, 0.05, -0.11, 0.14, -0.17, 0.12];
            for (native, rust) in native.iter_mut().zip(&mut rust) {
                native.qvel_mut().copy_from_slice(&velocity);
                rust.qvel_mut().copy_from_slice(&velocity);
            }
            for step in 0..5 {
                native.iter_mut().for_each(|data| data.step());
                rust.iter_mut().for_each(|data| data.step().unwrap());
                if step == 0 {
                    assert_eq!(native[0].contact_count(), count, "{geometry} at {position}");
                }
                for (actual, expected) in [
                    (native[1].sensordata(), native[0].sensordata()),
                    (rust[0].sensordata(), native[0].sensordata()),
                    (rust[1].sensordata(), native[0].sensordata()),
                    (native[1].qacc(), native[0].qacc()),
                    (rust[0].qacc(), native[0].qacc()),
                    (rust[1].qacc(), native[0].qacc()),
                ] {
                    assert_eq!(actual.len(), expected.len());
                    for (channel, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (actual - expected).abs() < 1e-7,
                            "{geometry} at {position}, step {step}, channel {channel}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "native-bindings")]
    #[test]
    fn plane_primitive_contacts_match_native_after_mjb_transfer() {
        use crate::{Model, native::Library};

        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::from([(
            "box.urdf".into(),
            br#"<robot name="box">
                <link name="base">
                    <inertial>
                        <mass value="1.4"/>
                        <inertia ixx=".0073" iyy=".0073" izz=".0073" ixy="0" ixz="0" iyz="0"/>
                    </inertial>
                    <collision name="hull"><geometry><box size=".25 .25 .25"/></geometry></collision>
                </link>
            </robot>"#
                .to_vec(),
        )]);
        for (shape, size, height, angles, count) in [
            ("box", ".12 .11 .1", 0.075, ".35 .25 .1", 3.),
            ("box", ".125 .125 .125", 0.15625, "0 0 0", 4.),
            ("capsule", ".08 .13", 0.045, ".2 1.5 .3", 2.),
            ("capsule", ".125 .125", 0.28125, "0 0 0", 1.),
            ("sphere", ".125", 0.15625, "0 0 0", 1.),
            ("ellipsoid", ".08 .11 .125", 0.15625, "0 0 0", 1.),
            ("urdf box", "", 0.15625, "0 0 0", 4.),
        ] {
            let (model_asset, object, geom_name) = if shape == "urdf box" {
                (
                    r#"<asset><model name="box" file="box.urdf"/></asset>"#,
                    r#"<attach model="box" prefix="robot/"/>"#.to_owned(),
                    "robot/hull",
                )
            } else {
                (
                    "",
                    format!(r#"<geom name="object" type="{shape}" size="{size}" mass="1.4"/>"#),
                    "object",
                )
            };
            let xml = format!(
                r#"<mujoco>
                    <compiler angle="radian"/>
                    <option timestep=".001" gravity=".1 -.2 -3" tolerance="1e-13"/>
                    {model_asset}
                    <worldbody>
                        <geom name="ground" type="plane" size="1 1 .02" margin=".03125"/>
                        <body pos=".13 -.18 {height}" euler="{angles}">
                            <freejoint/>
                            {object}
                        </body>
                    </worldbody>
                    <sensor>
                        <contact geom1="ground" geom2="{geom_name}" num="4"
                            data="found dist pos normal tangent"/>
                    </sensor>
                </mujoco>"#
            );
            let native = library
                .load_bundle("geometry.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let native_mjb = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let rust_mjb = Model::from_bytes(
                "geometry.mjb",
                &native.to_hermetic_mjb().unwrap(),
                &Assets::new(),
            )
            .unwrap();

            let mut expected = native.make_data().unwrap();
            let mut native_mjb = native_mjb.make_data().unwrap();
            let mut rust = [rust.make_data().unwrap(), rust_mjb.make_data().unwrap()];
            let velocity = [0.08, -0.05, -0.11, 0.14, -0.17, 0.12];
            expected.qvel_mut().copy_from_slice(&velocity);
            native_mjb.qvel_mut().copy_from_slice(&velocity);
            for data in &mut rust {
                data.qvel_mut().copy_from_slice(&velocity);
            }
            for step in 0..5 {
                expected.step();
                native_mjb.step();
                for data in &mut rust {
                    data.step().unwrap();
                }
                if step == 0 {
                    assert_eq!(expected.sensordata()[0], count, "{shape} at {height}");
                }
                for (actual, expected) in [
                    (native_mjb.sensordata(), expected.sensordata()),
                    (rust[0].sensordata(), expected.sensordata()),
                    (rust[1].sensordata(), expected.sensordata()),
                    (native_mjb.qacc(), expected.qacc()),
                    (rust[0].qacc(), expected.qacc()),
                    (rust[1].qacc(), expected.qacc()),
                ] {
                    assert_eq!(actual.len(), expected.len());
                    for (channel, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (actual - expected).abs() < 1e-7,
                            "{shape} at {height}, step {step}, channel {channel}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ellipsoid_contacts_a_box_at_the_rotated_semiaxis() {
        let model = Model::from_xml(
            r#"<mujoco><worldbody>
                <geom type="ellipsoid" size=".2 .3 .4"/>
                <geom type="box" size=".1 .45 .45"/>
            </worldbody></mujoco>"#,
            &Assets::new(),
        )
        .unwrap();
        let ellipsoid = Pose::rotation(Vec3::y() * std::f64::consts::FRAC_PI_2);
        for (center, expected) in [(0.51, None), (0.49, Some(-0.01))] {
            let box_pose = Pose::translation(center, 0., 0.);
            for (left, right, p, q, direction) in [
                (0, 1, ellipsoid, box_pose, 1.),
                (1, 0, box_pose, ellipsoid, -1.),
            ] {
                let mut hits = Vec::new();
                collide(
                    &model.geoms[left],
                    &model.geoms[right],
                    &p,
                    &q,
                    &[],
                    0.,
                    |hit| hits.push(hit),
                );
                if let Some(distance) = expected {
                    assert_eq!(hits.len(), 1);
                    assert!((hits[0].distance - distance).abs() < 1e-6);
                    assert!(hits[0].normal.x * direction > 0.999);
                    assert!((hits[0].point.x - 0.395).abs() < 1e-6);
                } else {
                    assert!(hits.is_empty());
                }
            }
        }
    }

    #[test]
    fn binary_stl_hull_contacts_cylinder_along_its_mjcf_axis() {
        // An STL tetrahedron resting on the cylinder's upper cap.
        let points = [
            [-0.2_f32, -0.2, 0.],
            [0.2, -0.2, 0.],
            [0., 0.2, 0.],
            [0., 0., 0.4],
        ];
        let mut stl = vec![0; 80];
        stl.extend(4_u32.to_le_bytes());
        for face in [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]] {
            stl.extend([0; 12]);
            for coordinate in face.into_iter().flat_map(|index| points[index]) {
                stl.extend(coordinate.to_le_bytes());
            }
            stl.extend([0; 2]);
        }
        let xml = r#"<mujoco>
            <asset><mesh name="tetrahedron" file="tetrahedron.stl"/></asset>
            <worldbody>
                <geom type="cylinder" size=".5 .6"/>
                <geom type="mesh" mesh="tetrahedron"/>
            </worldbody>
        </mujoco>"#;
        let model = Model::from_xml(xml, &Assets::from([("tetrahedron.stl".into(), stl)])).unwrap();
        let [cylinder, hull] = model.geoms.as_slice() else {
            panic!("expected two geoms")
        };
        let separated = Pose::translation(0., 0., 0.7) * hull.pose;
        collide(cylinder, hull, &cylinder.pose, &separated, &[], 0., |_| {
            panic!("unexpected contact")
        });
        let overlapping = Pose::translation(0., 0., 0.59) * hull.pose;
        for (a, b, p, q, sign) in [
            (cylinder, hull, cylinder.pose, overlapping, 1.),
            (hull, cylinder, overlapping, cylinder.pose, -1.),
        ] {
            let mut hits = Vec::new();
            collide(a, b, &p, &q, &[], 0., |contact| hits.push(contact));
            assert_eq!(hits.len(), 1);
            assert!(hits[0].normal.z * sign > 0.99);
            assert!((hits[0].distance + 0.01).abs() < 1e-5);
        }
    }
}
