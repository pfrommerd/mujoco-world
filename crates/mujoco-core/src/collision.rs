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
    let pos = |pose: &Pose| pose.translation.vector;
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
        (Shape::Plane, Shape::Sphere | Shape::Box | Shape::Capsule | Shape::Ellipsoid) => {
            plane(a, b, p, q, emit)
        }
        (Shape::Sphere | Shape::Box | Shape::Capsule | Shape::Ellipsoid, Shape::Plane) => {
            plane(b, a, q, p, |x, n, d| emit(x, -n, d))
        }
        (Shape::Sphere, Shape::Sphere) => {
            let delta = pos(q) - pos(p);
            let length = delta.norm();
            let normal = delta.try_normalize(1e-15).unwrap_or_else(Vec3::x);
            let distance = length - a.size.x - b.size.x;
            emit(
                pos(p) + (a.size.x + distance * 0.5) * normal,
                normal,
                distance,
            );
        }
        (Shape::Sphere, Shape::Box) => sphere_box(a, b, p, q, emit),
        (Shape::Box, Shape::Sphere) => sphere_box(b, a, q, p, |x, n, d| emit(x, -n, d)),
        (Shape::Box, Shape::Box) => box_box(a, b, p, q, margin, emit),
        (Shape::Ellipsoid, _) | (_, Shape::Ellipsoid) => {
            ellipsoid_contact(a, b, p, q, margin, emit);
        }
        (Shape::Mesh(_) | Shape::Cylinder | Shape::Capsule, _)
        | (_, Shape::Mesh(_) | Shape::Cylinder | Shape::Capsule) => {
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

fn ellipsoid_contact(
    a: &Geom,
    b: &Geom,
    p: &Pose,
    q: &Pose,
    margin: f64,
    mut add: impl FnMut(Vec3, Vec3, f64),
) {
    fn support<'a>(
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
    let (p, q) = (collider_pose(a, *p), collider_pose(b, *q));
    let (first, second) = (Ellipsoid(a.size), Ellipsoid(b.size));
    let (Some((left, left_bounds)), Some((right, right_bounds))) =
        (support(a, &first, &p), support(b, &second, &q))
    else {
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
    let (Some(left), Some(right)) = (&a.collider, &b.collider) else {
        return;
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
        return;
    }
    if let Ok(Some(contact)) = query::contact(&p, left.as_ref(), &q, right.as_ref(), prediction) {
        add(
            (contact.point1.coords + contact.point2.coords) * 0.5,
            *contact.normal1,
            contact.dist,
        );
    }
}

fn plane(_a: &Geom, b: &Geom, p: &Pose, q: &Pose, mut add: impl FnMut(Vec3, Vec3, f64)) {
    let normal = p.rotation * Vec3::z();
    let origin = p.translation.vector;
    if b.shape == Shape::Ellipsoid {
        let point = Ellipsoid(b.size).support_point(q, &-normal).coords;
        let distance = (point - origin).dot(&normal);
        add(point - distance * 0.5 * normal, normal, distance);
        return;
    }
    if matches!(b.shape, Shape::Sphere | Shape::Capsule) {
        let mut sphere = |center: Vec3| {
            let distance = (center - origin).dot(&normal) - b.size.x;
            add(
                center - (b.size.x + distance * 0.5) * normal,
                normal,
                distance,
            );
        };
        let center = q.translation.vector;
        if b.shape == Shape::Capsule && b.size.y > 0. {
            let offset = q.rotation * (Vec3::z() * b.size.y);
            sphere(center - offset);
            sphere(center + offset);
        } else {
            sphere(center);
        }
        return;
    }
    let mut candidates = [(0., Vec3::zeros()); 8];
    for (point, local) in candidates.iter_mut().zip(vertices(b.size)) {
        let world = q.transform_point(&local.into()).coords;
        *point = ((world - origin).dot(&normal), world);
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (distance, point) in candidates.into_iter().take(4) {
        add(point - distance * 0.5 * normal, normal, distance);
    }
}

fn sphere_box(s: &Geom, b: &Geom, p: &Pose, q: &Pose, mut add: impl FnMut(Vec3, Vec3, f64)) {
    let center = q
        .inverse_transform_point(&p.translation.vector.into())
        .coords;
    let near = center.zip_map(&b.size, |x, r| x.clamp(-r, r));
    let delta = near - center;
    let (normal, distance) = if let Some(n) = delta.try_normalize(1e-15) {
        (q.rotation * n, delta.norm() - s.size.x)
    } else {
        let slack = b.size - center.abs();
        let axis = slack.imin();
        let mut n = Vec3::zeros();
        n[axis] = if center[axis] >= 0. { -1. } else { 1. };
        (q.rotation * n, -slack[axis] - s.size.x)
    };
    add(
        p.translation.vector + (s.size.x + distance * 0.5) * normal,
        normal,
        distance,
    );
}

fn vertices(size: Vec3) -> [Vec3; 8] {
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
    a: &Geom,
    b: &Geom,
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
    for (i, axis) in u
        .into_iter()
        .chain(v)
        .chain(u.into_iter().flat_map(|x| v.map(|y| x.cross(&y))))
        .enumerate()
    {
        let Some(axis) = axis.try_normalize(1e-12) else {
            continue;
        };
        let projection = axis.dot(&offset);
        let distance = projection.abs() - radius(axis, u, a.size) - radius(axis, v, b.size);
        if distance >= margin {
            return;
        }
        if distance > best.0 + 1e-12 {
            best = (distance, if projection < 0. { -axis } else { axis }, i);
        }
    }
    let (distance, normal, feature) = best;
    if feature < 6 {
        let reference_a = feature < 3;
        let (reference, incident, rsize, isize, raxis, outward) = if reference_a {
            (p, q, a.size, b.size, feature, normal)
        } else {
            (q, p, b.size, a.size, feature - 3, -normal)
        };
        let incident_axes = axes(incident);
        let index = (0..3)
            .max_by(|&i, &j| {
                incident_axes[i]
                    .dot(&outward)
                    .abs()
                    .total_cmp(&incident_axes[j].dot(&outward).abs())
            })
            .unwrap();
        let mut face = Vec3::zeros();
        face[index] = if incident_axes[index].dot(&outward) > 0. {
            -isize[index]
        } else {
            isize[index]
        };
        let mut polygon = [Vec3::zeros(); 12];
        for (i, (x, y)) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .into_iter()
            .enumerate()
        {
            face[(index + 1) % 3] = x * isize[(index + 1) % 3];
            face[(index + 2) % 3] = y * isize[(index + 2) % 3];
            polygon[i] = reference
                .inverse_transform_point(&incident.transform_point(&face.into()))
                .coords;
        }
        let mut len = 4;
        for axis in [(raxis + 1) % 3, (raxis + 2) % 3] {
            for side in [-1., 1.] {
                len = clip(&mut polygon, len, axis, side, rsize[axis]);
            }
        }
        let side = outward.dot(&axes(reference)[raxis]).signum();
        let mut emitted = false;
        for &point in &polygon[..len] {
            let separation = side * point[raxis] - rsize[raxis];
            if separation >= margin {
                continue;
            }
            let world =
                reference.transform_point(&point.into()).coords - outward * separation * 0.5;
            add(world, normal, separation);
            emitted = true;
        }
        if emitted {
            return;
        }
    }
    let support = |pose: &Pose, size: Vec3, direction: Vec3| {
        let local = pose.rotation.inverse_transform_vector(&direction);
        pose.transform_point(
            &Vec3::from_fn(|i, _| {
                if local[i] > 1e-12 {
                    size[i]
                } else if local[i] < -1e-12 {
                    -size[i]
                } else {
                    0.
                }
            })
            .into(),
        )
        .coords
    };
    add(
        (support(p, a.size, normal) + support(q, b.size, -normal)) * 0.5,
        normal,
        distance,
    );
}

fn clip(points: &mut [Vec3; 12], len: usize, axis: usize, side: f64, limit: f64) -> usize {
    if len == 0 {
        return 0;
    }
    let mut output = [Vec3::zeros(); 12];
    let mut count = 0;
    let mut previous = points[len - 1];
    let mut before = side * previous[axis] - limit;
    for &point in &points[..len] {
        let after = side * point[axis] - limit;
        if (before > 0.) != (after > 0.) {
            output[count] = previous + (point - previous) * (before / (before - after));
            count += 1;
        }
        if after <= 0. {
            output[count] = point;
            count += 1;
        }
        previous = point;
        before = after;
    }
    *points = output;
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Assets, mjcf::Model};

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
        let separated = Pose::translation(0., 0., 0.7);
        collide(
            cylinder,
            hull,
            &Pose::identity(),
            &separated,
            &[],
            0.,
            |_| panic!("unexpected contact"),
        );
        let overlapping = Pose::translation(0., 0., 0.59);
        for (a, b, p, q, sign) in [
            (cylinder, hull, Pose::identity(), overlapping, 1.),
            (hull, cylinder, overlapping, Pose::identity(), -1.),
        ] {
            let mut hits = Vec::new();
            collide(a, b, &p, &q, &[], 0., |contact| hits.push(contact));
            assert_eq!(hits.len(), 1);
            assert!(hits[0].normal.z * sign > 0.99);
            assert!((hits[0].distance + 0.01).abs() < 1e-5);
        }
    }
}
