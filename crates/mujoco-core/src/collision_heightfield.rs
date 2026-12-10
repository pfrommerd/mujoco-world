//! Heightfield contacts against the finite triangular prisms used by MuJoCo 4.0.1.
//! See engine_collision_convex.c in the Apache-2.0 upstream source.

use nalgebra::Point3;
use parry3d_f64::{
    query::{self, PointQuery},
    shape::{SupportMap, Triangle},
};

use crate::{
    HeightField, Shape,
    collision::{Ellipsoid, collider_pose},
    mjcf::{Geom, Pose, Vec3},
};

pub(crate) fn collide(
    field: &HeightField,
    obj: &Geom,
    terrain_pose: &Pose,
    object_pose: &Pose,
    margin: f64,
    mut emit: impl FnMut(Vec3, Vec3, f64),
) {
    let ellipsoid = Ellipsoid(obj.size);
    let support: &dyn SupportMap = if obj.shape == Shape::Ellipsoid {
        &ellipsoid
    } else if let Some(support) = obj
        .collider
        .as_ref()
        .and_then(|shape| shape.as_support_map())
    {
        support
    } else {
        return;
    };
    let [x, y, top, base] = field.size;
    let relative = terrain_pose.inv_mul(&collider_pose(obj, *object_pose));
    let (min, max) = (
        Vec3::from_fn(|axis, _| {
            support.support_point(&relative, &-Vec3::ith(axis, 1.))[axis] - margin
        }),
        Vec3::from_fn(|axis, _| {
            support.support_point(&relative, &Vec3::ith(axis, 1.))[axis] + margin
        }),
    );
    if min.x > x || max.x < -x || min.y > y || max.y < -y || min.z > top || max.z < -base {
        return;
    }
    let index_range = |a: f64, b: f64, extent: f64, count: usize| {
        let grid = |position| (position + extent) / (2. * extent) * (count - 1) as f64;
        let first = grid(a).floor().max(0.) as usize;
        let end = (grid(b).ceil() as usize).min(count - 1);
        first..end
    };
    let rows = index_range(min.y, max.y, y, field.rows);
    let columns = index_range(min.x, max.x, x, field.cols);
    let mut count = 0;
    for row in rows {
        for col in columns.clone() {
            for surface in field.cell_triangles(row, col) {
                if surface.iter().all(|point| point.z < min.z) {
                    continue;
                }
                let prism = Prism { surface, base };
                let contact = if obj.shape == Shape::Sphere {
                    prism.sphere_contact(relative.translation.vector, obj.size.x)
                } else {
                    query::details::contact_support_map_support_map(
                        &relative,
                        &prism,
                        support,
                        margin.max(0.),
                    )
                    .map(|contact| {
                        let second = relative.transform_point(&contact.point2).coords;
                        (
                            (contact.point1.coords + second) * 0.5,
                            *contact.normal1,
                            contact.dist,
                        )
                    })
                };
                if let Some((point, normal, distance)) = contact
                    && distance < margin
                {
                    emit(
                        terrain_pose.transform_point(&point.into()).coords,
                        terrain_pose.rotation * normal,
                        distance,
                    );
                    count += 1;
                    if count == 50 {
                        return;
                    }
                }
            }
        }
    }
}

struct Prism {
    surface: [Vec3; 3],
    base: f64,
}

impl Prism {
    fn vertices(&self) -> [Vec3; 6] {
        let [a, b, c] = self.surface;
        let lower = |p: Vec3| Vec3::new(p.x, p.y, -self.base);
        [a, b, c, lower(a), lower(b), lower(c)]
    }

    fn sphere_contact(&self, center: Vec3, radius: f64) -> Option<(Vec3, Vec3, f64)> {
        let points = self.vertices();
        let faces = [
            [0, 1, 2],
            [5, 4, 3],
            [0, 3, 4],
            [0, 4, 1],
            [1, 4, 5],
            [1, 5, 2],
            [2, 5, 3],
            [2, 3, 0],
        ];
        let mut inside = true;
        let mut nearest = None;
        let mut best_distance = f64::INFINITY;
        for face in faces {
            let [a, b, c] = face.map(|vertex| points[vertex]);
            let normal = (b - a).cross(&(c - a)).try_normalize(1e-15)?;
            inside &= (center - a).dot(&normal) <= 0.;
            let point = Triangle::new(a.into(), b.into(), c.into())
                .project_local_point(&center.into(), false)
                .point
                .coords;
            let squared = (point - center).norm_squared();
            if squared < best_distance {
                best_distance = squared;
                nearest = Some((point, normal));
            }
        }
        let (point, face_normal) = nearest?;
        let delta = center - point;
        let orientation = if inside { -1. } else { 1. };
        let normal = delta
            .try_normalize(1e-15)
            .map_or(face_normal, |normal| orientation * normal);
        let sphere = center - radius * normal;
        Some((
            (point + sphere) * 0.5,
            normal,
            orientation * best_distance.sqrt() - radius,
        ))
    }
}

impl SupportMap for Prism {
    fn local_support_point(&self, direction: &Vec3) -> Point3<f64> {
        let points = if direction.z < 0. {
            self.surface.map(|p| Vec3::new(p.x, p.y, -self.base))
        } else {
            self.surface
        };
        points
            .into_iter()
            .max_by(|a, b| a.dot(direction).total_cmp(&b.dot(direction)))
            .unwrap()
            .into()
    }
}
