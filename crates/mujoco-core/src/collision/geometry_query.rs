//! Geometry witnesses and signed enclosure for the built-in MuJoCo sensors.

use std::cell::Cell;

use nalgebra::{Matrix3, Point3};
use parry3d_f64::{
    query,
    shape::{SharedShape, SupportMap},
};

use super::{Contact, Ellipsoid, capsule, capsule_box, collide, sphere_box};
use crate::{
    Shape,
    mjcf::{Geom, MeshSupport, Model, Pose, Vec3},
};

pub(crate) struct QueryShape<'a> {
    shape: Shape,
    size: Vec3,
    pose: Pose,
    vertices: &'a [Vec3],
    hull: Option<&'a MeshSupport>,
    vertex: Cell<Option<usize>>,
}

impl<'a> QueryShape<'a> {
    pub(crate) fn new(model: &'a Model, shape: Shape, size: Vec3, pose: Pose) -> Self {
        let (vertices, hull) = match shape {
            Shape::Mesh(id) => {
                let vertices = model.meshes[id].vertices.as_slice();
                let hull = model.mesh_frames[id].support_graph(vertices.len());
                (vertices, hull)
            }
            _ => (&[][..], None),
        };
        Self {
            shape,
            size,
            pose,
            vertices,
            hull,
            vertex: Cell::new(None),
        }
    }

    fn support(&self, direction: Vec3) -> Vec3 {
        self.support_point(&self.pose, &direction).coords
    }

    // The enclosure iteration uses unit directions and the same support
    // arithmetic as the native solver, including cap and vertex ties.
    fn unit_support(&self, rotation: &Matrix3<f64>, direction: Vec3) -> Vec3 {
        if self.shape == Shape::Sphere {
            return self.pose.translation.vector + direction * self.size.x;
        }
        let local = Vec3::from_fn(|axis, _| dot(&rotation.column(axis).into_owned(), &direction));
        let point = match self.shape {
            Shape::Capsule => {
                let mut point = local * self.size.x;
                point.z += if local.z >= 0. {
                    self.size.y
                } else {
                    -self.size.y
                };
                point
            }
            Shape::Cylinder => {
                let squared = local.x * local.x + local.y * local.y;
                let scale = if squared >= 1e-30 {
                    self.size.x / squared.sqrt()
                } else {
                    0.
                };
                Vec3::new(
                    scale * local.x,
                    scale * local.y,
                    if local.z >= 0. {
                        self.size.y
                    } else {
                        -self.size.y
                    },
                )
            }
            Shape::Ellipsoid => {
                let point = local.component_mul(&self.size);
                let squared = dot(&point, &point);
                if squared < 1e-30 {
                    Vec3::new(self.size.x, 0., 0.)
                } else {
                    let reciprocal = 1. / squared.sqrt();
                    point.component_mul(&(reciprocal * self.size))
                }
            }
            _ => self.local_support_point(&local).coords,
        };
        Vec3::from_fn(|axis, _| dot(&rotation.row(axis).transpose(), &point))
            + self.pose.translation.vector
    }

    fn endpoints(&self) -> [Vec3; 2] {
        let offset = self.pose.rotation * Vec3::new(0., 0., self.size.y);
        [
            self.pose.translation.vector - offset,
            self.pose.translation.vector + offset,
        ]
    }
}

impl SupportMap for QueryShape<'_> {
    fn local_support_point(&self, direction: &Vec3) -> Point3<f64> {
        let point = match self.shape {
            Shape::Sphere => direction.try_normalize(1e-15).unwrap_or_else(Vec3::x) * self.size.x,
            Shape::Capsule => {
                let mut point =
                    direction.try_normalize(1e-15).unwrap_or_else(Vec3::x) * self.size.x;
                point.z += if direction.z >= 0. {
                    self.size.y
                } else {
                    -self.size.y
                };
                point
            }
            Shape::Ellipsoid => Ellipsoid(self.size).local_support_point(direction).coords,
            Shape::Cylinder => {
                let radial = direction.xy().try_normalize(1e-15).unwrap_or_default() * self.size.x;
                Vec3::new(
                    radial.x,
                    radial.y,
                    if direction.z >= 0. {
                        self.size.y
                    } else {
                        -self.size.y
                    },
                )
            }
            Shape::Box => Vec3::from_fn(|axis, _| {
                if direction[axis] >= 0. {
                    self.size[axis]
                } else {
                    -self.size[axis]
                }
            }),
            Shape::Mesh(_) => {
                if let Some(hull) = self.hull {
                    let best = hull.support_vertex(self.vertices, *direction, self.vertex.get());
                    self.vertex.set(Some(best));
                    self.vertices[hull.vertex_ids()[best] as usize]
                } else {
                    let mut best = self.vertex.get().unwrap_or_default();
                    let mut best_dot = direction.dot(&self.vertices[best]);
                    for (id, vertex) in self.vertices.iter().enumerate() {
                        let dot = direction.dot(vertex);
                        if dot > best_dot {
                            best = id;
                            best_dot = dot;
                        }
                    }
                    self.vertex.set(Some(best));
                    self.vertices[best]
                }
            }
            Shape::Plane | Shape::HeightField(_) => {
                unreachable!("support point requires a compact convex shape")
            }
        };
        point.into()
    }
}

pub(crate) struct Witness {
    pub distance: f64,
    pub points: [Vec3; 2],
}

impl From<Contact> for Witness {
    fn from(contact: Contact) -> Self {
        let offset = 0.5 * contact.distance * contact.normal;
        Self {
            distance: contact.distance,
            points: [contact.point - offset, contact.point + offset],
        }
    }
}

pub(crate) fn geom_witness(
    model: &Model,
    poses: &[Pose],
    first: usize,
    second: usize,
    cutoff: f64,
) -> Option<Witness> {
    geom_witness_at(
        model,
        [first, second],
        [poses[first], poses[second]],
        cutoff,
    )
}

pub(crate) fn geom_witness_at(
    model: &Model,
    [first, second]: [usize; 2],
    [p, q]: [Pose; 2],
    cutoff: f64,
) -> Option<Witness> {
    let flip = model.geoms[first].shape.mujoco_type() > model.geoms[second].shape.mujoco_type();
    let ids = if flip {
        [second, first]
    } else {
        [first, second]
    };
    let poses = if flip { [q, p] } else { [p, q] };
    let [left, right] = std::array::from_fn(|i| {
        let id = ids[i];
        let geom = &model.geoms[id];
        QueryShape::new(model, geom.shape, geom.size, poses[i])
    });
    let mut nearest: Option<Witness> = None;
    let mut record = |contact: Contact| {
        if contact.distance < cutoff
            && nearest
                .as_ref()
                .is_none_or(|other| contact.distance < other.distance)
        {
            nearest = Some(contact.into());
        }
    };
    use Shape::*;
    match (left.shape, right.shape) {
        (Plane, Plane | HeightField(_)) | (HeightField(_), HeightField(_)) => (),
        (Plane, _) => {
            let normal = left.pose.rotation * Vec3::z();
            let point = plane_support(&right, normal);
            let distance = (point - left.pose.translation.vector).dot(&normal);
            record(Contact {
                point: point - normal * (0.5 * distance),
                normal,
                distance,
            });
        }
        (HeightField(_), shape) => {
            let a = &model.geoms[ids[0]];
            let b = &model.geoms[ids[1]];
            let mut proxy;
            let b = if b.collider.is_none() && shape != Ellipsoid {
                proxy = b.clone();
                proxy.collider = make_collider(model, b);
                &proxy
            } else {
                b
            };
            collide(
                a,
                b,
                &left.pose,
                &right.pose,
                &model.heightfields,
                cutoff,
                record,
            );
        }
        (Sphere, Sphere | Capsule) => {
            let center = left.pose.translation.vector;
            let other = right.pose.translation.vector;
            let segment = if right.shape == Capsule {
                let axis = right.pose.rotation * Vec3::z();
                axis * axis
                    .dot(&(center - other))
                    .clamp(-right.size.y, right.size.y)
            } else {
                Vec3::zeros()
            };
            if let Some(contact) = capsule::round_contact(
                center,
                other + segment,
                [left.size.x, right.size.x],
                cutoff,
                Vec3::x(),
            ) {
                record(contact);
            }
        }
        (Sphere, Cylinder) => {
            if let Some(contact) = sphere_cylinder(&left, &right, cutoff) {
                record(contact);
            }
        }
        (Sphere, Box) => sphere_box(left.size.x, right.size, &left.pose, &right.pose, cutoff)
            .into_iter()
            .for_each(record),
        (Capsule, Capsule) => capsule::capsule_capsule(
            left.endpoints(),
            right.endpoints(),
            [left.size.x, right.size.x],
            cutoff,
            record,
        ),
        (Capsule, Box) => capsule_box::capsule_box(
            left.pose.translation.vector,
            left.pose.rotation * Vec3::new(0., 0., left.size.y),
            left.size.x,
            &right.pose,
            right.size,
            cutoff,
            record,
        ),
        _ => {
            // MuJoCo's convex query uses the authored order even if the collision table swaps types.
            let (a, b) = if flip {
                (&right, &left)
            } else {
                (&left, &right)
            };
            return convex_witness(a, b, cutoff);
        }
    }
    nearest.map(|mut result| {
        if flip {
            result.points.swap(0, 1);
        }
        result
    })
}

pub(super) struct CoreShape<'a, 'b>(pub(super) &'a QueryShape<'b>);

impl SupportMap for CoreShape<'_, '_> {
    fn local_support_point(&self, direction: &Vec3) -> Point3<f64> {
        match self.0.shape {
            Shape::Sphere => Point3::origin(),
            Shape::Capsule => Point3::new(
                0.,
                0.,
                if direction.z >= 0. {
                    self.0.size.y
                } else {
                    -self.0.size.y
                },
            ),
            _ => self.0.local_support_point(direction),
        }
    }
}

fn convex_witness(a: &QueryShape<'_>, b: &QueryShape<'_>, cutoff: f64) -> Option<Witness> {
    let radius = |shape: &QueryShape<'_>| {
        if matches!(shape.shape, Shape::Sphere | Shape::Capsule) {
            shape.size.x
        } else {
            0.
        }
    };
    let [ra, rb] = [radius(a), radius(b)];
    let relative = a.pose.inv_mul(&b.pose);
    // Sphere and capsule margins have exact witnesses when their cores are separated.
    if ra + rb > 0.
        && let Some(mut result) = query::details::contact_support_map_support_map(
            &relative,
            &CoreShape(a),
            &CoreShape(b),
            (cutoff + ra + rb).max(0.),
        )
        && result.dist > 1e-15
    {
        let distance = result.dist - ra - rb;
        if distance >= cutoff {
            return None;
        }
        result.transform_by_mut(&a.pose, &b.pose);
        let direction = *result.normal1;
        return Some(Witness {
            distance,
            points: [
                result.point1.coords + ra * direction,
                result.point2.coords - rb * direction,
            ],
        });
    }
    let mut result =
        query::details::contact_support_map_support_map(&relative, a, b, cutoff.max(0.))?;
    if result.dist >= cutoff {
        return None;
    }
    result.transform_by_mut(&a.pose, &b.pose);
    Some(Witness {
        distance: result.dist,
        points: [result.point1.coords, result.point2.coords],
    })
}

fn plane_support(shape: &QueryShape<'_>, normal: Vec3) -> Vec3 {
    let pose = &shape.pose;
    match shape.shape {
        Shape::Box => {
            let local = pose.inverse_transform_vector(&normal);
            let point = Vec3::from_fn(|axis, _| {
                if local[axis] < 0. {
                    shape.size[axis]
                } else {
                    -shape.size[axis]
                }
            });
            pose.transform_point(&point.into()).coords
        }
        Shape::Cylinder => {
            let axis = pose.rotation * Vec3::z();
            let projection = normal.dot(&axis);
            let end = if projection > 0. {
                -shape.size.y
            } else {
                shape.size.y
            };
            let radial = (projection * axis - normal)
                .try_normalize(1e-15)
                .unwrap_or_else(|| pose.rotation * Vec3::x());
            pose.translation.vector + end * axis + shape.size.x * radial
        }
        _ => shape.support(-normal),
    }
}

fn sphere_cylinder(
    sphere: &QueryShape<'_>,
    cylinder: &QueryShape<'_>,
    cutoff: f64,
) -> Option<Contact> {
    let pose = &cylinder.pose;
    let center = sphere.pose.translation.vector;
    let radius = sphere.size.x;
    let axis = pose.rotation * Vec3::z();
    let [rim, height, _] = cylinder.size.into();
    let offset = center - pose.translation.vector;
    let axial = axis.dot(&offset);
    let radial = offset - axial * axis;
    let r = radial.norm();
    let near_side = axial.abs() < height;
    let near_cap = r < rim;
    if near_side && (!near_cap || rim - r <= height - axial.abs()) {
        let core = pose.translation.vector + axial * axis;
        return capsule::round_contact(center, core, [radius, rim], cutoff, Vec3::x());
    }
    let sign = if axial > 0. { 1. } else { -1. };
    if near_cap {
        let normal = -sign * axis;
        let distance = axial.abs() - height - radius;
        return Some(Contact {
            point: center + normal * (radius + 0.5 * distance),
            normal,
            distance,
        });
    }
    let corner = pose.translation.vector + sign * height * axis + (rim / r) * radial;
    capsule::round_contact(center, corner, [radius, 0.], cutoff, Vec3::x())
}

fn make_collider(model: &Model, geom: &Geom) -> Option<SharedShape> {
    let size = geom.size;
    Some(match geom.shape {
        Shape::Sphere => SharedShape::ball(size.x),
        Shape::Capsule => SharedShape::capsule_z(size.y, size.x),
        Shape::Cylinder => SharedShape::cylinder(size.y, size.x),
        Shape::Box => SharedShape::cuboid(size.x, size.y, size.z),
        Shape::Mesh(id) => model.mesh_frames[id].collision_hull(&model.meshes[id])?,
        _ => return None,
    })
}

fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn rotation_matrix(pose: &Pose) -> Matrix3<f64> {
    let q = pose.rotation.quaternion();
    let (w, x, y, z) = (q.w, q.i, q.j, q.k);
    let (ww, xx, yy, zz) = (w * w, x * x, y * y, z * z);
    Matrix3::new(
        (ww - yy) + (xx - zz),
        2. * (x * y - w * z),
        2. * (x * z + w * y),
        2. * (x * y + w * z),
        (ww + yy) - (xx + zz),
        2. * (y * z - w * x),
        2. * (x * z - w * y),
        2. * (y * z + w * x),
        (ww - yy) - (xx - zz),
    )
}

struct DirectionSearch {
    direction: Vec3,
    best_direction: Vec3,
    best_value: f64,
    tangent: Vec3,
    step: f64,
    active: bool,
}

impl DirectionSearch {
    fn advance(&mut self, delta: Vec3, tolerance: f64) {
        let excess = dot(&delta, &self.direction);
        let gradient = delta - excess * self.direction;
        let length = dot(&gradient, &gradient).sqrt();
        if excess > self.best_value {
            self.best_value = excess;
            self.best_direction = self.direction;
            self.active = length > 1e-15 && length > tolerance * excess.abs();
            if !self.active {
                return;
            }
            self.tangent = (1. / length) * gradient;
        } else {
            self.step *= 0.5;
            if self.step < tolerance {
                self.active = false;
                return;
            }
            if length > 1e-15 {
                self.tangent += (1. / length) * gradient;
            }
            self.tangent -= self.best_direction * dot(&self.tangent, &self.best_direction);
            let length = dot(&self.tangent, &self.tangent).sqrt();
            self.active = length > tolerance && length != 0.;
            if !self.active {
                return;
            }
            self.tangent *= 1. / length;
        }
        self.direction = self.best_direction + self.step * self.tangent;
        self.direction *= 1. / dot(&self.direction, &self.direction).sqrt();
    }
}

/// Search the sphere of support directions for the largest excess of the first
/// shape over the second. The six local axes and step schedule follow MuJoCo
/// 4.0.1's mjc_hausdorff in engine_collision_convex.c (Apache-2.0).
pub(crate) fn enclosure(
    first: &QueryShape<'_>,
    second: &QueryShape<'_>,
    iterations: u32,
    tolerance: f64,
) -> f64 {
    let first_rotation = rotation_matrix(&first.pose);
    let second_rotation = rotation_matrix(&second.pose);
    let mut searches: [DirectionSearch; 6] = std::array::from_fn(|index| {
        let sign = if index % 2 == 0 { 1. } else { -1. };
        let direction = sign * second_rotation.column(index / 2).into_owned();
        DirectionSearch {
            direction,
            best_direction: direction,
            best_value: -1e10,
            tangent: Vec3::zeros(),
            step: 0.5,
            active: true,
        }
    });
    for _ in 0..iterations {
        for search in searches.iter_mut().filter(|search| search.active) {
            let delta = first.unit_support(&first_rotation, search.direction)
                - second.unit_support(&second_rotation, search.direction);
            search.advance(delta, tolerance);
        }
        if !searches.iter().any(|search| search.active) {
            break;
        }
    }
    searches
        .iter()
        .map(|search| search.best_value)
        .fold(-1e10, f64::max)
}
