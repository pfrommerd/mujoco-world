//! Geometry witnesses and signed enclosure for the built-in MuJoCo sensors.

use std::cell::Cell;

use nalgebra::{Matrix3, Point3};
use parry3d_f64::{query, shape::SupportMap};

use super::{Contact, Ellipsoid, capsule, capsule_box, collide, sphere_box};
use crate::{
    Shape,
    mjcf::{MeshSupport, Model, Pose, Vec3},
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

    // The enclosure iteration uses unit directions and the same support
    // arithmetic as the native solver, including cap and vertex ties.
    pub(super) fn unit_support(&self, rotation: &Matrix3<f64>, direction: Vec3) -> Vec3 {
        if self.shape == Shape::Sphere {
            return self.pose.translation.vector + direction * self.size.x;
        }
        let local = mul_mat_transpose_vec(rotation, direction);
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
                self.vertex.set(Some(usize::from(local.z < 0.)));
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
            Shape::Ellipsoid => ellipsoid_local_support(self.size, local),
            _ => self.local_support_point(&local).coords,
        };
        mul_mat_vec(rotation, point) + self.pose.translation.vector
    }

    pub(super) fn rounded_core_support(&self, rotation: &Matrix3<f64>, direction: Vec3) -> Vec3 {
        match self.shape {
            Shape::Sphere => self.pose.translation.vector,
            Shape::Capsule => {
                // MuJoCo uses the same feature index for both segment endpoints.
                self.vertex.set(Some(0));
                let axis = rotation.column(2).into_owned();
                let length = if dot(&axis, &direction) >= 0. {
                    self.size.y
                } else {
                    -self.size.y
                };
                length * axis + self.pose.translation.vector
            }
            _ => self.unit_support(rotation, direction),
        }
    }

    pub(super) fn support_vertex(&self) -> Option<usize> {
        self.vertex.get().map(|index| {
            if let Some(hull) = self.hull {
                hull.vertex_ids()[index] as usize
            } else {
                index
            }
        })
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
            Shape::Box => {
                let mut index = 0;
                let point = Vec3::from_fn(|axis, _| {
                    if direction[axis] >= 0. {
                        index |= 1 << axis;
                        self.size[axis]
                    } else {
                        -self.size[axis]
                    }
                });
                self.vertex.set(Some(index));
                point
            }
            Shape::Mesh(_) => {
                if let Some(hull) = self.hull {
                    let best = hull.support_vertex(self.vertices, *direction, self.vertex.get());
                    self.vertex.set(Some(best));
                    self.vertices[hull.vertex_ids()[best] as usize]
                } else {
                    let mut best = self.vertex.get().unwrap_or_default();
                    let project = |id: usize| local_mesh_dot(*direction, self.vertices[id]);
                    let mut best_dot = project(best);
                    for id in 0..self.vertices.len() {
                        let dot = project(id);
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
    query_witness(
        model,
        [first, second],
        [poses[first], poses[second]],
        cutoff,
        true,
        false,
    )
}

pub(crate) fn geom_distance_witness(
    model: &Model,
    poses: &[Pose],
    first: usize,
    second: usize,
    cutoff: f64,
) -> Option<Witness> {
    query_witness(
        model,
        [first, second],
        [poses[first], poses[second]],
        cutoff,
        true,
        true,
    )
}

pub(crate) fn geoms_within_margin(
    model: &Model,
    ids: [usize; 2],
    poses: [Pose; 2],
    margin: f64,
) -> bool {
    super::native_ccd::sweep_witness(model, ids, poses, margin, None).is_some()
}

#[cfg(test)]
#[test]
fn speculative_distance_uses_the_ccd_iteration_budget() {
    let mut model = Model::from_xml(
        r#"<mujoco><worldbody><geom type="capsule" size=".25 1"/><geom size=".25"/></worldbody></mujoco>"#,
        &crate::Assets::new(),
    )
    .unwrap();
    let poses = [Pose::identity(), Pose::translation(1., 0., 1.)];
    model.ccd_iterations = 0;
    assert!(!geoms_within_margin(&model, [0, 1], poses, 0.6));
    model.ccd_iterations = 50;
    assert!(geoms_within_margin(&model, [0, 1], poses, 0.6));
}

#[cfg(test)]
#[test]
fn speculative_occlusion_includes_pairs_at_the_margin() {
    let model = Model::from_xml(
        r#"<mujoco><worldbody><geom size=".25"/><geom size=".25"/></worldbody></mujoco>"#,
        &crate::Assets::new(),
    )
    .unwrap();
    let poses = [Pose::identity(), Pose::translation(0.625, 0., 0.)];
    let margin = 0.125_f64;
    assert!(geoms_within_margin(&model, [0, 1], poses, margin));
    assert!(!geoms_within_margin(
        &model,
        [0, 1],
        poses,
        margin.next_down()
    ));
}

fn query_witness(
    model: &Model,
    [first, second]: [usize; 2],
    [p, q]: [Pose; 2],
    cutoff: f64,
    use_native_ccd: bool,
    inclusive_contacts: bool,
) -> Option<Witness> {
    let ccd_cutoff = cutoff;
    let cutoff = if inclusive_contacts {
        cutoff.next_up()
    } else {
        cutoff
    };
    let flip = model.geoms[first].mujoco_type() > model.geoms[second].mujoco_type();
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
        _ if super::sdf::collide(model, ids, poses, &mut record) => (),
        _ if !model.nativeccd_enabled
            && super::legacy_ccd::collide(model, ids, poses, cutoff, &mut record) =>
        {
            ()
        }
        (Box, Box) if !model.nativeccd_enabled => {
            super::box_box::collide(
                [left.size, right.size],
                [&left.pose, &right.pose],
                cutoff,
                record,
            );
        }
        (Plane, Plane | HeightField(_)) | (HeightField(_), HeightField(_)) => (),
        (Plane, Mesh(mesh)) => super::plane_mesh(
            &left.pose,
            &right.pose,
            &model.meshes[mesh].vertices,
            &model.mesh_frames[mesh],
            cutoff,
            record,
        ),
        (Plane, _) => collide(
            &model.geoms[ids[0]],
            &model.geoms[ids[1]],
            &left.pose,
            &right.pose,
            cutoff,
            record,
        ),
        (HeightField(field), _) => {
            super::native_ccd::terrain_contacts(model, field, ids[1], poses, ccd_cutoff, record);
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
        _ if use_native_ccd => {
            let result = super::native_ccd::compact_witness_with_cutoff(
                model,
                [first, second],
                [p, q],
                0.,
                ccd_cutoff,
            )?;
            let distance = result.contact.distance;
            return (distance < ccd_cutoff).then_some(Witness {
                distance,
                points: [result.point_on_first, result.point_on_second],
            });
        }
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

struct CoreShape<'a, 'b>(&'a QueryShape<'b>);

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

fn ellipsoid_local_support(size: Vec3, local: Vec3) -> Vec3 {
    let point = local.component_mul(&size);
    let squared = dot(&point, &point);
    if squared < 1e-30 {
        Vec3::new(size.x, 0., 0.)
    } else {
        let reciprocal = 1. / squared.sqrt();
        point.component_mul(&(reciprocal * size))
    }
}

pub(super) fn plane_ellipsoid_support(size: Vec3, pose: &Pose, normal: Vec3) -> Vec3 {
    // mjc_PlaneConvex uses the same matrix-based support as native CCD.
    let rotation = rotation_matrix(pose);
    let local = mul_mat_transpose_vec(&rotation, -normal);
    mul_mat_vec(&rotation, ellipsoid_local_support(size, local)) + pose.translation.vector
}

fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn local_mesh_dot(direction: Vec3, vertex: Vec3) -> f64 {
    direction.x * vertex.x + direction.y * vertex.y + direction.z * vertex.z
}

// Keep the component order used by engine_collision_convex.c's
// mulMatTVec3/localToGlobal helpers for support mapping.
fn mul_mat_transpose_vec(matrix: &Matrix3<f64>, vector: Vec3) -> Vec3 {
    Vec3::new(
        matrix[(0, 0)] * vector.x + matrix[(1, 0)] * vector.y + matrix[(2, 0)] * vector.z,
        matrix[(0, 1)] * vector.x + matrix[(1, 1)] * vector.y + matrix[(2, 1)] * vector.z,
        matrix[(0, 2)] * vector.x + matrix[(1, 2)] * vector.y + matrix[(2, 2)] * vector.z,
    )
}

fn mul_mat_vec(matrix: &Matrix3<f64>, vector: Vec3) -> Vec3 {
    Vec3::new(
        matrix[(0, 0)] * vector.x + matrix[(0, 1)] * vector.y + matrix[(0, 2)] * vector.z,
        matrix[(1, 0)] * vector.x + matrix[(1, 1)] * vector.y + matrix[(1, 2)] * vector.z,
        matrix[(2, 0)] * vector.x + matrix[(2, 1)] * vector.y + matrix[(2, 2)] * vector.z,
    )
}

pub(crate) fn rotation_matrix(pose: &Pose) -> Matrix3<f64> {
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
