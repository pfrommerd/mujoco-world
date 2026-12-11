//! Capsule–box contact manifold following MuJoCo 4.0.1's analytical primitive.

use super::{Contact, Pose, Vec3, box_vertices, sphere_box_local};

const MIN_VALUE: f64 = 1e-15;

enum Feature {
    Endpoint {
        face: Option<usize>,
    },
    Edge {
        axis: usize,
        corner: usize,
        edge_parameter: f64,
    },
    Corner(usize),
}

struct Nearest {
    capsule_parameter: f64,
    distance_squared: f64,
    feature: Feature,
}

// The flex element is a capsule pointing toward its first authored vertex.
pub(crate) fn box_segment(
    vertices: [Vec3; 2],
    radius: f64,
    pose: &Pose,
    size: Vec3,
    margin: f64,
    mut add: impl FnMut(Contact),
) {
    let difference = vertices[0] - vertices[1];
    let length = difference.norm();
    let direction = if length < MIN_VALUE {
        Vec3::z()
    } else {
        difference / length
    };
    let perpendicular = Vec3::z().cross(&direction);
    let sine = perpendicular.norm();
    let axis = if sine < MIN_VALUE {
        if direction.z < 0. {
            -Vec3::z()
        } else {
            Vec3::z()
        }
    } else {
        let angle = sine.atan2(direction.z);
        let rotation = nalgebra::UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_unchecked(perpendicular / sine),
            angle,
        );
        rotation
            .to_rotation_matrix()
            .matrix()
            .column(2)
            .into_owned()
    };
    capsule_box(
        0.5 * (vertices[0] + vertices[1]),
        axis * (0.5 * length),
        radius,
        pose,
        size,
        margin,
        |mut contact| {
            contact.normal = -contact.normal;
            add(contact);
        },
    );
}

// Contacts point from the capsule into the box.
pub(super) fn capsule_box(
    center: Vec3,
    half_axis: Vec3,
    radius: f64,
    pose: &Pose,
    size: Vec3,
    margin: f64,
    mut add: impl FnMut(Contact),
) {
    let center = pose.inverse_transform_point(&center.into()).coords;
    let half_length_squared = half_axis.norm_squared();
    let half_axis = pose.rotation.to_rotation_matrix().matrix().transpose() * half_axis;
    let Some(nearest) = closest_box_feature(center, half_axis, half_length_squared, size) else {
        return;
    };
    let primary = nearest.capsule_parameter;
    let secondary = secondary_offset(&nearest, center, half_axis, half_length_squared, size);
    for t in [Some(primary), secondary.map(|offset| primary + offset)]
        .into_iter()
        .flatten()
    {
        if let Some(contact) = sphere_box_local(center + t * half_axis, radius, size, margin) {
            add(Contact {
                point: pose.transform_point(&contact.point.into()).coords,
                normal: pose.rotation * contact.normal,
                distance: contact.distance,
            });
        }
    }
}

fn closest_box_feature(
    center: Vec3,
    half_axis: Vec3,
    half_length_squared: f64,
    size: Vec3,
) -> Option<Nearest> {
    let mut nearest: Option<Nearest> = None;
    for t in [-1., 1.] {
        let point = center + t * half_axis;
        let mut outside = (0..3).filter(|&axis| point[axis].abs() > size[axis]);
        let face = outside.next();
        if outside.next().is_some() {
            continue;
        }
        let distance_squared = face.map_or(0., |axis| (point[axis].abs() - size[axis]).powi(2));
        if nearest
            .as_ref()
            .is_none_or(|best| distance_squared < best.distance_squared)
        {
            nearest = Some(Nearest {
                capsule_parameter: t,
                distance_squared,
                feature: Feature::Endpoint { face },
            });
        }
    }

    let vertices = box_vertices(size);
    for axis in 0..3 {
        let extent = size[axis];
        let edge_squared = extent * extent;
        let cross = -extent * half_axis[axis];
        let determinant = edge_squared * half_length_squared - cross * cross;
        if determinant.abs() < MIN_VALUE {
            continue;
        }
        for (corner, &vertex) in vertices.iter().enumerate() {
            if corner & (1 << axis) != 0 {
                continue;
            }
            let mut midpoint = vertex;
            midpoint[axis] = 0.;
            let offset = midpoint - center;
            let u = -extent * offset[axis];
            let v = half_axis.dot(&offset);
            let inverse = determinant.recip();
            let mut s = (half_length_squared * u - cross * v) * inverse;
            let mut t = (edge_squared * v - cross * u) * inverse;
            let mut edge_end = None;
            if s.abs() > 1. {
                s = s.signum();
                edge_end = Some(s);
                t = (v - s * cross) / half_length_squared;
            }
            if t.abs() > 1. {
                t = t.signum();
                s = (u - t * cross) / edge_squared;
                if s.abs() > 1. {
                    s = s.signum();
                    edge_end = Some(s);
                }
            }

            let mut delta = offset - t * half_axis;
            delta[axis] += extent * s;
            let distance_squared = delta.norm_squared();
            if nearest
                .as_ref()
                .is_none_or(|best| distance_squared < best.distance_squared - MIN_VALUE)
            {
                let feature = match edge_end {
                    Some(end) => Feature::Corner(corner | if end > 0. { 1 << axis } else { 0 }),
                    None => Feature::Edge {
                        axis,
                        corner,
                        edge_parameter: s,
                    },
                };
                nearest = Some(Nearest {
                    capsule_parameter: t,
                    distance_squared,
                    feature,
                });
            }
        }
    }
    nearest
}

fn secondary_offset(
    nearest: &Nearest,
    center: Vec3,
    half_axis: Vec3,
    half_length_squared: f64,
    size: Vec3,
) -> Option<f64> {
    let t = nearest.capsule_parameter;
    let signs = (0..3).fold(0, |bits, axis| {
        bits | (usize::from(half_axis[axis] > 0.) << axis)
    });
    let face_width = |axis: usize| 2. * size[axis] / half_axis[axis].abs();
    match nearest.feature {
        Feature::Endpoint { face: None } => None,
        Feature::Endpoint { face: Some(face) } => {
            let direction = -t;
            let endpoint = center + t * half_axis;
            let mut travel: f64 = 2.;
            for axis in (0..3).filter(|&axis| axis != face && half_axis[axis] != 0.) {
                for bound in [-size[axis], size[axis]] {
                    let distance = (bound - endpoint[axis]) / half_axis[axis] * direction;
                    if distance > 0. {
                        travel = travel.min(distance);
                    }
                }
            }
            Some(direction * travel)
        }
        Feature::Corner(corner) => {
            let mut relative = signs ^ corner;
            if relative == 0 || relative == 7 {
                return None;
            }
            let direction = if relative.is_power_of_two() {
                1.
            } else {
                relative ^= 7;
                -1.
            };
            let axis = relative.trailing_zeros() as usize;
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            if half_axis[axis].powi(2) > 0.5 * half_length_squared {
                Some(direction * (1. - direction * t).min(face_width(axis)))
            } else {
                Some(-direction * (1. + direction * t).min(face_width(a)).min(face_width(b)))
            }
        }
        Feature::Edge {
            axis,
            corner,
            edge_parameter,
        } => {
            let across = (signs ^ corner) & !(1 << axis);
            if !across.is_power_of_two() {
                return None;
            }
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            let across_face = if half_axis[a].abs() > half_axis[b].abs() {
                a
            } else {
                b
            };
            let forward = across & (1 << across_face) != 0;
            let direction = if forward { 1. } else { -1. };
            let along_edge = if (signs & (1 << axis) != 0) == forward {
                1. - edge_parameter
            } else {
                1. + edge_parameter
            };
            let room = size[axis] * along_edge / half_axis[axis].abs();
            Some(direction * (1. - direction * t).min(face_width(across_face)).min(room))
        }
    }
}
