//! Box contact manifold following MuJoCo 4.0.1's engine_collision_box.c.
//! Adapted from code copyright DeepMind Technologies Limited, Apache-2.0.

use nalgebra::Matrix3;

use super::{Contact, Pose, Vec3, geometry_query::rotation_matrix};

const PARALLEL_EPSILON: f64 = 1e-16;
const SEPARATION_EPSILON: f64 = 1e-13;
const AMBIGUOUS_EDGE_EPSILON: f64 = 1e-9;

#[derive(Clone, Copy)]
struct Pair {
    // Rotation and center of the second box in the first box's coordinates.
    rotation: Matrix3<f64>,
    center: Vec3,
    size: [Vec3; 2],
}

#[derive(Clone, Copy)]
struct FaceAxis {
    owner: usize,
    axis: usize,
    separation: f64,
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn transform(rotation: &Matrix3<f64>, vector: Vec3) -> Vec3 {
    Vec3::from_fn(|i, _| dot(rotation.row(i).transpose(), vector))
}

fn others(axis: usize) -> [usize; 2] {
    [(axis + 1) % 3, (axis + 2) % 3]
}

fn edge_axis(rotation: &Matrix3<f64>, [i, j]: [usize; 2]) -> Vec3 {
    let [u, v] = others(i);
    let mut axis = Vec3::zeros();
    axis[u] = -rotation[(v, j)];
    axis[v] = rotation[(u, j)];
    axis
}

pub(super) fn collide(size: [Vec3; 2], poses: [&Pose; 2], margin: f64, add: impl FnMut(Contact)) {
    let rotations = poses.map(rotation_matrix);
    let positions = poses.map(|pose| pose.translation.vector);
    let centers = [
        transform(&rotations[0].transpose(), positions[1] - positions[0]),
        transform(&rotations[1].transpose(), positions[0] - positions[1]),
    ];
    let rotation = Matrix3::from_fn(|i, j| {
        dot(
            rotations[0].column(i).into_owned(),
            rotations[1].column(j).into_owned(),
        )
    });
    let relative_rotations = [rotation, rotation.transpose()];
    let [a, b] = size;
    let limit = margin + SEPARATION_EPSILON * (a.x + a.y + a.z + b.x + b.y + b.z);
    let mut face = FaceAxis {
        owner: 0,
        axis: 0,
        separation: f64::NEG_INFINITY,
    };
    for owner in 0..2 {
        let abs_rotation = relative_rotations[owner].abs();
        for axis in 0..3 {
            let radius = dot(abs_rotation.row(axis).transpose(), size[1 - owner]);
            let separation = centers[owner][axis].abs() - size[owner][axis] - radius;
            if separation > limit {
                return;
            }
            if separation > face.separation {
                face = FaceAxis {
                    owner,
                    axis,
                    separation,
                };
            }
        }
    }

    let mut edge = None;
    let mut best_separation = face.separation;
    for i in 0..3 {
        let [u, v] = others(i);
        for j in 0..3 {
            let axis = edge_axis(&rotation, [i, j]);
            let length_squared = dot(axis, axis);
            if length_squared < PARALLEL_EPSILON {
                continue;
            }
            let axis = axis * (1. / length_squared.sqrt());
            let radius_a = a[u] * axis[u].abs() + a[v] * axis[v].abs();
            let [s, t] = others(j);
            let projection_b = |k| axis[u] * rotation[(u, k)] + axis[v] * rotation[(v, k)];
            let radius_b = b[s] * projection_b(s).abs() + b[t] * projection_b(t).abs();
            let projection = axis[u] * centers[0][u] + axis[v] * centers[0][v];
            let separation = projection.abs() - radius_a - radius_b;
            if separation > limit {
                return;
            }
            if separation - 1e-6 * separation.abs() > best_separation
                && separation > face.separation
            {
                best_separation = separation;
                edge = Some([i, j]);
            }
        }
    }

    if let Some(edges) = edge {
        let axis = edge_axis(&rotation, edges).normalize();
        let face_alignment = if face.owner == 0 {
            axis[face.axis]
        } else {
            dot(axis, rotation.column(face.axis).into_owned())
        };
        // Prefer the nearly coincident face if the edge improves the depth by less than 5%.
        let prefer_face = face_alignment.abs() > 0.99
            && best_separation < face.separation + 0.05 * face.separation.abs() + 1e-15;
        if !prefer_face {
            edge_contact(
                Pair {
                    rotation,
                    center: centers[0],
                    size,
                },
                edges,
                axis,
                poses[0],
                &rotations[0],
                limit,
                add,
            );
            return;
        }
    }

    let reference = face.owner;
    face_contacts(
        Pair {
            rotation: relative_rotations[reference],
            center: centers[reference],
            size: [size[reference], size[1 - reference]],
        },
        face.axis,
        if reference == 0 { 1. } else { -1. },
        poses[reference],
        &rotations[reference],
        margin,
        add,
    );
}

fn edge_centers(size: Vec3, axis: usize, direction: Vec3, sign: f64) -> [Option<Vec3>; 2] {
    let transverse = others(axis);
    let mut center = Vec3::zeros();
    for i in transverse {
        center[i] = sign
            * if direction[i] >= 0. {
                size[i]
            } else {
                -size[i]
            };
    }
    let alternative = transverse
        .into_iter()
        .find(|&i| direction[i].abs() < AMBIGUOUS_EDGE_EPSILON)
        .map(|i| {
            let mut alternative = center;
            alternative[i] = -alternative[i];
            alternative
        });
    [Some(center), alternative]
}

fn edge_contact(
    pair: Pair,
    [i, j]: [usize; 2],
    mut axis: Vec3,
    pose: &Pose,
    rotation: &Matrix3<f64>,
    limit: f64,
    mut add: impl FnMut(Contact),
) {
    if dot(axis, pair.center) < 0. {
        axis = -axis;
    }
    let [first, second] = pair.size;
    let direction = pair.rotation.column(j).into_owned();
    let alignment = direction[i];
    let denominator = 1. - alignment * alignment;
    let mut closest = (f64::INFINITY, Vec3::zeros(), Vec3::zeros());
    for a in edge_centers(first, i, axis, 1.).into_iter().flatten() {
        for local_b in edge_centers(second, j, transform(&pair.rotation.transpose(), axis), -1.)
            .into_iter()
            .flatten()
        {
            let b = transform(&pair.rotation, local_b) + pair.center;
            let offset = b - a;
            let x = offset[i];
            let y = dot(direction, offset);
            let s = if denominator < 1e-15 {
                0.
            } else {
                (x - alignment * y) / denominator
            };
            let s = s.clamp(-first[i], first[i]);
            let t = (alignment * s - y).clamp(-second[j], second[j]);
            let mut point_a = a;
            point_a[i] += (x + alignment * t).clamp(-first[i], first[i]);
            let point_b = b + t * direction;
            let gap = point_b - point_a;
            let squared = dot(gap, gap);
            if squared < closest.0 {
                closest = (squared, point_a, point_b);
            }
        }
    }
    let (_, a, b) = closest;
    let distance = dot(b - a, axis);
    if distance <= limit {
        add(Contact {
            point: transform(rotation, 0.5 * (a + b)) + pose.translation.vector,
            normal: transform(rotation, axis),
            distance,
        });
    }
}

fn face_contacts(
    pair: Pair,
    axis: usize,
    orientation: f64,
    pose: &Pose,
    rotation: &Matrix3<f64>,
    margin: f64,
    mut add: impl FnMut(Contact),
) {
    let [reference, incident] = pair.size;
    let side = if pair.center[axis] >= 0. { 1. } else { -1. };
    let mut opposing = 0;
    for i in 1..3 {
        if pair.rotation[(axis, i)].abs() > pair.rotation[(axis, opposing)].abs() {
            opposing = i;
        }
    }
    let sign = if side * pair.rotation[(axis, opposing)] > 0. {
        -1.
    } else {
        1.
    };
    let center = pair.center + sign * incident[opposing] * pair.rotation.column(opposing);
    let [x, y] = others(axis);
    let [u, v] = others(opposing);
    let project = |p: Vec3| Vec3::new(p[x], p[y], side * p[axis]);
    let center = project(center) - Vec3::new(0., 0., reference[axis]);
    let u = project(incident[u] * pair.rotation.column(u));
    let v = project(incident[v] * pair.rotation.column(v));
    let mut polygon = [Vec3::zeros(); 12];
    for (slot, (s, t)) in polygon
        .iter_mut()
        .zip([(1., 1.), (-1., 1.), (-1., -1.), (1., -1.)])
    {
        *slot = center + s * u + t * v;
    }
    let mut count = 4;
    for (dimension, limit) in [reference[x], reference[y]].into_iter().enumerate() {
        for sign in [1., -1.] {
            count = clip(&mut polygon, count, dimension, sign, limit);
        }
    }
    let normal = orientation * side * rotation.column(axis);
    let same_point = 1e-14 * (reference[x] * reference[x] + reference[y] * reference[y]);
    let mut accepted = [Vec3::zeros(); 12];
    let mut kept = 0;
    for &point in &polygon[..count] {
        if point.z > margin
            || accepted[..kept].iter().any(|previous| {
                let x = point.x - previous.x;
                let y = point.y - previous.y;
                x * x + y * y < same_point
            })
        {
            continue;
        }
        accepted[kept] = point;
        kept += 1;
        let mut local = Vec3::zeros();
        local[x] = point.x;
        local[y] = point.y;
        local[axis] = side * (reference[axis] + 0.5 * point.z);
        add(Contact {
            point: transform(rotation, local) + pose.translation.vector,
            normal,
            distance: point.z,
        });
    }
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

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{
        Assets,
        backends::{native, rust},
        view::DataView,
    };

    #[test]
    fn box_contacts_match_upstream_at_faces_edges_and_margins() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let first = Vec3::new(0.3, 0.2, 0.1);
        let second = Vec3::new(0.26, 0.18, 0.12);
        let assets = Assets::new();
        let mut single_contact = false;
        let mut wide_manifold = false;
        for (pos, angles, margin) in [
            ("0 0 .22", "0 0 .23", 0.),
            ("0 0 .21", "0 0 .5", 0.),
            (".03 .02 .21", ".21 -.1 .32", 0.),
            (".14 -.03 .13", ".3 .7 .4", 0.),
            (".34 .34 .16", ".4 .5 .2", 0.),
            (".45 .13 .09", ".48 -.4 -.5", 0.),
            (".03 .02 .23", ".004 .008 .36", 0.01),
            (".8 0 .12", "0 -.5 0", 0.),
        ] {
            let xml = format!(
                r#"<mujoco>
                    <compiler angle="radian"/>
                    <worldbody>
                        <geom name="a" type="box" size=".3 .2 .1"/>
                        <body pos="{pos}" euler="{angles}">
                            <freejoint/>
                            <geom name="b" type="box" size=".26 .18 .12"/>
                        </body>
                    </worldbody>
                    <contact><pair geom1="a" geom2="b" margin="{margin}"/></contact>
                </mujoco>"#
            );
            let model = native::Model::from_xml(&xml, &assets).unwrap();
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            let raw = data.ffi();
            let count = raw.ncon as usize;
            let expected = if count == 0 {
                &[]
            } else {
                // The native data owns this contact array until the next forward pass.
                unsafe { std::slice::from_raw_parts(raw.contact, count) }
            };
            single_contact |= count == 1;
            wide_manifold |= count > 4;
            let exported = model.to_hermetic_mjb().unwrap();
            for model in [
                rust::Model::from_xml(&xml, &assets).unwrap(),
                rust::Model::from_bytes("native.mjb", &exported, &assets).unwrap(),
            ] {
                let mut replay = model.make_data().unwrap();
                replay.forward().unwrap();
                let poses = replay.geom_poses();
                let mut actual = Vec::new();
                collide([first, second], [&poses[0], &poses[1]], margin, |contact| {
                    actual.push(contact)
                });
                let label = format!("pos {pos}, orientation {angles}, margin {margin}");
                assert_eq!(actual.len(), count, "{label}");
                assert_eq!(replay.contacts().len(), count, "{label}");
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a.distance - b.dist).abs() < 1e-12, "{label}");
                    assert!((a.point - Vec3::from(b.pos)).norm() < 1e-12, "{label}");
                    assert!(
                        (a.normal - Vec3::from_row_slice(&b.frame[..3])).norm() < 1e-12,
                        "{label}"
                    );
                }
                for (&a, &b) in replay.qacc().iter().zip(data.qacc()) {
                    assert!(
                        (a - b).abs() <= 1e-7 + 1e-6 * a.abs().max(b.abs()),
                        "{label}: {a} vs {b}"
                    );
                }
            }
        }
        assert!(single_contact && wide_manifold);
    }
}
