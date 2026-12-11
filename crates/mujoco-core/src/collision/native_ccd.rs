//! Single-contact GJK and EPA following MuJoCo 4.0.1's engine_collision_gjk.c.
//! Adapted from code copyright 2024 DeepMind Technologies Limited, Apache-2.0.

use super::{
    Contact, Pose, Vec3,
    geometry_query::{QueryShape, Witness, rotation_matrix},
};
use crate::{Shape, mjcf::Model};

mod polytope;
mod simplex;

const MIN_VALUE: f64 = 1e-15;
const MIN_DISTANCE_SQUARED: f64 = MIN_VALUE * MIN_VALUE;

#[derive(Clone, Copy, Default)]
struct Vertex {
    point: Vec3,
    witnesses: [Vec3; 2],
    first_support: Option<usize>,
    second_support: Option<usize>,
}

pub(super) struct ConvexWitness {
    pub contact: Contact,
    pub point_on_first: Vec3,
    pub point_on_second: Vec3,
    pub first_support: [Option<usize>; 3],
    pub second_support: [Option<usize>; 3],
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn norm(v: Vec3) -> f64 {
    dot(v, v).sqrt()
}

fn compact_order(shape: Shape) -> Option<u8> {
    match shape {
        Shape::Sphere => Some(0),
        Shape::Capsule => Some(1),
        Shape::Ellipsoid => Some(2),
        Shape::Cylinder => Some(3),
        Shape::Box => Some(4),
        Shape::Mesh(_) => Some(5),
        _ => None,
    }
}

/// Find the closest rounded-core witnesses for a speculative contact.
pub(crate) fn sweep_witness(
    model: &Model,
    ids: [usize; 2],
    poses: [Pose; 2],
    cutoff: f64,
    previous: Option<([Pose; 2], &Witness, Vec3)>,
) -> Option<(Witness, Vec3, [[Option<usize>; 3]; 2])> {
    let geoms = ids.map(|id| &model.geoms[id]);
    if geoms.iter().any(|geom| {
        geom.sdf.is_some() || (geom.shape != Shape::Plane && compact_order(geom.shape).is_none())
    }) {
        return None;
    }
    let pair = std::array::from_fn::<_, 2, _>(|i| {
        QueryShape::new(model, geoms[i].shape, geoms[i].size, poses[i])
    });
    let rotations = poses.map(|pose| rotation_matrix(&pose));
    let radii = geoms.map(|geom| match geom.shape {
        Shape::Sphere | Shape::Capsule => geom.size.x,
        _ => 0.,
    });
    let centers = poses.map(|pose| pose.translation.vector);
    if let Some(plane) = geoms.iter().position(|geom| geom.shape == Shape::Plane) {
        let other = 1 - plane;
        if geoms[other].shape == Shape::Plane {
            return None;
        }
        let axis = rotations[plane].column(2).into_owned();
        let point =
            pair[other].rounded_core_support(&rotations[other], -axis) - axis * radii[other];
        let distance = dot(axis, point) - dot(axis, centers[plane]);
        let mut points = [point; 2];
        points[plane] -= axis * distance;
        let normal = if plane == 0 { axis } else { -axis };
        return (distance <= cutoff).then_some((
            Witness { distance, points },
            normal,
            [[None; 3]; 2],
        ));
    }

    let discrete = geoms.iter().all(|geom| {
        matches!(
            geom.shape,
            Shape::Sphere | Shape::Capsule | Shape::Box | Shape::Mesh(_)
        )
    });
    let padding = radii[0] + radii[1];
    let seed = previous.map_or(centers, |(previous_poses, witness, normal)| {
        let core = [
            witness.points[0] - normal * radii[0],
            witness.points[1] + normal * radii[1],
        ];
        std::array::from_fn(|i| {
            let local = previous_poses[i].inverse_transform_point(&core[i].into());
            poses[i].transform_point(&local).coords
        })
    });
    let simplex = gjk(
        seed[0] - seed[1],
        |direction| {
            let mut vertex = support_vertex(
                pair[0].rounded_core_support(&rotations[0], direction),
                pair[1].rounded_core_support(&rotations[1], -direction),
            );
            vertex.first_support = pair[0].support_vertex();
            vertex.second_support = pair[1].support_vertex();
            vertex
        },
        model.ccd_tolerance,
        model.ccd_iterations,
        (cutoff + padding).next_up(),
        discrete,
    )?;
    let distance = simplex.distance - padding;
    if distance > cutoff {
        return None;
    }
    let mut points = if simplex.length == 0 {
        seed
    } else {
        simplex.witnesses()
    };
    let normal = (points[1] - points[0])
        .try_normalize(MIN_VALUE)
        .unwrap_or_else(Vec3::z);
    points[0] += normal * radii[0];
    points[1] -= normal * radii[1];
    let mut support = [[None; 3]; 2];
    for (i, vertex) in simplex
        .vertices
        .iter()
        .take(simplex.length.min(3))
        .enumerate()
    {
        support[0][i] = vertex.first_support;
        support[1][i] = vertex.second_support;
    }
    Some((Witness { distance, points }, normal, support))
}

/// Handle native convex collisions that only need a single witness.
pub(crate) fn collide_single(
    model: &Model,
    mut ids: [usize; 2],
    mut poses: [Pose; 2],
    margin: f64,
    add: impl FnOnce(Contact),
) -> bool {
    let shapes = ids.map(|id| model.geoms[id].shape);
    let capsule_mesh = matches!(
        shapes,
        [Shape::Capsule, Shape::Mesh(_)] | [Shape::Mesh(_), Shape::Capsule]
    );
    let generic_single = !model.multiccd_enabled
        && matches!(
            shapes,
            [Shape::Capsule, Shape::Cylinder] | [Shape::Cylinder, Shape::Capsule]
        );
    if !(shapes.contains(&Shape::Ellipsoid)
        || capsule_mesh && !model.multiccd_enabled
        || generic_single)
    {
        return false;
    }
    let [Some(first), Some(second)] = shapes.map(compact_order) else {
        return false;
    };
    let flipped = first > second;
    if flipped {
        ids.swap(0, 1);
        poses.swap(0, 1);
    }
    if let Some(witness) = compact_witness(model, ids, poses, margin) {
        let mut contact = witness.contact;
        if flipped {
            contact.normal = -contact.normal;
        }
        add(contact);
    }
    true
}

pub(super) fn compact_witness(
    model: &Model,
    ids: [usize; 2],
    poses: [Pose; 2],
    margin: f64,
) -> Option<ConvexWitness> {
    compact_witness_with_cutoff(model, ids, poses, margin, 0.)
}

pub(super) fn compact_witness_with_cutoff(
    model: &Model,
    ids: [usize; 2],
    poses: [Pose; 2],
    margin: f64,
    distance_cutoff: f64,
) -> Option<ConvexWitness> {
    let shapes = ids.map(|id| {
        let geom = &model.geoms[id];
        (geom.shape, geom.size)
    });
    // Diagnostic callers also query arbitrary contact pairs. Keep planes,
    // height fields and flex elements out of this compact convex solver.
    if shapes
        .iter()
        .any(|(shape, _)| compact_order(*shape).is_none())
    {
        return None;
    }
    let initial = poses[0].translation.vector - poses[1].translation.vector;
    let bounds = shapes.map(|(shape, size)| match shape {
        Shape::Ellipsoid => size.max(),
        Shape::Sphere => size.x,
        Shape::Capsule => size.x + size.y,
        Shape::Cylinder => size.x.hypot(size.y),
        Shape::Mesh(id) => {
            let frame = &model.mesh_frames[id];
            // Bounds are computed before the compiled vertices are rounded to float32.
            norm(frame.min.abs().zip_map(&frame.max.abs(), f64::max)) * (1. + 1e-7)
        }
        _ => norm(size),
    });
    let cutoff = bounds[0] + bounds[1] + margin.max(0.) + distance_cutoff.max(0.);
    if norm(initial) > cutoff + 1e-12 * cutoff.max(1.) {
        return None;
    }
    let pair: [_; 2] =
        std::array::from_fn(|i| QueryShape::new(model, shapes[i].0, shapes[i].1, poses[i]));
    let rotations = poses.map(|pose| rotation_matrix(&pose));
    #[cfg(test)]
    let trace_support = std::env::var_os("MUJOCO_PARITY_TRACE_RUST_SUPPORT").is_some()
        && std::env::var("MUJOCO_PARITY_TRACE_MESH_PAIR")
            .is_ok_and(|pair| pair == format!("{},{}", ids[0], ids[1]));
    let support = |direction: Vec3, core: bool| {
        let [left, right] = std::array::from_fn(|i| {
            let d = if i == 0 { direction } else { -direction };
            if core {
                pair[i].rounded_core_support(&rotations[i], d)
            } else {
                pair[i].unit_support(&rotations[i], d) + d * (margin.max(0.) * 0.5)
            }
        });
        let vertex = Vertex {
            point: left - right,
            witnesses: [left, right],
            first_support: pair[0].support_vertex(),
            second_support: pair[1].support_vertex(),
        };
        #[cfg(test)]
        if trace_support && !core {
            println!(
                "PARITY_DETAIL_RUST_CCD_SUPPORT\tdirection={direction:?}\tindices={:?}\tpoint={:?}",
                [vertex.first_support, vertex.second_support],
                vertex.point,
            );
        }
        vertex
    };
    let tolerance = model.ccd_tolerance;
    let iterations = model.ccd_iterations;
    // Match engine_collision_gjk.c::discreteGeom: smooth sphere and capsule
    // supports are not discrete. A nonzero geom margin also makes an otherwise
    // discrete support smooth.
    let discrete = margin == 0.
        && shapes
            .iter()
            .all(|(shape, _)| matches!(shape, Shape::Box | Shape::Mesh(_)));
    // MuJoCo temporarily replaces sphere and capsule support functions with
    // point and line support while it solves the rounded-core distance query.
    // discreteGeom classifies those temporary supports as discrete, even
    // though the original shapes are rounded.
    let core_discrete = shapes.iter().all(|(shape, _)| {
        matches!(
            shape,
            Shape::Sphere | Shape::Capsule | Shape::Box | Shape::Mesh(_)
        )
    });
    let padding = shapes.map(|(shape, size)| {
        let radius = if matches!(shape, Shape::Sphere | Shape::Capsule) {
            size.x
        } else {
            0.
        };
        radius + 0.5 * margin
    });
    let total_padding = padding[0] + padding[1];
    if total_padding > 0. {
        let close = gjk(
            initial,
            |d| support(d, true),
            tolerance,
            iterations,
            total_padding + distance_cutoff.max(0.),
            core_discrete,
        )?;
        if close.distance > tolerance {
            #[cfg(test)]
            if trace_support {
                println!(
                    "PARITY_DETAIL_RUST_GJK_CLOSE_SEED\tgeoms={ids:?}\tdistance={:?}\tlength={}\tvertices={:?}",
                    close.distance,
                    close.length,
                    close.vertices[..close.length]
                        .iter()
                        .map(|vertex| (
                            vertex.first_support,
                            vertex.second_support,
                            vertex.point,
                            vertex.witnesses,
                        ))
                        .collect::<Vec<_>>()
                );
            }
            let [a, b] = close.witnesses();
            let direction = normalize(b - a);
            let a = a + direction * padding[0];
            let b = b - direction * padding[1];
            return (close.distance - total_padding < distance_cutoff).then_some(ConvexWitness {
                contact: Contact {
                    point: (a + b) * 0.5,
                    normal: normalize(a - b),
                    distance: margin + (close.distance - total_padding),
                },
                point_on_first: a,
                point_on_second: b,
                first_support: std::array::from_fn(|i| {
                    (i < close.length)
                        .then_some(close.vertices[i].first_support)
                        .flatten()
                }),
                second_support: std::array::from_fn(|i| {
                    (i < close.length)
                        .then_some(close.vertices[i].second_support)
                        .flatten()
                }),
            });
        }
    }
    let support = |direction| support(direction, false);
    let simplex = gjk(
        initial,
        support,
        tolerance,
        iterations,
        distance_cutoff.max(0.),
        discrete,
    )?;
    if distance_cutoff > 0. && (simplex.separated || simplex.distance > tolerance) {
        let [a, b] = simplex.witnesses();
        return (simplex.distance < distance_cutoff).then_some(ConvexWitness {
            contact: Contact {
                distance: simplex.distance,
                normal: normalize(b - a),
                point: (a + b) * 0.5,
            },
            point_on_first: a,
            point_on_second: b,
            first_support: [None; 3],
            second_support: [None; 3],
        });
    }
    #[cfg(test)]
    if trace_support {
        println!(
            "PARITY_DETAIL_RUST_GJK_SEED\tgeoms={ids:?}\tdistance={:?}\tlength={}\tvertices={:?}",
            simplex.distance,
            simplex.length,
            simplex.vertices[..simplex.length]
                .iter()
                .map(|vertex| (
                    vertex.first_support,
                    vertex.second_support,
                    vertex.point,
                    vertex.witnesses,
                ))
                .collect::<Vec<_>>()
        );
    }
    #[cfg(test)]
    if std::env::var_os("MUJOCO_PARITY_TRACE_CAPSULE_MESH").is_some()
        && std::env::var("MUJOCO_PARITY_TRACE_MESH_PAIR")
            .is_ok_and(|pair| pair == format!("{},{}", ids[0], ids[1]))
        && shapes
            .iter()
            .any(|(shape, _)| matches!(shape, Shape::Mesh(_)))
    {
        eprintln!(
            "PARITY_EPA_SEED\tlength={}\tdistance={:?}\tvertices={:?}",
            simplex.length,
            simplex.distance,
            simplex.vertices[..simplex.length]
                .iter()
                .map(|v| (v.point, v.witnesses, v.first_support, v.second_support))
                .collect::<Vec<_>>()
        );
    }
    if simplex.separated || simplex.distance > tolerance || simplex.length < 2 {
        return None;
    }
    // engine_collision_gjk.c::epa uses mjMINEPATOL for discrete pairs,
    // independent of mjOption.ccd_tolerance. For double precision MuJoCo 4.0.1
    // defines mjMINEPATOL as mjMINVAL (1e-15); smooth pairs use ccd_tolerance.
    let penetration_tolerance = if discrete { 1e-15 } else { tolerance };
    let result = polytope::penetration(
        &simplex.vertices[..simplex.length],
        &support,
        penetration_tolerance,
        iterations,
        discrete,
    )?;
    let [a, b] = result.witnesses;
    Some(ConvexWitness {
        contact: Contact {
            distance: margin - result.distance,
            normal: normalize(a - b),
            point: (a + b) * 0.5,
        },
        point_on_first: a,
        point_on_second: b,
        first_support: result.first_support,
        second_support: result.second_support,
    })
}

/// MuJoCo's native CCD witness for a convex geom against one flex element.
/// The element support is the convex hull of its vertices rounded by the
/// flex radius, matching `mjc_flexSupport` in MuJoCo 4.0.1.
pub(crate) fn geom_element_contact(
    model: &Model,
    geom: &crate::mjcf::Geom,
    pose: Pose,
    vertices: &[Vec3],
    radius: f64,
    margin: f64,
) -> Option<Contact> {
    let geom_shape = QueryShape::new(model, geom.shape, geom.size, pose);
    let rotation = rotation_matrix(&pose);
    let center = vertices.iter().copied().sum::<Vec3>() / vertices.len() as f64;
    rounded_element_contact(
        model,
        pose.translation.vector - center,
        |direction| geom_shape.unit_support(&rotation, direction),
        vertices,
        radius,
        margin,
    )
}

pub(crate) fn prism_element_contact(
    model: &Model,
    prism: &crate::collision_heightfield::Prism,
    vertices: &[Vec3],
    center: Vec3,
    radius: f64,
    margin: f64,
) -> Option<Contact> {
    let points = prism.ccd_vertices();
    let prism_center = points.iter().copied().sum::<Vec3>() * (1. / 6.);
    rounded_element_contact(
        model,
        prism_center - center,
        |direction| prism_support(&points, direction),
        vertices,
        radius,
        margin,
    )
}

pub(crate) fn terrain_contacts(
    model: &Model,
    field: usize,
    geom: usize,
    [terrain, object]: [Pose; 2],
    margin: f64,
    emit: impl FnMut(Contact),
) {
    let field = &model.heightfields[field];
    let pose = terrain.inv_mul(&object);
    let center = pose.translation.vector;
    let radius = model.geom_bounds(geom).1 + margin;
    if !crate::collision_heightfield::overlaps_geom_bound(field, center, radius) {
        return;
    }
    let geom = &model.geoms[geom];
    let shape = QueryShape::new(model, geom.shape, geom.size, pose);
    let rotation = rotation_matrix(&pose);
    let min = Vec3::from_fn(|i, _| shape.unit_support(&rotation, -Vec3::ith(i, 1.))[i] - margin);
    let max = Vec3::from_fn(|i, _| shape.unit_support(&rotation, Vec3::ith(i, 1.))[i] + margin);
    let rounded = matches!(geom.shape, Shape::Sphere | Shape::Capsule);
    let discrete = matches!(geom.shape, Shape::Box | Shape::Mesh(_));
    let geom_radius = if rounded { geom.size.x } else { 0. };
    let padding = 0.5 * margin;
    crate::collision_heightfield::collide_prisms(
        field,
        &terrain,
        min,
        max,
        |prism| {
            let points = prism.ccd_vertices();
            let initial = points.iter().copied().sum::<Vec3>() * (1. / 6.) - center;
            if rounded || margin > 0. {
                let close = gjk(
                    initial,
                    |direction| {
                        support_vertex(
                            prism_support(&points, direction),
                            shape.rounded_core_support(&rotation, -direction),
                        )
                    },
                    model.ccd_tolerance,
                    model.ccd_iterations,
                    margin + geom_radius,
                    rounded || discrete,
                )?;
                if close.distance > model.ccd_tolerance {
                    let depth = margin + geom_radius - close.distance;
                    let [a, b] = close.witnesses();
                    let normal = normalize(b - a);
                    let point = (a + b - geom_radius * normal) * 0.5;
                    return (depth > 0.).then_some(Contact {
                        point,
                        normal,
                        distance: margin - depth,
                    });
                }
            }
            penetrating_contact(
                model,
                initial,
                margin,
                discrete && margin == 0.,
                |direction| {
                    let pad = padding * direction;
                    support_vertex(
                        prism_support(&points, direction) + pad,
                        shape.unit_support(&rotation, -direction) - pad,
                    )
                },
            )
        },
        emit,
    );
}

fn prism_support(points: &[Vec3; 6], direction: Vec3) -> Vec3 {
    let face = if direction.z < 0. {
        &points[..3]
    } else {
        &points[3..]
    };
    furthest(face, direction)
}

fn support_vertex(first: Vec3, second: Vec3) -> Vertex {
    Vertex {
        point: first - second,
        witnesses: [first, second],
        first_support: None,
        second_support: None,
    }
}

fn rounded_element_contact(
    model: &Model,
    initial: Vec3,
    first_support: impl Fn(Vec3) -> Vec3,
    vertices: &[Vec3],
    radius: f64,
    margin: f64,
) -> Option<Contact> {
    penetrating_contact(model, initial, margin, false, |direction| {
        let geom_point = first_support(direction) + direction * (0.5 * margin);
        let flex_point = furthest(vertices, -direction) - direction * (radius + 0.5 * margin);
        support_vertex(geom_point, flex_point)
    })
}

fn penetrating_contact(
    model: &Model,
    initial: Vec3,
    margin: f64,
    discrete: bool,
    support: impl Fn(Vec3) -> Vertex,
) -> Option<Contact> {
    let simplex = gjk(
        initial,
        &support,
        model.ccd_tolerance,
        model.ccd_iterations,
        0.,
        discrete,
    )?;
    if simplex.separated || simplex.distance > model.ccd_tolerance || simplex.length < 2 {
        return None;
    }
    let result = polytope::penetration(
        &simplex.vertices[..simplex.length],
        &support,
        if discrete {
            MIN_VALUE
        } else {
            model.ccd_tolerance
        },
        model.ccd_iterations,
        discrete,
    )?;
    let [a, b] = result.witnesses;
    (result.distance > 0.).then_some(Contact {
        point: (a + b) * 0.5,
        normal: normalize(a - b),
        distance: margin - result.distance,
    })
}

fn furthest(vertices: &[Vec3], direction: Vec3) -> Vec3 {
    let mut best = vertices[0];
    let mut projection = dot(best, direction);
    for &vertex in &vertices[1..] {
        let candidate = dot(vertex, direction);
        if candidate > projection {
            best = vertex;
            projection = candidate;
        }
    }
    best
}

#[cfg(test)]
pub(crate) fn witness_trace(
    model: &Model,
    ids: [usize; 2],
    poses: [Pose; 2],
    margin: f64,
) -> Vec<f64> {
    let Some(witness) = compact_witness(model, ids, poses, margin) else {
        return vec![f64::INFINITY; 7];
    };
    let first = witness.point_on_first;
    let second = witness.point_on_second;
    std::iter::once(witness.contact.distance)
        .chain(first.iter().copied())
        .chain(second.iter().copied())
        .collect()
}

fn normalize(vector: Vec3) -> Vec3 {
    let length = norm(vector);
    if length < MIN_VALUE {
        Vec3::x()
    } else {
        vector * (1. / length)
    }
}

struct Simplex {
    vertices: [Vertex; 4],
    weights: [f64; 4],
    length: usize,
    distance: f64,
    separated: bool,
}

impl Simplex {
    fn witnesses(&self) -> [Vec3; 2] {
        std::array::from_fn(|i| {
            simplex::weighted(self.vertices.map(|v| v.witnesses[i]), self.weights)
        })
    }
}

fn gjk(
    mut point: Vec3,
    support: impl Fn(Vec3) -> Vertex,
    tolerance: f64,
    iterations: u32,
    cutoff: f64,
    discrete: bool,
) -> Option<Simplex> {
    let mut vertices = [Vertex::default(); 4];
    let mut weights = [0.; 4];
    let mut length = 0;
    let mut separated = false;
    let mut distance = norm(point);
    if distance < MIN_VALUE {
        point = Vec3::x();
        distance = 1.;
    }
    for iteration in 0..iterations {
        let vertex = support(-(point * (1. / distance)));
        let lower = dot(point, vertex.point);
        if lower > 0. {
            if cutoff <= 0. || lower >= cutoff * distance {
                return None;
            }
            separated = true;
        }
        let epsilon = if discrete {
            0.
        } else {
            0.5 * (tolerance * tolerance)
        };
        if iteration > 0 && dot(point, point - vertex.point) < epsilon {
            break;
        }
        vertices[length] = vertex;
        let barycentric = simplex::closest_weights(vertices.map(|v| v.point), length + 1);
        length = 0;
        weights = [0.; 4];
        for (i, weight) in barycentric.into_iter().enumerate() {
            if weight != 0. {
                vertices[length] = vertices[i];
                weights[length] = weight;
                length += 1;
            }
        }
        if length == 0 {
            return None;
        }
        if length == 4 {
            if !separated {
                distance = 0.;
            }
            break;
        }

        let [a, b, c, _] = vertices.map(|v| v.point);
        let next = match length {
            2 => simplex::gjk_project_line(a, b),
            3 => simplex::gjk_project_plane([a, b, c]),
            _ => None,
        }
        .unwrap_or_else(|| simplex::weighted(vertices.map(|v| v.point), weights));
        let next_distance = norm(next);
        let stop_tolerance = if length == 1 || cutoff > 0. || discrete {
            MIN_VALUE
        } else {
            tolerance
        };
        let stop = next_distance < stop_tolerance
            || (iteration > 0 && (next_distance - distance).abs() < MIN_VALUE);
        point = next;
        distance = next_distance;
        if stop {
            break;
        }
    }
    if !separated && length < 4 && distance >= MIN_VALUE {
        let vertex = support(-(point * (1. / distance)));
        separated = dot(point, vertex.point) > 0.;
    }
    Some(Simplex {
        vertices,
        weights,
        length,
        distance,
        separated,
    })
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, backends::native::Model as NativeModel};

    #[test]
    fn ellipsoid_witnesses_match_upstream_at_the_compiled_tolerance() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }

        let ellipsoids = [
            ("0 .2 0", "0 0 0", "0", "1e-6", 1.),
            (".018 .199 -.024", ".1 -.15 .2", "0", "1e-6", 1.),
            ("0 .249 0", "0 0 0", ".012", "1e-8", 1.),
            ("0 .259 0", "0 0 0", ".012", "1e-8", 0.),
            (".028 .193 -.009", ".15 -.21 .31", "0", "1e-8", 1.),
        ]
        .map(|case| ("ellipsoid", ".12 .12 .14", case));
        let primitives = [
            ("sphere", ".08", ("0 .18 0", "0 0 0", "0", "1e-6", 1.)),
            ("sphere", ".08", ("0 .065 0", "0 0 0", "0", "1e-6", 1.)),
            (
                "capsule",
                ".06 .11",
                (".03 .164 .01", ".03 -.04 .10", "0", "1e-6", 1.),
            ),
            (
                "cylinder",
                ".05 .08",
                (".02 .157 .012", ".05 .09 .13", ".001", "1e-6", 1.),
            ),
            (
                "box",
                ".06 .075 .05",
                ("0 .18 .011", ".15 -.09 .2", ".001", "1e-6", 1.),
            ),
            (
                "mesh",
                "",
                ("0 .18 .011", ".15 -.09 .2", ".001", "1e-6", 1.),
            ),
        ];
        for (shape, size, (position, orientation, margin, tolerance, found)) in
            ellipsoids.into_iter().chain(primitives)
        {
            let geometry = if shape == "mesh" {
                r#"type="mesh" mesh="prism""#.into()
            } else {
                format!(r#"type="{shape}" size="{size}""#)
            };
            let xml = format!(
                r#"<mujoco>
                    <compiler angle="radian"/>
                    <option ccd_tolerance="{tolerance}"/>
                    <asset><mesh name="prism" vertex="
                        -.06 -.075 -.05  .06 -.075 -.05  .06 .075 -.05  -.06 .075 -.05
                        -.06 -.075  .05  .06 -.075  .05  .06 .075  .05  -.06 .075  .05
                    "/></asset>
                    <worldbody>
                        <geom name="a" type="ellipsoid" size=".12 .12 .15" margin="{margin}"/>
                        <body pos="{position}" euler="{orientation}">
                            <freejoint/>
                            <geom name="b" {geometry} mass="1"/>
                        </body>
                    </worldbody>
                    <sensor><contact geom1="a" geom2="b" data="found dist pos normal"/></sensor>
                </mujoco>"#
            );
            check_witness(
                &xml,
                found,
                &format!(
                    "{shape} at {position}, {orientation}, margin {margin}, tolerance {tolerance}"
                ),
            );
        }
    }

    #[test]
    fn capsule_mesh_clipping_uses_upstream_witnesses() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (pos, euler, count) in [
            ("0 .06 .072", ".3 .5 .6", 1.),
            (".04 .08 .058", ".5 .1 -.3", 1.),
            (".17 .1 .042", ".7 .6 -.2", 1.),
            ("0 .01 .04", "1.55 .02 .10", 2.),
            (".01 .082 .03", "0 1.55 .07", 2.),
            (".01 .082 .08", "0 1.57 .07", 2.),
        ] {
            let xml = format!(
                r#"<mujoco>
                    <compiler angle="radian"/>
                    <asset><mesh name="prism" vertex="
                        -.18 -.11 -.05  .18 -.11 -.05  .18 .11 -.05  -.18 .11 -.05
                        -.18 -.11  .05  .18 -.11  .05  .18 .11  .05  -.18 .11  .05
                    "/></asset>
                    <worldbody>
                        <geom name="a" type="mesh" mesh="prism"/>
                        <body pos="{pos}" euler="{euler}"><freejoint/>
                            <geom name="b" type="capsule" size=".035 .11" mass="1"/>
                        </body>
                    </worldbody>
                    <sensor><contact geom1="a" geom2="b" num="2" data="found dist pos normal"/></sensor>
                </mujoco>"#
            );
            let label = format!("capsule at {pos}, {euler}");
            check_witness(&xml, count, &label);
            let single = xml.replace(
                "<worldbody>",
                r#"<option><flag multiccd="disable"/></option><worldbody>"#,
            );
            check_witness(&single, 1., &format!("{label}, multiccd disabled"));
        }
    }

    fn check_witness(xml: &str, found: f64, label: &str) {
        let assets = Assets::new();
        let native = NativeModel::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let native_bytes = native.to_hermetic_mjb().unwrap();
        let reloaded = Model::from_bytes("native.mjb", &native_bytes, &assets).unwrap();
        let mut reference = native.make_data().unwrap();
        reference.forward().unwrap();
        let native_trace = reference.narrowphase_witness_trace([0, 1]);
        let ccd_trace =
            (xml.contains("type=\"capsule\"") && xml.contains("type=\"mesh\"")).then(|| {
                let ccd = reference.ccd_witness_trace([0, 1]);
                assert_eq!(ccd[1], 1.0, "native CCD witness count: {label}");
                for (component, (&actual, &expected)) in
                    ccd[31..37].iter().zip(&native_trace[1..7]).enumerate()
                {
                    assert!(
                        (actual - expected).abs() < 1e-12,
                        "native CCD ABI witness[{component}] for {label}: {actual} != {expected}"
                    );
                }
                ccd
            });
        if std::env::var_os("MUJOCO_PARITY_TRACE_CAPSULE_MESH").is_some() {
            println!(
                "PARITY_DETAIL_CAPSULE_MESH_NATIVE_WITNESS\t{:?}",
                native_trace
            );
            if let Some(ccd_trace) = ccd_trace {
                println!("PARITY_DETAIL_CAPSULE_MESH_NATIVE_CCD\t{ccd_trace:?}");
            }
        }
        assert_eq!(reference.sensordata()[0], found, "{label}");
        let exported_reference = (found == 2.).then(|| {
            // Hull compilers can start a polygon at different vertices.
            // Compare the ordered contacts using the same compiled polygon.
            let bytes = rust.to_hermetic_mjb().unwrap();
            let model = NativeModel::from_bytes("rust.mjb", &bytes, &assets).unwrap();
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            if std::env::var_os("MUJOCO_PARITY_TRACE_CAPSULE_MESH").is_some() {
                println!(
                    "PARITY_DETAIL_CAPSULE_MESH_EXPORTED_NATIVE_WITNESS\t{:?}",
                    data.narrowphase_witness_trace([0, 1])
                );
            }
            data
        });
        for (source, model, reference) in [
            ("native MJB", &reloaded, &reference),
            (
                "Rust MJCF",
                &rust,
                exported_reference.as_ref().unwrap_or(&reference),
            ),
        ] {
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            if std::env::var_os("MUJOCO_PARITY_TRACE_CAPSULE_MESH").is_some() {
                println!(
                    "PARITY_DETAIL_CAPSULE_MESH_RUST_WITNESS\t{source}\t{:?}",
                    data.narrowphase_witness_trace([0, 1])
                );
            }
            for (field, actual, expected) in [
                ("contact", data.sensordata(), reference.sensordata()),
                ("acceleration", data.qacc(), reference.qacc()),
            ] {
                assert_eq!(actual.len(), expected.len(), "{label}: {field}");
                for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-7 + 1e-6 * a.abs().max(b.abs()),
                        "{label}, {source}, {field}[{i}]: Rust {a}, C {b}"
                    );
                }
            }
        }
    }
}
