//! MuJoCo's rigid-body sweep-and-prune candidate generation.

use std::collections::BTreeSet;

use crate::mjcf::{Model, Pose, Vec3};

#[derive(Clone, Copy)]
struct Bounds {
    min: [f64; 3],
    max: [f64; 3],
}

pub(super) fn geom_spheres_overlap(
    model: &Model,
    ids: [usize; 2],
    poses: [Pose; 2],
    sweeps: [(Vec3, f64); 2],
    margin: f64,
) -> bool {
    let radii = ids.map(|id| model.geom_bounds(id).1);
    let offset = poses[1].translation.vector - poses[0].translation.vector;
    let threshold = ids.iter().filter_map(|&id| {
        (model.geoms[id].shape != crate::Shape::Plane).then(|| {
            let bounds = model.geom_bounds(id).0;
            bounds[3].min(bounds[4]).min(bounds[5])
        })
    }).fold(f64::INFINITY, f64::min);
    let [first, second] = sweeps.map(|(translation, angular)| {
        if translation.norm() + angular >= threshold { translation } else { Vec3::zeros() }
    });
    match radii {
        [a, b] if a > 0. && b > 0. => {
            let motion = second - first;
            let squared = motion.norm_squared();
            let fraction = if squared > 1e-15 {
                (-offset.dot(&motion) / squared).clamp(0., 1.)
            } else {
                0.
            };
            (offset + fraction * motion).norm_squared() <= (a + b + margin).powi(2)
        }
        [_, radius] if model.geoms[ids[0]].shape == crate::Shape::Plane => {
            let normal = poses[0].rotation * Vec3::z();
            offset.dot(&normal) + second.dot(&normal).min(0.) <= radius + margin
        }
        _ => true,
    }
}

/// MuJoCo's leaf-level `mj_collideOBB` test for two geom bounding boxes.
/// Keep this separate from the narrowphase SAT tolerance: the upstream tree
/// traversal uses strict OBB overlap before it calls the tolerant box collider.
pub(super) fn geom_bounds_overlap(
    model: &Model,
    a: usize,
    b: usize,
    poses: [Pose; 2],
    margin: f64,
) -> bool {
    let bounds = [a, b].map(|id| model.geom_bounds(id).0);
    let transforms = poses.map(|pose| {
        let q = pose.rotation.quaternion();
        crate::view::quat_to_mat([q.w, q.i, q.j, q.k])
    });
    let overlaps = obb_bounds_overlap(
        bounds,
        poses.map(|pose| pose.translation.vector.into()),
        transforms,
        margin,
    );
    overlaps
}

pub(super) fn body_bvh_geom_pairs(
    model: &Model,
    bodies: [usize; 2],
    poses: &[Pose],
    pairs: &mut Vec<[usize; 2]>,
    pending: &mut Vec<[usize; 2]>,
) {
    let trees = bodies.map(|body| &model.body_bvh[body]);
    let frames = bodies.map(|body| poses[body] * model.bodies[body].inertial_pose());
    let centers = frames.map(|frame| frame.translation.vector.into());
    let rotations = frames.map(|frame| {
        let q = frame.rotation.quaternion();
        crate::view::quat_to_mat([q.w, q.i, q.j, q.k])
    });
    let margin = model.contacts.overrides.margin(trees[0].margin + trees[1].margin);
    let area = |bounds: &[f64; 6]| {
        let [_, _, _, x, y, z] = *bounds;
        x * y + y * z + z * x
    };
    // Both body frames are fixed for the whole traversal, so cache the
    // frame products once per body pair, as mj_collideTree does.
    let mut frame: Option<ObbPairFrame> = None;
    pending.clear();
    pending.push([0, 0]);
    while let Some([first, second]) = pending.pop() {
        let (a, b) = (&trees[0].nodes[first], &trees[1].nodes[second]);
        if let (Some(a), Some(b)) = (a.geom, b.geom) {
            pairs.push([a, b]);
            continue;
        }
        let frame = frame.get_or_insert_with(|| ObbPairFrame::new(centers, rotations));
        if !frame.overlap([&a.bounds, &b.bounds], margin) {
            continue;
        }
        if b.geom.is_some() || (a.geom.is_none() && area(&a.bounds) > area(&b.bounds)) {
            for child in a.children.into_iter().flatten() {
                pending.push([child, second]);
            }
        } else {
            for child in b.children.into_iter().flatten() {
                pending.push([first, child]);
            }
        }
    }
    pairs.sort_unstable();
}

/// Axis products and offsets that `mj_collideOBB` caches for a pair of frames.
struct ObbPairFrame {
    /// `product[18 i + 9 j + 3 k + l]` is axis `l` of frame `i` dotted with axis `k` of frame `j`.
    product: [f64; 36],
    /// `offset[6 i + 3 j + k]` is the origin of frame `i` along axis `k` of frame `j`.
    offset: [f64; 12],
}

impl ObbPairFrame {
    fn new(centers: [[f64; 3]; 2], rotations: [[f64; 9]; 2]) -> Self {
        let axis = |frame: usize, axis: usize| {
            let r = &rotations[frame];
            [r[axis], r[3 + axis], r[6 + axis]]
        };
        let mut product = [0.; 36];
        let mut offset = [0.; 12];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..3 {
                    for l in 0..3 {
                        product[18 * i + 9 * j + 3 * k + l] = dot3(axis(i, l), axis(j, k));
                    }
                    offset[6 * i + 3 * j + k] = dot3(centers[i], axis(j, k));
                }
            }
        }
        Self { product, offset }
    }

    /// Separating-axis test with the cached-product arithmetic of `mj_collideOBB`.
    fn overlap(&self, bounds: [&[f64; 6]; 2], margin: f64) -> bool {
        let infinite = |index: usize| {
            let aabb = bounds[index];
            [
                aabb[3] >= f64::MAX,
                aabb[4] >= f64::MAX,
                aabb[5] >= f64::MAX,
            ]
        };
        let infinite = [infinite(0), infinite(1)];
        if infinite[0].iter().all(|&axis| axis) || infinite[1].iter().all(|&axis| axis) {
            return true;
        }
        for owner in 0..2 {
            if infinite[1 - owner].iter().any(|&axis| axis) {
                continue;
            }
            for face in 0..3 {
                let measure = |index: usize| {
                    let address = 18 * index + 9 * owner + 3 * face;
                    let p = &self.product[address..address + 3];
                    let b = bounds[index];
                    let projection = b[0] * p[0]
                        + b[1] * p[1]
                        + b[2] * p[2]
                        + self.offset[6 * index + 3 * owner + face];
                    let radius = (b[3] * p[0]).abs() + (b[4] * p[1]).abs() + (b[5] * p[2]).abs();
                    (projection, radius)
                };
                let [(p0, r0), (p1, r1)] = [measure(0), measure(1)];
                let reach = r0 + r1 + margin;
                let separation = (p1 - p0).abs();
                // Adding the non-negative roundoff cannot make `reach < separation`
                // true when it was false, so the tolerance is only needed here.
                if reach < separation {
                    let roundoff = f64::EPSILON * reach.abs().max(separation.abs());
                    if reach + roundoff < separation {
                        return false;
                    }
                }
            }
        }
        true
    }
}

fn obb_bounds_overlap(
    bounds: [[f64; 6]; 2],
    centers: [[f64; 3]; 2],
    rotations: [[f64; 9]; 2],
    margin: f64,
) -> bool {
    // This runs for every BVH node pair in the midphase, so the box centers
    // and axes are computed once rather than per separating axis. The
    // arithmetic order matches the per-axis form exactly.
    let infinite = |index: usize| {
        let aabb = &bounds[index];
        [
            aabb[3] >= f64::MAX,
            aabb[4] >= f64::MAX,
            aabb[5] >= f64::MAX,
        ]
    };
    let infinite = [infinite(0), infinite(1)];
    if infinite[0].iter().all(|&axis| axis) || infinite[1].iter().all(|&axis| axis) {
        return true;
    }
    let world_center = |index: usize| {
        let (r, b, c) = (&rotations[index], &bounds[index], &centers[index]);
        [
            c[0] + (r[0] * b[0] + r[1] * b[1] + r[2] * b[2]),
            c[1] + (r[3] * b[0] + r[4] * b[1] + r[5] * b[2]),
            c[2] + (r[6] * b[0] + r[7] * b[1] + r[8] * b[2]),
        ]
    };
    let world_centers = [world_center(0), world_center(1)];
    let axes = |index: usize| {
        let r = &rotations[index];
        [[r[0], r[3], r[6]], [r[1], r[4], r[7]], [r[2], r[5], r[8]]]
    };
    let axes = [axes(0), axes(1)];
    for owner in 0..2 {
        let other = 1 - owner;
        if infinite[other].iter().any(|&axis| axis) {
            continue;
        }
        for face in 0..3 {
            let normal = axes[owner][face];
            let projection = [
                dot3(world_centers[0], normal),
                dot3(world_centers[1], normal),
            ];
            // Rust's f64 `Sum` folds from -0.0, which leaves `a + b + c` unchanged.
            let radius = |index: usize| {
                bounds[index][3] * dot3(axes[index][0], normal).abs()
                    + bounds[index][4] * dot3(axes[index][1], normal).abs()
                    + bounds[index][5] * dot3(axes[index][2], normal).abs()
            };
            let radius = [radius(0), radius(1)];
            let reach = radius[0] + radius[1] + margin;
            let separation = (projection[1] - projection[0]).abs();
            let roundoff = f64::EPSILON * reach.abs().max(separation.abs());
            if reach + roundoff < separation {
                return false;
            }
        }
    }
    true
}

pub(super) fn geom_flex_bounds_overlap(
    (aabb, radius): ([f64; 6], f64),
    pose: Pose,
    min: Vec3,
    max: Vec3,
    margin: f64,
    use_obb: bool,
) -> bool {
    let origin = pose.translation.vector;
    let reach = radius + margin;
    if (0..3).any(|axis| origin[axis] + reach < min[axis] || origin[axis] - reach > max[axis]) {
        return false;
    }
    if !use_obb {
        return true;
    }
    let center = (min + max) * 0.5;
    let half = (max - min) * 0.5;
    let q = pose.rotation.quaternion();
    obb_bounds_overlap(
        [aabb, [center.x, center.y, center.z, half.x, half.y, half.z]],
        [origin.into(), [0.; 3]],
        [
            crate::view::quat_to_mat([q.w, q.i, q.j, q.k]),
            [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        ],
        margin,
    )
}

/// Collision data that depends only on the model, built once per `Data`.
#[derive(Default)]
pub(super) struct CollisionCache {
    /// Geoms of each body, ascending.
    pub(super) geoms_by_body: Vec<Vec<usize>>,
    /// Bodies other than the world that have a collidable geom, ascending.
    sap_bodies: Vec<usize>,
    /// Per geom: local AABB (center, half extents), bounding radius and
    /// broadphase candidate margin.
    geom_bounds: Vec<([f64; 6], f64, f64)>,
    /// Geoms outside the world body, ascending.
    dynamic_geoms: Vec<usize>,
    /// Pairs of a world or plane body with every other collidable body:
    /// planes have no finite broadphase bounds, so these always pass.
    pub(super) always_pairs: Vec<(usize, usize)>,
    /// Per body, the union of its collidable geoms' contype and conaffinity.
    pub(super) collision_bits: Vec<(u32, u32)>,
}

impl CollisionCache {
    pub(super) fn new(model: &Model) -> Self {
        let mut geoms_by_body = vec![Vec::new(); model.bodies.len()];
        for (geom, description) in model.geoms.iter().enumerate() {
            geoms_by_body[description.body].push(geom);
        }
        let collidable = |geom: usize| {
            let geom = &model.geoms[geom];
            geom.contype != 0 || geom.conaffinity != 0
        };
        let sap_bodies = (1..model.bodies.len())
            .filter(|&body| geoms_by_body[body].iter().any(|&geom| collidable(geom)))
            .collect();
        let geom_bounds = (0..model.geoms.len())
            .map(|id| {
                let geom = &model.geoms[id];
                let (bounds, radius) = model.geom_bounds(id);
                // MuJoCo treats a zero override margin as the unset sentinel
                // in `makeAAMM`, even when the override flag is enabled.
                let margin = geom_candidate_margin(
                    model.contacts.overrides.enabled,
                    model.contacts.overrides.softness.margin,
                    geom.softness.margin,
                    geom.gap,
                );
                (bounds, radius, margin)
            })
            .collect();
        let dynamic_geoms = (0..model.geoms.len())
            .filter(|&geom| model.geoms[geom].body != 0)
            .collect();
        let collidable_bodies: Vec<_> = geoms_by_body
            .iter()
            .enumerate()
            .filter_map(|(body, geoms)| {
                let mut geoms = geoms
                    .iter()
                    .map(|&id| &model.geoms[id])
                    .filter(|geom| geom.contype != 0 || geom.conaffinity != 0)
                    .peekable();
                geoms.peek()?;
                let always = body == 0 || geoms.any(|geom| geom.shape == crate::Shape::Plane);
                Some((body, always))
            })
            .collect();
        let mut always_pairs = Vec::new();
        for &(first, _) in collidable_bodies.iter().filter(|(_, always)| *always) {
            for &(second, _) in &collidable_bodies {
                if first != second {
                    always_pairs.push((first.min(second), first.max(second)));
                }
            }
        }
        always_pairs.sort_unstable();
        always_pairs.dedup();
        let collision_bits = geoms_by_body
            .iter()
            .map(|geoms| {
                geoms
                    .iter()
                    .map(|&geom| &model.geoms[geom])
                    .filter(|geom| geom.contype != 0 || geom.conaffinity != 0)
                    .fold((0, 0), |(contype, affinity), geom| {
                        (contype | geom.contype, affinity | geom.conaffinity)
                    })
            })
            .collect();
        Self {
            geoms_by_body,
            sap_bodies,
            geom_bounds,
            dynamic_geoms,
            always_pairs,
            collision_bits,
        }
    }
}

/// Rigid body pairs admitted by MuJoCo's covariance-aligned SAP broadphase,
/// unordered and without duplicates.
pub(super) fn rigid_body_pairs(
    cache: &CollisionCache,
    model: &Model,
    geom_poses: &[Pose],
    flex_positions: &[Vec3],
    geom_sweeps: &[(Vec3, f64)],
) -> Vec<(usize, usize)> {
    let frame = covariance_frame(&cache.dynamic_geoms, model, geom_poses, flex_positions);
    let mut body_bounds = Vec::<(usize, Bounds)>::with_capacity(cache.sap_bodies.len());
    for &body in &cache.sap_bodies {
        let mut bounds = Bounds {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        };
        for &geom_id in &cache.geoms_by_body[body] {
            let ([cx, cy, cz, hx, hy, hz], radius, margin) = cache.geom_bounds[geom_id];
            let center_local = Vec3::new(cx, cy, cz);
            let half_local = Vec3::new(hx, hy, hz);
            let pose = geom_poses[geom_id];
            let quaternion = pose.rotation.quaternion();
            let rotation =
                crate::view::quat_to_mat([quaternion.w, quaternion.i, quaternion.j, quaternion.k]);
            let center_world = pose.translation.vector + rotate(rotation, center_local.into());
            let aabb_axes: [[f64; 3]; 3] = std::array::from_fn(|column| {
                [rotation[column], rotation[3 + column], rotation[6 + column]]
            });
            let (translation, rotation_sweep) = geom_sweeps[geom_id];
            for axis in 0..3 {
                let frame_axis = frame[axis];
                let center_projection = dot3(center_world.into(), frame_axis);
                let radius_center = dot3(pose.translation.vector.into(), frame_axis);
                let half_extent = (half_local.x * dot3(aabb_axes[0], frame_axis)).abs()
                    + (half_local.y * dot3(aabb_axes[1], frame_axis)).abs()
                    + (half_local.z * dot3(aabb_axes[2], frame_axis)).abs()
                    + rotation_sweep;
                let mut lower = (radius_center - radius).max(center_projection - half_extent);
                let mut upper = (radius_center + radius).min(center_projection + half_extent);
                let displacement = dot3(translation.into(), frame_axis);
                lower += displacement.min(0.) - margin;
                upper += displacement.max(0.) + margin;
                bounds.min[axis] = bounds.min[axis].min(lower);
                bounds.max[axis] = bounds.max[axis].max(upper);
            }
        }
        body_bounds.push((body, bounds));
    }

    // MuJoCo's SAP comparator orders all minimum endpoints before all
    // maximum endpoints at equal f32 coordinates. Ties otherwise keep body
    // order, so packing (coordinate, is_max, index) into one integer key and
    // sorting it gives the same order as a stable sort on the first two.
    assert!(
        body_bounds.len() < 1 << 31,
        "too many bodies for the SAP sort key"
    );
    let total_order = |value: f32| {
        let bits = value.to_bits();
        if bits >> 31 == 1 {
            !bits
        } else {
            bits | 1 << 31
        }
    };
    let mut endpoints = Vec::with_capacity(2 * body_bounds.len());
    for (index, (_, bounds)) in body_bounds.iter().enumerate() {
        let index = index as u64;
        endpoints.push(u64::from(total_order(bounds.min[0] as f32)) << 32 | index);
        endpoints.push(u64::from(total_order(bounds.max[0] as f32)) << 32 | 1 << 31 | index);
    }
    endpoints.sort_unstable();

    let mut candidates = Vec::new();
    let mut active = Vec::<usize>::new();
    for key in endpoints {
        let (is_max, index) = (key >> 31 & 1 == 1, (key & 0x7fff_ffff) as usize);
        if is_max {
            active.retain(|&other| other != index);
            continue;
        }
        let (body_a, a) = body_bounds[index];
        for &other in &active {
            let (body_b, b) = body_bounds[other];
            let overlaps =
                (1..3).all(|axis| a.min[axis] <= b.max[axis] && b.min[axis] <= a.max[axis]);
            if overlaps {
                candidates.push((body_a.min(body_b), body_a.max(body_b)));
            }
        }
        active.push(index);
    }
    candidates
}

/// Body/flex pairs admitted by conservative world-axis bounds.
///
/// MuJoCo sweeps bodies and flexes together in its covariance frame. The Rust
/// rigid SAP remains separate, so this companion pass supplies the flex bounds
/// needed to avoid testing every flex against every body's geoms. World body
/// pairs are retained unconditionally, matching MuJoCo's always-colliding
/// body path.
pub(super) fn flex_body_pairs(
    model: &Model,
    geom_poses: &[Pose],
    flex_positions: &[Vec3],
) -> BTreeSet<(usize, usize)> {
    let mut result = BTreeSet::new();
    if model.flexes.is_empty() {
        return result;
    }

    let mut geom_bounds = Vec::new();
    for (geom_id, geom) in model.geoms.iter().enumerate() {
        if geom.contype == 0 && geom.conaffinity == 0 || geom.shape == crate::Shape::Plane {
            continue;
        }
        let pose = geom_poses[geom_id];
        let quaternion = pose.rotation.quaternion();
        let rotation =
            crate::view::quat_to_mat([quaternion.w, quaternion.i, quaternion.j, quaternion.k]);
        let ([cx, cy, cz, hx, hy, hz], _) = model.geom_bounds(geom_id);
        let local_center = [cx, cy, cz];
        let local_half = [hx, hy, hz];
        let center = pose.translation.vector.into();
        let center = vec_add3(center, mat_vec3(rotation, local_center));
        let half: [f64; 3] = std::array::from_fn(|axis| {
            (0..3)
                .map(|column| rotation[axis * 3 + column].abs() * local_half[column])
                .sum::<f64>()
        });
        let bounds = Bounds {
            min: std::array::from_fn(|axis| center[axis] - half[axis]),
            max: std::array::from_fn(|axis| center[axis] + half[axis]),
        };
        geom_bounds.push((geom.body, geom_id, bounds));
    }

    for (flex_id, flex) in model.flexes.iter().enumerate() {
        if flex.contact.masks == [0, 0] || flex.info.vertices.is_empty() {
            continue;
        }
        let vertices = &flex_positions[flex.info.vertices.clone()];
        let mut flex_bounds = Bounds {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        };
        for vertex in vertices {
            for axis in 0..3 {
                flex_bounds.min[axis] = flex_bounds.min[axis].min(vertex[axis]);
                flex_bounds.max[axis] = flex_bounds.max[axis].max(vertex[axis]);
            }
        }
        let rod_padding = flex
            .rod_box_size()
            .map_or(0., |[a, b]| (a * a + b * b).sqrt());
        let padding = flex.info.radius + rod_padding;
        for axis in 0..3 {
            flex_bounds.min[axis] -= padding;
            flex_bounds.max[axis] += padding;
        }

        for &(body, geom_id, bounds) in &geom_bounds {
            let geom = &model.geoms[geom_id];
            if !flex.contact.overlaps([geom.contype, geom.conaffinity]) {
                continue;
            }
            // MuJoCo always admits world:flex pairs; planes are handled in a
            // separate pass, but world geoms still use this path.
            if body == 0 {
                result.insert((body, flex_id));
                continue;
            }
            let parameters =
                crate::mjcf::ContactParameters::combine(geom.into(), flex.contact.material);
            let margin =
                model.contacts.overrides.margin(parameters.softness.margin) + parameters.gap;
            let mut expanded = bounds;
            for axis in 0..3 {
                expanded.min[axis] -= margin;
                expanded.max[axis] += margin;
            }
            if aabb_overlaps(expanded, flex_bounds) {
                result.insert((body, flex_id));
            }
        }
    }
    result
}

fn aabb_overlaps(a: Bounds, b: Bounds) -> bool {
    (0..3).all(|axis| a.min[axis] <= b.max[axis] && b.min[axis] <= a.max[axis])
}

fn mat_vec3(matrix: [f64; 9], vector: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|row| {
        matrix[row * 3] * vector[0]
            + matrix[row * 3 + 1] * vector[1]
            + matrix[row * 3 + 2] * vector[2]
    })
}

fn vec_add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| a[axis] + b[axis])
}

fn geom_candidate_margin(
    overrides_enabled: bool,
    override_margin: f64,
    geom_margin: f64,
    geom_gap: f64,
) -> f64 {
    let override_margin = if overrides_enabled {
        0.5 * override_margin
    } else {
        0.
    };
    if override_margin != 0. {
        override_margin
    } else {
        geom_margin + geom_gap
    }
}

fn covariance_frame(
    dynamic_geoms: &[usize],
    model: &Model,
    geom_poses: &[Pose],
    flex_positions: &[Vec3],
) -> [[f64; 3]; 3] {
    let mut count = 0usize;
    let mut center = [0.; 3];
    for &geom in dynamic_geoms {
        add3(&mut center, geom_poses[geom].translation.vector.into());
        count += 1;
    }
    for flex in &model.flexes {
        for_each_dynamic_flex_position(flex, flex_positions, |position| {
            add3(&mut center, (*position).into());
            count += 1;
        });
    }
    if count == 0 {
        return [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    }
    let inverse_count = 1. / count as f64;
    center.iter_mut().for_each(|value| *value *= inverse_count);

    let mut covariance = [0.; 9];
    let mut accumulate = |position: [f64; 3]| {
        let delta = [
            position[0] - center[0],
            position[1] - center[1],
            position[2] - center[2],
        ];
        covariance[0] += delta[0] * delta[0];
        covariance[1] += delta[0] * delta[1];
        covariance[2] += delta[0] * delta[2];
        covariance[3] += delta[0] * delta[1];
        covariance[4] += delta[1] * delta[1];
        covariance[5] += delta[1] * delta[2];
        covariance[6] += delta[0] * delta[2];
        covariance[7] += delta[1] * delta[2];
        covariance[8] += delta[2] * delta[2];
    };
    for &geom in dynamic_geoms {
        {
            accumulate(geom_poses[geom].translation.vector.into());
        }
    }
    for flex in &model.flexes {
        for_each_dynamic_flex_position(flex, flex_positions, |position| {
            accumulate((*position).into());
        });
    }
    covariance
        .iter_mut()
        .for_each(|value| *value *= inverse_count);
    let rotation = symmetric_eigen_rotation(covariance);
    std::array::from_fn(|axis| [rotation[axis], rotation[3 + axis], rotation[6 + axis]])
}

fn for_each_dynamic_flex_position(
    flex: &crate::mjb::EdgeFlex,
    positions: &[Vec3],
    mut visit: impl FnMut(&Vec3),
) {
    let range = flex.info.vertices.clone();
    for index in 0..range.len() {
        let dynamic = if let Some(grid) = &flex.grid {
            grid.vertex_weights.get(index).is_some_and(|weights| {
                weights
                    .iter()
                    .any(|&(node, _)| grid.nodes.get(node).is_some_and(|(body, _)| *body != 0))
            })
        } else {
            flex.vertices.get(index).is_some_and(|(body, _)| *body != 0)
        };
        if dynamic && let Some(position) = positions.get(range.start + index) {
            visit(position);
        }
    }
}

// Port of MuJoCo 4.0.1 mju_eig3Tol for the covariance frame used by SAP.
fn symmetric_eigen_rotation(matrix: [f64; 9]) -> [f64; 9] {
    let scale = matrix.iter().map(|value| value.abs()).fold(0., f64::max);
    if scale == 0. {
        return [1., 0., 0., 0., 1., 0., 0., 0., 1.];
    }
    let tolerance = scale * 1e-3f64.max(4e-15);
    let mut quaternion = [1., 0., 0., 0.];
    let mut eigenvalues = [0.; 3];
    for _ in 0..500 {
        let rotation = crate::view::quat_to_mat(quaternion);
        let mut temporary = [0.; 9];
        let mut diagonalized = [0.; 9];
        for row in 0..3 {
            for column in 0..3 {
                temporary[row * 3 + column] = (0..3)
                    .map(|k| rotation[k * 3 + row] * matrix[k * 3 + column])
                    .sum();
            }
        }
        for row in 0..3 {
            for column in 0..3 {
                diagonalized[row * 3 + column] = (0..3)
                    .map(|k| temporary[row * 3 + k] * rotation[k * 3 + column])
                    .sum();
            }
        }
        eigenvalues = [diagonalized[0], diagonalized[4], diagonalized[8]];
        let (row, column, axis) = if diagonalized[1].abs() > diagonalized[2].abs()
            && diagonalized[1].abs() > diagonalized[5].abs()
        {
            (0, 1, 2)
        } else if diagonalized[2].abs() > diagonalized[5].abs() {
            (0, 2, 1)
        } else {
            (1, 2, 0)
        };
        let off_diagonal = diagonalized[3 * row + column];
        if off_diagonal.abs() <= tolerance {
            break;
        }
        let tau = (diagonalized[4 * column] - diagonalized[4 * row]) / (2. * off_diagonal);
        let tangent = if tau >= 0. {
            1. / (tau + (1. + tau * tau).sqrt())
        } else {
            -1. / (-tau + (1. + tau * tau).sqrt())
        };
        let half_tangent = tangent / (1. + (1. + tangent * tangent).sqrt());
        let inverse_norm = 1. / (1. + half_tangent * half_tangent).sqrt();
        let mut delta = [inverse_norm, 0., 0., 0.];
        delta[axis + 1] = (if axis == 1 {
            half_tangent
        } else {
            -half_tangent
        }) * inverse_norm;
        quaternion = quaternion_product(quaternion, delta);
        normalize_quaternion(&mut quaternion);
    }
    for index in 0..3 {
        let lead = index % 2;
        if eigenvalues[lead] + scale * 1e-12 < eigenvalues[lead + 1] {
            eigenvalues.swap(lead, lead + 1);
            let mut delta = [0., 0., 0., 0.];
            delta[0] = 0.707106781186548;
            delta[(lead + 2) % 3 + 1] = delta[0];
            quaternion = quaternion_product(quaternion, delta);
            normalize_quaternion(&mut quaternion);
        }
    }
    crate::view::quat_to_mat(quaternion)
}

fn quaternion_product(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        (a[0] * b[0] - a[1] * b[1]) + (-a[2] * b[2] - a[3] * b[3]),
        (a[0] * b[1] + a[1] * b[0]) + (a[2] * b[3] - a[3] * b[2]),
        (a[0] * b[2] - a[1] * b[3]) + (a[2] * b[0] + a[3] * b[1]),
        (a[0] * b[3] + a[1] * b[2]) + (-a[2] * b[1] + a[3] * b[0]),
    ]
}

fn normalize_quaternion(quaternion: &mut [f64; 4]) {
    let norm = ((quaternion[0] * quaternion[0] + quaternion[1] * quaternion[1])
        + (quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3]))
        .sqrt();
    if (norm - 1.).abs() > 1e-15 {
        quaternion.iter_mut().for_each(|value| *value /= norm);
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

fn rotate(matrix: [f64; 9], vector: [f64; 3]) -> Vec3 {
    Vec3::new(
        dot3([matrix[0], matrix[1], matrix[2]], vector),
        dot3([matrix[3], matrix[4], matrix[5]], vector),
        dot3([matrix[6], matrix[7], matrix[8]], vector),
    )
}

#[cfg(test)]
mod tests {
    use super::{flex_body_pairs, geom_candidate_margin, obb_bounds_overlap};
    use crate::{Assets, dynamics::Data, mjcf::Model};

    fn flex_geom_candidates(flex_pos: &str) -> std::collections::BTreeSet<(usize, usize)> {
        let xml = format!(
            r#"<mujoco>
              <worldbody>
                <body name="obstacle" pos="0 0 0">
                  <freejoint/>
                  <geom name="obstacle_geom" type="sphere" size=".2" mass="1"/>
                </body>
                <flexcomp name="volume" type="grid" dim="3" count="2 2 2"
                          spacing=".05 .05 .05" dof="trilinear" cellcount="1 1 1"
                          radius=".01" mass=".08" pos="{flex_pos}">
                  <contact selfcollide="none"/>
                  <elasticity young="1000" poisson=".1" damping=".01"/>
                </flexcomp>
              </worldbody>
            </mujoco>"#
        );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut data = Data::new(&model);
        data.forward(&model).unwrap();
        flex_body_pairs(&model, &data.geom_poses, &data.flex_positions)
    }

    #[test]
    fn flex_body_sweep_bounds_admit_overlapping_geom_and_flex() {
        assert!(flex_geom_candidates(".15 0 0").contains(&(1, 0)));
    }

    #[test]
    fn flex_body_sweep_bounds_prune_separated_geom_and_flex() {
        assert!(!flex_geom_candidates("10 0 0").contains(&(1, 0)));
    }

    #[test]
    fn zero_override_margin_falls_back_to_geom_margin_and_gap() {
        assert_eq!(geom_candidate_margin(true, 0., 0.01, 0.002), 0.012);
        assert_eq!(geom_candidate_margin(false, 0.2, 0.01, 0.002), 0.012);
        assert_eq!(geom_candidate_margin(true, 0.2, 0.01, 0.002), 0.1);
    }

    #[test]
    fn geom_obb_leaf_test_uses_strict_upstream_overlap_with_margin() {
        let identity = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        let bounds = [[0., 0., 0., 1., 1., 1.]; 2];
        let separated =
            obb_bounds_overlap(bounds, [[0.; 3], [2. + 1e-14, 0., 0.]], [identity; 2], 0.);
        let margin_contact =
            obb_bounds_overlap(bounds, [[0.; 3], [2. + 1e-5, 0., 0.]], [identity; 2], 2e-5);
        let outside_margin =
            obb_bounds_overlap(bounds, [[0.; 3], [2. + 3e-5, 0., 0.]], [identity; 2], 2e-5);
        assert!(!separated);
        assert!(margin_contact);
        assert!(!outside_margin);
    }

    #[test]
    fn geom_obb_leaf_test_keeps_replicated_stonehenge_tangency() {
        let bounds = [[0., 0., 0., 1., 0.5, 2.], [0., 0., 0., 1.5, 0.5, 0.4]];
        let rotations = [
            crate::view::quat_to_mat([0., 0., 0.10452846326765346, 0.9945218953682733]),
            crate::view::quat_to_mat([0., 0., 0.15643446504023084, 0.9876883405951377]),
        ];
        let centers = [
            [3.1186753622663894, -14.672214011007084, 1.9999999999999998],
            [4.5858967633670975, -14.360346474780444, 4.3999999999999995],
        ];
        assert!(obb_bounds_overlap(bounds, centers, rotations, 0.));
    }
}

fn add3(target: &mut [f64; 3], value: [f64; 3]) {
    for axis in 0..3 {
        target[axis] += value[axis];
    }
}
