use std::collections::BTreeSet;

use crate::{
    HeightField, Shape,
    collision::{
        Contact, Ellipsoid, box_segment, collide_rod_box, collider_pose, convex_geom_support,
        legacy_ccd,
    },
    collision_heightfield::collide_prisms,
    dynamics::{
        ContactInput, RodContact, broadphase::geom_flex_bounds_overlap, sensors::ContactObject,
    },
    mjcf::{ContactParameters, Pose},
};

use super::{Data, Model, Vec3};

mod capsule;
mod convex;
mod pair;
mod tetrahedron;

impl Data {
    pub(in crate::dynamics) fn add_flex_plane_rows<const DETECT_ONLY: bool>(
        &mut self,
        model: &Model,
    ) {
        let mut contacts = Vec::new();
        let boxes: Vec<_> = model
            .flexes
            .iter()
            .map(|flex| self.rod_boxes(model, flex))
            .collect();
        for (id, plane) in model
            .geoms
            .iter()
            .enumerate()
            .filter(|(_, geom)| geom.shape == Shape::Plane)
        {
            let pose = self.geom_poses[id];
            let normal = pose.rotation * Vec3::z();
            for (flex_id, (flex, boxes)) in model.flexes.iter().zip(&boxes).enumerate() {
                if flex.info.dimension == 2 && model.ipc_vertex_geom(id) {
                    continue;
                }
                if !flex.contact.overlaps([plane.contype, plane.conaffinity])
                    || !self.flex_can_collide_with_body(model, flex_id, plane.body)
                {
                    continue;
                }
                let parameters = ContactParameters::combine(plane.into(), flex.contact.material);
                let detection_margin =
                    model.contacts.overrides.margin(parameters.softness.margin) + parameters.gap;
                let passive_flex =
                    !model.ipc && flex.uses_passive_contact() && model.bodies[plane.body].weld == 0;
                contacts.clear();
                for vertex_id in 0..flex.info.vertices.len() {
                    let vertex = self.flex_positions[flex.info.vertices.start + vertex_id];
                    let element = flex
                        .elasticity
                        .rod_chain
                        .as_ref()
                        .and_then(|chain| chain.vertex_elements[vertex_id]);
                    let rod = element.map(|element| RodContact {
                        flex,
                        element,
                        vertex: Some(vertex_id),
                    });
                    if let Some(cuboid) = element.and_then(|id| boxes.get(id).copied().flatten()) {
                        box_plane_contacts(
                            vertex,
                            cuboid,
                            pose.translation.vector,
                            normal,
                            detection_margin,
                            |contact| {
                                contacts.push(((vertex_id, rod), contact));
                            },
                        );
                        continue;
                    }
                    let distance =
                        (vertex - pose.translation.vector).dot(&normal) - flex.info.radius;
                    if distance > detection_margin {
                        continue;
                    }
                    let point = vertex - (flex.info.radius + 0.5 * distance) * normal;
                    contacts.push((
                        (vertex_id, rod),
                        Contact {
                            point,
                            normal,
                            distance,
                        },
                    ));
                }
                if contacts.len() > MAX_CONTACTS_PER_PAIR && contact_reducible(flex) {
                    reduce_contacts(&mut contacts);
                }
                for &((vertex, rod), contact) in &contacts {
                    let side = flex_body_weights(flex, &[vertex], &[1.]);
                    let (linear, angular) = self.geom_surface_velocity(model, id, contact.point);
                    self.add_contact_input::<DETECT_ONLY>(
                        model,
                        ContactInput {
                            custom_excluded: None,
                            contact,
                            speculative: false,
                            sides: [&[(plane.body, 1.)], &side],
                            objects: [
                                ContactObject::Geom(id),
                                ContactObject::FlexVertex(flex, vertex),
                            ],
                            parameters,
                            tangent_hint: None,
                            surface_velocity: (-linear, -angular),
                            friction_reference: [0.; 2],
                            self_collision: false,
                            passive_flex,
                            rods: [None, rod],
                        },
                    );
                }
            }
        }
    }
}

fn box_plane_contacts(
    vertex: Vec3,
    cuboid: crate::scene::FlexBoxData,
    origin: Vec3,
    normal: Vec3,
    margin: f64,
    mut emit: impl FnMut(Contact),
) {
    let axes = [
        cuboid.rotation_matrix.column(0).into_owned(),
        cuboid.rotation_matrix.column(1).into_owned(),
    ];
    let n = axes.map(|axis| normal.dot(&axis));
    let a = [cuboid.geometry.half_size.x, cuboid.geometry.half_size.y];
    let corner = std::array::from_fn::<_, 2, _>(|i| if n[i] >= 0. { -a[i] } else { a[i] });
    let flip = if a[0] * n[0].abs() <= a[1] * n[1].abs() {
        0
    } else {
        1
    };
    let mut next = corner;
    next[flip] = -next[flip];
    for (i, [u, v]) in [corner, next].into_iter().enumerate() {
        let offset = u * axes[0] + v * axes[1];
        let depth = offset.dot(&normal);
        let distance = (vertex - origin).dot(&normal) + depth;
        if distance <= margin && (i == 0 || depth <= 0.) {
            let mut point = vertex + offset;
            point += normal * (-0.5 * distance);
            emit(Contact {
                normal,
                point,
                distance,
            });
        }
    }
}

const MAX_CONTACTS_PER_PAIR: usize = 50;

fn contact_reducible(flex: &crate::mjb::EdgeFlex) -> bool {
    flex.is_rigid() || flex.grid.is_some()
}

fn reduce_contacts<T>(contacts: &mut Vec<(T, Contact)>) {
    // Mirror MuJoCo's farthest-point reduction, including initial seed and
    // tie order, then keep the selected contacts in their original order.
    let mut nearest = vec![f64::INFINITY; contacts.len()];
    let mut selected = vec![false; contacts.len()];
    let mut best = 0;
    for i in 1..contacts.len() {
        if contacts[i].1.distance < contacts[best].1.distance {
            best = i;
        }
    }
    for _ in 0..MAX_CONTACTS_PER_PAIR {
        selected[best] = true;
        let point = contacts[best].1.point;
        let mut farthest = -1.;
        for (i, (_, contact)) in contacts.iter().enumerate() {
            if !selected[i] {
                nearest[i] = nearest[i].min((contact.point - point).norm_squared());
                if nearest[i] > farthest {
                    farthest = nearest[i];
                    best = i;
                }
            }
        }
    }
    let mut selected = selected.into_iter();
    contacts.retain(|_| selected.next().unwrap());
}

impl Data {
    pub(in crate::dynamics) fn add_flex_element_rows<const DETECT_ONLY: bool>(
        &mut self,
        model: &Model,
    ) {
        if model.flexes.is_empty() {
            return;
        }
        let boxes = self.flex_element_contact_boxes(model);
        let bodyflex_candidates = crate::dynamics::broadphase::flex_body_pairs(
            model,
            &self.geom_poses,
            &self.flex_positions,
        );
        for id in 0..model.geoms.len() {
            self.add_flex_element_rows_for_geom::<DETECT_ONLY>(
                model,
                id,
                &boxes,
                &bodyflex_candidates,
            );
        }
    }

    pub(in crate::dynamics) fn flex_element_contact_boxes(
        &self,
        model: &Model,
    ) -> Vec<Vec<Option<crate::scene::FlexBoxData>>> {
        model
            .flexes
            .iter()
            .map(|flex| self.rod_boxes(model, flex))
            .collect()
    }

    pub(in crate::dynamics) fn add_flex_element_rows_for_geom<const DETECT_ONLY: bool>(
        &mut self,
        model: &Model,
        id: usize,
        boxes: &[Vec<Option<crate::scene::FlexBoxData>>],
        bodyflex_candidates: &BTreeSet<(usize, usize)>,
    ) {
        let geom = &model.geoms[id];
        if geom.shape == Shape::Plane || geom.contype == 0 && geom.conaffinity == 0 {
            return;
        }
        let mut contacts = Vec::new();
        let pose = self.geom_poses[id];
        let compiled_bounds = model.geom_bounds(id);
        let body = model.body_bvh.get(geom.body);
        let body_has_bvh = body.is_none_or(|tree| !tree.nodes.is_empty());
        let collider_pose = collider_pose(geom, pose);
        let ellipsoid = Ellipsoid(geom.size);
        let convex_geom = convex_geom_support(geom, &ellipsoid, &collider_pose);
        let terrain = match geom.shape {
            Shape::HeightField(id) => Some(&model.heightfields[id]),
            _ => None,
        };
        if convex_geom.is_none() && terrain.is_none() && geom.sdf.is_none() {
            return;
        }
        let center = pose.translation.vector;
        let axis = pose.rotation.to_rotation_matrix().matrix().column(2) * geom.size.y;
        for (flex_id, flex) in model.flexes.iter().enumerate() {
            let boxes = &boxes[flex_id];
            if flex.info.dimension == 2 && model.ipc_vertex_geom(id) {
                continue;
            }
            if !flex.contact.overlaps([geom.contype, geom.conaffinity])
                || !bodyflex_candidates.contains(&(geom.body, flex_id))
                || !self.flex_can_collide_with_body(model, flex_id, geom.body)
            {
                continue;
            }
            let parameters = ContactParameters::combine(geom.into(), flex.contact.material);
            let margin =
                model.contacts.overrides.margin(parameters.softness.margin) + parameters.gap;
            let dimension = flex.info.dimension as usize;
            let stride = dimension + 1;
            let positions = &self.flex_positions[flex.info.vertices.clone()];
            let has_collision_bvh = !flex.collision_bvh.is_empty();
            let use_leaf_obb = model.midphase_enabled && body_has_bvh && has_collision_bvh;
            let passive_flex =
                !model.ipc && flex.uses_passive_contact() && model.bodies[geom.body].weld == 0;
            contacts.clear();
            let mut sdf_points = Vec::new();
            let mut sdf_candidates = 0;
            let candidates = if let (2, Some(field), true) =
                (dimension, geom.sdf.as_ref(), has_collision_bvh)
            {
                Some(crate::collision::sdf::flex_bvh_elements(
                    &flex.collision_bvh, &flex.elements, positions, flex.info.radius, pose, field,
                    model.midphase_enabled,
                ))
            } else if geom.sdf.is_none() && use_leaf_obb && let Some(body) = body {
                let frame = self.body_poses[geom.body] * model.bodies[geom.body].inertial_pose();
                let branch_margin = model.contacts.overrides.margin(
                    body.margin + flex.contact.material.softness.margin,
                ) + flex.contact.material.gap;
                Some(body_flex_tree_elements(body, frame, flex, positions, id, branch_margin))
            } else {
                None
            };
            let element_count = candidates.as_ref().map_or(flex.elements.len() / stride, Vec::len);
            for index in 0..element_count {
                let element = candidates.as_ref().map_or(index, |ids| ids[index]);
                let vertices = &flex.elements[element * stride..(element + 1) * stride];
                if (dimension == 3 && flex.layers[element] >= flex.contact.active_layers)
                    || (flex.grid.is_none()
                        && vertices
                            .iter()
                            .any(|&vertex| flex.vertices[vertex].0 == geom.body))
                {
                    continue;
                }
                let simplex = simplex_vertices(positions, vertices);
                if geom.sdf.is_some() {
                    use crate::collision::sdf::{MAX_PAIR, flex_triangle_contacts};
                    if dimension != 2 || contacts.len() == MAX_PAIR || sdf_candidates == MAX_PAIR {
                        break;
                    }
                    if !has_collision_bvh {
                        sdf_points.clear();
                    }
                    let limit = MAX_PAIR - contacts.len();
                    sdf_candidates += usize::from(flex_triangle_contacts(
                        model,
                        id,
                        pose,
                        [simplex[0], simplex[1], simplex[2]],
                        has_collision_bvh,
                        limit,
                        &mut sdf_points,
                        |contact| contacts.push((element, contact)),
                    ));
                    continue;
                }
                let rod_box = boxes.get(element).copied().flatten();
                let padding = rod_box.map_or(flex.info.radius, |rod| {
                    flex.info.radius.max(rod.geometry.half_size.xy().norm())
                });
                let (min, max) = element_bounds(&simplex[..stride], padding);
                if (use_leaf_obb || !model.midphase_enabled)
                    && !geom_flex_bounds_overlap(
                        compiled_bounds,
                        pose,
                        min,
                        max,
                        margin,
                        use_leaf_obb,
                    )
                {
                    continue;
                }
                let mut add = |contact| contacts.push((element, contact));
                if let Some(terrain) = terrain {
                    heightfield_element(
                        model,
                        terrain,
                        &pose,
                        &simplex[..stride],
                        flex.info.radius,
                        margin,
                        add,
                    );
                    continue;
                }
                let Some((support, geom_bounds)) = convex_geom else {
                    continue;
                };
                if (0..3).any(|axis| {
                    geom_bounds.maxs[axis] + margin < min[axis]
                        || geom_bounds.mins[axis] - margin > max[axis]
                }) {
                    continue;
                }
                if let Some(cuboid) = rod_box
                    && matches!(geom.shape, Shape::Sphere | Shape::Capsule | Shape::Box)
                {
                    collide_rod_box(geom.shape, &pose, geom.size, &cuboid.geometry, margin, add);
                    continue;
                }
                if model.nativeccd_enabled && geom.shape == Shape::Cylinder && dimension == 1 {
                    if let Some(contact) = crate::collision::native_ccd::geom_element_contact(
                        model,
                        geom,
                        pose,
                        &simplex[..stride],
                        flex.info.radius,
                        margin,
                    ) {
                        add(contact);
                    }
                    continue;
                }
                let radii = [geom.size.x, flex.info.radius];
                let endpoints = [center - axis, center + axis];
                match (geom.shape, dimension) {
                    (Shape::Box, 1) => box_segment(
                        [simplex[0], simplex[1]],
                        flex.info.radius,
                        &pose,
                        geom.size,
                        margin,
                        add,
                    ),
                    (Shape::Box, 2) => box_triangle(
                        &pose,
                        geom.size,
                        [simplex[0], simplex[1], simplex[2]],
                        radii[1],
                        margin,
                        add,
                    ),
                    (Shape::Capsule, 1) => capsule::capsule_capsule(
                        endpoints,
                        [simplex[1], simplex[0]],
                        radii,
                        margin,
                        add,
                    ),
                    (Shape::Capsule, 2) => capsule::capsule_triangle(
                        endpoints,
                        [simplex[0], simplex[1], simplex[2]],
                        radii,
                        margin,
                        add,
                    ),
                    (Shape::Sphere | Shape::Capsule, 3) => {
                        let axis = if geom.shape == Shape::Sphere {
                            [center; 2]
                        } else {
                            endpoints
                        };
                        let fallback = || {
                            if model.nativeccd_enabled {
                                convex::rounded_element_contact([&axis, &simplex], radii, margin)
                            } else {
                                legacy_ccd::geom_element_contact(
                                    model,
                                    geom,
                                    &pose,
                                    &simplex,
                                    element_center(&simplex),
                                    radii[1],
                                    margin,
                                )
                            }
                        };
                        if let Some(contact) =
                            tetrahedron::capsule_tetrahedron(axis, simplex, radii, margin, fallback)
                        {
                            add(contact);
                        }
                    }
                    (Shape::Sphere, 1 | 2) => {
                        let fallback_normal = if dimension == 1 {
                            let capsule_axis = (simplex[0] - simplex[1])
                                .try_normalize(1e-15)
                                .unwrap_or_else(Vec3::x);
                            (pose.rotation * Vec3::z())
                                .cross(&capsule_axis)
                                .try_normalize(1e-15)
                                .unwrap_or_else(Vec3::x)
                        } else {
                            Vec3::x()
                        };
                        if let Some(contact) = sphere_simplex(
                            center,
                            radii[0],
                            &simplex[..stride],
                            radii[1],
                            margin,
                            fallback_normal,
                        ) {
                            add(contact);
                        }
                    }
                    _ if !model.nativeccd_enabled => {
                        let vertices = &simplex[..stride];
                        if let Some(contact) = legacy_ccd::geom_element_contact(
                            model,
                            geom,
                            &pose,
                            vertices,
                            element_center(vertices),
                            radii[1],
                            margin,
                        ) {
                            add(contact);
                        }
                    }
                    _ => {
                        if let Some(mut contact) = convex::geom_element_contact(
                            support,
                            collider_pose,
                            &simplex[..stride],
                            flex.info.radius,
                            margin,
                        ) {
                            if dimension == 2 {
                                convex::refine_surface_normal(
                                    &mut contact,
                                    &pose,
                                    geom.shape,
                                    geom.size,
                                );
                            }
                            add(contact);
                        }
                    }
                }
            }
            if contacts.len() > MAX_CONTACTS_PER_PAIR && contact_reducible(flex) {
                reduce_contacts(&mut contacts);
            }
            for &(element, contact) in &contacts {
                let vertices = &flex.elements[element * stride..(element + 1) * stride];
                let simplex =
                    simplex_vertices(&self.flex_positions[flex.info.vertices.clone()], vertices);
                // Contact Jacobians use the barycentric weights at the
                // contact midpoint, independently of the closest point
                // used for detection and surface normal construction.
                let weights = simplex_weights(contact.point, &simplex[..stride]);
                let side = flex_body_weights(flex, vertices, &weights);
                let (linear, angular) = self.geom_surface_velocity(model, id, contact.point);
                self.add_contact_input::<DETECT_ONLY>(
                    model,
                    ContactInput {
                        custom_excluded: None,
                        contact,
                        speculative: false,
                        sides: [&[(geom.body, 1.)], &side],
                        objects: [
                            ContactObject::Geom(id),
                            ContactObject::FlexElement(flex, element),
                        ],
                        parameters,
                        tangent_hint: None,
                        surface_velocity: (-linear, -angular),
                        friction_reference: [0.; 2],
                        self_collision: false,
                        passive_flex,
                        rods: [
                            None,
                            flex.elasticity.rod_chain.as_ref().map(|_| RodContact {
                                flex,
                                element,
                                vertex: None,
                            }),
                        ],
                    },
                );
            }
        }
    }
}

pub(in crate::dynamics) fn flex_body_weights(
    flex: &crate::mjb::EdgeFlex,
    vertices: &[usize],
    weights: &[f64],
) -> Vec<(usize, f64)> {
    if let Some(grid) = &flex.grid {
        // Interpolate the contact in the reference lattice. For quadratic
        // elements, interpolating the vertex stencils themselves would instead
        // make each contact simplex piecewise linear.
        let reference = vertices
            .iter()
            .zip(weights)
            .map(|(&vertex, &weight)| weight * grid.coordinates[vertex])
            .sum();
        grid.contact_weights(reference)
    } else {
        vertices
            .iter()
            .zip(weights)
            .map(|(&vertex, &weight)| (flex.vertices[vertex].0, weight))
            .collect()
    }
}

fn body_flex_tree_elements(
    body: &crate::mjcf::BodyBvh,
    frame: Pose,
    flex: &crate::mjb::EdgeFlex,
    positions: &[Vec3],
    geom: usize,
    margin: f64,
) -> Vec<usize> {
    use crate::mjb::FlexBvhNode::{Branch, Element};
    let nodes = &flex.collision_bvh;
    let stride = flex.info.dimension as usize + 1;
    let radius = flex.rod_box_size().map_or(flex.info.radius, |[a, b]| {
        a.hypot(b).max(flex.info.radius)
    });
    let mut bounds = vec![(Vec3::zeros(), Vec3::zeros()); nodes.len()];
    for (index, &node) in nodes.iter().enumerate().rev() {
        bounds[index] = match node {
            Element(element) => {
                let start = stride * element;
                let vertices = simplex_vertices(positions, &flex.elements[start..start + stride]);
                element_bounds(&vertices[..stride], radius)
            }
            Branch([left, right]) => (
                bounds[left].0.inf(&bounds[right].0),
                bounds[left].1.sup(&bounds[right].1),
            ),
        };
    }
    let mut elements = Vec::new();
    let mut pending = vec![[0, 0]];
    while let Some([rigid, soft]) = pending.pop() {
        let node = body.nodes[rigid];
        if node.geom.is_some_and(|leaf| leaf != geom) {
            continue;
        }
        if let (Some(_), Element(element)) = (node.geom, nodes[soft]) {
            elements.push(element);
            continue;
        }
        let (min, max) = bounds[soft];
        if !geom_flex_bounds_overlap((node.bounds, f64::INFINITY), frame, min, max, margin, true) {
            continue;
        }
        let area = |[x, y, z]: [f64; 3]| x * y + y * z + z * x;
        match nodes[soft] {
            Branch(children)
                if node.geom.is_some()
                    || area(node.bounds[3..].try_into().unwrap()) <= area(((max - min) * 0.5).into()) =>
            {
                pending.extend(children.map(|child| [rigid, child]));
            }
            _ => pending.extend(node.children.into_iter().flatten().map(|child| [child, soft])),
        }
    }
    elements.sort_unstable();
    elements
}

fn element_bounds(vertices: &[Vec3], padding: f64) -> (Vec3, Vec3) {
    let first = vertices[0];
    let (min, max) = vertices.iter().fold((first, first), |(min, max), point| {
        (min.inf(point), max.sup(point))
    });
    let padding = Vec3::repeat(padding);
    (min - padding, max + padding)
}

fn element_center(vertices: &[Vec3]) -> Vec3 {
    let (min, max) = element_bounds(vertices, 0.);
    (min + max) * 0.5
}

fn heightfield_element(
    model: &Model,
    terrain: &HeightField,
    pose: &Pose,
    vertices: &[Vec3],
    radius: f64,
    margin: f64,
    add: impl FnMut(Contact),
) {
    let mut local = [Vec3::zeros(); 4];
    for (point, vertex) in local.iter_mut().zip(vertices) {
        *point = pose.inverse_transform_point(&(*vertex).into()).coords;
    }
    let local = &local[..vertices.len()];
    let (min, max) = element_bounds(local, radius + margin);
    let world_center = element_center(vertices);
    let center = pose.inverse_transform_point(&world_center.into()).coords;
    collide_prisms(
        terrain,
        pose,
        min,
        max,
        |prism| {
            if model.nativeccd_enabled {
                crate::collision::native_ccd::prism_element_contact(
                    model, prism, local, center, radius, margin,
                )
            } else {
                legacy_ccd::prism_contact(model, prism, center, margin, |direction| {
                    legacy_ccd::rounded_element_support(local, radius + 0.5 * margin, direction)
                })
            }
        },
        add,
    );
}

const TETRAHEDRON_FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];

pub(in crate::dynamics) fn simplex_vertices(positions: &[Vec3], indices: &[usize]) -> [Vec3; 4] {
    let mut simplex = [Vec3::zeros(); 4];
    for (point, &index) in simplex.iter_mut().zip(indices) {
        *point = positions[index];
    }
    simplex
}

fn box_triangle(
    pose: &Pose,
    size: Vec3,
    vertices: [Vec3; 3],
    radius: f64,
    margin: f64,
    mut add: impl FnMut(Contact),
) {
    for vertex in vertices {
        let local = pose.inverse_transform_point(&vertex.into()).coords;
        let distances = local.abs() - size;
        if distances.max() > radius + margin {
            continue;
        }
        let mut axis = 0;
        for i in 1..3 {
            if distances[i] > distances[axis] {
                axis = i;
            }
        }
        let mut direction = Vec3::zeros();
        direction[axis] = if local[axis] > 0. { 1. } else { -1. };
        let normal = pose.rotation * direction;
        let distance = distances[axis] - radius;
        add(Contact {
            normal,
            point: vertex - (radius + 0.5 * distance) * normal,
            distance,
        });
    }
    for corner in 0..8 {
        let local = Vec3::from_fn(|axis, _| {
            if corner & (1 << axis) != 0 {
                size[axis]
            } else {
                -size[axis]
            }
        });
        let point = pose.transform_point(&local.into()).coords;
        if let Some(contact) = sphere_simplex(point, 0., &vertices, radius, margin, Vec3::x()) {
            add(contact);
        }
    }
}

fn sphere_simplex(
    center: Vec3,
    sphere_radius: f64,
    vertices: &[Vec3],
    flex_radius: f64,
    margin: f64,
    fallback_normal: Vec3,
) -> Option<Contact> {
    let closest: Vec3 = vertices
        .iter()
        .zip(simplex_weights(center, vertices))
        .map(|(point, weight)| weight * point)
        .sum();
    let vector = closest - center;
    let distance_to_simplex =
        (vector.x * vector.x + vector.y * vector.y + vector.z * vector.z).sqrt();
    let normal = if distance_to_simplex < 1e-15 {
        fallback_normal.try_normalize(1e-15).unwrap_or_else(Vec3::x)
    } else {
        // MuJoCo's mju_normalize3 computes one reciprocal and multiplies all
        // components, rather than dividing each component independently.
        vector * (1. / distance_to_simplex)
    };
    let distance = distance_to_simplex - sphere_radius - flex_radius;
    if distance > margin {
        return None;
    }
    Some(Contact {
        normal,
        point: center + (sphere_radius + 0.5 * distance) * normal,
        distance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "native-bindings")]
    #[test]
    fn rigid_flex_midphase_uses_compiled_leaf_elements() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        for (flag, expected_after_edit) in [("", 0), (r#"midphase="disable""#, 1)] {
            let xml = format!(
                r#"<mujoco>
                <option><flag {flag}/></option>
                <worldbody>
                    <geom size=".1" pos="0 0 .06"/>
                    <flexcomp name="line" type="direct" dim="1" radius=".02" mass=".1"
                        point="-.2 0 0 .2 0 0 1.2 0 0" element="0 1 1 2">
                        <contact selfcollide="none"/>
                    </flexcomp>
                </worldbody>
                </mujoco>"#
            );
            let assets = crate::Assets::new();
            let mut bytes = NativeModel::from_xml(&xml, &assets).unwrap().to_hermetic_mjb().unwrap();
            let image = crate::mjb_bundle::File::read(&bytes).unwrap();
            let root = image.int("flex_bvhadr", 0).unwrap() as usize;
            let count = image.int("flex_bvhnum", 0).unwrap() as usize;
            let leaf = (root..root + count)
                .find(|&i| image.int("bvh_nodeid", i).unwrap() == 0)
                .unwrap();
            let offset = image.arrays["bvh_nodeid"].as_ptr() as usize - bytes.as_ptr() as usize + 4 * leaf;
            for expected in [1, expected_after_edit] {
                let native = NativeModel::from_bytes("flex.mjb", &bytes, &assets).unwrap();
                let rust = crate::Model::from_bytes("flex.mjb", &bytes, &assets).unwrap();
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                native.forward().unwrap();
                rust.forward().unwrap();
                assert_eq!(native.ncon(), expected, "native, {flag}");
                assert_eq!(rust.ncon(), expected, "Rust, {flag}");
                bytes[offset..offset + 4].copy_from_slice(&1_i32.to_le_bytes());
            }
        }
    }

    #[cfg(feature = "native-bindings")]
    #[test]
    fn heightfield_flex_contacts_respect_ccd_iteration_limit() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (iterations, expected) in [(0, 0), (50, 2)] {
            let xml = format!(
                r#"<mujoco>
                <option ccd_iterations="{iterations}"/>
                <asset><hfield name="ground" size="1 1 1 .1" nrow="2" ncol="2" elevation="0 0 0 0"/></asset>
                <worldbody>
                    <geom type="hfield" hfield="ground"/>
                    <body name="a" pos="-.2 0 .01"><joint type="slide"/>
                        <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
                    <body name="b" pos=".2 0 .01"><joint type="slide"/>
                        <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
                </worldbody>
                <deformable><flex name="line" dim="1" body="a b" element="0 1" radius=".02"/></deformable>
                </mujoco>"#
            );
            let assets = crate::Assets::new();
            let native = crate::backends::native::Model::from_xml(&xml, &assets).unwrap();
            let rust = crate::Model::from_xml(&xml, &assets).unwrap();
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.forward().unwrap();
            rust.forward().unwrap();
            assert_eq!(native.ncon(), expected, "native, iterations={iterations}");
            assert_eq!(rust.ncon(), expected, "Rust, iterations={iterations}");
        }
    }

    #[cfg(feature = "native-bindings")]
    #[test]
    fn imported_body_tree_and_geom_bounds_filter_flex_midphase_leaves() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let xml = r#"<mujoco><worldbody>
            <geom size=".1" pos="0 0 .06"/>
            <geom size=".1" pos="0 0 -.14"/>
            <body name="a" pos="-.2 0 0"><joint type="slide"/>
                <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
            <body name="b" pos=".2 0 0"><joint type="slide"/>
                <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
            </worldbody><deformable>
            <flex name="line" dim="1" body="a b" element="0 1" radius=".02"/>
            </deformable></mujoco>"#;
        let assets = crate::Assets::new();
        let native = NativeModel::from_xml(xml, &assets).unwrap();
        let original = native.to_hermetic_mjb().unwrap();
        let image = crate::mjb_bundle::File::read(&original).unwrap();
        let aabb_offset = image.arrays["geom_aabb"].as_ptr() as usize - original.as_ptr() as usize + 16;
        let root = image.int("body_bvhadr", 0).unwrap() as usize;
        let root_offset = image.arrays["bvh_aabb"].as_ptr() as usize - original.as_ptr() as usize + 48 * root;
        let count = image.int("body_bvhnum", 0).unwrap() as usize;
        let leaf = (root..root + count).find(|&index| image.int("bvh_nodeid", index).unwrap() == 0).unwrap();
        let leaf_offset = image.arrays["bvh_nodeid"].as_ptr() as usize - original.as_ptr() as usize + 4 * leaf;
        let mut changed_aabb = original.clone();
        changed_aabb[aabb_offset..aabb_offset + 8].copy_from_slice(&0.5_f64.to_le_bytes());
        let mut changed_leaf = original.clone();
        changed_leaf[leaf_offset..leaf_offset + 4].copy_from_slice(&1_i32.to_le_bytes());
        let mut changed_root = original.clone();
        changed_root[root_offset..root_offset + 8].copy_from_slice(&10_f64.to_le_bytes());
        for (bytes, expected) in [(original, 1), (changed_aabb, 0), (changed_leaf, 0), (changed_root, 0)] {
            let native = NativeModel::from_bytes("bounds.mjb", &bytes, &assets).unwrap();
            let rust = crate::Model::from_bytes("bounds.mjb", &bytes, &assets).unwrap();
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.forward().unwrap();
            rust.forward().unwrap();
            assert_eq!(native.ncon(), expected);
            assert_eq!(rust.ncon(), expected);
        }
    }

    #[test]
    fn coincident_sphere_and_line_use_upstream_capsule_axis_fallback() {
        let vertices = [Vec3::new(-0.5, 0., 0.), Vec3::new(0.5, 0., 0.)];
        let capsule_axis = vertices[0] - vertices[1];
        let fallback = Vec3::z().cross(&capsule_axis).try_normalize(1e-15).unwrap();
        let contact = sphere_simplex(Vec3::zeros(), 0.01, &vertices, 0.005, 0., fallback)
            .expect("the rounded sphere and line overlap");

        assert_eq!(contact.normal, -Vec3::y());
        assert!((contact.point - Vec3::new(0., -0.0025, 0.)).norm() < 1e-15);
        assert!((contact.distance + 0.015).abs() < 1e-15);
    }
}

pub(in crate::dynamics) fn simplex_weights(point: Vec3, vertices: &[Vec3]) -> [f64; 4] {
    match vertices {
        [_] => [1., 0., 0., 0.],
        [a, b] => {
            let segment = b - a;
            let length = segment.norm_squared();
            let t = if length > 1e-15 {
                (segment.dot(&(point - a)) / length).clamp(0., 1.)
            } else {
                0.
            };
            [1. - t, t, 0., 0.]
        }
        [a, b, c] => {
            let (_, [a, b, c]) = project_triangle(point, [*a, *b, *c]);
            [a, b, c, 0.]
        }
        [a, b, c, d] => {
            if let Some(weights) = tetrahedron_weights(point, [*a, *b, *c, *d])
                && weights.iter().all(|&weight| weight >= 0.)
            {
                return weights;
            }
            let mut best = [0.25; 4];
            let mut distance = f64::INFINITY;
            for face in TETRAHEDRON_FACES {
                let (projection, weights) = project_triangle(point, face.map(|i| vertices[i]));
                let squared = (projection - point).norm_squared();
                if squared < distance {
                    distance = squared;
                    best.fill(0.);
                    for (index, weight) in face.into_iter().zip(weights) {
                        best[index] = weight;
                    }
                }
            }
            best
        }
        _ => unreachable!("contact elements are segments, triangles or tetrahedra"),
    }
}

pub(in crate::dynamics) fn project_triangle(point: Vec3, [a, b, c]: [Vec3; 3]) -> (Vec3, [f64; 3]) {
    let ab = b - a;
    let ac = c - a;
    let from_a = point - a;
    let from_b = point - b;
    let from_c = point - c;
    let d1 = ab.dot(&from_a);
    let d2 = ac.dot(&from_a);
    let d3 = ab.dot(&from_b);
    let d4 = ac.dot(&from_b);
    let d5 = ab.dot(&from_c);
    let d6 = ac.dot(&from_c);
    let va = d3 * d6 - d5 * d4;
    let vb = d5 * d2 - d1 * d6;
    let vc = d1 * d4 - d3 * d2;
    let weights = if d1 <= 0. && d2 <= 0. {
        [1., 0., 0.]
    } else if d3 >= 0. && d4 <= d3 {
        [0., 1., 0.]
    } else if d6 >= 0. && d5 <= d6 {
        [0., 0., 1.]
    } else if vc <= 0. && d1 >= 0. && d3 <= 0. {
        let t = d1 / (d1 - d3);
        [1. - t, t, 0.]
    } else if vb <= 0. && d2 >= 0. && d6 <= 0. {
        let t = d2 / (d2 - d6);
        [1. - t, 0., t]
    } else if va <= 0. && d4 >= d3 && d5 >= d6 {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        [0., 1. - t, t]
    } else {
        let inverse = (va + vb + vc).recip();
        let t = vb * inverse;
        let u = vc * inverse;
        [1. - t - u, t, u]
    };
    let [s, t, u] = if weights.iter().all(|weight| weight.is_finite()) {
        weights
    } else {
        [1. / 3.; 3]
    };
    (s * a + t * b + u * c, [s, t, u])
}

fn tetrahedron_weights(point: Vec3, [a, b, c, d]: [Vec3; 4]) -> Option<[f64; 4]> {
    let [u, v, w] = [b - a, c - a, d - a];
    let relative = point - a;
    let determinant = u.dot(&v.cross(&w));
    if determinant.abs() <= 1e-15 {
        return None;
    }
    let b = relative.dot(&v.cross(&w)) / determinant;
    let c = u.dot(&relative.cross(&w)) / determinant;
    let d = u.dot(&v.cross(&relative)) / determinant;
    Some([1. - b - c - d, b, c, d])
}
