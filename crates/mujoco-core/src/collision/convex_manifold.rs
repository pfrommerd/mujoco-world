use super::{Contact, Pose, Shape, Vec3, convex_contact};
use crate::mjcf::{MeshPolygon, Model};

const FACE_ALIGNMENT: f64 = 0.999999;
const MULTICCD_FACE_ALIGNMENT: f64 = 0.996;
const EDGE_ALIGNMENT: f64 = 0.0888;

pub(crate) fn collide(
    model: &Model,
    mut geoms: [usize; 2],
    mut poses: [&Pose; 2],
    margin: f64,
    mut add: impl FnMut(Contact),
) -> bool {
    #[cfg(test)]
    let original_order = (geoms, poses);
    let shapes = geoms.map(|id| model.geoms[id].shape);
    #[cfg(test)]
    if std::env::var_os("MUJOCO_PARITY_TRACE_SUPPORT_FACE").is_some()
        && matches!(
            shapes,
            [Shape::Box, Shape::Mesh(_)] | [Shape::Mesh(_), Shape::Box]
        )
    {
        println!("PARITY_DETAIL_SUPPORT_FACE_ENTER\tgeoms={geoms:?}\tshapes={shapes:?}");
    }
    // Dedicated primitive colliders already handle these contact manifolds.
    if matches!(
        shapes,
        [Shape::Capsule, Shape::Capsule | Shape::Box] | [Shape::Box, Shape::Capsule | Shape::Box]
    ) {
        return false;
    }
    let geom_order = |shape| match shape {
        Shape::Capsule => Some(0),
        Shape::Cylinder => Some(1),
        Shape::Box => Some(2),
        Shape::Mesh(_) => Some(3),
        _ => None,
    };
    let [Some(a), Some(b)] = shapes.map(geom_order) else {
        return false;
    };
    let reverse = a > b;
    if reverse {
        geoms.swap(0, 1);
        poses.swap(0, 1);
    }
    let [a, b] = geoms.map(|id| &model.geoms[id]);
    let [p, q] = poses;
    let sign = if reverse { -1. } else { 1. };
    #[cfg(test)]
    if std::env::var_os("MUJOCO_PARITY_TRACE_CAPSULE_MESH").is_some()
        && std::env::var("MUJOCO_PARITY_TRACE_MESH_PAIR")
            .is_ok_and(|pair| pair == format!("{},{}", original_order.0[0], original_order.0[1]))
        && matches!(
            shapes,
            [Shape::Capsule, Shape::Mesh(_)] | [Shape::Mesh(_), Shape::Capsule]
        )
    {
        let (original_geoms, original_poses) = original_order;
        let original = super::native_ccd::compact_witness(
            model,
            original_geoms,
            [*original_poses[0], *original_poses[1]],
            margin,
        );
        let id_order = [original_geoms[1], original_geoms[0]];
        let id_order_witness = super::native_ccd::compact_witness(
            model,
            id_order,
            [*original_poses[1], *original_poses[0]],
            margin,
        );
        println!(
            "PARITY_DETAIL_CAPSULE_MESH_ORDER\toriginal={original_geoms:?}/{:?}\tcurrent={geoms:?}/{poses:?}\toriginal_witness={:?}\tid_order_witness={:?}",
            original_poses,
            original.map(|w| (
                w.contact.point,
                w.contact.normal,
                w.contact.distance,
                w.point_on_first
            )),
            id_order_witness.map(|w| (
                w.contact.point,
                w.contact.normal,
                w.contact.distance,
                w.point_on_first
            ))
        );
    }
    #[cfg(test)]
    let trace_mesh_pair = {
        use std::sync::atomic::{AtomicBool, Ordering};
        static REPORTED: AtomicBool = AtomicBool::new(false);
        let selected = std::env::var("MUJOCO_PARITY_TRACE_MESH_PAIR")
            .is_ok_and(|pair| pair == format!("{},{}", geoms[0], geoms[1]));
        selected
            && (std::env::var_os("MUJOCO_PARITY_TRACE_MESH_PAIR_REPEAT").is_some()
                || std::env::var_os("MUJOCO_PARITY_TRACE_MESH_PAIR_ALL").is_some()
                || !REPORTED.swap(true, Ordering::Relaxed))
    };
    if let (Shape::Capsule, Shape::Mesh(mesh)) = (a.shape, b.shape) {
        capsule_mesh(model, geoms, mesh, poses, margin, sign, &mut add);
        return true;
    }
    let native_ccd_witness = matches!(
        (a.shape, b.shape),
        (Shape::Capsule, Shape::Cylinder) | (Shape::Cylinder, Shape::Capsule)
    ) || matches!(a.shape, Shape::Cylinder | Shape::Box | Shape::Mesh(_))
        && matches!(b.shape, Shape::Cylinder | Shape::Box | Shape::Mesh(_));
    let native_witness = native_ccd_witness
        .then(|| super::native_ccd::compact_witness(model, geoms, [*p, *q], margin))
        .flatten();
    #[cfg(test)]
    if std::env::var_os("MUJOCO_PARITY_TRACE_SUPPORT_FACE").is_some()
        && matches!(
            shapes,
            [Shape::Box, Shape::Mesh(_)] | [Shape::Mesh(_), Shape::Box]
        )
    {
        println!(
            "PARITY_DETAIL_SUPPORT_FACE_WITNESS\tgeoms={geoms:?}\torder={:?}\twitness={:?}",
            [a.shape, b.shape],
            native_witness.as_ref().map(|witness| (
                witness.first_support,
                witness.second_support,
                witness.contact.distance,
                witness.contact.normal
            ))
        );
    }
    let support_vertices = native_witness
        .as_ref()
        .map(|witness| [witness.first_support, witness.second_support]);
    let mesh_support = native_witness.as_ref().and_then(|witness| {
        matches!((a.shape, b.shape), (Shape::Mesh(_), Shape::Mesh(_)))
            .then_some([witness.first_support, witness.second_support])
    });
    let witness = native_witness
        .map(|witness| {
            let point1 = witness.point_on_first;
            let point2 = witness.point_on_second;
            (
                point1,
                point2,
                witness.contact.normal,
                witness.contact.distance,
            )
        })
        .or_else(|| {
            convex_contact(a, b, p, q, margin)
                .filter(|contact| contact.dist < margin)
                .map(|contact| {
                    (
                        contact.point1.coords,
                        contact.point2.coords,
                        *contact.normal1,
                        contact.dist,
                    )
                })
        });
    let Some((point1, point2, normal, distance)) = witness else {
        return true;
    };
    let reference = face(model, geoms[0], p, normal, FACE_ALIGNMENT);
    let incident = face(model, geoms[1], q, -normal, FACE_ALIGNMENT);
    // A penetration direction can be oblique to one or both faces of a
    // polygonal pair. Recover opposing faces within MuJoCo's alignment tolerance.
    let mesh_features = if let (Shape::Mesh(left), Shape::Mesh(right)) = (a.shape, b.shape) {
        let features =
            recover_mesh_features(model, geoms, [left, right], poses, mesh_support, normal);
        #[cfg(test)]
        if trace_mesh_pair {
            let describe = |mesh: usize, pose: &Pose, face: &Face| {
                let rotation = super::geometry_query::rotation_matrix(pose);
                let polygon = model.mesh_frames[mesh]
                    .polygons
                    .iter()
                    .position(|candidate| {
                        candidate
                            .vertices
                            .iter()
                            .rev()
                            .map(|&v| {
                                mul_mat_vec(rotation, model.meshes[mesh].vertices[v])
                                    + pose.translation.vector
                            })
                            .eq(face.vertices.iter().copied())
                    });
                (polygon, face.normal, face.vertices.clone())
            };
            match &features {
                Some(MeshFeature::Faces(first, second)) => println!(
                    "PARITY_DETAIL_MESH_FEATURES\tgeoms={geoms:?}\tkind=faces\tfirst={:?}\tsecond={:?}",
                    describe(left, p, first),
                    describe(right, q, second)
                ),
                Some(MeshFeature::EdgeOnFirst { face, edge }) => println!(
                    "PARITY_DETAIL_MESH_FEATURES\tgeoms={geoms:?}\tkind=edge_first\tface={:?}\tedge={edge:?}",
                    describe(right, q, face)
                ),
                Some(MeshFeature::EdgeOnSecond { face, edge }) => println!(
                    "PARITY_DETAIL_MESH_FEATURES\tgeoms={geoms:?}\tkind=edge_second\tface={:?}\tedge={edge:?}",
                    describe(left, p, face)
                ),
                None => println!("PARITY_DETAIL_MESH_FEATURES\tgeoms={geoms:?}\tkind=none"),
            }
        }
        features
    } else {
        None
    };
    if let Some(MeshFeature::EdgeOnSecond { face, edge }) = &mesh_features {
        let contacts = clip_mesh_edge_contacts(face, *edge, margin, sign * face.normal);
        #[cfg(test)]
        if trace_mesh_pair {
            println!(
                "PARITY_DETAIL_MESH_EDGE_CONTACTS\tgeoms={geoms:?}\tcontacts={:?}",
                contacts
                    .iter()
                    .map(|contact| (contact.point, contact.normal, contact.distance))
                    .collect::<Vec<_>>()
            );
        }
        if !contacts.is_empty() {
            contacts.into_iter().for_each(&mut add);
            return true;
        }
    }
    if let Some(MeshFeature::EdgeOnFirst { face, edge }) = &mesh_features {
        let contacts = clip_mesh_edge_contacts(face, *edge, margin, -sign * face.normal);
        #[cfg(test)]
        if trace_mesh_pair {
            println!(
                "PARITY_DETAIL_MESH_EDGE_CONTACTS\tgeoms={geoms:?}\tcontacts={:?}",
                contacts
                    .iter()
                    .map(|contact| (contact.point, contact.normal, contact.distance))
                    .collect::<Vec<_>>()
            );
        }
        if !contacts.is_empty() {
            contacts.into_iter().for_each(&mut add);
            return true;
        }
    }
    let support_faces = support_vertices.and_then(|supports| {
        matches!((a.shape, b.shape), (Shape::Box, Shape::Mesh(_)))
            .then(|| support_triangle_faces(model, geoms, poses, supports, point1, point2))
            .flatten()
    });
    let (reference, incident) = if let Some((first, second)) = support_faces {
        (Some(first), Some(second))
    } else if let Some(MeshFeature::Faces(first, second)) = mesh_features {
        (Some(first), Some(second))
    } else if matches!(
        (a.shape, b.shape),
        (Shape::Box | Shape::Mesh(_), Shape::Mesh(_))
    ) && (reference.is_none() || incident.is_none())
        && let (Some(candidate1), Some(candidate2)) = (
            face(model, geoms[0], p, normal, MULTICCD_FACE_ALIGNMENT),
            face(model, geoms[1], q, -normal, MULTICCD_FACE_ALIGNMENT),
        )
        && candidate1.normal.dot(&candidate2.normal) < -MULTICCD_FACE_ALIGNMENT
    {
        (Some(candidate1), Some(candidate2))
    } else {
        (reference, incident)
    };
    let edge_pair = match (reference, incident) {
        (Some(reference), None) => Some((reference, geoms[1], q, sign, point2)),
        (None, Some(incident)) => Some((incident, geoms[0], p, -sign, point1)),
        (None, None) => match (a.shape, b.shape) {
            (Shape::Mesh(left), Shape::Mesh(right)) => witness_face(model, left, p, normal, point1)
                .map(|face| (face, geoms[1], q, sign, point2))
                .or_else(|| {
                    witness_face(model, right, q, -normal, point2)
                        .map(|face| (face, geoms[0], p, -sign, point1))
                }),
            _ => None,
        },
        (Some(reference), Some(incident)) => {
            #[cfg(test)]
            let incident_vertices_trace = trace_mesh_pair.then(|| incident.vertices.clone());
            let mut polygon = clip(&reference, incident.vertices);
            #[cfg(test)]
            if trace_mesh_pair {
                println!(
                    "PARITY_DETAIL_MESH_CLIP_INPUT\tgeoms={geoms:?}\treference_normal={:?}\treference_vertices={:?}\tincident_normal={:?}\tincident_vertices={:?}\tclipped={polygon:?}",
                    reference.normal, reference.vertices, incident.normal, incident_vertices_trace
                );
            }
            let origin = reference.vertices[0];
            polygon.retain(|vertex| reference.normal.dot(&(vertex - origin)) <= margin);
            if !polygon.is_empty() {
                let (corners, count) = manifold_corners(&polygon);
                #[cfg(test)]
                if trace_mesh_pair {
                    println!(
                        "PARITY_DETAIL_MESH_CORNERS\tgeoms={geoms:?}\tpolygon_len={}\tcorners={:?}",
                        polygon.len(),
                        &corners[..count]
                    );
                }
                let dir = incident.normal;
                for &corner in &corners[..count] {
                    let vertex = polygon[corner];
                    let relative = vertex - origin;
                    let offset = dot3(relative, reference.normal);
                    let on_reference = vertex + (-offset) * reference.normal;
                    let plane_delta = on_reference - vertex;
                    // Match witnessOnFace's operation order: its direction is
                    // the incident face normal, and it dots that direction
                    // directly instead of negating an equivalent axis dot.
                    let distance = dot3(plane_delta, dir);
                    // MuJoCo normalizes each clipped witness pair separately.
                    // Reconstruct x2 with the same add-scaled operation before
                    // subtracting; normalizing `axis` directly loses the
                    // contact-specific rounding present in mjc_penetration.
                    let on_incident = on_reference + (-distance) * dir;
                    let normal = normalize_witness(on_reference - on_incident);
                    #[cfg(test)]
                    if trace_mesh_pair {
                        println!(
                            "PARITY_DETAIL_MESH_CLIP_CONTACT\tgeoms={geoms:?}\tvertex={vertex:?}\ton_reference={on_reference:?}\ton_incident={on_incident:?}\tdistance={distance:.17e}\tnormal={normal:?}\tpoint={:?}",
                            0.5 * (on_reference + on_incident)
                        );
                    }
                    add(Contact {
                        // mjc_penetration computes (x1 + x2) * 0.5 after
                        // constructing both witnesses. Keep that operation
                        // order here: algebraically equivalent midpoint
                        // formulas can shift the contact depth by an ulp.
                        point: 0.5 * (on_reference + on_incident),
                        normal: normal * sign,
                        distance,
                    });
                }
                return true;
            }
            None
        }
    };
    if let Some((face, other, pose, orientation, witness)) = edge_pair
        && let Some(edge) = supporting_edge(model, other, pose, -face.normal, witness)
        && let Some([start, end]) = clip_edge(&face, edge)
    {
        let mut found = false;
        for vertex in [start, end] {
            let distance = face.normal.dot(&(vertex - face.vertices[0]));
            if distance <= margin {
                add(Contact {
                    point: vertex - 0.5 * distance * face.normal,
                    normal: orientation * face.normal,
                    distance,
                });
                found = true;
            }
        }
        if found {
            return true;
        }
    }
    add(Contact {
        point: (point1 + point2) * 0.5,
        normal: normal * sign,
        distance,
    });
    true
}

#[cfg(test)]
mod polygon_clip_tests {
    use super::{Face, aligned_support_faces, clip_mesh_edge_contacts, mesh_simplex_feature};
    use nalgebra::Vector3;

    #[test]
    fn support_faces_use_upstream_face_tolerance() {
        let reference = [(0, Vector3::x())];
        let direction = -Vector3::x();
        let within_tolerance = [(
            1,
            Vector3::new(-0.997, 0.0, (1.0_f64 - 0.997_f64.powi(2)).sqrt()),
        )];
        let outside_tolerance = [(
            2,
            Vector3::new(-0.995, 0.0, (1.0_f64 - 0.995_f64.powi(2)).sqrt()),
        )];

        assert_eq!(
            aligned_support_faces(&reference, &within_tolerance, direction),
            Some((0, 0))
        );
        assert_eq!(
            aligned_support_faces(&reference, &outside_tolerance, direction),
            None
        );
    }

    #[test]
    fn clipped_edge_contacts_follow_support_edge_order() {
        let face = Face {
            normal: Vector3::z(),
            vertices: vec![
                Vector3::new(-1., -1., 0.),
                Vector3::new(-1., 1., 0.),
                Vector3::new(1., 1., 0.),
                Vector3::new(1., -1., 0.),
            ],
        };
        let contacts = clip_mesh_edge_contacts(
            &face,
            [Vector3::new(-2., 0., -0.1), Vector3::new(2., 0., -0.1)],
            0.,
            Vector3::z(),
        );
        assert_eq!(contacts.len(), 2);
        assert!((contacts[0].point.x + 1.).abs() < 1e-12);
        assert!((contacts[1].point.x - 1.).abs() < 1e-12);
        assert!((contacts[0].distance + 0.1).abs() < 1e-12);
        assert!((contacts[1].distance + 0.1).abs() < 1e-12);

        let reversed = clip_mesh_edge_contacts(
            &face,
            [Vector3::new(2., 0., -0.1), Vector3::new(-2., 0., -0.1)],
            0.,
            Vector3::z(),
        );
        assert_eq!(reversed.len(), 2);
        assert!((reversed[0].point.x - 1.).abs() < 1e-12);
        assert!((reversed[1].point.x + 1.).abs() < 1e-12);
    }

    #[test]
    fn support_simplex_dimension_matches_mujoco_vertex_reordering() {
        assert_eq!(
            mesh_simplex_feature([Some(36), Some(36), Some(12)]),
            (2, [Some(36), Some(12), Some(12)])
        );
        assert_eq!(
            mesh_simplex_feature([Some(12), Some(13), Some(12)]),
            (2, [Some(12), Some(13), Some(12)])
        );
        assert_eq!(
            mesh_simplex_feature([Some(12), Some(12), Some(12)]),
            (1, [Some(12), Some(12), Some(12)])
        );
        assert_eq!(
            mesh_simplex_feature([Some(12), Some(13), Some(14)]),
            (3, [Some(12), Some(13), Some(14)])
        );
    }
}

fn capsule_mesh(
    model: &Model,
    geoms: [usize; 2],
    mesh: usize,
    [capsule_pose, mesh_pose]: [&Pose; 2],
    margin: f64,
    sign: f64,
    add: &mut impl FnMut(Contact),
) {
    #[cfg(test)]
    let trace_capsule_mesh = std::env::var_os("MUJOCO_PARITY_TRACE_CAPSULE_MESH").is_some()
        && std::env::var("MUJOCO_PARITY_TRACE_MESH_PAIR")
            .is_ok_and(|pair| pair == format!("{},{}", geoms[0], geoms[1]));
    let Some(witness) =
        super::native_ccd::compact_witness(model, geoms, [*capsule_pose, *mesh_pose], margin)
    else {
        return;
    };
    let mut contact = witness.contact;
    let mut support = Vec::with_capacity(3);
    for vertex in witness.second_support.into_iter().flatten() {
        if !support.contains(&vertex) {
            support.push(vertex);
        }
    }
    let direction = mesh_pose.rotation.inverse_transform_vector(&contact.normal);
    let axis = capsule_pose.rotation * Vec3::z();
    let local_axis = mesh_pose.rotation.inverse_transform_vector(&axis);
    // EPA identifies the mesh feature. Visit its adjacent polygons in compiled
    // order, limited to the one face or two edge neighbors used by MuJoCo.
    let count = match support.len() {
        1 => usize::MAX,
        2 => 2,
        3 => 1,
        _ => 0,
    };
    let polygon = model.mesh_frames[mesh]
        .polygons
        .iter()
        .filter(|poly| support.iter().all(|vertex| poly.vertices.contains(vertex)))
        .take(count)
        .find(|poly| {
            poly.normal.dot(&direction) < -1e-15 && poly.normal.dot(&local_axis).abs() < 0.0888
        });
    #[cfg(test)]
    if trace_capsule_mesh {
        let polygon_index = polygon.and_then(|selected| {
            model.mesh_frames[mesh]
                .polygons
                .iter()
                .position(|candidate| std::ptr::eq(candidate, selected))
        });
        println!(
            "PARITY_DETAIL_CAPSULE_MESH_FEATURE\tgeoms={geoms:?}\twitness={:?}\tcontact={:?}\tsupport={support:?}\tdirection={direction:?}\taxis={axis:?}\tpolygon={polygon_index:?}",
            witness.point_on_first,
            (
                witness.contact.point,
                witness.contact.normal,
                witness.contact.distance
            )
        );
    }
    if let Some(polygon) = polygon {
        let face = mesh_face(model, mesh, mesh_pose, polygon);
        let half_length = model.geoms[geoms[0]].size.y;
        let mut clipped_contacts = Vec::new();
        let clipped = {
            let mut collect = |contact| clipped_contacts.push(contact);
            add_clipped_capsule_edge(
                &face,
                capsule_pose,
                half_length,
                witness.point_on_first,
                margin,
                sign,
                &mut collect,
            )
        };
        if clipped {
            #[cfg(test)]
            if trace_capsule_mesh {
                println!(
                    "PARITY_DETAIL_CAPSULE_MESH\tgeoms={geoms:?}\twitness={:?}\tsupport={support:?}\tface={:?}\taxis={axis:?}\tcontacts={:?}",
                    witness.point_on_first,
                    face.vertices,
                    clipped_contacts
                        .iter()
                        .map(|contact| (contact.point, contact.normal, contact.distance))
                        .collect::<Vec<_>>()
                );
            }
            clipped_contacts.into_iter().for_each(add);
            return;
        }
    }
    contact.normal *= sign;
    add(contact);
}

fn add_clipped_capsule_edge(
    face: &Face,
    capsule_pose: &Pose,
    half_length: f64,
    witness: Vec3,
    margin: f64,
    sign: f64,
    add: &mut impl FnMut(Contact),
) -> bool {
    let axis = capsule_pose.rotation * Vec3::z();
    let projection = (witness - capsule_pose.translation.vector).dot(&axis);
    let mut edge = vec![
        witness + (-projection - half_length) * axis,
        witness + (-projection + half_length) * axis,
    ];
    let mut scratch = Vec::new();
    // Clip the segment as a closed polygon, matching the native traversal.
    // The endpoint order is observable in the contact sensor and solver.
    for (&a, &b) in face
        .vertices
        .iter()
        .zip(face.vertices.iter().cycle().skip(1))
    {
        let perpendicular = (b - a).cross(&((a + face.normal) - a));
        let inward = perpendicular.try_normalize(1e-15).unwrap_or_else(Vec3::x);
        for (&p, &q) in edge.iter().zip(edge.iter().cycle().skip(1)) {
            let head = (p - a).dot(&inward);
            let tail = (q - a).dot(&inward);
            let inside_head = head > -1e-15;
            let inside_tail = tail > -1e-15;
            if inside_head != inside_tail && head != tail {
                let fraction = head / (head - tail);
                if (0. ..=1.).contains(&fraction) {
                    scratch.push(p + fraction * (q - p));
                }
            }
            if inside_tail {
                scratch.push(q);
            }
        }
        std::mem::swap(&mut edge, &mut scratch);
        scratch.clear();
    }
    edge.retain(|p| (p - face.vertices[0]).dot(&face.normal) <= 0.5 * margin);
    if edge.len() > 2 {
        let mut pair = (0, 1);
        let mut longest = 0.;
        for (i, p) in edge.iter().enumerate() {
            for (j, q) in edge.iter().enumerate().skip(i + 1) {
                let distance = (p - q).norm_squared();
                if distance > longest {
                    longest = distance;
                    pair = (i, j);
                }
            }
        }
        edge[0] = edge[pair.0];
        edge[1] = edge[pair.1];
        edge.truncate(2);
    }
    for &vertex in &edge {
        let distance = face.normal.dot(&(vertex - face.vertices[0]));
        add(Contact {
            distance: distance + 0.5 * margin,
            point: vertex + (0.25 * margin - 0.5 * distance) * face.normal,
            normal: -face.normal * sign,
        });
    }
    !edge.is_empty()
}

pub(crate) fn manifold_corners(polygon: &[Vec3]) -> ([usize; 4], usize) {
    let count = polygon.len();
    let mut best = [0, 1, 2, 3];
    if count <= 4 {
        return (best, count);
    }
    let area = |a: usize, b: usize, c: usize, d: usize| {
        // Match engine_collision_gjk.c::area4 component-for-component. The
        // candidate quadrilaterals can have nearly tied areas, so using
        // nalgebra's vector cross/norm path can change the selected vertices.
        let ca = polygon[a] - polygon[c];
        let db = polygon[b] - polygon[d];
        let cross = [
            ca.y * db.z - ca.z * db.y,
            ca.z * db.x - ca.x * db.z,
            ca.x * db.y - ca.y * db.x,
        ];
        0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt()
    };
    let (mut a, mut b, mut c, mut d) = (0, 1, 2, 3);
    let mut best_area = area(a, b, c, d);
    for _ in 0..count {
        loop {
            let d_next = (d + 1) % count;
            let next_area = area(a, b, c, d_next);
            if next_area <= best_area {
                break;
            }
            d = d_next;
            best_area = next_area;
            best = [a, b, c, d];
            loop {
                let c_next = (c + 1) % count;
                let next_area = area(a, b, c_next, d);
                if next_area <= best_area {
                    break;
                }
                c = c_next;
                best_area = next_area;
                best = [a, b, c, d];
            }
            loop {
                let b_next = (b + 1) % count;
                let next_area = area(a, b_next, c, d);
                if next_area <= best_area {
                    break;
                }
                b = b_next;
                best_area = next_area;
                best = [a, b, c, d];
            }
        }
        // The C loop advances `a` in its for-loop header. Keep the index
        // repair below associated with the current `a`, before advancing it.
        if b == a {
            b = (b + 1) % count;
            if c == b {
                c = (c + 1) % count;
                if d == c {
                    d = (d + 1) % count;
                }
            }
        }
        a = (a + 1) % count;
    }
    (best, 4)
}

pub(crate) fn convex_sweep_points(
    model: &Model,
    ids: [usize; 2],
    poses: [Pose; 2],
    support: [[Option<usize>; 3]; 2],
    witnesses: [Vec3; 2],
    normal: Vec3,
    pad: f64,
) -> Vec<[Vec3; 2]> {
    let direction = witnesses[1] - witnesses[0] - pad * normal;
    let half_pad = 0.5 * pad;
    let inflation = half_pad * normal;
    let dimensions = support.map(support_dimension);
    let rotations = poses.map(|pose| super::geometry_query::rotation_matrix(&pose));
    let geoms = ids.map(|id| &model.geoms[id]);
    if dimensions.iter().any(Vec::is_empty)
        || geoms.iter().any(|geom| {
            matches!(geom.shape, Shape::Mesh(mesh) if model.mesh_frames[mesh].polygons.is_empty())
        })
    {
        return Vec::new();
    }
    let normals: [_; 2] = std::array::from_fn(|i| match geoms[i].shape {
        Shape::Mesh(mesh) => mesh_support_normals(model, mesh, &dimensions[i], rotations[i]),
        Shape::Box => box_support_normals(
            &dimensions[i],
            if i == 0 { -direction } else { direction },
            rotations[i],
        ),
        Shape::Cylinder if dimensions[i].len() == 1 => {
            let cap = dimensions[i][0];
            let sign = if cap == 0 { 1. } else { -1. };
            vec![(cap, sign * rotations[i].column(2).into_owned())]
        }
        _ => Vec::new(),
    });
    let face = |i: usize, index| match geoms[i].shape {
        Shape::Mesh(mesh) => mesh_support_face(model, mesh, &poses[i], index),
        Shape::Box => Some(box_support_face(geoms[i].size, &poses[i], index)),
        Shape::Cylinder => {
            let sign = if index == 0 { 1. } else { -1. };
            Some(Face {
                normal: sign * rotations[i].column(2).into_owned(),
                vertices: cylinder_cap(poses[i], geoms[i].size, sign),
            })
        }
        _ => None,
    };
    let (reference, incident, reverse, projection) =
        if let Some((i, j)) = aligned_support_faces(&normals[0], &normals[1], direction) {
            let (Some(first), Some(second)) = (face(0, normals[0][i].0), face(1, normals[1][j].0))
            else {
                return Vec::new();
            };
            (first, second.vertices, false, second.normal)
        } else {
            let count = dimensions.each_ref().map(Vec::len);
            let prefer_second = (count[1] < count[0] || normals[1].is_empty())
                && count[1] < 3
                && !normals[0].is_empty();
            let order = if prefer_second { [1, 0] } else { [0, 1] };
            let recovered = order.into_iter().find_map(|edge| {
                let reference = 1 - edge;
                let direction = if edge == 0 { direction } else { -direction };
                let geom = geoms[edge];
                if matches!(geom.shape, Shape::Capsule | Shape::Cylinder) && count[edge] < 3 {
                    return normals[reference].iter().find_map(|&(index, normal)| {
                        if normal.dot(&direction) <= 1e-15 {
                            return None;
                        }
                        let vertices = if geom.shape == Shape::Capsule {
                            let shifted =
                                witnesses[edge] + if edge == 0 { inflation } else { -inflation };
                            plane_capsule_vertices(poses[edge], geom.size.y, normal, shifted, 0.)
                        } else {
                            let axis = rotations[edge].column(2).into_owned();
                            if axis.dot(&normal).abs() >= EDGE_ALIGNMENT {
                                return None;
                            }
                            cylinder_side(poses[edge], geom.size, axis, normal)
                        };
                        if vertices.is_empty() {
                            return None;
                        }
                        Some((face(reference, index)?, vertices, reference == 1, -normal))
                    });
                }
                let start = *dimensions[edge].first()?;
                let endpoints = match dimensions[edge].as_slice() {
                    [_] => match geoms[edge].shape {
                        Shape::Box => vec![start ^ 1, start ^ 2, start ^ 4],
                        Shape::Mesh(mesh) => model.mesh_frames[mesh]
                            .polygons
                            .iter()
                            .filter_map(|polygon| {
                                let vertices = &polygon.vertices;
                                let i = vertices.iter().position(|&vertex| vertex == start)?;
                                Some(vertices[(i + vertices.len() - 1) % vertices.len()])
                            })
                            .collect(),
                        _ => return None,
                    },
                    [_, end] => vec![*end],
                    _ => return None,
                };
                let world = |vertex: usize| {
                    let local = match geoms[edge].shape {
                        Shape::Mesh(mesh) => model.meshes[mesh].vertices[vertex],
                        _ => Vec3::from_fn(|axis, _| {
                            let sign = if vertex & (1 << axis) == 0 { -1. } else { 1. };
                            geoms[edge].size[axis] * sign
                        }),
                    };
                    poses[edge].translation.vector + mul_mat_vec(rotations[edge], local)
                };
                let start = world(start);
                for &(index, normal) in &normals[reference] {
                    if normal.dot(&direction) <= 1e-15 {
                        continue;
                    }
                    for end in endpoints.iter().copied().map(world) {
                        let side = end - start;
                        if normal.dot(&side).abs() < EDGE_ALIGNMENT * side.norm() {
                            return Some((
                                face(reference, index)?,
                                vec![start, end],
                                reference == 1,
                                -normal,
                            ));
                        }
                    }
                }
                None
            });
            let Some(pair) = recovered else {
                return Vec::new();
            };
            pair
        };
    let edge = incident.len() == 2;
    let mut polygon = clip(&reference, incident);
    let origin = reference.vertices[0];
    let offset = |vertex: Vec3| reference.normal.dot(&(vertex - origin));
    let margin = geoms.map(|geom| {
        if geom.shape == Shape::Capsule {
            0.
        } else {
            half_pad
        }
    });
    polygon.retain(|vertex| offset(*vertex) <= margin[0] + margin[1]);
    if edge && polygon.len() > 2 {
        // Clipping a segment as a closed polygon can duplicate its endpoints.
        polygon.dedup_by(|a, b| (*a - *b).norm_squared() < 1e-30);
        if polygon.len() > 2 && (polygon[0] - polygon[polygon.len() - 1]).norm_squared() < 1e-30 {
            polygon.pop();
        }
    }
    let (corners, count) = manifold_corners(&polygon);
    corners
        .into_iter()
        .take(count)
        .map(|i| {
            let vertex = polygon[i];
            let first = vertex - offset(vertex) * reference.normal;
            let second = first - (first - vertex).dot(&projection) * projection;
            let points = if reverse {
                [second, first]
            } else {
                [first, second]
            };
            let contact_normal = if reverse { projection } else { -projection };
            [
                points[0] + margin[0] * contact_normal - inflation,
                points[1] - margin[1] * contact_normal + inflation,
            ]
        })
        .collect()
}

pub(crate) fn plane_capsule_vertices(
    pose: Pose,
    half_length: f64,
    normal: Vec3,
    witness: Vec3,
    pad: f64,
) -> Vec<Vec3> {
    let axis = pose.rotation * Vec3::z();
    let alignment = normal.dot(&axis);
    if alignment.abs() >= EDGE_ALIGNMENT {
        return Vec::new();
    }
    // Removing the temporary margin restores the normal offset on the
    // capsule side. Its component along the edge remains in both witnesses.
    let projection = (witness - pose.translation.vector).dot(&axis) - 0.5 * pad * alignment;
    vec![
        witness + axis * (-projection - half_length),
        witness + axis * (-projection + half_length),
    ]
}

pub(crate) fn plane_mesh_vertices(
    model: &Model,
    mesh: usize,
    pose: Pose,
    normal: Vec3,
) -> Vec<Vec3> {
    use super::geometry_query::{QueryShape, rotation_matrix};

    let polygons = &model.mesh_frames[mesh].polygons;
    let rotation = rotation_matrix(&pose);
    let query = QueryShape::new(model, Shape::Mesh(mesh), Vec3::zeros(), pose);
    let point = query.unit_support(&rotation, -normal);
    let Some(vertex) = query.support_vertex() else {
        return Vec::new();
    };
    let incident = mesh_support_normals(model, mesh, &[vertex], rotation);
    let face = incident
        .iter()
        .filter(|(_, face_normal)| face_normal.dot(&normal) < -EDGE_ALIGNMENT)
        .min_by(|(_, a), (_, b)| a.dot(&normal).total_cmp(&b.dot(&normal)));
    if let Some(&(index, _)) = face {
        return mesh_support_face(model, mesh, &pose, index)
            .map_or_else(Vec::new, |face| face.vertices);
    }
    for (index, _) in incident {
        let vertices = &polygons[index].vertices;
        let Some(anchor) = vertices.iter().position(|&id| id == vertex) else {
            continue;
        };
        let previous = vertices[(anchor + vertices.len() - 1) % vertices.len()];
        let endpoint =
            mul_mat_vec(rotation, model.meshes[mesh].vertices[previous]) + pose.translation.vector;
        if (endpoint - point)
            .try_normalize(1e-15)
            .is_some_and(|edge| edge.dot(&normal).abs() < EDGE_ALIGNMENT)
        {
            return vec![point, endpoint];
        }
    }
    Vec::new()
}

pub(crate) fn plane_cylinder_vertices(pose: Pose, size: Vec3, normal: Vec3) -> Vec<Vec3> {
    let axis = pose.rotation * Vec3::z();
    let alignment = normal.dot(&axis);
    if alignment.abs() < EDGE_ALIGNMENT {
        return cylinder_side(pose, size, axis, normal);
    }

    cylinder_cap(pose, size, -alignment.signum())
}

fn cylinder_side(pose: Pose, size: Vec3, axis: Vec3, normal: Vec3) -> Vec<Vec3> {
    let radial = (normal.dot(&axis) * axis - normal).normalize() * size.x;
    let center = pose.translation.vector + radial;
    vec![center - axis * size.y, center + axis * size.y]
}

fn cylinder_cap(pose: Pose, size: Vec3, sign: f64) -> Vec<Vec3> {
    // These coordinates follow MuJoCo's cylinder cap polygon. Rounding
    // changes which four vertices win the nearly tied area comparison.
    let cos = [
        1.0,
        0.923879532511287,
        0.707106781186548,
        0.382683432365090,
        0.0,
        -0.382683432365090,
        -0.707106781186547,
        -0.923879532511287,
        -1.0,
        -0.923879532511287,
        -0.707106781186548,
        -0.382683432365090,
        0.0,
        0.382683432365090,
        0.707106781186547,
        0.923879532511287,
    ];
    let sin = [
        0.0,
        0.382683432365090,
        0.707106781186547,
        0.923879532511287,
        1.0,
        0.923879532511287,
        0.707106781186548,
        0.382683432365090,
        0.0,
        -0.382683432365090,
        -0.707106781186547,
        -0.923879532511287,
        -1.0,
        -0.923879532511287,
        -0.707106781186548,
        -0.382683432365090,
    ];
    cos.into_iter()
        .zip(sin)
        .map(|(cos, sin)| {
            let local = Vec3::new(size.x * cos, -sign * size.x * sin, sign * size.y);
            pose.transform_point(&local.into()).coords
        })
        .collect()
}

struct Face {
    normal: Vec3,
    vertices: Vec<Vec3>,
}

// An edge-on-edge penetration witness can be oblique to both adjacent
// polygons. Only consider faces incident to the witness and facing the other
// geom before trying to clip its supporting edge.
fn witness_face(
    model: &Model,
    mesh: usize,
    pose: &Pose,
    direction: Vec3,
    witness: Vec3,
) -> Option<Face> {
    let local_direction = pose.rotation.inverse_transform_vector(&direction);
    let polygon = witness_polygons(model, mesh, pose, direction, witness).max_by(|a, b| {
        a.normal
            .dot(&local_direction)
            .total_cmp(&b.normal.dot(&local_direction))
    })?;
    Some(mesh_face(model, mesh, pose, polygon))
}

fn witness_polygons<'a>(
    model: &'a Model,
    mesh: usize,
    pose: &Pose,
    direction: Vec3,
    witness: Vec3,
) -> impl Iterator<Item = &'a MeshPolygon> {
    let point = pose.inverse_transform_point(&witness.into()).coords;
    let direction = pose.rotation.inverse_transform_vector(&direction);
    let frame = &model.mesh_frames[mesh];
    let vertices = &model.meshes[mesh].vertices;
    let planar_tolerance = (frame.max - frame.min).norm() * 1e-7;
    frame.polygons.iter().filter(move |polygon| {
        polygon.normal.dot(&direction) > 1e-15
            && polygon
                .normal
                .dot(&(point - vertices[polygon.vertices[0]]))
                .abs()
                <= planar_tolerance
            && polygon
                .vertices
                .iter()
                .zip(polygon.vertices.iter().cycle().skip(1))
                .all(|(&a, &b)| {
                    let edge = vertices[b] - vertices[a];
                    let inward = polygon.normal.cross(&edge);
                    inward.dot(&(point - vertices[a])) >= -planar_tolerance * inward.norm()
                })
    })
}

fn mesh_face(model: &Model, mesh: usize, pose: &Pose, polygon: &MeshPolygon) -> Face {
    let rotation = super::geometry_query::rotation_matrix(pose);
    Face {
        normal: mul_mat_vec(rotation, polygon.normal),
        vertices: polygon
            .vertices
            .iter()
            .rev()
            .map(|&vertex| {
                mul_mat_vec(rotation, model.meshes[mesh].vertices[vertex]) + pose.translation.vector
            })
            .collect(),
    }
}

enum MeshFeature {
    Faces(Face, Face),
    EdgeOnFirst { face: Face, edge: [Vec3; 2] },
    EdgeOnSecond { face: Face, edge: [Vec3; 2] },
}

fn mesh_simplex_feature(mut vertices: [Option<usize>; 3]) -> (usize, [Option<usize>; 3]) {
    match vertices {
        [Some(first), Some(second), Some(third)] if first != second => {
            let dimension = if third == first || third == second {
                2
            } else {
                3
            };
            (dimension, vertices)
        }
        [Some(first), Some(second), Some(third)] if first == second && first != third => {
            vertices[1] = Some(third);
            (2, vertices)
        }
        [Some(_), Some(_), Some(_)] => (1, vertices),
        _ => (0, vertices),
    }
}

fn recover_mesh_features(
    model: &Model,
    _geoms: [usize; 2],
    [left, right]: [usize; 2],
    [p, q]: [&Pose; 2],
    support: Option<[[Option<usize>; 3]; 2]>,
    direction: Vec3,
) -> Option<MeshFeature> {
    let support = support?;
    let support_polygons = |mesh: usize, vertices: [Option<usize>; 3]| {
        let (dimension, vertices) = mesh_simplex_feature(vertices);
        if dimension == 0 {
            return (dimension, vertices, Vec::new());
        }
        let required = &vertices[..dimension];
        let polygons: Vec<_> = model.mesh_frames[mesh]
            .polygons
            .iter()
            .filter(|polygon| {
                required
                    .iter()
                    .flatten()
                    .all(|vertex| polygon.vertices.contains(vertex))
            })
            .collect();
        (dimension, vertices, polygons)
    };
    let (dim1, vertices1, faces1) = support_polygons(left, support[0]);
    let (dim2, vertices2, faces2) = support_polygons(right, support[1]);
    #[cfg(test)]
    if std::env::var_os("MUJOCO_PARITY_TRACE_MESH_PAIR_ALL").is_some()
        || std::env::var("MUJOCO_PARITY_TRACE_MESH_PAIR")
            .is_ok_and(|pair| pair == format!("{},{}", _geoms[0], _geoms[1]))
    {
        let face_ids = |mesh: usize, faces: &[&MeshPolygon]| {
            faces
                .iter()
                .map(|face| {
                    model.mesh_frames[mesh]
                        .polygons
                        .iter()
                        .position(|polygon| std::ptr::eq(*face, polygon))
                })
                .collect::<Vec<_>>()
        };
        println!(
            "PARITY_DETAIL_MESH_SUPPORT_FEATURES\tgeoms={_geoms:?}\tmesh_ids=[{left}, {right}]\tdims=[{dim1}, {dim2}]\tsupport={support:?}\tfaces={:?}/{:?}\tdirection={direction:?}",
            face_ids(left, &faces1),
            face_ids(right, &faces2)
        );
    }
    if faces1.is_empty() || faces2.is_empty() {
        return None;
    }
    // MuJoCo's meshNormals transforms each compiled polygon normal through
    // the geom matrix before alignedFaces compares the two world-space
    // vectors. Keep that sequence and the same loop ordering here; comparing
    // through a relative quaternion is mathematically equivalent but rounds
    // differently near competing face pairs.
    let rotation1 = super::geometry_query::rotation_matrix(p);
    let rotation2 = super::geometry_query::rotation_matrix(q);
    let mut best = -MULTICCD_FACE_ALIGNMENT;
    let mut result = None;
    let direction_tolerance = EDGE_ALIGNMENT * dot3(direction, direction).sqrt();
    for a in &faces1 {
        let normal1 = mul_mat_vec(rotation1, a.normal);
        if dot3(normal1, direction) <= direction_tolerance {
            continue;
        }
        for b in &faces2 {
            let normal2 = mul_mat_vec(rotation2, b.normal);
            if dot3(normal2, direction) >= -direction_tolerance {
                continue;
            }
            let alignment = dot3(normal1, normal2);
            if alignment < best {
                result = Some((*a, *b));
                best = alignment;
            }
        }
    }
    if let Some((a, b)) = result {
        return Some(MeshFeature::Faces(
            mesh_face(model, left, p, a),
            mesh_face(model, right, q, b),
        ));
    }

    let edge_candidates = |mesh: usize, pose: &Pose, support_vertices: [Option<usize>; 3], dim| {
        let vertices = &model.meshes[mesh].vertices;
        let rotation = super::geometry_query::rotation_matrix(pose);
        let world_vertex =
            |vertex: usize| mul_mat_vec(rotation, vertices[vertex]) + pose.translation.vector;
        if dim == 2 {
            let [Some(start), Some(end), _] = support_vertices else {
                return Vec::new();
            };
            return vec![[world_vertex(start), world_vertex(end)]];
        }
        if dim != 1 {
            return Vec::new();
        }
        let Some(vertex) = support_vertices[0] else {
            return Vec::new();
        };
        model.mesh_frames[mesh]
            .polygons
            .iter()
            .filter_map(|polygon| {
                let index = polygon.vertices.iter().position(|&id| id == vertex)?;
                let previous =
                    polygon.vertices[(index + polygon.vertices.len() - 1) % polygon.vertices.len()];
                Some([world_vertex(vertex), world_vertex(previous)])
            })
            .collect()
    };
    let aligned_edge = |edges: Vec<[Vec3; 2]>, faces: &[&MeshPolygon], pose: &Pose, direction| {
        faces.iter().enumerate().find_map(|(face_index, face)| {
            let normal = pose.rotation * face.normal;
            if normal.dot(&direction) <= 0. {
                return None;
            }
            edges.iter().find_map(|edge| {
                let vector = edge[1] - edge[0];
                (normal.dot(&vector).abs() < EDGE_ALIGNMENT * vector.norm())
                    .then_some((face_index, *edge))
            })
        })
    };
    // Match MuJoCo's edge-on-face fallback order when no pair of face normals
    // is aligned. Prefer the lower-dimensional simplex as the edge feature.
    let order_second = dim2 < dim1 || faces2.is_empty() && dim2 < 3 && !faces1.is_empty();
    if order_second && dim2 < 3 {
        let edges = edge_candidates(right, q, vertices2, dim2);
        if let Some((face, edge)) = aligned_edge(edges, &faces1, p, direction) {
            return Some(MeshFeature::EdgeOnSecond {
                face: mesh_face(model, left, p, faces1[face]),
                edge,
            });
        }
    }
    if dim1 < 3 {
        let edges = edge_candidates(left, p, vertices1, dim1);
        if let Some((face, edge)) = aligned_edge(edges, &faces2, q, -direction) {
            return Some(MeshFeature::EdgeOnFirst {
                face: mesh_face(model, right, q, faces2[face]),
                edge,
            });
        }
    }
    if !order_second && dim2 < 3 {
        let edges = edge_candidates(right, q, vertices2, dim2);
        if let Some((face, edge)) = aligned_edge(edges, &faces1, p, direction) {
            return Some(MeshFeature::EdgeOnSecond {
                face: mesh_face(model, left, p, faces1[face]),
                edge,
            });
        }
    }
    None
}

fn face(model: &Model, geom: usize, pose: &Pose, direction: Vec3, tolerance: f64) -> Option<Face> {
    // Recover the planar feature indicated by the penetration direction.
    let geom = &model.geoms[geom];
    let rotation = super::geometry_query::rotation_matrix(pose);
    let local = mul_mat_transpose_vec(rotation, direction);
    let (normal, mut vertices): (Vec3, Vec<Vec3>) = match geom.shape {
        Shape::Mesh(id) => {
            let mut candidates = model.mesh_frames[id]
                .polygons
                .iter()
                .map(|polygon| (polygon.normal.dot(&local), polygon))
                .filter(|(alignment, _)| *alignment >= tolerance);
            let (_, polygon) = if tolerance == FACE_ALIGNMENT {
                candidates.next()?
            } else {
                candidates.reduce(|best, candidate| {
                    if candidate.0 > best.0 {
                        candidate
                    } else {
                        best
                    }
                })?
            };
            (
                polygon.normal,
                polygon
                    .vertices
                    .iter()
                    .rev()
                    .map(|&i| model.meshes[id].vertices[i])
                    .collect(),
            )
        }
        Shape::Box => {
            let axis = local.iamax();
            if local[axis].abs() < tolerance {
                return None;
            }
            let sign = local[axis].signum();
            let mut normal = Vec3::zeros();
            normal[axis] = sign;
            (normal, box_face_vertices(geom.size, axis, sign).into())
        }
        Shape::Cylinder if local.z.abs() >= tolerance => {
            let sign = local.z.signum();
            let vertices = (0..16)
                .map(|i| {
                    let angle = f64::from(i) * std::f64::consts::TAU / 16.;
                    let (sin, cos) = angle.sin_cos();
                    Vec3::new(
                        geom.size.x * cos,
                        -sign * geom.size.x * sin,
                        sign * geom.size.y,
                    )
                })
                .collect();
            (sign * Vec3::z(), vertices)
        }
        _ => return None,
    };
    for vertex in &mut vertices {
        *vertex = mul_mat_vec(rotation, *vertex) + pose.translation.vector;
    }
    Some(Face {
        normal: mul_mat_vec(rotation, normal),
        vertices,
    })
}

fn mul_mat_vec(matrix: nalgebra::Matrix3<f64>, vector: Vec3) -> Vec3 {
    Vec3::new(
        matrix[(0, 0)] * vector.x + matrix[(0, 1)] * vector.y + matrix[(0, 2)] * vector.z,
        matrix[(1, 0)] * vector.x + matrix[(1, 1)] * vector.y + matrix[(1, 2)] * vector.z,
        matrix[(2, 0)] * vector.x + matrix[(2, 1)] * vector.y + matrix[(2, 2)] * vector.z,
    )
}

fn mul_mat_transpose_vec(matrix: nalgebra::Matrix3<f64>, vector: Vec3) -> Vec3 {
    Vec3::new(
        matrix[(0, 0)] * vector.x + matrix[(1, 0)] * vector.y + matrix[(2, 0)] * vector.z,
        matrix[(0, 1)] * vector.x + matrix[(1, 1)] * vector.y + matrix[(2, 1)] * vector.z,
        matrix[(0, 2)] * vector.x + matrix[(1, 2)] * vector.y + matrix[(2, 2)] * vector.z,
    )
}

fn normalize_witness(mut vector: Vec3) -> Vec3 {
    let norm = dot3(vector, vector).sqrt();
    if norm < 1e-15 {
        Vec3::x()
    } else {
        let inverse = 1. / norm;
        vector.x *= inverse;
        vector.y *= inverse;
        vector.z *= inverse;
        vector
    }
}

fn dot3(first: Vec3, second: Vec3) -> f64 {
    first.x * second.x + first.y * second.y + first.z * second.z
}

fn support_triangle_faces(
    model: &Model,
    geoms: [usize; 2],
    poses: [&Pose; 2],
    support_vertices: [[Option<usize>; 3]; 2],
    point1: Vec3,
    point2: Vec3,
) -> Option<(Face, Face)> {
    let mesh = match model.geoms[geoms[1]].shape {
        Shape::Mesh(mesh) => mesh,
        _ => return None,
    };
    let dimensions = support_vertices.map(support_dimension);
    if dimensions.iter().any(Vec::is_empty) {
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_SUPPORT_FACE").is_some() {
            println!(
                "PARITY_DETAIL_SUPPORT_FACE_MISSING\tgeoms={geoms:?}\tsupport={support_vertices:?}\tdimensions={dimensions:?}"
            );
        }
        return None;
    }
    let direction = point2 - point1;
    let box_normals = box_support_normals(
        dimensions[0].as_slice(),
        direction,
        super::geometry_query::rotation_matrix(poses[0]),
    );
    let mesh_normals = mesh_support_normals(
        model,
        mesh,
        dimensions[1].as_slice(),
        super::geometry_query::rotation_matrix(poses[1]),
    );
    #[cfg(test)]
    if std::env::var_os("MUJOCO_PARITY_TRACE_SUPPORT_FACE").is_some() {
        println!(
            "PARITY_DETAIL_SUPPORT_FACE_NORMALS\tgeoms={geoms:?}\tsupport={support_vertices:?}\tdimensions={dimensions:?}\tdirection={direction:?}\tbox={box_normals:?}\tmesh={mesh_normals:?}"
        );
    }
    let selected = aligned_support_faces(&box_normals, &mesh_normals, direction)?;
    #[cfg(test)]
    if std::env::var_os("MUJOCO_PARITY_TRACE_SUPPORT_FACE").is_some() {
        println!(
            "PARITY_DETAIL_SUPPORT_FACE\tgeoms={geoms:?}\tsupport={support_vertices:?}\tdimensions={dimensions:?}\tbox_normals={box_normals:?}\tmesh_normals={mesh_normals:?}\tselected={selected:?}"
        );
    }
    let reference = box_support_face(
        model.geoms[geoms[0]].size,
        poses[0],
        box_normals[selected.0].0,
    );
    let incident = mesh_support_face(model, mesh, poses[1], mesh_normals[selected.1].0)?;
    Some((reference, incident))
}

fn support_dimension(vertices: [Option<usize>; 3]) -> Vec<usize> {
    let mut distinct = Vec::with_capacity(3);
    for vertex in vertices.into_iter().flatten() {
        if !distinct.contains(&vertex) {
            distinct.push(vertex);
        }
    }
    distinct
}

fn box_support_normals(
    vertices: &[usize],
    direction: Vec3,
    rotation: nalgebra::Matrix3<f64>,
) -> Vec<(usize, Vec3)> {
    let world = |local| mul_mat_vec(rotation, local);
    let face = |index: usize| {
        let axis = index / 2;
        let sign = if index % 2 == 0 { 1. } else { -1. };
        (index, world(Vec3::ith(axis, sign)))
    };
    let nearest_face = || {
        let mut local = mul_mat_transpose_vec(rotation, direction);
        let length = local.norm();
        if length > 0. {
            local /= length;
        }
        (0..6)
            .find(|&index| {
                let axis = index / 2;
                let sign = if index % 2 == 0 { 1. } else { -1. };
                local[axis] * sign > FACE_ALIGNMENT
            })
            .map(face)
            .into_iter()
            .collect()
    };
    match vertices {
        [vertex] => [0, 1, 2]
            .into_iter()
            .map(|axis| {
                let positive = vertex & (1 << axis) != 0;
                face(axis * 2 + usize::from(!positive))
            })
            .collect(),
        [first, second] => {
            let mut normals = Vec::with_capacity(3);
            for axis in 0..3 {
                let mask = 1 << axis;
                let same_positive = first & mask != 0 && second & mask != 0;
                let same_negative = first & mask == 0 && second & mask == 0;
                if same_positive || same_negative {
                    normals.push(face(axis * 2 + usize::from(same_negative)));
                }
            }
            if normals.is_empty() {
                nearest_face()
            } else {
                normals
            }
        }
        [first, second, third] => {
            let mut constant = Vec::new();
            for axis in 0..3 {
                let mask = 1 << axis;
                let positive = first & mask != 0 && second & mask != 0 && third & mask != 0;
                let negative = first & mask == 0 && second & mask == 0 && third & mask == 0;
                if positive || negative {
                    constant.push(face(axis * 2 + usize::from(negative)));
                }
            }
            if constant.len() == 1 {
                constant
            } else {
                nearest_face()
            }
        }
        _ => Vec::new(),
    }
}

fn mesh_support_normals(
    model: &Model,
    mesh: usize,
    vertices: &[usize],
    rotation: nalgebra::Matrix3<f64>,
) -> Vec<(usize, Vec3)> {
    let polygons = &model.mesh_frames[mesh].polygons;
    let world = |index: usize| mul_mat_vec(rotation, polygons[index].normal);
    polygons
        .iter()
        .enumerate()
        .filter(|(_, polygon)| {
            vertices
                .iter()
                .all(|vertex| polygon.vertices.contains(vertex))
        })
        .map(|(index, _)| (index, world(index)))
        .collect()
}

fn aligned_support_faces(
    first: &[(usize, Vec3)],
    second: &[(usize, Vec3)],
    direction: Vec3,
) -> Option<(usize, usize)> {
    let direction_tolerance = EDGE_ALIGNMENT * direction.norm();
    // MuJoCo's EPA manifold path uses mjFACE_TOL here (0.996 for
    // non-plane convex pairs). FACE_ALIGNMENT is the stricter threshold used
    // when selecting a single clipping face from a penetration normal.
    let mut best = -MULTICCD_FACE_ALIGNMENT;
    let mut selected = None;
    for (i, (_, normal1)) in first.iter().enumerate() {
        if normal1.dot(&direction) >= -direction_tolerance {
            continue;
        }
        for (j, (_, normal2)) in second.iter().enumerate() {
            if normal2.dot(&direction) <= direction_tolerance {
                continue;
            }
            let alignment = normal1.dot(normal2);
            if alignment < best {
                best = alignment;
                selected = Some((i, j));
            }
        }
    }
    selected
}

fn box_support_face(size: Vec3, pose: &Pose, index: usize) -> Face {
    let axis = index / 2;
    let sign = if index % 2 == 0 { 1. } else { -1. };
    let rotation = super::geometry_query::rotation_matrix(pose);
    let vertices = box_face_vertices(size, axis, sign)
        .into_iter()
        .map(|vertex| mul_mat_vec(rotation, vertex) + pose.translation.vector)
        .collect();
    let mut normal = Vec3::zeros();
    normal[axis] = sign;
    Face {
        normal: mul_mat_vec(rotation, normal),
        vertices,
    }
}

fn mesh_support_face(model: &Model, mesh: usize, pose: &Pose, index: usize) -> Option<Face> {
    let polygon = model.mesh_frames[mesh].polygons.get(index)?;
    let rotation = super::geometry_query::rotation_matrix(pose);
    let vertices = polygon
        .vertices
        .iter()
        .rev()
        .map(|&vertex| {
            mul_mat_vec(rotation, model.meshes[mesh].vertices[vertex]) + pose.translation.vector
        })
        .collect();
    Some(Face {
        normal: mul_mat_vec(rotation, polygon.normal),
        vertices,
    })
}

pub(crate) fn box_face_vertices(size: Vec3, axis: usize, sign: f64) -> [Vec3; 4] {
    // Start each clockwise face at the same corner as MuJoCo.
    let starts = [
        [[-1., 1., -1.], [1., 1., 1.]],
        [[-1., -1., 1.], [-1., 1., -1.]],
        [[1., 1., -1.], [-1., 1., 1.]],
    ];
    let mut corner = Vec3::from(starts[axis][usize::from(sign > 0.)]);
    let next_axis = [2, 0, 0][axis];
    let following_axis = 3 - axis - next_axis;
    [next_axis, following_axis, next_axis, following_axis].map(|component| {
        let vertex = corner.component_mul(&size);
        corner[component] *= -1.;
        vertex
    })
}

fn supporting_edge(
    model: &Model,
    geom: usize,
    pose: &Pose,
    direction: Vec3,
    witness: Vec3,
) -> Option<[Vec3; 2]> {
    // MuJoCo permits a small slope between a straight edge and the face.
    const EDGE_ALIGNMENT: f64 = 0.0888;
    const SUPPORT_TOLERANCE: f64 = 1e-6;
    let geom = &model.geoms[geom];
    let local = pose.rotation.inverse_transform_vector(&direction);
    let endpoints = match geom.shape {
        Shape::Cylinder | Shape::Capsule if local.z.abs() < EDGE_ALIGNMENT => {
            let radial = Vec3::new(local.x, local.y, 0.);
            let radial = if geom.shape == Shape::Cylinder {
                radial.normalize()
            } else {
                // Capsule witness points sit on the line left by projecting
                // the sphere offset perpendicular to the capsule axis.
                radial
            } * geom.size.x;
            [
                radial - Vec3::z() * geom.size.y,
                radial + Vec3::z() * geom.size.y,
            ]
        }
        Shape::Box => {
            let axis = local.iamin();
            if local[axis].abs() >= EDGE_ALIGNMENT {
                return None;
            }
            let mut low = geom.size.component_mul(&local.map(f64::signum));
            let mut high = low;
            low[axis] = -geom.size[axis];
            high[axis] = geom.size[axis];
            [low, high]
        }
        Shape::Mesh(id) => {
            let vertices = &model.meshes[id].vertices;
            let frame = &model.mesh_frames[id];
            let extent = (frame.max - frame.min).norm();
            let witness = pose.inverse_transform_point(&witness.into()).coords;
            let aligned = |edge: Vec3| local.dot(&edge).abs() < EDGE_ALIGNMENT * edge.norm();
            // A vertex witness can lie on several edges. Visit the incoming
            // edge of each incident polygon in compiled order. Render meshes
            // can have several vertex IDs at the same position, so match the
            // position against the vertices that actually belong to the hull.
            let vertex_tolerance = (128. * f64::EPSILON * extent).powi(2);
            let at_witness = |vertex: &Vec3| (vertex - witness).norm_squared() <= vertex_tolerance;
            if vertices.iter().any(at_witness)
                && let Some(edge) = frame.polygons.iter().find_map(|polygon| {
                    let ids = &polygon.vertices;
                    let index = ids.iter().position(|&id| at_witness(&vertices[id]))?;
                    let previous = ids[(index + ids.len() - 1) % ids.len()];
                    let [start, end] = [vertices[ids[index]], vertices[previous]];
                    aligned(end - start).then_some([start, end])
                })
            {
                return Some(edge.map(|vertex| pose.translation.vector + pose.rotation * vertex));
            }
            let extreme = if let Some(hull) = frame.support_graph(vertices.len()) {
                local.dot(&vertices[hull.deepest(vertices, -local)])
            } else {
                vertices
                    .iter()
                    .map(|vertex| local.dot(vertex))
                    .reduce(f64::max)?
            };
            let tolerance = extent * SUPPORT_TOLERANCE;
            let mut nearest = None::<(f64, [Vec3; 2], f64)>;
            let mut nearest_support = None::<(f64, [Vec3; 2])>;
            for polygon in &frame.polygons {
                let face = &polygon.vertices;
                for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                    let [a, b] = [vertices[a], vertices[b]];
                    let edge = b - a;
                    let length_squared = edge.norm_squared();
                    if length_squared == 0. {
                        continue;
                    }
                    let parameter = ((witness - a).dot(&edge) / length_squared).clamp(0., 1.);
                    let distance = (witness - (a + parameter * edge)).norm_squared();
                    if nearest.is_none_or(|(best, _, _)| distance < best) {
                        nearest = Some((distance, [a, b], parameter));
                    }
                    if aligned(edge)
                        && extreme - local.dot(&a).max(local.dot(&b)) <= tolerance
                        && nearest_support.is_none_or(|(best, _)| distance < best)
                    {
                        nearest_support = Some((distance, [a, b]));
                    }
                }
            }
            // A witness inside an edge identifies the feature even when that
            // edge fails the face-angle test. Keep the single contact in that case.
            if let Some((distance, [a, b], parameter)) = nearest
                && distance <= tolerance.powi(2)
                && parameter > 128. * f64::EPSILON
                && parameter < 1. - 128. * f64::EPSILON
            {
                aligned(b - a).then_some([a, b])?
            } else {
                nearest_support?.1
            }
        }
        _ => return None,
    };
    Some(endpoints.map(|vertex| pose.translation.vector + pose.rotation * vertex))
}

fn clip_edge(reference: &Face, [start, end]: [Vec3; 2]) -> Option<[Vec3; 2]> {
    let mut enter = 0_f64;
    let mut exit = 1_f64;
    for (point, inside) in side_planes(reference) {
        let head = inside.dot(&(start - point));
        let tail = inside.dot(&(end - point));
        if head < 0. && tail < 0. {
            return None;
        }
        if head < 0. {
            enter = enter.max(head / (head - tail));
        }
        if tail < 0. {
            exit = exit.min(head / (head - tail));
        }
    }
    (enter < exit).then(|| [start + enter * (end - start), start + exit * (end - start)])
}

fn side_planes(reference: &Face) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
    let face = &reference.vertices;
    let center = face.iter().sum::<Vec3>() / face.len() as f64;
    face.iter()
        .zip(face.iter().cycle().skip(1))
        .map(move |(&start, &end)| {
            let edge_normal = reference.normal.cross(&(end - start));
            (
                start,
                edge_normal.dot(&(center - start)).signum() * edge_normal,
            )
        })
}

// Port the edge-versus-face branch of MuJoCo's polygonClip, including its
// Sutherland-Hodgman traversal order and witness projection.
fn clip_mesh_edge_contacts(
    reference: &Face,
    edge: [Vec3; 2],
    margin: f64,
    orientation: Vec3,
) -> Vec<Contact> {
    const MIN_VALUE: f64 = 1e-15;
    let mut polygon = edge.to_vec();
    let mut clipped = Vec::with_capacity(2 * reference.vertices.len());
    let mut side_normals = Vec::with_capacity(reference.vertices.len());
    for (&start, &end) in reference
        .vertices
        .iter()
        .zip(reference.vertices.iter().cycle().skip(1))
        .take(reference.vertices.len())
    {
        // Match MuJoCo's planeNormal operation order. It constructs v3 as
        // `start + normal` and then subtracts `start`; simplifying that to
        // `normal` can move a vertex across the clipping tolerance.
        let offset = start + reference.normal;
        let edge = end - start;
        let normal = offset - start;
        let side = edge.cross(&normal);
        // MuJoCo normalizes via one reciprocal followed by component-wise
        // multiplication; dividing each component independently can change
        // which side of the clipping tolerance a point lands on.
        let inverse_norm = 1. / side.norm();
        side_normals.push((start, side * inverse_norm));
    }
    for (start, side) in side_normals {
        for index in 0..polygon.len() {
            let p = polygon[index];
            let q = polygon[(index + 1) % polygon.len()];
            let pq = q - p;
            let dist_p = side.dot(&(p - start));
            let dist_q = side.dot(&(q - start));
            let inside_p = dist_p > -MIN_VALUE;
            let inside_q = dist_q > -MIN_VALUE;
            if !inside_p && !inside_q {
                continue;
            }
            if inside_p && inside_q {
                clipped.push(q);
                continue;
            }
            let denominator = dist_p - dist_q;
            if denominator != 0. {
                let t = dist_p / denominator;
                if (0. ..=1.).contains(&t) {
                    clipped.push(p + pq * t);
                }
            }
            if inside_q {
                clipped.push(q);
            }
        }
        std::mem::swap(&mut polygon, &mut clipped);
        clipped.clear();
        if polygon.is_empty() {
            return Vec::new();
        }
    }
    polygon.retain(|point| reference.normal.dot(&(point - reference.vertices[0])) <= margin);
    if polygon.is_empty() {
        return Vec::new();
    }
    let selected = if polygon.len() > 2 {
        let mut best = (0, 1);
        let mut best_distance = (polygon[1] - polygon[0]).norm_squared();
        for i in 0..polygon.len() {
            for j in i + 1..polygon.len() {
                let distance = (polygon[j] - polygon[i]).norm_squared();
                if distance > best_distance {
                    best = (i, j);
                    best_distance = distance;
                }
            }
        }
        vec![polygon[best.0], polygon[best.1]]
    } else {
        polygon
    };
    selected
        .into_iter()
        .map(|vertex| {
            let witness_direction = -reference.normal;
            let relative = vertex - reference.vertices[0];
            let offset = dot3(relative, reference.normal);
            let on_face = vertex + (-offset) * reference.normal;
            let plane_delta = on_face - vertex;
            let distance = dot3(plane_delta, witness_direction);
            // Match witnessOnFace/mjc_penetration: construct the opposite
            // witness, then derive the normal and midpoint from that pair.
            let on_edge = on_face + (-distance) * witness_direction;
            Contact {
                point: 0.5 * (on_face + on_edge),
                normal: orientation.dot(&reference.normal).signum()
                    * normalize_witness(on_face - on_edge),
                distance,
            }
        })
        .collect()
}

fn clip(reference: &Face, mut polygon: Vec<Vec3>) -> Vec<Vec3> {
    let mut clipped = Vec::with_capacity(polygon.len() + reference.vertices.len());
    for (&start, &end) in reference
        .vertices
        .iter()
        .zip(reference.vertices.iter().cycle().skip(1))
        .take(reference.vertices.len())
    {
        // Match engine_collision_gjk.c::planeNormal: form (v1 + n) - v1
        // explicitly, take edge x n, and normalize before clipping.
        let displaced = start + reference.normal;
        let edge = end - start;
        let normal_delta = displaced - start;
        let mut side_normal = edge.cross(&normal_delta);
        side_normal = normalize_witness(side_normal);
        for index in 0..polygon.len() {
            let p = polygon[index];
            let q = polygon[(index + 1) % polygon.len()];
            let p_delta = p - start;
            let q_delta = q - start;
            let p_distance = dot3(p_delta, side_normal);
            let q_distance = dot3(q_delta, side_normal);
            let p_inside = p_distance > -1e-15;
            let q_inside = q_distance > -1e-15;
            if !p_inside && !q_inside {
                continue;
            }
            if p_inside && q_inside {
                clipped.push(q);
                continue;
            }
            let denominator = p_distance - q_distance;
            if denominator != 0. {
                let fraction = p_distance / denominator;
                if (0. ..=1.).contains(&fraction) {
                    clipped.push(p + fraction * (q - p));
                }
            }
            if q_inside {
                clipped.push(q);
            }
        }
        std::mem::swap(&mut polygon, &mut clipped);
        clipped.clear();
    }
    polygon
}

#[cfg(all(test, feature = "native-bindings"))]
mod tests {
    use crate::{Assets, Model, native::Library};

    #[test]
    fn cylinder_capsule_witness_matches_native_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <compiler angle="radian"/>
            <option gravity="0 0 0" tolerance="1e-13"><flag multiccd="disable"/></option>
            <worldbody>
                <geom name="cylinder" type="cylinder" size=".007 .014"/>
                <body pos=".01 0 .01">
                    <freejoint/>
                    <geom name="capsule" type="capsule" size=".007 .034" mass=".08"/>
                </body>
            </worldbody>
            <sensor>
                <contact geom1="cylinder" geom2="capsule" num="1" data="found dist pos normal"/>
            </sensor>
        </mujoco>"#;
        let native = library
            .load_bundle("cylinder_capsule.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let native_mjb = native.to_hermetic_mjb().unwrap();
        let rust_mjb = rust.to_hermetic_mjb().unwrap();
        let imported_native = Model::from_bytes("native.mjb", &native_mjb, &assets).unwrap();
        let exported_native = library.load_mjb(&rust_mjb).unwrap();

        let mut reference = native.make_data().unwrap();
        reference.forward();
        assert_eq!(reference.sensordata()[0], 1.);
        for (model, source) in [(&rust, "Rust MJCF"), (&imported_native, "native MJB")] {
            let mut actual = model.make_data().unwrap();
            actual.forward().unwrap();
            assert_eq!(actual.sensordata()[0], 1., "{source}");
            for (index, (actual, expected)) in actual
                .sensordata()
                .iter()
                .zip(reference.sensordata())
                .enumerate()
            {
                assert!(
                    (actual - expected).abs() < 1e-8,
                    "{source}: sensor[{index}] {actual} vs {expected}"
                );
            }
        }

        let mut exported = exported_native.make_data().unwrap();
        exported.forward();
        assert_eq!(exported.sensordata()[0], 1.);
        for (index, (actual, expected)) in exported
            .sensordata()
            .iter()
            .zip(reference.sensordata())
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 1e-8,
                "Rust MJB sensor[{index}] {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn urdf_cylinder_against_box_matches_native_after_mjb_transfer() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let urdf = br#"<robot name="cylinder edge">
            <mujoco><option gravity=".12 -.13 -2" tolerance="1e-13"/></mujoco>
            <link name="world">
                <collision name="box"><geometry><box size=".38 .34 .1"/></geometry></collision>
            </link>
            <link name="moving">
                <inertial>
                    <mass value="1.2"/>
                    <inertia ixx=".011" iyy=".011" izz=".002" ixy="0" ixz="0" iyz="0"/>
                </inertial>
                <collision name="cylinder">
                    <geometry><cylinder radius=".052" length=".30"/></geometry>
                </collision>
            </link>
            <joint name="free" type="floating">
                <parent link="world"/><child link="moving"/>
                <origin xyz=".11 .025 .096" rpy="0 1.55 0"/>
            </joint>
        </robot>"#;
        let native = library.load_bundle("edge.urdf", urdf, &assets).unwrap();
        let authored = Model::from_bytes("edge.urdf", urdf, &assets).unwrap();
        let imported =
            Model::from_bytes("edge.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported = library
            .load_mjb(&authored.to_hermetic_mjb().unwrap())
            .unwrap();
        let mut reference = native.make_data().unwrap();
        let mut roundtrip = exported.make_data().unwrap();
        reference.forward();
        roundtrip.forward();
        assert!(reference.qacc()[2] > 0.);
        for (model, reference) in [(&authored, &roundtrip), (&imported, &reference)] {
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            assert_eq!(data.qacc().len(), reference.qacc().len());
            for (actual, expected) in data.qacc().iter().zip(reference.qacc()) {
                assert!(
                    (actual - expected).abs() < 5e-6,
                    "acceleration {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn convex_face_edge_contacts_match_native_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for (fixed, moving, position, rotation) in [
            (
                r#"type="box" size=".19 .17 .05""#,
                r#"type="cylinder" size=".052 .15""#,
                ".11 .025 .096",
                "0 1.5707963267948966 0",
            ),
            (
                r#"type="box" size=".19 .17 .05""#,
                r#"type="cylinder" size=".052 .15""#,
                ".11 .025 .096",
                "0 1.55 0",
            ),
            (
                r#"type="mesh" mesh="support""#,
                r#"type="capsule" size=".052 .15""#,
                ".11 .025 .096",
                "0 1.5707963267948966 0",
            ),
            (
                r#"type="mesh" mesh="support""#,
                r#"type="capsule" size=".052 .15""#,
                ".22 .172 .056",
                ".35 1.545 .01",
            ),
            (
                r#"type="mesh" mesh="support""#,
                r#"type="box" size=".14 .065 .045""#,
                "-.105 .025 .105",
                ".34 0 0",
            ),
            (
                r#"type="box" size=".19 .17 .05""#,
                r#"type="mesh" mesh="support""#,
                "-.105 .025 .115",
                ".17 0 0",
            ),
            (
                r#"type="box" size=".19 .17 .05""#,
                r#"type="mesh" mesh="support""#,
                "-.105 .025 .115",
                ".17 .02 0",
            ),
        ] {
            let xml = format!(
                r#"<mujoco>
                    <compiler angle="radian"/>
                    <option gravity=".12 -.13 -2" tolerance="1e-13"/>
                    <asset>
                        <mesh name="support" vertex="-.19 -.17 -.05 .19 -.17 -.05 .19 .17 -.05 -.19 .17 -.05 -.19 -.17 .05 .19 -.17 .05 .19 .17 .05 -.19 .17 .05"/>
                    </asset>
                    <worldbody>
                        <geom name="fixed" {fixed}/>
                        <body pos="{position}" euler="{rotation}">
                            <freejoint/>
                            <geom name="moving" {moving} mass="1.2"/>
                        </body>
                    </worldbody>
                    <sensor>
                        <contact geom1="fixed" geom2="moving" num="3" data="found dist pos normal"/>
                    </sensor>
                </mujoco>"#,
            );
            let native = library
                .load_bundle("edge.xml", xml.as_bytes(), &assets)
                .unwrap();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let imported =
                Model::from_bytes("edge.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
            let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
            let mut reference = native.make_data().unwrap();
            let mut roundtrip = exported.make_data().unwrap();
            reference.forward();
            roundtrip.forward();
            for (model, reference, source) in [
                (&model, &roundtrip, "Rust MJCF"),
                (&imported, &reference, "native MJCF"),
            ] {
                let label = format!("{fixed}/{moving} at {position}, {source}");
                assert_eq!(reference.sensordata()[0], 2., "{label}");
                let mut data = model.make_data().unwrap();
                data.forward().unwrap();
                assert_eq!(data.sensordata()[0], 2., "{label}");
                for actual in data.sensordata()[..16].chunks_exact(8) {
                    assert!(
                        reference.sensordata()[..16]
                            .chunks_exact(8)
                            .any(|expected| {
                                actual
                                    .iter()
                                    .zip(expected)
                                    .all(|(a, b)| (a - b).abs() < 1e-7)
                            }),
                        "{label}: contact {actual:?} vs {:?}",
                        reference.sensordata()
                    );
                }
                for (actual, expected) in data.qacc().iter().zip(reference.qacc()) {
                    assert!(
                        (actual - expected).abs() < 5e-6,
                        "{label}: acceleration {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn convex_face_contacts_match_native_with_multiccd_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for (fixed, moving, offset, rotation) in [
            (
                r#"type="box" size=".19 .17 .05""#,
                r#"type="mesh" mesh="small""#,
                0.01,
                "0 0 .13",
            ),
            (
                r#"type="box" size=".19 .17 .05""#,
                r#"type="mesh" mesh="small""#,
                0.15,
                "0 0 .13",
            ),
            (
                r#"type="mesh" mesh="large""#,
                r#"type="mesh" mesh="small""#,
                0.15,
                "0 0 .13",
            ),
            (
                r#"type="box" size=".19 .17 .05""#,
                r#"type="mesh" mesh="small""#,
                0.,
                ".025 0 .13",
            ),
            (
                r#"type="mesh" mesh="large""#,
                r#"type="mesh" mesh="small""#,
                0.,
                ".025 0 .13",
            ),
            (
                r#"type="cylinder" size=".28 .05""#,
                r#"type="box" size=".10 .08 .04""#,
                0.01,
                "0 0 .13",
            ),
            (
                r#"type="cylinder" size=".12 .05""#,
                r#"type="box" size=".13 .11 .04""#,
                0.034,
                "0 0 .13",
            ),
        ] {
            for (flag, count) in [("enable", 4.), ("disable", 1.)] {
                let xml = format!(
                    r#"<mujoco>
                        <compiler angle="radian"/>
                        <option gravity=".12 -.13 -2" tolerance="1e-13">
                            <flag multiccd="{flag}"/>
                        </option>
                        <asset>
                            <mesh name="large" vertex="-.19 -.17 -.05 .19 -.17 -.05 .19 .17 -.05 -.19 .17 -.05 -.19 -.17 .05 .19 -.17 .05 .19 .17 .05 -.19 .17 .05"/>
                            <mesh name="small" vertex="-.10 -.08 -.04 .10 -.08 -.04 .10 .08 -.04 -.10 .08 -.04 -.10 -.08 .04 .10 -.08 .04 .10 .08 .04 -.10 .08 .04"/>
                        </asset>
                        <worldbody>
                            <geom name="fixed" {fixed}/>
                            <body pos="{offset} .025 .084" euler="{rotation}">
                                <freejoint/>
                                <geom name="moving" {moving} mass="1.2"/>
                            </body>
                        </worldbody>
                        <sensor>
                            <contact geom1="fixed" geom2="moving" num="4" data="found dist pos normal"/>
                        </sensor>
                    </mujoco>"#,
                );
                let native = library
                    .load_bundle("faces.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let model = Model::from_xml(&xml, &assets).unwrap();
                let native_bytes = native.to_hermetic_mjb().unwrap();
                let imported = Model::from_bytes("faces.mjb", &native_bytes, &assets).unwrap();
                let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
                let mut reference = native.make_data().unwrap();
                let mut roundtrip = exported.make_data().unwrap();
                reference.forward();
                roundtrip.forward();
                let label = format!(
                    "{fixed}/{moving}, offset {offset}, rotation {rotation}, multiccd {flag}"
                );
                assert_eq!(reference.sensordata()[0], count, "{label}");
                assert_eq!(roundtrip.sensordata()[0], count, "{label}");
                for (model, reference) in [(&model, &roundtrip), (&imported, &reference)] {
                    let mut data = model.make_data().unwrap();
                    data.forward().unwrap();
                    assert_eq!(data.sensordata()[0], count, "{label}");
                    if flag == "disable" {
                        // A single witness on a flat surface has no unique position.
                        assert!(
                            (data.sensordata()[1] - reference.sensordata()[1]).abs() < 1e-7,
                            "{label}"
                        );
                        continue;
                    }
                    let mut unmatched: Vec<_> = reference.sensordata().chunks_exact(8).collect();
                    for actual in data.sensordata().chunks_exact(8) {
                        let index = unmatched.iter().position(|expected| {
                            actual
                                .iter()
                                .zip(*expected)
                                .all(|(a, b)| (a - b).abs() < 1e-7)
                        });
                        assert!(
                            index.is_some(),
                            "{label}: contact {actual:?}, remaining {unmatched:?}"
                        );
                        let expected = unmatched.swap_remove(index.unwrap());
                        for axis in 5..8 {
                            assert!(
                                (actual[axis] - expected[axis]).abs() < 1e-14,
                                "{label}: normal component {axis} differs: {} vs {}",
                                actual[axis],
                                expected[axis]
                            );
                        }
                    }
                    for (actual, expected) in data.qacc().iter().zip(reference.qacc()) {
                        assert!(
                            (actual - expected).abs() < 5e-6,
                            "{label}: acceleration {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod hull4_tests {
    use super::{Vec3, manifold_corners};

    #[test]
    fn manifold_corner_search_repairs_indices_before_advancing_outer_index() {
        // Clipped vertices from the Gothic mesh pair 3/4 regression. This
        // near-tie distinguishes MuJoCo's hull4 loop order from the previous
        // Rust port, which repaired indices after advancing `a`.
        let polygon = [
            Vec3::new(0.14999999537014386, -1.0873625633321056, 0.4019987155601539),
            Vec3::new(0.1500000091142174, -0.9407696057131767, 0.3747143052198609),
            Vec3::new(
                0.15000001793156958,
                -0.8430568887580521,
                0.35652766168546324,
            ),
            Vec3::new(
                -0.14999999364548824,
                -0.8430568618498203,
                0.35652765513685236,
            ),
            Vec3::new(
                -0.15000000280670686,
                -0.940769532832579,
                0.37471429011470736,
            ),
            Vec3::new(
                -0.15000001603489443,
                -1.0873625374443514,
                0.40199870920147807,
            ),
        ];
        assert_eq!(manifold_corners(&polygon), ([2, 2, 3, 5], 4));
    }
}
