use nalgebra::Unit;
use parry3d_f64::query::gjk::{self, CSOPoint, GJKResult, VoronoiSimplex};

use super::{
    Contact, Pose, Shape, Vec3, convex_contact,
    geometry_query::{CoreShape, QueryShape},
};
use crate::mjcf::{MeshPolygon, Model};

const FACE_ALIGNMENT: f64 = 0.999999;
const MULTICCD_FACE_ALIGNMENT: f64 = 0.996;

pub(crate) fn collide(
    model: &Model,
    mut geoms: [usize; 2],
    mut poses: [&Pose; 2],
    margin: f64,
    mut add: impl FnMut(Contact),
) -> bool {
    let shapes = geoms.map(|id| model.geoms[id].shape);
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
    if let (Shape::Capsule, Shape::Mesh(mesh)) = (a.shape, b.shape)
        && capsule_mesh(model, geoms, mesh, poses, margin, sign, &mut add).is_some()
    {
        return true;
    }
    let Some(witness) = convex_contact(a, b, p, q, margin).filter(|contact| contact.dist < margin)
    else {
        return true;
    };
    let normal = *witness.normal1;
    let reference = face(model, geoms[0], p, normal, FACE_ALIGNMENT);
    let incident = face(model, geoms[1], q, -normal, FACE_ALIGNMENT);
    // A penetration direction can be oblique to one or both faces of a
    // polygonal pair. Recover opposing faces within MuJoCo's alignment tolerance.
    let (reference, incident) = if let (Shape::Mesh(left), Shape::Mesh(right)) = (a.shape, b.shape)
        && let Some((first, second)) = opposing_mesh_faces(
            model,
            [left, right],
            poses,
            [witness.point1.coords, witness.point2.coords],
            normal,
        ) {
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
        (Some(reference), None) => Some((reference, geoms[1], q, sign, witness.point2.coords)),
        (None, Some(incident)) => Some((incident, geoms[0], p, -sign, witness.point1.coords)),
        (None, None) => match (a.shape, b.shape) {
            (Shape::Mesh(left), Shape::Mesh(right)) => {
                witness_face(model, left, p, normal, witness.point1.coords)
                    .map(|face| (face, geoms[1], q, sign, witness.point2.coords))
                    .or_else(|| {
                        witness_face(model, right, q, -normal, witness.point2.coords)
                            .map(|face| (face, geoms[0], p, -sign, witness.point1.coords))
                    })
            }
            _ => None,
        },
        (Some(reference), Some(incident)) => {
            let mut polygon = clip(&reference, incident.vertices);
            let origin = reference.vertices[0];
            polygon.retain(|vertex| reference.normal.dot(&(vertex - origin)) <= margin);
            if !polygon.is_empty() {
                let (corners, count) = manifold_corners(&polygon);
                let axis = -incident.normal;
                for &corner in &corners[..count] {
                    let vertex = polygon[corner];
                    let offset = reference.normal.dot(&(vertex - origin));
                    let on_reference = vertex - offset * reference.normal;
                    let distance = offset * reference.normal.dot(&axis);
                    add(Contact {
                        point: on_reference + 0.5 * distance * axis,
                        normal: axis * sign,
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
        point: (witness.point1.coords + witness.point2.coords) * 0.5,
        normal: normal * sign,
        distance: witness.dist,
    });
    true
}

// Recover shallow capsule contacts from the segment core. The simplex's mesh
// vertices identify eligible clipping faces even at an angled edge contact.
fn capsule_mesh(
    model: &Model,
    [capsule, mesh_geom]: [usize; 2],
    mesh_id: usize,
    [capsule_pose, mesh_pose]: [&Pose; 2],
    margin: f64,
    sign: f64,
    add: &mut impl FnMut(Contact),
) -> Option<()> {
    let [capsule, mesh_geom] = [capsule, mesh_geom].map(|id| &model.geoms[id]);
    let size = capsule.size;
    let capsule = QueryShape::new(model, capsule.shape, size, *capsule_pose);
    let core = CoreShape(&capsule);
    let mesh_support = QueryShape::new(model, mesh_geom.shape, mesh_geom.size, *mesh_pose);
    let relative = capsule_pose.inv_mul(mesh_pose);
    let initial = Unit::try_new(relative.translation.vector, 1e-15).unwrap_or_else(Vec3::x_axis);
    let mut simplex = VoronoiSimplex::new();
    simplex.reset(CSOPoint::from_shapes(
        &relative,
        &core,
        &mesh_support,
        &initial,
    ));
    let (point1, point2) = match gjk::closest_points(
        &relative,
        &core,
        &mesh_support,
        size.x + margin,
        true,
        &mut simplex,
    ) {
        GJKResult::NoIntersection(_) => return Some(()),
        GJKResult::ClosestPoints(point1, point2, _) => (point1, point2),
        _ => return None,
    };
    let delta = point2 - point1;
    let separation = delta.norm();
    if separation <= model.ccd_tolerance {
        return None;
    }
    let distance = separation - size.x;
    if distance >= margin {
        return Some(());
    }

    let normal = capsule_pose.rotation * (delta / separation);
    let point = capsule_pose.transform_point(&point1).coords;
    let capsule_witness = point + (size.x + 0.5 * margin) * normal;
    let axis = capsule_pose.rotation * Vec3::z();
    let mesh = &model.meshes[mesh_id];
    let polygon = model.mesh_frames[mesh_id].polygons.iter().find(|polygon| {
        let outward = mesh_pose.rotation * polygon.normal;
        outward.dot(&normal) < -1e-15
            && outward.dot(&axis).abs() < 0.0888
            && (0..=simplex.dimension()).all(|i| {
                let support = simplex.point(i).orig2;
                polygon.vertices.iter().any(|&vertex| {
                    relative.transform_point(&mesh.vertices[vertex].into()) == support
                })
            })
    });
    if let Some(polygon) = polygon {
        let face = Face {
            normal: mesh_pose.rotation * polygon.normal,
            vertices: polygon
                .vertices
                .iter()
                .rev()
                .map(|&vertex| {
                    mesh_pose
                        .transform_point(&mesh.vertices[vertex].into())
                        .coords
                })
                .collect(),
        };
        let center =
            capsule_witness - axis * (capsule_witness - capsule_pose.translation.vector).dot(&axis);
        let extent = size.y * axis;
        if let Some(edge) = clip_edge(&face, [center - extent, center + extent]) {
            let mut clipped = false;
            for vertex in edge {
                let distance = face.normal.dot(&(vertex - face.vertices[0]));
                if distance <= 0.5 * margin {
                    add(Contact {
                        distance: distance + 0.5 * margin,
                        point: vertex + (0.25 * margin - 0.5 * distance) * face.normal,
                        normal: -face.normal * sign,
                    });
                    clipped = true;
                }
            }
            if clipped {
                return Some(());
            }
        }
    }
    add(Contact {
        distance,
        normal: normal * sign,
        point: point + 0.5 * (separation + size.x) * normal,
    });
    Some(())
}

fn manifold_corners(polygon: &[Vec3]) -> ([usize; 4], usize) {
    let count = polygon.len();
    let mut best = [0, 1, 2, 3];
    if count <= 4 {
        return (best, count);
    }
    let area = |[a, b, c, d]: [usize; 4]| {
        (polygon[a] - polygon[c])
            .cross(&(polygon[b] - polygon[d]))
            .norm()
    };
    let mut corners = best;
    let mut best_area = area(best);
    let mut advance = |corners: &mut [usize; 4], corner| {
        let mut next = *corners;
        next[corner] = (next[corner] + 1) % count;
        let next_area = area(next);
        if next_area <= best_area {
            return false;
        }
        best_area = next_area;
        best = next;
        *corners = next;
        true
    };
    // Search the convex hull in polygon order for the largest quadrilateral.
    for anchor in 0..count {
        corners[0] = anchor;
        while advance(&mut corners, 3) {
            while advance(&mut corners, 2) {}
            while advance(&mut corners, 1) {}
        }
        for corner in 1..4 {
            if corners[corner] != corners[corner - 1] {
                break;
            }
            corners[corner] = (corners[corner] + 1) % count;
        }
    }
    (best, 4)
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
    Face {
        normal: pose.rotation * polygon.normal,
        vertices: polygon
            .vertices
            .iter()
            .rev()
            .map(|&vertex| {
                pose.transform_point(&model.meshes[mesh].vertices[vertex].into())
                    .coords
            })
            .collect(),
    }
}

fn opposing_mesh_faces(
    model: &Model,
    [left, right]: [usize; 2],
    [p, q]: [&Pose; 2],
    [first, second]: [Vec3; 2],
    direction: Vec3,
) -> Option<(Face, Face)> {
    let incident: Vec<_> = witness_polygons(model, right, q, -direction, second).collect();
    let between = p.rotation.inverse() * q.rotation;
    let mut best = -MULTICCD_FACE_ALIGNMENT;
    let mut result = None;
    for a in witness_polygons(model, left, p, direction, first) {
        for &b in &incident {
            let alignment = a.normal.dot(&(between * b.normal));
            if alignment < best {
                result = Some((a, b));
                best = alignment;
            }
        }
    }
    let (a, b) = result?;
    Some((mesh_face(model, left, p, a), mesh_face(model, right, q, b)))
}

fn face(model: &Model, geom: usize, pose: &Pose, direction: Vec3, tolerance: f64) -> Option<Face> {
    // Recover the planar feature indicated by the penetration direction.
    let geom = &model.geoms[geom];
    let local = pose.rotation.inverse_transform_vector(&direction);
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
        *vertex = pose.translation.vector + pose.rotation * *vertex;
    }
    Some(Face {
        normal: pose.rotation * normal,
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

fn clip(reference: &Face, mut polygon: Vec<Vec3>) -> Vec<Vec3> {
    let mut clipped = Vec::new();
    for (start, inside) in side_planes(reference) {
        for (&p, &q) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            let a = inside.dot(&(p - start));
            let b = inside.dot(&(q - start));
            if (a < 0. && b > 0.) || (a > 0. && b < 0.) {
                clipped.push(p + a / (a - b) * (q - p));
            }
            if b >= 0. {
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
                        unmatched.swap_remove(index.unwrap());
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
