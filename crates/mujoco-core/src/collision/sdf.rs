use super::{Contact, Pose, Shape, Vec3};
use crate::mjcf::Model;

pub(crate) const MAX_PAIR: usize = 50;

pub(crate) fn flex_bvh_elements(
    nodes: &[crate::mjb::FlexBvhNode],
    elements: &[usize],
    positions: &[Vec3],
    radius: f64,
    pose: Pose,
    field: &crate::mjcf::sdf::Surface,
    midphase: bool,
) -> Vec<usize> {
    use crate::mjb::FlexBvhNode::{Branch, Element};
    let mut bounds = vec![(Vec3::zeros(), Vec3::zeros()); nodes.len()];
    if midphase {
        for (index, &node) in nodes.iter().enumerate().rev() {
            bounds[index] = match node {
                Element(element) => {
                    let offset = 3 * element;
                    let a = positions[elements[offset]];
                    let b = positions[elements[offset + 1]];
                    let c = positions[elements[offset + 2]];
                    let pad = Vec3::repeat(radius);
                    (a.inf(&b).inf(&c) - pad, a.sup(&b).sup(&c) + pad)
                }
                Branch([left, right]) => (
                    bounds[left].0.inf(&bounds[right].0),
                    bounds[left].1.sup(&bounds[right].1),
                ),
            };
        }
    }
    let mut visible = Vec::new();
    let mut pending = vec![0];
    while let Some(index) = pending.pop() {
        let (min, max) = bounds[index];
        let center = pose.inverse_transform_point(&((min + max) * 0.5).into()).coords;
        if field.distance(center) < (max - min).norm() * 0.5 {
            match nodes[index] {
                Element(element) => visible.push(element),
                Branch(children) => pending.extend(children),
            }
        }
    }
    visible
}

pub(crate) fn flex_triangle_contacts(
    model: &Model,
    id: usize,
    pose: Pose,
    vertices: [Vec3; 3],
    deepest_only: bool,
    limit: usize,
    accepted: &mut Vec<Vec3>,
    mut add: impl FnMut(Contact),
) -> bool {
    let field = model.geoms[id].sdf.as_ref().unwrap();
    let corners = vertices.map(|p| pose.inverse_transform_point(&p.into()).coords);
    let candidates = triangle_candidates(model, field, corners).take(MAX_PAIR);
    let contact = |(p, distance): (Vec3, f64)| {
        let normal = pose.rotation * field.gradient(p).try_normalize(1e-15)?;
        Some(Contact {
            normal,
            distance,
            point: pose.transform_point(&p.into()).coords - 0.5 * distance * normal,
        })
    };
    let mut record = |candidate: (Vec3, f64)| {
        if accepted.iter().any(|previous| (previous - candidate.0).norm() < 1e-15) {
            return false;
        }
        let Some(hit) = contact(candidate) else {
            return false;
        };
        accepted.push(candidate.0);
        add(hit);
        true
    };
    if deepest_only {
        if let Some(candidate) = candidates.min_by(|a, b| a.1.total_cmp(&b.1)) {
            record(candidate);
            return true;
        }
        return false;
    }
    let mut added = 0;
    for candidate in candidates {
        if record(candidate) {
            added += 1;
        }
        if added == limit {
            break;
        }
    }
    false
}

fn halton(mut i: i32, base: i32) -> f64 {
    let mut x = 0.;
    let mut weight = 1.;
    while i > 0 {
        weight /= base as f64;
        x += weight * (i % base) as f64;
        i /= base;
    }
    x
}

pub(crate) fn gradient(f: &impl Fn(Vec3) -> f64, p: Vec3) -> Vec3 {
    Vec3::from_fn(|i, _| {
        let mut delta = Vec3::zeros();
        delta[i] = 1e-6;
        (f(p + delta) - f(p - delta)) / 2e-6
    })
}

fn triangle_intersects(corners: [Vec3; 3], distance: impl Fn(Vec3) -> f64) -> bool {
    let [a, b, c] = corners;
    let centroid = (a + b + c) / 3.;
    let centroid_distance = distance(centroid);
    let height = centroid_distance / 10.;
    let centroid_test = || {
        let radius = corners
            .iter()
            .map(|p| (p - centroid).norm())
            .fold(0., f64::max);
        centroid_distance < radius
    };
    if height.abs() < 0.1 {
        return centroid_test();
    }
    let Some(normal) = (b - a).cross(&(c - a)).try_normalize(1e-15) else {
        return centroid_test();
    };
    // The lifted triangle defines a tetrahedron whose circumsphere bounds the face.
    let lifted = centroid + height * normal;
    let [u, v, w] = corners.map(|p| p - lifted);
    let cross = v.cross(&w);
    let denominator = 2. * u.dot(&cross);
    if denominator.abs() < 1e-15 {
        return centroid_test();
    }
    let center = (u.norm_squared() * cross
        + v.norm_squared() * w.cross(&u)
        + w.norm_squared() * u.cross(&v))
        / denominator;
    distance(lifted + center) < center.norm()
}

fn triangle_candidates<'a>(
    model: &'a Model,
    field: &'a crate::mjcf::sdf::Surface,
    corners: [Vec3; 3],
) -> impl Iterator<Item = (Vec3, f64)> + 'a {
    let samples = if triangle_intersects(corners, |point| field.distance(point)) {
        model.sdf_initpoints.max(1)
    } else {
        0
    };
    (1..=samples).filter_map(move |sample| {
        let (mut u, mut v) = (halton(sample, 2), halton(sample, 3));
        if u + v > 1. {
            (u, v) = (1. - u, 1. - v);
        }
        let mut p = (1. - u - v) * corners[0] + u * corners[1] + v * corners[2];
        for iteration in 0..model.sdf_iterations {
            let gradient = field.gradient(p);
            let target = corners
                .iter()
                .min_by(|a, b| gradient.dot(a).total_cmp(&gradient.dot(b)))
                .unwrap();
            p += (*target - p) * (2. / (iteration + 2) as f64);
        }
        let distance = field.distance(p);
        (distance.is_finite() && distance < 0.).then_some((p, distance))
    })
}

fn mesh_contacts(
    model: &Model,
    mesh: usize,
    field: &crate::mjcf::sdf::Surface,
    field_pose: Pose,
    mesh_pose: Pose,
    mesh_first: bool,
    mut add: impl FnMut(Contact),
) {
    use crate::mjcf::MeshRayNodeKind;
    let transform = field_pose.inverse() * mesh_pose;
    let nodes = &model.mesh_frames[mesh].ray_bvh;
    let mesh = &model.meshes[mesh];
    if nodes.is_empty() {
        return;
    }

    let mut candidates = 0;
    let mut accepted: Vec<Vec3> = Vec::new();
    let mut stack = vec![0];
    while let Some(index) = stack.pop() {
        let node = &nodes[index];
        let center = transform
            .transform_point(&((node.min + node.max) * 0.5).into())
            .coords;
        if field.distance(center) >= (node.max - node.min).norm() * 0.5 {
            continue;
        }
        let face = match node.kind {
            MeshRayNodeKind::Branch(children) => {
                stack.extend(children.into_iter().flatten());
                continue;
            }
            MeshRayNodeKind::Face(face) => face,
        };
        let corners = mesh.faces[face].map(|v| {
            transform
                .transform_point(&mesh.vertices[v as usize].into())
                .coords
        });
        for (p, distance) in triangle_candidates(model, field, corners) {
            candidates += 1;
            if !accepted.iter().any(|previous| (previous - p).norm() < 1e-15)
                && let Some(outward) = field.gradient(p).try_normalize(1e-15)
            {
                let normal = field_pose.rotation * outward;
                accepted.push(p);
                add(Contact {
                    normal: if mesh_first { -normal } else { normal },
                    distance,
                    point: field_pose.transform_point(&p.into()).coords - 0.5 * distance * normal,
                });
            }
            if candidates == MAX_PAIR {
                return;
            }
        }
    }
}

fn descent_step(
    point: Vec3,
    gradient: Vec3,
    value: f64,
    objective: impl Fn(Vec3) -> f64,
) -> Option<Vec3> {
    let squared = gradient.norm_squared();
    let mut step = 1.;
    loop {
        let candidate = point - step * gradient;
        let change = objective(candidate) - value;
        if step <= 1e-4 || change <= -0.1 * step * squared {
            return (change <= 0.).then_some(candidate);
        }
        step *= 0.5;
    }
}

pub(crate) fn collide(
    model: &Model,
    ids: [usize; 2],
    poses: [Pose; 2],
    mut add: impl FnMut(Contact),
) -> bool {
    let [a, b] = ids.map(|i| &model.geoms[i]);
    if a.sdf.is_none() && b.sdf.is_none() {
        return false;
    }
    for i in 0..2 {
        if [a, b][i].sdf.is_some() {
            continue;
        }
        match [a, b][i].shape {
            Shape::Plane => return false,
            Shape::Mesh(id) => {
                let field_pose = poses[1 - i];
                let field = [a, b][1 - i].sdf.as_ref().unwrap();
                mesh_contacts(model, id, field, field_pose, poses[i], i == 0, &mut add);
                return true;
            }
            Shape::HeightField(_) => return true,
            _ => {}
        }
    }
    let mut low = Vec3::repeat(f64::NEG_INFINITY);
    let mut high = Vec3::repeat(f64::INFINITY);
    let inv = poses.map(|pose| pose.inverse());
    // Upstream intersects the compiled boxes in the lower geom type's frame.
    let first = usize::from(a.mujoco_type() > b.mujoco_type());
    for (i, id) in ids.into_iter().enumerate() {
        let [x, y, z, u, v, w] = model.geom_bounds(id).0;
        let local = if i == first {
            Pose::identity()
        } else {
            inv[first] * poses[i]
        };
        let center = local.translation.vector + local.rotation * Vec3::new(x, y, z);
        let half = local.rotation.to_rotation_matrix().matrix().abs() * Vec3::new(u, v, w);
        low = low.sup(&(center - half));
        high = high.inf(&(center + half));
    }
    if (high - low).min() < 0. {
        return true;
    }
    let distance = |i: usize, p: Vec3| {
        let local = inv[i].translation.vector + inv[i].rotation * p;
        let geom = &model.geoms[ids[i]];
        match &geom.sdf {
            Some(field) => field.distance(local),
            None => primitive_distance(geom.shape, geom.size, local),
        }
    };
    let field_gradient = |i: usize, p: Vec3| {
        let local = inv[i].transform_point(&p.into()).coords;
        let geom = &model.geoms[ids[i]];
        let gradient = match &geom.sdf {
            Some(field) => field.gradient(local),
            None => primitive_gradient(geom.shape, geom.size, local),
        };
        poses[i].rotation * gradient
    };
    let mut points = Vec::new();
    'samples: for j in 0..model.sdf_initpoints {
        let sample = Vec3::new(halton(j, 2), halton(j, 3), halton(j, 5));
        let local = low + (high - low).component_mul(&sample);
        let mut p = poses[first].transform_point(&local.into()).coords;
        // Minimize the collision potential, then descend once on the intersection.
        for intersection in [false, true] {
            let objective = |x| {
                let (a, b) = (distance(0, x), distance(1, x));
                if intersection {
                    a.max(b)
                } else {
                    a + b + a.max(b).abs()
                }
            };
            for _ in 0..if intersection {
                1
            } else {
                model.sdf_iterations
            } {
                let distances = [distance(0, p), distance(1, p)];
                let active = if distances[0] == distances[1] {
                    first
                } else {
                    usize::from(distances[1] > distances[0])
                };
                let outer = distances[active];
                let g = if intersection {
                    field_gradient(active, p)
                } else {
                    let sign = if outer > 0. { 1. } else { -1. };
                    let gradients = [field_gradient(0, p), field_gradient(1, p)];
                    gradients[0] + gradients[1] + sign * gradients[active]
                };
                let value = if intersection {
                    outer
                } else {
                    distances[0] + distances[1] + outer.abs()
                };
                if g.iter().any(|component| !component.is_finite() || component.abs() > 1e10) {
                    if intersection {
                        continue 'samples;
                    }
                    break;
                }
                let Some(next) = descent_step(p, g, value, objective) else {
                    break;
                };
                p = next;
            }
        }
        let depth = distance(0, p).max(distance(1, p));
        if depth > 0. || points.iter().any(|q: &Vec3| (p - q).norm() < 1e-15) {
            continue;
        }
        let normal = |i| field_gradient(i, p).try_normalize(1e-15).unwrap_or_default();
        if let Some(normal) = (normal(0) - normal(1)).try_normalize(1e-15) {
            points.push(p);
            add(Contact {
                point: p + 0.5 * depth * normal,
                normal,
                distance: depth,
            });
            if points.len() == MAX_PAIR {
                break;
            }
        }
    }
    true
}
pub(crate) fn primitive_distance(shape: Shape, size: Vec3, point: Vec3) -> f64 {
    match shape {
        Shape::Plane => point.z,
        Shape::Sphere => point.norm() - size.x,
        Shape::Capsule => {
            let z = point.z - point.z.clamp(-size.y, size.y);
            Vec3::new(point.x, point.y, z).norm() - size.x
        }
        Shape::Ellipsoid => {
            let scaled = point.component_div(&size);
            let radius = scaled.norm();
            let slope = scaled.component_div(&size).norm();
            if slope < 1e-15 {
                -size.min()
            } else {
                radius * (radius - 1.) / slope
            }
        }
        Shape::Cylinder => {
            let radial = point.x.hypot(point.y) - size.x;
            let vertical = point.z.abs() - size.y;
            radial.max(vertical).min(0.) + radial.max(0.).hypot(vertical.max(0.))
        }
        Shape::Box => {
            let offset = point.abs() - size;
            if offset.max() >= 0. {
                offset.sup(&Vec3::zeros()).norm()
            } else {
                // Within the box, upstream uses a radial field instead of the nearest face.
                let radial = size.component_div(&-offset).normalize();
                -(-offset).component_div(&radial).min()
            }
        }
        _ => unreachable!(),
    }
}

fn primitive_gradient(shape: Shape, size: Vec3, point: Vec3) -> Vec3 {
    // Upstream supplies a deterministic direction at nonsmooth box and
    // cylinder features, where finite differences can average distinct faces.
    let signs = point.map(|x| if x < 0. { -1. } else { 1. });
    let normalize = |v: Vec3| v.try_normalize(1e-15).unwrap_or_default();
    match shape {
        Shape::Plane => Vec3::z(),
        Shape::Sphere => normalize(point),
        Shape::Capsule => normalize(Vec3::new(
            point.x,
            point.y,
            point.z - point.z.clamp(-size.y, size.y),
        )),
        Shape::Box => {
            let offset = point.abs() - size;
            if offset.max() < 0. {
                normalize(size.component_div(&-offset)).component_mul(&signs)
            } else {
                let outside = offset.sup(&Vec3::zeros());
                let outward = if outside.norm_squared() > 0. {
                    outside
                } else {
                    offset.map(|gap| if gap == 0. { 1. } else { 0. })
                };
                normalize(outward).component_mul(&signs)
            }
        }
        Shape::Ellipsoid => {
            let scaled = point.component_div(&size);
            let slope = scaled.component_div(&size);
            let radius = scaled.norm();
            let norm = slope.norm();
            if radius < 1e-15 || norm < 1e-15 {
                return Vec3::zeros();
            }
            let slope_derivative = slope.component_div(&size.component_mul(&size));
            normalize(
                slope * ((2. * radius - 1.) / (radius * norm))
                    - slope_derivative * (radius * (radius - 1.) / norm.powi(3)),
            )
        }
        Shape::Cylinder => {
            let radial = Vec3::new(point.x, point.y, 0.);
            let vertical = Vec3::z() * (point.z / point.z.abs().max(1e-10));
            let side = radial.norm() - size.x;
            let cap = point.z.abs() - size.y;
            if side.max(cap) < 0. {
                if side > cap {
                    normalize(radial)
                } else {
                    vertical
                }
            } else {
                let (side, cap) = (side.max(0.), cap.max(0.));
                (normalize(radial) * side + vertical * cap) / side.hypot(cap).max(1e-10)
            }
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangle_culling_uses_the_lifted_sphere_for_large_centroid_distances() {
        let corners = [
            Vec3::new(-1., 0., 1.1),
            Vec3::new(1., 0., 1.1),
            Vec3::new(0., 1., 1.1),
        ];
        assert!(triangle_intersects(corners, |p| p.z));
        assert!(!triangle_intersects(corners, |p| p.z + 3.));
    }

    #[test]
    fn descent_accepts_an_improving_final_step_at_the_search_limit() {
        let final_step = 1. / 16384.;
        let curvature = 1.9 / final_step;
        let value = 0.025 * final_step;
        let objective = |p: Vec3| value + p.x + 0.5 * curvature * p.x * p.x;
        let point = descent_step(Vec3::zeros(), Vec3::x(), value, objective).unwrap();
        assert_eq!(point.x, -final_step);
        assert!(objective(point) < 0.);
    }

    #[test]
    fn primitive_sdf_gradients_select_boundary_directions() {
        let size = Vec3::repeat(1.);
        let center = primitive_gradient(Shape::Box, size, Vec3::zeros());
        assert_eq!(center, Vec3::repeat(1.).normalize());
        let corner = primitive_gradient(Shape::Box, size, Vec3::new(-1., 1., 0.));
        assert_eq!(corner, Vec3::new(-1., 1., 0.).normalize());
        let axis = primitive_gradient(Shape::Cylinder, size, Vec3::zeros());
        assert_eq!(axis, Vec3::zeros());
    }

    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    #[test]
    fn flex_sdf_contacts_require_triangles() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::{Assets, Model as RustModel, backends::native::Model as NativeModel};
        let assets = Assets::new();
        for (dim, points, element, expected) in [
            (1, ".2 0 0 .22 0 0", "0 1", 0),
            (2, ".2 0 0 .22 0 0 .2 .02 0", "0 1 2", 1),
            (3, ".2 0 0 .22 0 0 .2 .02 0 .2 0 .02", "0 1 2 3", 0),
        ] {
            let xml = format!(r#"<mujoco>
                <option sdf_iterations="0" sdf_initpoints="8"/>
                <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
                <asset><mesh name="ring"><plugin instance="ring"/></mesh></asset>
                <worldbody>
                    <geom type="sdf" mesh="ring"><plugin instance="ring"/></geom>
                    <flexcomp name="flex" type="direct" dim="{dim}" point="{points}"
                              element="{element}" radius=".002" mass=".1">
                        <contact selfcollide="none"/>
                    </flexcomp>
                </worldbody>
            </mujoco>"#);
            let rust_model = RustModel::from_xml(&xml, &assets).unwrap();
            let native_model = NativeModel::from_xml(&xml, &assets).unwrap();
            let mut rust = rust_model.make_data().unwrap();
            let mut native = native_model.make_data().unwrap();
            rust.forward().unwrap();
            native.forward().unwrap();
            assert_eq!(native.ncon(), expected, "dimension {dim}");
            assert_eq!(rust.ncon(), expected, "dimension {dim}");
            if dim == 2 {
                let mut bytes = native_model.to_hermetic_mjb().unwrap();
                let image = crate::mjb_bundle::File::read(&bytes).unwrap();
                let address =
                    image.arrays["flex_bvhadr"].as_ptr() as usize - bytes.as_ptr() as usize;
                let count =
                    image.arrays["flex_bvhnum"].as_ptr() as usize - bytes.as_ptr() as usize;
                bytes[address..address + 4].copy_from_slice(&(-1_i32).to_le_bytes());
                bytes[count..count + 4].copy_from_slice(&0_i32.to_le_bytes());

                let imported = RustModel::from_bytes("flex.mjb", &bytes, &assets).unwrap();
                let native_imported = NativeModel::from_bytes("flex.mjb", &bytes, &assets).unwrap();
                let exported = imported.to_hermetic_mjb().unwrap();
                let roundtrip = RustModel::from_bytes("flex.mjb", &exported, &assets).unwrap();
                let mut native = native_imported.make_data().unwrap();
                native.forward().unwrap();
                assert_eq!(native.ncon(), 6);
                for model in [&imported, &roundtrip] {
                    let mut data = model.make_data().unwrap();
                    data.forward().unwrap();
                    assert_eq!(data.ncon(), native.ncon());
                }
            }
        }
    }

    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    #[test]
    fn flex_sdf_bvh_deduplicates_shared_element_contacts() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::{Assets, Model as RustModel, backends::native::Model as NativeModel};
        let xml = r#"<mujoco>
            <option sdf_iterations="1" sdf_initpoints="8"/>
            <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
            <asset><mesh name="ring"><plugin instance="ring"/></mesh></asset>
            <worldbody>
                <geom type="sdf" mesh="ring"><plugin instance="ring"/></geom>
                <flexcomp name="flex" type="direct" dim="2" radius=".002" mass=".1"
                    point=".38 0 0 .42 .01 0 .42 0 .01 .42 -.01 0" element="0 1 2 0 2 3">
                    <contact selfcollide="none"/>
                </flexcomp>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let native_source = NativeModel::from_xml(xml, &assets).unwrap();
        let rust_source = RustModel::from_xml(xml, &assets).unwrap();
        let rust_bytes = rust_source.to_hermetic_mjb().unwrap();
        let rust_import = RustModel::from_bytes("flex.mjb", &rust_bytes, &assets).unwrap();
        let mut native = native_source.make_data().unwrap();
        native.forward().unwrap();
        assert_eq!(native.ncon(), 1);
        let expected_sides = native.contact_spec(0).unwrap().sides;
        for model in [&rust_source, &rust_import] {
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            assert_eq!(data.ncon(), 1);
            assert_eq!(data.contact_spec(0).unwrap().sides, expected_sides);
        }

        let mut bytes = native_source.to_hermetic_mjb().unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let address = image.arrays["flex_bvhadr"].as_ptr() as usize - bytes.as_ptr() as usize;
        let count = image.arrays["flex_bvhnum"].as_ptr() as usize - bytes.as_ptr() as usize;
        let root = image.int("flex_bvhadr", 0).unwrap() as usize;
        let leaf = image.arrays["bvh_nodeid"].as_ptr() as usize - bytes.as_ptr() as usize + 4 * root;
        for (root_id, expected) in [(None, 1), (Some(0_i32), 1), (Some(1_i32), 1), (None, 2)] {
            if let Some(id) = root_id {
                bytes[leaf..leaf + 4].copy_from_slice(&id.to_le_bytes());
            } else if expected == 2 {
                bytes[address..address + 4].copy_from_slice(&(-1_i32).to_le_bytes());
                bytes[count..count + 4].copy_from_slice(&0_i32.to_le_bytes());
            }
            let native = NativeModel::from_bytes("flex.mjb", &bytes, &assets).unwrap();
            let rust = RustModel::from_bytes("flex.mjb", &bytes, &assets).unwrap();
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.forward().unwrap();
            rust.forward().unwrap();
            assert_eq!(native.ncon(), expected);
            assert_eq!(rust.ncon(), expected);
            if let Some(id) = root_id {
                let side = crate::ContactSide::FlexElement { flex: 0, element: id as usize };
                assert!(native.contact_spec(0).unwrap().sides.contains(&side));
                assert!(rust.contact_spec(0).unwrap().sides.contains(&side));
            }
        }
    }

    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    #[test]
    fn mesh_sdf_contacts_sample_multiple_triangle_points() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::{Assets, Model as RustModel, backends::native::Model as NativeModel};
        let xml = r#"<mujoco>
            <option sdf_iterations="0" sdf_initpoints="60"/>
            <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
            <asset>
                <mesh name="ring"><plugin instance="ring"/></mesh>
                <mesh name="tetra" vertex="0 0 0 .02 0 0 0 .02 0 0 0 .02"/>
            </asset>
            <worldbody>
                <geom type="sdf" mesh="ring"><plugin instance="ring"/></geom>
                <body pos=".2 0 0"><freejoint/><geom type="mesh" mesh="tetra"/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let rust_model = RustModel::from_xml(xml, &assets).unwrap();
        let native_model = NativeModel::from_xml(xml, &assets).unwrap();
        let mut rust = rust_model.make_data().unwrap();
        let mut native = native_model.make_data().unwrap();
        rust.forward().unwrap();
        native.forward().unwrap();
        assert!((40..=MAX_PAIR).contains(&native.ncon()));
        assert!((40..=MAX_PAIR).contains(&rust.ncon()));
    }

    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    #[test]
    fn sdf_contacts_respect_imported_geom_aabbs() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::{Assets, Model as RustModel, backends::native::Model as NativeModel};
        let xml = r#"<mujoco>
            <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
            <asset><mesh name="ring"><plugin instance="ring"/></mesh></asset>
            <worldbody>
                <geom name="field" type="sdf" mesh="ring"><plugin instance="ring"/></geom>
                <body pos=".16 0 0"><freejoint/><geom name="ball" size=".06"/></body>
            </worldbody>
            <contact><pair geom1="field" geom2="ball"/></contact>
        </mujoco>"#;
        let assets = Assets::new();
        let source = NativeModel::from_xml(xml, &assets).unwrap();
        let ball = source.geom_id("ball").unwrap();
        let mut bytes = source.to_hermetic_mjb().unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let offset = image.arrays["geom_aabb"].as_ptr() as usize - bytes.as_ptr() as usize;
        let center = offset + 6 * 8 * ball;
        for expected in [true, false] {
            let rust_model = RustModel::from_bytes("aabb.mjb", &bytes, &assets).unwrap();
            let native_model = NativeModel::from_bytes("aabb.mjb", &bytes, &assets).unwrap();
            let mut rust = rust_model.make_data().unwrap();
            let mut native = native_model.make_data().unwrap();
            rust.forward().unwrap();
            native.forward().unwrap();
            assert_eq!(native.ncon() > 0, expected);
            assert_eq!(rust.ncon() > 0, expected);
            bytes[center..center + 8].copy_from_slice(&2_f64.to_le_bytes());
        }
    }

    #[test]
    fn sphere_passes_through_hole_and_contacts_inner_wall() {
        let model = Model::from_xml(
            r#"<mujoco>
<extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
<asset><mesh name="ring"><plugin instance="ring"/></mesh></asset>
<worldbody><geom type="sdf" mesh="ring"><plugin instance="ring"/></geom>
<body><freejoint/><geom type="sphere" size=".06"/></body></worldbody></mujoco>"#,
            &crate::Assets::new(),
        )
        .unwrap();
        let contacts = |x| {
            let mut hits = Vec::new();
            assert!(collide(
                &model,
                [0, 1],
                [Pose::identity(), Pose::translation(x, 0., 0.)],
                |c| hits.push(c)
            ));
            hits
        };
        assert!(contacts(0.).is_empty());
        assert!(
            contacts(0.16)
                .iter()
                .any(|c| c.distance < 0. && c.normal.x < -0.9)
        );
    }
}
