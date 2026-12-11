use super::{Image, Model, Vec3, geom_aabb};
use crate::Mesh;

struct ElementBounds {
    id: i32,
    min: Vec3,
    max: Vec3,
}

fn bounds(items: &[ElementBounds]) -> (Vec3, Vec3) {
    items[1..]
        .iter()
        .fold((items[0].min, items[0].max), |(min, max), item| {
            (min.inf(&item.min), max.sup(&item.max))
        })
}

fn write_node(
    image: &mut Image,
    elements: &mut [ElementBounds],
    node: usize,
    depth: i32,
    dynamic: bool,
) {
    let (min, max) = bounds(elements);
    let center = (min + max) / 2.;
    let half = (max - min) / 2.;
    image.int("bvh_depth", depth);
    if !dynamic {
        image.doubles(
            "bvh_aabb",
            &[center.x, center.y, center.z, half.x, half.y, half.z],
        );
    }

    if elements.len() == 1 {
        image.int("bvh_nodeid", elements[0].id);
        image.integers("bvh_child", &[-1, -1]);
        return;
    }

    let axis = half.imax();
    let mid = elements.len() / 2;
    elements.select_nth_unstable_by(mid, |a, b| {
        (a.min[axis] + a.max[axis])
            .total_cmp(&(b.min[axis] + b.max[axis]))
            .then(a.id.cmp(&b.id))
    });
    let (left, right) = elements.split_at_mut(mid);
    // A subtree with n leaves has 2n-1 nodes. Child indices are tree-local.
    let left_node = node + 1;
    let right_node = node + 2 * left.len();
    image.int("bvh_nodeid", -1);
    image.integers("bvh_child", &[left_node as i32, right_node as i32]);
    write_node(image, left, left_node, depth + 1, dynamic);
    write_node(image, right, right_node, depth + 1, dynamic);
}

pub(super) fn write_mesh(image: &mut Image, mesh: &Mesh, address: usize) -> usize {
    if mesh.faces.is_empty() {
        image.int("mesh_bvhadr", -1);
        image.int("mesh_bvhnum", 0);
        return 0;
    }

    let mut faces: Vec<_> = mesh
        .faces
        .iter()
        .enumerate()
        .map(|(face, indices)| {
            let [a, b, c] =
                indices.map(|index| mesh.vertices[index as usize].cast::<f32>().cast::<f64>());
            ElementBounds {
                id: face as i32,
                min: a.inf(&b).inf(&c),
                max: a.sup(&b).sup(&c),
            }
        })
        .collect();
    let nodes = 2 * faces.len() - 1;
    image.int("mesh_bvhadr", address as i32);
    image.int("mesh_bvhnum", nodes as i32);
    write_node(image, &mut faces, 0, 0, false);
    nodes
}

pub(super) fn write_bodies(image: &mut Image, model: &Model) -> usize {
    let mut by_body: Vec<Vec<_>> = vec![Vec::new(); model.bodies.len()];
    for (id, geom) in model.geoms.iter().enumerate() {
        if geom.contype != 0 || geom.conaffinity != 0 {
            by_body[geom.body].push((id, geom));
        }
    }
    let mut address = 0;
    for (body, geoms) in model.bodies.iter().zip(by_body) {
        if geoms.is_empty() {
            image.int("body_bvhadr", -1);
            image.int("body_bvhnum", 0);
            continue;
        }
        let inverse = body.inertia.rotation.inverse();
        let mut elements: Vec<_> = geoms
            .into_iter()
            .map(|(id, geom)| {
                let [x, y, z, hx, hy, hz] = geom_aabb(model, geom);
                let center = inverse
                    * (geom.pose.transform_point(&Vec3::new(x, y, z).into()).coords
                        - body.inertia.center);
                let rotation = (inverse * geom.pose.rotation).to_rotation_matrix();
                let half = (rotation.matrix().abs() * Vec3::new(hx, hy, hz))
                    .map(|extent| extent.max(1e-14));
                ElementBounds {
                    id: id as i32,
                    min: center - half,
                    max: center + half,
                }
            })
            .collect();
        let count = 2 * elements.len() - 1;
        image.int("body_bvhadr", address as i32);
        image.int("body_bvhnum", count as i32);
        write_node(image, &mut elements, 0, 0, false);
        address += count;
    }
    address
}

pub(super) fn write_flex(
    image: &mut Image,
    flex: &crate::mjb::EdgeFlex,
    positions: &[Vec3],
    address: usize,
) -> usize {
    let width = flex.info.dimension as usize + 1;
    let mut elements = Vec::new();
    if flex.contact.masks != [0, 0] {
        for (id, indices) in flex.elements.chunks_exact(width).enumerate() {
            if width == 4 && flex.layers[id] >= flex.contact.active_layers {
                continue;
            }
            let first = positions[indices[0]];
            let (min, max) = indices[1..].iter().fold((first, first), |(min, max), &v| {
                (min.inf(&positions[v]), max.sup(&positions[v]))
            });
            elements.push(ElementBounds {
                id: id as i32,
                min,
                max,
            });
        }
    }
    let count = if elements.is_empty() {
        image.int("flex_bvhadr", -1);
        0
    } else {
        image.int("flex_bvhadr", address as i32);
        write_node(image, &mut elements, 0, 0, true);
        2 * elements.len() - 1
    };
    image.int("flex_bvhnum", count as i32);
    count
}
