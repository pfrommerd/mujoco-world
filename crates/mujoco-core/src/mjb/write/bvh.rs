use super::{Image, Model, Vec3, geom_inertial_bounds};
use crate::{mjb::FlexBvhNode, mjcf::{BodyBvh, BodyBvhNode, MeshRayNode, MeshRayNodeKind}};

struct ElementBounds {
    id: usize,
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

fn append_body_node(nodes: &mut Vec<BodyBvhNode>, elements: &mut [ElementBounds]) {
    let (min, max) = bounds(elements);
    let center = (min + max) * 0.5;
    let half = (max - min) * 0.5;
    let bounds = [center.x, center.y, center.z, half.x, half.y, half.z];
    if elements.len() == 1 {
        nodes.push(BodyBvhNode { bounds, children: [None; 2], geom: Some(elements[0].id) });
        return;
    }

    let mut axis = 0;
    for i in 1..3 {
        if half[i] >= half[axis] + 0.5e-14 {
            axis = i;
        }
    }
    let mid = elements.len() / 2;
    elements.select_nth_unstable_by(mid, |a, b| {
        (a.min[axis] + a.max[axis])
            .total_cmp(&(b.min[axis] + b.max[axis]))
            .then(a.id.cmp(&b.id))
    });
    let left = nodes.len() + 1;
    nodes.push(BodyBvhNode { bounds, children: [Some(left), Some(left + 2 * mid - 1)], geom: None });
    let (first, second) = elements.split_at_mut(mid);
    append_body_node(nodes, first);
    append_body_node(nodes, second);
}

pub(super) fn write_mesh(image: &mut Image, nodes: &[MeshRayNode], address: usize) -> usize {
    image.int("mesh_bvhadr", if nodes.is_empty() { -1 } else { address as i32 });
    image.int("mesh_bvhnum", nodes.len() as i32);

    // Compiled children are tree-local indices in preorder.
    let mut depths = vec![0; nodes.len()];
    for (index, node) in nodes.iter().enumerate() {
        let center = (node.min + node.max) * 0.5;
        let half = (node.max - node.min) * 0.5;
        image.int("bvh_depth", depths[index]);
        image.doubles("bvh_aabb", &[center.x, center.y, center.z, half.x, half.y, half.z]);
        match node.kind {
            MeshRayNodeKind::Face(face) => {
                image.int("bvh_nodeid", face as i32);
                image.integers("bvh_child", &[-1, -1]);
            }
            MeshRayNodeKind::Branch(children) => {
                let depth = depths[index] + 1;
                for child in children.into_iter().flatten() {
                    depths[child] = depth;
                }
                image.int("bvh_nodeid", -1);
                image.integers("bvh_child", &children.map(|child| child.map_or(-1, |id| id as i32)));
            }
        }
    }
    nodes.len()
}

pub(crate) fn compile_body_bvhs(model: &Model) -> Vec<BodyBvh> {
    let mut bounds_by_body = Vec::with_capacity(model.bodies.len());
    bounds_by_body.resize_with(model.bodies.len(), Vec::new);
    let mut margins = vec![0_f64; model.bodies.len()];
    for (id, geom) in model.geoms.iter().enumerate() {
        margins[geom.body] = margins[geom.body].max(geom.softness.margin + geom.gap);
        if geom.contype != 0 || geom.conaffinity != 0 {
            let (min, max) = geom_inertial_bounds(model, geom);
            bounds_by_body[geom.body].push(ElementBounds { id, min, max });
        }
    }
    bounds_by_body.into_iter().zip(margins).map(|(mut elements, margin)| {
        let mut nodes = Vec::new();
        if !elements.is_empty() {
            append_body_node(&mut nodes, &mut elements);
        }
        BodyBvh { margin, nodes }
    }).collect()
}

pub(super) fn write_bodies(image: &mut Image, model: &Model) -> usize {
    let mut address = 0;
    for body in &model.body_bvh {
        let nodes = &body.nodes;
        image.int("body_bvhadr", if nodes.is_empty() { -1 } else { address as i32 });
        image.int("body_bvhnum", nodes.len() as i32);
        image.doubles("body_margin", &[body.margin]);
        let mut depths = vec![0; nodes.len()];
        for (index, node) in nodes.iter().enumerate() {
            image.int("bvh_depth", depths[index]);
            image.doubles("bvh_aabb", &node.bounds);
            image.int("bvh_nodeid", node.geom.map_or(-1, |geom| geom as i32));
            image.integers("bvh_child", &node.children.map(|child| child.map_or(-1, |id| id as i32)));
            let depth = depths[index] + 1;
            for child in node.children.into_iter().flatten() {
                depths[child] = depth;
            }
        }
        address += nodes.len();
    }
    address
}

pub(super) fn write_flex(image: &mut Image, nodes: &[FlexBvhNode], address: usize) -> usize {
    image.int("flex_bvhadr", if nodes.is_empty() { -1 } else { address as i32 });
    image.int("flex_bvhnum", nodes.len() as i32);

    let mut depths = vec![0; nodes.len()];
    for (index, &node) in nodes.iter().enumerate() {
        image.int("bvh_depth", depths[index]);
        match node {
            FlexBvhNode::Element(element) => {
                image.int("bvh_nodeid", element as i32);
                image.integers("bvh_child", &[-1, -1]);
            }
            FlexBvhNode::Branch(children) => {
                let depth = depths[index] + 1;
                for child in children {
                    depths[child] = depth;
                }
                image.int("bvh_nodeid", -1);
                image.integers("bvh_child", &children.map(|child| child as i32));
            }
        }
    }
    nodes.len()
}
