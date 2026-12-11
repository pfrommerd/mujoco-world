//! Vertex ordering consumed by MuJoCo's sparse effective-metric factorization.
use std::collections::{BTreeMap, BTreeSet};

use super::Model;
use crate::{JointKind, mjcf::Vec3};

const MAX_FACTOR_VERTICES: usize = 8192;

pub(crate) fn vertices(model: &Model) -> Vec<i32> {
    if let Some(order) = &model.flex_factor_order {
        return order.clone();
    }
    let direct = model.flexes.iter().enumerate().filter(|(_, flex)| {
        flex.grid.is_none()
            && !flex.is_rigid()
            && (flex.info.dimension >= 2 || !flex.elasticity.rod.is_empty())
    });
    let capacity = direct
        .clone()
        .map(|(_, flex)| flex.vertices.len())
        .sum::<usize>()
        .min(model.nv / 3);
    if capacity == 0 {
        return Vec::new();
    }

    let mut order = vec![-1; capacity];
    if !model
        .flexes
        .iter()
        .any(|flex| flex.grid.is_some() && (flex.has_elasticity() || flex.uses_passive_contact()))
    {
        let mut links = BTreeMap::<usize, BTreeSet<usize>>::new();
        for (id, flex) in direct {
            if !flex.has_elasticity() && !model.has_flex_equality(id) {
                continue;
            }
            let slots: Vec<_> = flex
                .vertices
                .iter()
                .map(|&(id, _)| {
                    let body = &model.bodies[id];
                    let [x, y, z] = &model.joints[body.joints.clone()] else {
                        return None;
                    };
                    (body.ancestors.len() == 3
                        && [x, y, z].iter().zip([Vec3::x(), Vec3::y(), Vec3::z()]).all(
                            |(joint, axis)| joint.kind == JointKind::Slide && *joint.axis == axis,
                        ))
                    .then_some(x.dof)
                })
                .collect();
            for &dof in slots.iter().flatten() {
                links.entry(dof).or_default();
            }
            let mut connect = |vertices: &[usize]| {
                for (index, &left) in vertices.iter().enumerate() {
                    for &right in &vertices[..index] {
                        if let (Some(a), Some(b)) = (slots[left], slots[right])
                            && a != b
                        {
                            links.get_mut(&a).unwrap().insert(b);
                            links.get_mut(&b).unwrap().insert(a);
                        }
                    }
                }
            };
            for (edge, endpoints) in flex.info.edges.iter().enumerate() {
                connect(endpoints);
                if let Some(hinge) = flex.elasticity.bending.get(edge)
                    && let [Some(a), Some(b)] = hinge.opposite
                {
                    connect(&[endpoints[0], endpoints[1], a, b]);
                }
            }
            for hinge in &flex.elasticity.rod {
                let [a, b, c] = hinge.vertices;
                match hinge.kind {
                    crate::mjb::RodBendKind::Single { .. } => connect(&[a, b, c]),
                    crate::mjb::RodBendKind::Pair { last, .. } => connect(&[a, b, c, last]),
                }
            }
        }
        if links.len() <= capacity && links.len() <= MAX_FACTOR_VERTICES {
            order_vertices(&mut order[..links.len()], links);
        }
    }
    order
}

fn order_vertices(output: &mut [i32], mut links: BTreeMap<usize, BTreeSet<usize>>) {
    // Equal-degree vertices begin in DOF order. Updating a neighbor puts it at
    // the front of its degree bucket, matching the native elimination order.
    let mut priority: BTreeMap<_, _> = links.keys().map(|&dof| (dof, dof as isize)).collect();
    let mut degrees: BTreeSet<_> = links
        .iter()
        .map(|(&dof, edges)| (edges.len(), priority[&dof], dof))
        .collect();
    let mut stamp = 0_isize;
    for slot in output.iter_mut().rev() {
        let (_, _, dof) = degrees.pop_first().unwrap();
        *slot = dof as i32;
        let neighbors = links.remove(&dof).unwrap();
        for &neighbor in &neighbors {
            let edges = links.get_mut(&neighbor).unwrap();
            degrees.remove(&(edges.len(), priority[&neighbor], neighbor));
            edges.remove(&dof);
            edges.extend(neighbors.iter().copied().filter(|&other| other != neighbor));
            stamp -= 1;
            priority.insert(neighbor, stamp);
            degrees.insert((edges.len(), stamp, neighbor));
        }
    }
}
