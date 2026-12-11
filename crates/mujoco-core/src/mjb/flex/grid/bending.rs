//! Compile bending across shared edges of the box's quadrilateral shell faces.

use std::collections::BTreeMap;

use super::{GridBend, GridElement, Lattice, Vec3};

struct Side {
    face: usize,
    edge: usize,
    sample: [f64; 2],
    normal: Vec3,
    across: f64,
    along: f64,
}

impl Lattice {
    pub(super) fn bending(
        &self,
        elements: &[GridElement],
        span: Vec3,
        rigidity: f64,
    ) -> Vec<GridBend> {
        let order = self.order;
        let far = order * (order + 1);
        let corners = [
            [0, order],
            [far, far + order],
            [0, far],
            [order, far + order],
        ];
        let mut neighbors = BTreeMap::<[usize; 2], Side>::new();
        let mut hinges = Vec::new();
        for element in elements {
            let normal = element.normal.unwrap();
            let axes = [(normal + 1) % 3, (normal + 2) % 3];
            for (edge, corners) in corners.into_iter().enumerate() {
                let across = edge / 2;
                let mut sample = [0.5; 2];
                sample[across] = (edge % 2) as f64;
                let mut normal_vector = Vec3::zeros();
                normal_vector[normal] = 1.;
                let side = Side {
                    face: element.index,
                    edge,
                    sample,
                    normal: normal_vector,
                    across: span[axes[across]],
                    along: span[axes[1 - across]],
                };
                let mut key = corners.map(|node| element.nodes[node]);
                key.sort_unstable();
                if let Some(first) = neighbors.remove(&key) {
                    let samples = [first.sample, side.sample];
                    hinges.push((
                        (first.face, first.edge),
                        GridBend {
                            faces: [first.face, side.face],
                            samples,
                            derivatives: samples.map(|sample| self.face_derivatives(sample)),
                            stiffness: rigidity * (0.5 * (first.along + side.along))
                                / (0.5 * (first.across + side.across)).max(1e-12),
                            reference_jump: first.normal - side.normal,
                        },
                    ));
                } else {
                    neighbors.insert(key, side);
                }
            }
        }
        debug_assert!(neighbors.is_empty());
        hinges.sort_unstable_by_key(|(order, _)| *order);
        hinges.into_iter().map(|(_, hinge)| hinge).collect()
    }
}
