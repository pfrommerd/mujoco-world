use std::collections::BTreeMap;

use nalgebra::{DMatrix, Matrix3};

use super::{Data, Model, Vec3, grid, rod::RodTerms, rod_chain::ChainHinge, snh};
use crate::mjb::{EdgeFlex, FlexGrid, FlexStretch};

type PointJacobian = Vec<(usize, Vec3)>;

impl Data {
    pub(in crate::dynamics) fn add_discrete_flex_terms(
        &mut self,
        model: &Model,
        metric: &mut DMatrix<f64>,
    ) {
        let dt = model.timestep;
        for flex in model.flexes.iter().filter(|flex| flex.has_elasticity()) {
            let spring = if model.springs_enabled { dt } else { 0. };
            let damping = if model.dampers_enabled {
                flex.elasticity.damping
            } else {
                0.
            };
            let scale = dt * (spring + damping);
            if scale == 0. {
                continue;
            }
            if let Some(grid) = &flex.grid {
                self.add_discrete_grid(model, grid, metric, scale, spring);
                continue;
            }

            let points = &self.flex_positions[flex.info.vertices.clone()];
            let jacobians: Vec<PointJacobian> = flex
                .vertices
                .iter()
                .zip(points)
                .map(|(&(body, _), &point)| {
                    model.bodies[body]
                        .ancestors
                        .iter()
                        .map(|&dof| (dof, self.jacobian_column(dof, point).0))
                        .collect()
                })
                .collect();
            for jacobian in &jacobians {
                for &(dof, _) in jacobian {
                    self.discrete_coupled_dofs[dof] = true;
                }
            }
            let chain = flex.elasticity.rod_chain.as_ref().and_then(|chain| {
                self.rod_chain_hinges(model, flex, chain).map(|hinges| {
                    let joints: Vec<_> = chain
                        .joints
                        .iter()
                        .map(|id| id.map(|id| model.joints[id].dof))
                        .collect();
                    (hinges, joints)
                })
            });
            if let Some((_, joints)) = &chain {
                for &dof in joints.iter().flatten() {
                    self.discrete_coupled_dofs[dof] = true;
                }
            }

            let mut assembly = StiffnessAssembly {
                metric,
                force: &mut self.smooth_force,
                velocity: &self.qvel,
                scale,
                spring,
            };
            if let Some((hinges, joints)) = chain {
                assembly.rod_chain(&hinges, &joints, &jacobians, dt, damping);
                continue;
            }
            for hinge in &flex.elasticity.rod {
                let Some(terms) = RodTerms::evaluate(hinge, points) else {
                    continue;
                };
                let vertices = &terms.vertices[..terms.count];
                let weights = dt * (spring * terms.stiffness + damping * terms.damping);
                for (row, &a) in vertices.iter().enumerate() {
                    let left = terms.jacobian[row].transpose();
                    for (column, &b) in vertices.iter().enumerate() {
                        let right = terms.jacobian[column];
                        assembly.scaled_block(
                            &jacobians[a],
                            &jacobians[b],
                            left * weights * right,
                            spring * left * terms.stiffness * right,
                        );
                    }
                }
            }
            if let Some(stretch) = &flex.elasticity.stretch {
                let plastic = flex.elasticity.plastic_address.map_or(&[][..], |start| {
                    &self.plastic[start..start + flex.plastic_stretch_size()]
                });
                assembly.stretch(flex, stretch, points, &jacobians, plastic);
            }
            for (&[a, b], hinge) in flex.info.edges.iter().zip(&flex.elasticity.bending) {
                let [Some(c), Some(d)] = hinge.opposite else {
                    continue;
                };
                let vertices = [a, b, c, d];
                let q = &hinge.coefficients;
                // A concave rest crease has a negative semidefinite bending stencil.
                if q[0] + q[5] + q[10] + q[15] < 0. {
                    continue;
                }
                for (row, &a) in vertices.iter().enumerate() {
                    for (column, &b) in vertices.iter().enumerate() {
                        assembly.block(
                            &jacobians[a],
                            &jacobians[b],
                            Matrix3::identity() * q[4 * row + column],
                        );
                    }
                }
            }
        }
    }

    fn add_discrete_grid(
        &mut self,
        model: &Model,
        grid: &FlexGrid,
        metric: &mut DMatrix<f64>,
        scale: f64,
        spring: f64,
    ) {
        if grid.rigid || !grid.has_stretch() {
            return;
        }
        let points = grid::positions(grid, &self.body_poses);
        let jacobians: Vec<PointJacobian> = grid
            .nodes
            .iter()
            .zip(&points)
            .map(|(&(body, _), &point)| {
                model.bodies[body]
                    .ancestors
                    .iter()
                    .map(|&dof| (dof, self.jacobian_column(dof, point).0))
                    .collect()
            })
            .collect();
        for jacobian in &jacobians {
            for &(dof, _) in jacobian {
                self.discrete_coupled_dofs[dof] = true;
            }
        }
        let mut assembly = StiffnessAssembly {
            metric,
            force: &mut self.smooth_force,
            velocity: &self.qvel,
            scale,
            spring,
        };
        for element in &grid.elements {
            let rotation = grid::rotation(element, &grid.reference, &points);
            for (row, &a) in element.nodes.iter().enumerate() {
                for (column, &b) in element.nodes.iter().enumerate() {
                    let block = -rotation * element.block(row, column) * rotation.transpose();
                    assembly.block(&jacobians[a], &jacobians[b], block);
                }
            }
        }
    }
}

struct StiffnessAssembly<'a> {
    metric: &'a mut DMatrix<f64>,
    force: &'a mut [f64],
    velocity: &'a [f64],
    scale: f64,
    spring: f64,
}

impl StiffnessAssembly<'_> {
    fn rod_chain(
        &mut self,
        hinges: &[ChainHinge],
        joints: &[Option<usize>],
        jacobians: &[PointJacobian],
        timestep: f64,
        damping: f64,
    ) {
        for (h, term) in hinges.iter().enumerate() {
            let weights = self.spring * term.stiffness + damping * term.damping;
            for (row, &a) in term.vertices.iter().enumerate() {
                let left = term.jacobian[row].transpose();
                for (column, &b) in term.vertices.iter().enumerate() {
                    let right = term.jacobian[column];
                    let bishop = term.twist_stiffness
                        * term.twist_row[row]
                        * term.twist_row[column].transpose();
                    self.scaled_block(
                        &jacobians[a],
                        &jacobians[b],
                        timestep * left * weights * right + self.scale * bishop,
                        // MuJoCo includes Bishop torsion in the positive metric,
                        // while its velocity shift applies the bend block alone.
                        self.spring * left * term.stiffness * right,
                    );
                }
            }
            for (side, sign) in [(0, -1.), (1, 1.)] {
                let Some(row) = joints[h + side] else {
                    continue;
                };
                let bending = self.spring * term.angle_stiffness[side];
                self.metric[(row, row)] += timestep * bending;
                self.force[row] -= bending * self.velocity[row];
                for (other, other_sign) in [(0, -1.), (1, 1.)] {
                    if let Some(column) = joints[h + other] {
                        let twist = sign * other_sign * term.twist_stiffness;
                        self.metric[(row, column)] += self.scale * twist;
                        self.force[row] -= self.spring * twist * self.velocity[column];
                    }
                }
            }
        }
    }

    fn stretch(
        &mut self,
        flex: &EdgeFlex,
        stretch: &FlexStretch,
        points: &[Vec3],
        jacobians: &[PointJacobian],
        plastic: &[f64],
    ) {
        let edge_count = 3 * (flex.info.dimension as usize - 1);
        if stretch
            .elements
            .first()
            .is_some_and(|element| element.snh_reference.is_some())
        {
            for (index, (element, vertices)) in stretch
                .elements
                .iter()
                .zip(flex.elements.chunks_exact(4))
                .enumerate()
            {
                let vertices: [usize; 4] = vertices.try_into().unwrap();
                let plastic = plastic.get(6 * index..6 * (index + 1));
                let (current, elongation) = snh::geometry(
                    vertices.map(|vertex| points[vertex]),
                    element,
                    &stretch.rest_lengths,
                    plastic,
                );
                let projected = snh::Projected::new(
                    &element.stiffness,
                    element.snh_reference.as_ref().unwrap(),
                    &current,
                    &elongation,
                );
                for (row, &a) in vertices.iter().enumerate() {
                    for (column, &b) in vertices.iter().enumerate() {
                        self.block(&jacobians[a], &jacobians[b], projected.block(row, column));
                    }
                }
            }
            return;
        }
        let edges: Vec<_> = flex
            .info
            .edges
            .iter()
            .map(|&[a, b]| {
                let mut difference = BTreeMap::<usize, Vec3>::new();
                for (vertex, sign) in [(a, -1.), (b, 1.)] {
                    for &(dof, column) in &jacobians[vertex] {
                        *difference.entry(dof).or_default() += sign * column;
                    }
                }
                (
                    points[b] - points[a],
                    difference.into_iter().collect::<PointJacobian>(),
                )
            })
            .collect();
        for (index, element) in stretch.elements.iter().enumerate() {
            let indices = &element.edges[..edge_count];
            let elongation: [f64; 6] = std::array::from_fn(|local| {
                indices.get(local).map_or(0., |&edge| {
                    edges[edge].0.norm_squared()
                        - stretch.rest_lengths[edge].powi(2)
                        - plastic
                            .get(index * edge_count + local)
                            .copied()
                            .unwrap_or(0.)
                })
            });
            let mut tension = [0.; 6];
            let mut coefficients = element.stiffness.iter();
            for (i, &row) in indices.iter().enumerate() {
                for (j, &column) in indices.iter().enumerate().skip(i) {
                    let coefficient = *coefficients.next().unwrap();
                    tension[i] += coefficient * elongation[j];
                    if i != j {
                        tension[j] += coefficient * elongation[i];
                    }
                    let (left, left_jacobian) = &edges[row];
                    let (right, right_jacobian) = &edges[column];
                    // Differentiating squared length supplies the factor of two.
                    let block = (2. * coefficient) * left * right.transpose();
                    self.block(left_jacobian, right_jacobian, block);
                    if i != j {
                        self.block(right_jacobian, left_jacobian, block.transpose());
                    }
                }
            }
            for (&edge, tension) in indices.iter().zip(tension) {
                let (_, jacobian) = &edges[edge];
                // Compressive geometric stiffness stays explicit to keep the metric positive.
                self.block(jacobian, jacobian, Matrix3::identity() * tension.max(0.));
            }
        }
    }

    fn block(&mut self, left: &[(usize, Vec3)], right: &[(usize, Vec3)], block: Matrix3<f64>) {
        self.scaled_block(left, right, self.scale * block, self.spring * block);
    }

    fn scaled_block(
        &mut self,
        left: &[(usize, Vec3)],
        right: &[(usize, Vec3)],
        metric: Matrix3<f64>,
        spring: Matrix3<f64>,
    ) {
        for &(column, b) in right {
            let response = metric * b;
            let shift = (spring * b) * self.velocity[column];
            for &(row, a) in left {
                self.metric[(row, column)] += a.dot(&response);
                self.force[row] -= a.dot(&shift);
            }
        }
    }
}
