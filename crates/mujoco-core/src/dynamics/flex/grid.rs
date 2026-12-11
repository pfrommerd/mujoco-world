use nalgebra::{Matrix3, Rotation3, UnitQuaternion};

use super::{Data, Model, Vec3};
use crate::dynamics::{ConstraintKind, Softness};
use crate::{
    Pose,
    mjb::{FlexGrid, GridElement},
};

pub(super) fn positions(grid: &FlexGrid, poses: &[Pose]) -> Vec<Vec3> {
    grid.nodes
        .iter()
        .map(|&(body, offset)| poses[body].transform_point(&offset.into()).coords)
        .collect()
}

pub(super) fn rotation(element: &GridElement, rest: &[Vec3], current: &[Vec3]) -> Matrix3<f64> {
    let gradient = deformation_gradient(
        element,
        rest,
        element.nodes.iter().map(|&node| current[node]),
    );
    corotation(element, gradient)
}

fn corotation(element: &GridElement, mut gradient: Matrix3<f64>) -> Matrix3<f64> {
    if let Some(n) = element.normal {
        let normal = gradient
            .column((n + 1) % 3)
            .cross(&gradient.column((n + 2) % 3));
        gradient.set_column(n, &normal);
    }
    if gradient == Matrix3::zeros() {
        return Matrix3::identity();
    }
    let svd = gradient.svd(true, true);
    let mut left = svd.u.unwrap();
    let right = svd.v_t.unwrap();
    if left.determinant() * right.determinant() < 0. {
        left.column_mut(2).neg_mut();
    }
    left * right
}

fn deformation_gradient(
    element: &GridElement,
    rest: &[Vec3],
    mut current: impl Iterator<Item = Vec3>,
) -> Matrix3<f64> {
    let [first, last] = [element.nodes[0], *element.nodes.last().unwrap()];
    let span = rest[last] - rest[first];
    let origin = current.next().unwrap();
    let mut gradient: Matrix3<f64> = current
        .zip(&element.derivatives[1..])
        .map(|(point, d)| (point - origin) * d.transpose())
        .sum();
    for axis in 0..3 {
        if span[axis] > 1e-15 {
            gradient.column_mut(axis).scale_mut(span[axis].recip());
        }
    }
    gradient
}

impl GridElement {
    pub(super) fn block(&self, row: usize, column: usize) -> Matrix3<f64> {
        let width = 3 * self.nodes.len();
        Matrix3::from_fn(|i, j| self.stiffness[(3 * row + i) * width + 3 * column + j])
    }

    fn strain_axes(&self) -> (&[usize], &[[usize; 2]]) {
        match self.normal {
            Some(0) => (&[1, 2], &[[1, 2]]),
            Some(1) => (&[2, 0], &[[2, 0]]),
            Some(_) => (&[0, 1], &[[0, 1]]),
            None => (&[0, 1, 2], &[[0, 1], [0, 2], [1, 2]]),
        }
    }

    fn plastic_strain(&self, data: &[f64]) -> Matrix3<f64> {
        let mut result = Matrix3::zeros();
        let (normal, shear) = self.strain_axes();
        for (&axis, &strain) in normal.iter().zip(data) {
            result[(axis, axis)] = strain;
        }
        for (&[a, b], &strain) in shear.iter().zip(&data[normal.len()..]) {
            result[(a, b)] = 0.5 * strain;
            result[(b, a)] = 0.5 * strain;
        }
        result
    }

    fn update_plastic_strain(&self, gradient: Matrix3<f64>, state: &mut [f64], yield_strain: f64) {
        let (normal, shear) = self.strain_axes();
        let plastic = self.plastic_strain(state);
        let mut elastic = Matrix3::zeros();
        for &axis in normal {
            elastic[(axis, axis)] = gradient[(axis, axis)] - 1. - plastic[(axis, axis)];
        }
        for &[a, b] in shear {
            let strain = 0.5 * (gradient[(a, b)] + gradient[(b, a)]) - plastic[(a, b)];
            elastic[(a, b)] = strain;
            elastic[(b, a)] = strain;
        }
        let mean = elastic.trace() / normal.len() as f64;
        let tensile = if self.normal.is_some() {
            mean.max(0.)
        } else {
            0.
        };
        for &axis in normal {
            elastic[(axis, axis)] -= mean;
        }
        let equivalent = (2. * elastic.norm_squared() / 3. + tensile * tensile).sqrt();
        if equivalent <= yield_strain {
            return;
        }
        for &axis in normal {
            elastic[(axis, axis)] += tensile;
        }
        let mut updated = plastic + (1. - yield_strain / equivalent) * elastic;
        let norm = updated.norm();
        if norm > 0.35 {
            updated *= 0.35 / norm;
        }
        for (i, &axis) in normal.iter().enumerate() {
            state[i] = updated[(axis, axis)];
        }
        for (i, &[a, b]) in shear.iter().enumerate() {
            state[normal.len() + i] = 2. * updated[(a, b)];
        }
    }
}

impl Data {
    pub(in crate::dynamics) fn add_grid_strain_equality(
        &mut self,
        model: &Model,
        grid: &FlexGrid,
        element: &GridElement,
        softness: Softness,
    ) {
        if element.strain_modes.is_empty() {
            return;
        }
        let bodies = || element.nodes.iter().map(|&node| grid.nodes[node].0);
        let points: Vec<_> = element
            .nodes
            .iter()
            .map(|&node| {
                let (body, offset) = grid.nodes[node];
                self.body_poses[body].transform_point(&offset.into()).coords
            })
            .collect();
        let gradient = deformation_gradient(element, &grid.reference, points.iter().copied());
        let rotation = corotation(element, gradient);
        let inverse = rotation.transpose();
        let displacements: Vec<_> = element
            .nodes
            .iter()
            .zip(&points)
            .map(|(&node, point)| inverse * point - grid.reference[node])
            .collect();
        let inverse_weight = bodies()
            .map(|body| self.body_inverse_weight0[body][0])
            .sum::<f64>()
            / points.len() as f64;
        let first_row = self.constraints.len();
        for mode in element.strain_modes.chunks_exact(3 * points.len()) {
            self.joint_row.fill(0.);
            let mut residual = 0.;
            for (((body, &point), displacement), weights) in bodies()
                .zip(&points)
                .zip(&displacements)
                .zip(mode.chunks_exact(3))
            {
                let weights = Vec3::from_column_slice(weights);
                residual += weights.dot(displacement);
                let direction = rotation * weights;
                for &dof in &model.bodies[body].ancestors {
                    self.joint_row[dof] += self.jacobian_column(dof, point).0.dot(&direction);
                }
            }
            self.add_position_row(
                softness,
                residual,
                model,
                ConstraintKind::Equality,
                Some(inverse_weight),
            );
        }
        self.mark_contact_trees(model, bodies(), std::iter::empty(), first_row);
    }

    pub(super) fn grid_passive(
        &mut self,
        model: &Model,
        grid: &FlexGrid,
        damping: f64,
        plastic_start: Option<usize>,
    ) {
        if grid.rigid
            || (!grid.has_stretch() && (grid.bending.is_empty() || !model.springs_enabled))
        {
            return;
        }
        let current = positions(grid, &self.body_poses);
        let velocity: Vec<Vec3> = grid
            .nodes
            .iter()
            .zip(&current)
            .map(|(&(body, _), &point)| {
                if damping == 0. {
                    Vec3::zeros()
                } else {
                    model.bodies[body]
                        .ancestors
                        .iter()
                        .map(|&dof| self.jacobian_column(dof, point).0 * self.qvel[dof])
                        .sum()
                }
            })
            .collect();
        let mut forces = vec![Vec3::zeros(); current.len()];
        let rotations: Vec<_> = grid
            .elements
            .iter()
            .map(|element| rotation(element, &grid.reference, &current))
            .collect();
        for (element, r) in grid.elements.iter().zip(&rotations) {
            if element.stiffness.is_empty() {
                continue;
            }
            let r_t = r.transpose();
            let strain = plastic_start.map_or(Matrix3::zeros(), |start| {
                let width = grid.plastic_width();
                let offset = start + width * element.index;
                element.plastic_strain(&self.plastic[offset..offset + width])
            });
            let origin = grid.reference[element.nodes[0]];
            let shift: Vec<_> = element
                .nodes
                .iter()
                .map(|&node| {
                    let displacement = if model.springs_enabled {
                        r_t * current[node]
                            - grid.reference[node]
                            - strain * (grid.reference[node] - origin)
                    } else {
                        Vec3::zeros()
                    };
                    displacement + damping * r_t * velocity[node]
                })
                .collect();
            for (row, &node) in element.nodes.iter().enumerate() {
                let force: Vec3 = shift
                    .iter()
                    .enumerate()
                    .map(|(column, value)| element.block(row, column) * value)
                    .sum();
                forces[node] += r * force;
            }
        }
        if model.springs_enabled {
            add_shell_bending(grid, &current, &rotations, &mut forces);
        }
        for ((&(body, offset), point), force) in grid.nodes.iter().zip(current).zip(forces) {
            let body_model = &model.bodies[body];
            if offset == Vec3::zeros() && !body_model.joints.is_empty() {
                // For nodes at a moving body's origin, MuJoCo writes the
                // body-local force to its consecutive DOFs.
                let first = model.joints[body_model.joints.start].dof;
                let local_force = self.body_poses[body]
                    .rotation
                    .inverse_transform_vector(&force);
                for (total, &force) in self.passive[first..].iter_mut().zip(local_force.iter()) {
                    *total += force;
                }
            } else {
                for &dof in &body_model.ancestors {
                    self.passive[dof] += self.jacobian_column(dof, point).0.dot(&force);
                }
            }
        }
    }

    pub(super) fn advance_grid_plasticity(
        &mut self,
        model: &Model,
        grid: &FlexGrid,
        start: usize,
        yield_strain: f64,
        velocity: Option<&[f64]>,
    ) {
        let mut predicted = positions(grid, &self.body_poses);
        let velocity = velocity.unwrap_or(&self.qvel);
        for (&(body, _), point) in grid.nodes.iter().zip(&mut predicted) {
            let rate: Vec3 = model.bodies[body]
                .ancestors
                .iter()
                .map(|&dof| self.jacobian_column(dof, *point).0 * velocity[dof])
                .sum();
            *point += model.timestep * rate;
        }
        let width = grid.plastic_width();
        for element in &grid.elements {
            let r = rotation(element, &grid.reference, &predicted);
            let gradient = r.transpose()
                * deformation_gradient(
                    element,
                    &grid.reference,
                    element.nodes.iter().map(|&node| predicted[node]),
                );
            let offset = start + width * element.index;
            element.update_plastic_strain(
                gradient,
                &mut self.plastic[offset..offset + width],
                yield_strain,
            );
        }
    }
}

fn add_shell_bending(
    grid: &FlexGrid,
    points: &[Vec3],
    rotations: &[Matrix3<f64>],
    forces: &mut [Vec3],
) {
    for hinge in &grid.bending {
        if hinge.stiffness == 0. {
            continue;
        }
        let tangents = std::array::from_fn::<_, 2, _>(|side| {
            let face = &grid.elements[hinge.faces[side]];
            let mut tangent = [Vec3::zeros(); 2];
            for (&node, &[du, dv]) in face.nodes.iter().zip(&hinge.derivatives[side]) {
                tangent[0] += du * points[node];
                tangent[1] += dv * points[node];
            }
            tangent
        });
        let area = tangents.map(|[u, v]| u.cross(&v));
        let length = area.map(|normal| normal.norm());
        if length.iter().any(|&length| length < 1e-15) {
            continue;
        }
        let normal = std::array::from_fn::<_, 2, _>(|side| area[side] / length[side]);
        let [a, b] = hinge.faces.map(|face| {
            UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(rotations[face]))
        });
        let sign = if a.coords.dot(&b.coords) < 0. {
            -1.
        } else {
            1.
        };
        let average = UnitQuaternion::new_normalize(a.into_inner() + sign * b.into_inner());
        let residual = normal[0] - normal[1] - average * hinge.reference_jump;
        for (side, sign) in [(0, 1.), (1, -1.)] {
            let [u, v] = tangents[side];
            let n = normal[side];
            let projected =
                (sign * hinge.stiffness / length[side]) * (residual - n * n.dot(&residual));
            let du_force = projected.cross(&v);
            let dv_force = projected.cross(&u);
            let face = &grid.elements[hinge.faces[side]];
            for (&node, &[du, dv]) in face.nodes.iter().zip(&hinge.derivatives[side]) {
                forces[node] += du * du_force - dv * dv_force;
            }
        }
    }
}
