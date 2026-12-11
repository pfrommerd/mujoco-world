use nalgebra::{Matrix3, Rotation3, SymmetricEigen, UnitQuaternion};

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

fn corotation(element: &GridElement, gradient: Matrix3<f64>) -> Matrix3<f64> {
    quaternion_matrix(corotation_quaternion(element, gradient))
}

pub(super) fn rotation_quaternion(
    element: &GridElement,
    rest: &[Vec3],
    current: &[Vec3],
) -> [f64; 4] {
    let gradient = deformation_gradient(
        element,
        rest,
        element.nodes.iter().map(|&node| current[node]),
    );
    corotation_quaternion(element, gradient)
}

fn corotation_quaternion(element: &GridElement, mut gradient: Matrix3<f64>) -> [f64; 4] {
    if let Some(n) = element.normal {
        let normal = gradient
            .column((n + 1) % 3)
            .cross(&gradient.column((n + 2) % 3));
        gradient.set_column(n, &normal);
    }
    // Match MuJoCo 4.0.1's mju_mat2Rot iteration. A generic SVD polar
    // decomposition is mathematically equivalent for ordinary deformation
    // gradients, but its rounding differs enough to perturb stiff flex forces.
    let matrix = gradient;
    let mut quaternion = [1., 0., 0., 0.];
    for _ in 0..500 {
        let rotation = quaternion_matrix(quaternion);
        let rotation_columns = [rotation.column(0), rotation.column(1), rotation.column(2)];
        let matrix_columns = [matrix.column(0), matrix.column(1), matrix.column(2)];
        let mut omega = [0.; 3];
        for column in 0..3 {
            let cross = rotation_columns[column].cross(&matrix_columns[column]);
            for axis in 0..3 {
                omega[axis] += cross[axis];
            }
        }
        let trace = (0..3)
            .map(|column| rotation_columns[column].dot(&matrix_columns[column]))
            .sum::<f64>();
        let scale = 1. / (trace.abs() + 1e-15);
        for value in &mut omega {
            *value *= scale;
        }
        let angle = omega.iter().map(|value| value * value).sum::<f64>().sqrt();
        if angle > 0. {
            for value in &mut omega {
                *value /= angle;
            }
        }
        if angle < 1e-9 {
            let product = Matrix3::from_fn(|row, column| {
                rotation[(0, row)] * matrix[(0, column)]
                    + rotation[(1, row)] * matrix[(1, column)]
                    + rotation[(2, row)] * matrix[(2, column)]
            });
            let symmetric = (product + product.transpose()) * 0.5;
            let off01 = symmetric[(0, 1)];
            let off02 = symmetric[(0, 2)];
            let off12 = symmetric[(1, 2)];
            let t00 = symmetric[(1, 1)] + symmetric[(2, 2)];
            let t11 = symmetric[(0, 0)] + symmetric[(2, 2)];
            let t22 = symmetric[(0, 0)] + symmetric[(1, 1)];
            let det = t00 * (t11 * t22 - off12 * off12)
                - off01 * off01 * t22
                - off02 * off02 * t11
                - 2. * off01 * off02 * off12;
            let magnitude =
                symmetric[(0, 0)].abs() + symmetric[(1, 1)].abs() + symmetric[(2, 2)].abs() + 1e-15;
            let tolerance = 1e-9 * magnitude;
            if t00 > tolerance
                && t00 * t11 - off01 * off01 > tolerance * magnitude
                && det > tolerance * magnitude * magnitude
            {
                break;
            }
            let eigen = SymmetricEigen::new(symmetric);
            let largest = (0..3)
                .max_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]))
                .unwrap();
            let eigenvalue = eigen.eigenvalues[largest];
            let threshold = trace + 1e-9 * (eigenvalue.abs() + trace.abs() + 1e-15);
            if eigenvalue <= threshold {
                break;
            }
            let axis = rotation * eigen.eigenvectors.column(largest);
            quaternion = normalize_quaternion(multiply_quaternion(
                [0., axis[0], axis[1], axis[2]],
                quaternion,
            ));
            continue;
        }
        let half_angle = angle * 0.5;
        let sine = half_angle.sin();
        let delta = [
            half_angle.cos(),
            omega[0] * sine,
            omega[1] * sine,
            omega[2] * sine,
        ];
        quaternion = normalize_quaternion(multiply_quaternion(delta, quaternion));
    }
    quaternion
}

fn rotate_vector([w, x, y, z]: [f64; 4], vector: Vec3) -> Vec3 {
    let [vx, vy, vz] = [vector[0], vector[1], vector[2]];
    let tx = w * vx + y * vz - z * vy;
    let ty = w * vy + z * vx - x * vz;
    let tz = w * vz + x * vy - y * vx;
    Vec3::new(
        vx + 2. * (y * tz - z * ty),
        vy + 2. * (z * tx - x * tz),
        vz + 2. * (x * ty - y * tx),
    )
}

fn quaternion_matrix([w, x, y, z]: [f64; 4]) -> Matrix3<f64> {
    let q00 = w * w;
    let q01 = w * x;
    let q02 = w * y;
    let q03 = w * z;
    let q11 = x * x;
    let q12 = x * y;
    let q13 = x * z;
    let q22 = y * y;
    let q23 = y * z;
    let q33 = z * z;
    Matrix3::from_row_slice(&[
        (q00 - q22) + (q11 - q33),
        2. * (q12 - q03),
        2. * (q13 + q02),
        2. * (q12 + q03),
        (q00 + q22) - (q11 + q33),
        2. * (q23 - q01),
        2. * (q13 - q02),
        2. * (q23 + q01),
        (q00 - q22) - (q11 - q33),
    ])
}

fn multiply_quaternion(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        (a[0] * b[0] - a[1] * b[1]) + (-a[2] * b[2] - a[3] * b[3]),
        (a[0] * b[1] + a[1] * b[0]) + (a[2] * b[3] - a[3] * b[2]),
        (a[0] * b[2] - a[1] * b[3]) + (a[2] * b[0] + a[3] * b[1]),
        (a[0] * b[3] + a[1] * b[2]) + (-a[2] * b[1] + a[3] * b[0]),
    ]
}

fn normalize_quaternion(mut quaternion: [f64; 4]) -> [f64; 4] {
    let norm = ((quaternion[0] * quaternion[0] + quaternion[1] * quaternion[1])
        + (quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3]))
        .sqrt();
    if norm < 1e-15 {
        quaternion = [1., 0., 0., 0.];
    } else if (norm - 1.).abs() > 1e-15 {
        for value in &mut quaternion {
            *value /= norm;
        }
    }
    quaternion
}

fn deformation_gradient(
    element: &GridElement,
    rest: &[Vec3],
    current: impl Iterator<Item = Vec3>,
) -> Matrix3<f64> {
    let [first, last] = [element.nodes[0], *element.nodes.last().unwrap()];
    let span = rest[last] - rest[first];
    let mut gradient = Matrix3::zeros();
    for (point, derivative) in current.zip(&element.derivatives) {
        for row in 0..3 {
            for column in 0..3 {
                gradient[(row, column)] += point[row] * derivative[column];
            }
        }
    }
    for axis in 0..3 {
        if span[axis] > 1e-15 {
            gradient.column_mut(axis).scale_mut(span[axis].recip());
        }
    }
    gradient
}

// MuJoCo's mju_mulMatVec delegates each row to mju_dot, whose four-lane
// accumulation order is part of the numerical behavior of stiff flexes.
fn stiffness_product(stiffness: &[f64], values: &[Vec3]) -> Vec<Vec3> {
    let width = 3 * values.len();
    (0..width)
        .map(|row| {
            let mut accum = [0.; 4];
            let mut column = 0;
            while column + 4 <= width {
                for lane in 0..4 {
                    accum[lane] += stiffness[row * width + column + lane]
                        * values[(column + lane) / 3][(column + lane) % 3];
                }
                column += 4;
            }
            let mut result = (accum[0] + accum[2]) + (accum[1] + accum[3]);
            match width - column {
                3 => {
                    result += stiffness[row * width + column] * values[column / 3][column % 3]
                        + stiffness[row * width + column + 1]
                            * values[(column + 1) / 3][(column + 1) % 3]
                        + stiffness[row * width + column + 2]
                            * values[(column + 2) / 3][(column + 2) % 3];
                }
                2 => {
                    result += stiffness[row * width + column] * values[column / 3][column % 3]
                        + stiffness[row * width + column + 1]
                            * values[(column + 1) / 3][(column + 1) % 3];
                }
                1 => {
                    result += stiffness[row * width + column] * values[column / 3][column % 3];
                }
                _ => {}
            }
            result
        })
        .collect::<Vec<_>>()
        .chunks_exact(3)
        .map(|xyz| Vec3::new(xyz[0], xyz[1], xyz[2]))
        .collect()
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
    pub(super) fn cached_grid_rotations(
        &mut self,
        model: &Model,
        flex_id: usize,
    ) -> Vec<Matrix3<f64>> {
        self.cached_grid_rotation_quaternions(model, flex_id)
            .into_iter()
            .map(quaternion_matrix)
            .collect()
    }

    pub(super) fn cached_grid_rotation_quaternions(
        &mut self,
        model: &Model,
        flex_id: usize,
    ) -> Vec<[f64; 4]> {
        if self.flex_grid_rotation_cache[flex_id].is_none() {
            let grid = model.flexes[flex_id].grid.as_ref().unwrap();
            let current = positions(grid, &self.body_poses);
            self.flex_grid_rotation_cache[flex_id] = Some(
                grid.elements
                    .iter()
                    .map(|element| rotation_quaternion(element, &grid.reference, &current))
                    .collect(),
            );
        }
        self.flex_grid_rotation_cache[flex_id]
            .as_ref()
            .unwrap()
            .clone()
    }

    pub(in crate::dynamics) fn add_grid_strain_equality(
        &mut self,
        model: &Model,
        grid: &FlexGrid,
        element: &GridElement,
        softness: Softness,
    ) {
        let bodies = || element.nodes.iter().map(|&node| grid.nodes[node].0);
        let mut columns: Vec<_> = bodies()
            .flat_map(|body| model.bodies[model.bodies[body].weld].ancestors.iter().copied())
            .collect();
        columns.sort_unstable();
        columns.dedup();
        let first_row = self.constraints.len();
        if model.arena_memory.is_some() {
            self.strain_equality_scratch.push((first_row, element.nodes.len(), columns.len()));
        }
        if element.strain_modes.is_empty() {
            return;
        }
        if super::super::uses_dense_jacobian(model) {
            columns.clear();
        }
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
            let position = residual - softness.margin;
            self.add_position_row_with_columns(
                softness,
                position,
                model,
                ConstraintKind::Equality,
                Some(inverse_weight),
                Self::position_impedance(softness, position),
                0.,
                columns.clone(),
            );
        }
        self.mark_constraint_trees(model, bodies(), std::iter::empty(), first_row);
    }

    pub(super) fn grid_passive(
        &mut self,
        model: &Model,
        flex_id: usize,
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
                    let body_model = &model.bodies[body];
                    let inertial_offset =
                        self.body_poses[body].rotation * body_model.inertia.center;
                    let inertial_position =
                        self.body_poses[body].translation.vector + inertial_offset;
                    let inertial_velocity = self.motion[body].translated(inertial_offset).velocity;
                    inertial_velocity
                        + self.motion[body]
                            .angular
                            .cross(&(point - inertial_position))
                }
            })
            .collect();
        let mut forces = vec![Vec3::zeros(); current.len()];
        let mut damping_forces = vec![Vec3::zeros(); current.len()];
        let rotations = self.cached_grid_rotations(model, flex_id);
        let quaternions = self.cached_grid_rotation_quaternions(model, flex_id);
        for (element, quat) in grid.elements.iter().zip(&quaternions) {
            if element.stiffness.is_empty() {
                continue;
            }
            let inverse_quat = [quat[0], -quat[1], -quat[2], -quat[3]];
            let strain = plastic_start.map_or(Matrix3::zeros(), |start| {
                let width = grid.plastic_width();
                let offset = start + width * element.index;
                element.plastic_strain(&self.plastic[offset..offset + width])
            });
            let origin = grid.reference[element.nodes[0]];
            let displacement: Vec<_> = element
                .nodes
                .iter()
                .map(|&node| {
                    if model.springs_enabled {
                        rotate_vector(inverse_quat, current[node])
                            - grid.reference[node]
                            - strain * (grid.reference[node] - origin)
                    } else {
                        Vec3::zeros()
                    }
                })
                .collect();
            let local_force = stiffness_product(&element.stiffness, &displacement);
            let local_velocity: Vec<_> = element
                .nodes
                .iter()
                .map(|&node| rotate_vector(inverse_quat, velocity[node]))
                .collect();
            let local_damping = stiffness_product(&element.stiffness, &local_velocity);
            for (row, &node) in element.nodes.iter().enumerate() {
                forces[node] += rotate_vector(*quat, local_force[row]);
                damping_forces[node] += rotate_vector(*quat, local_damping[row]);
            }
        }
        for (force, damping_force) in forces.iter_mut().zip(&mut damping_forces) {
            *damping_force *= damping;
            *force += *damping_force;
        }
        if model.springs_enabled {
            add_shell_bending(grid, &current, &rotations, &mut forces);
        }
        for (((&(body, offset), point), force), damper) in grid
            .nodes
            .iter()
            .zip(current)
            .zip(forces)
            .zip(damping_forces)
        {
            let body_model = &model.bodies[body];
            if offset == Vec3::zeros() && !body_model.joints.is_empty() {
                // For nodes at a moving body's origin, MuJoCo writes the
                // body-local force to its consecutive DOFs.
                let first = model.joints[body_model.joints.start].dof;
                let local_force = self.body_poses[body]
                    .rotation
                    .inverse_transform_vector(&force);
                let local_damper = self.body_poses[body]
                    .rotation
                    .inverse_transform_vector(&damper);
                for (i, (total, &force)) in self.passive[first..]
                    .iter_mut()
                    .zip(local_force.iter())
                    .enumerate()
                {
                    self.damper_force[first + i] += local_damper[i];
                    self.spring_force[first + i] += force - local_damper[i];
                    *total += force;
                }
            } else {
                for &dof in &body_model.ancestors {
                    let linear = self.jacobian_column(dof, point).0;
                    self.passive[dof] += linear.dot(&force);
                    self.damper_force[dof] += linear.dot(&damper);
                    self.spring_force[dof] += linear.dot(&(force - damper));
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
