use std::collections::BTreeMap;

use nalgebra::{DMatrix, Matrix3};

use super::{Data, Model, Vec3, grid, rod::RodTerms, rod_chain::ChainHinge, snh};
use crate::mjb::{EdgeFlex, FlexGrid, FlexStretch};

type PointJacobian = Vec<(usize, Vec3)>;

impl Data {
    pub(in crate::dynamics) fn simple_grid_metric_rows(&self, model: &Model) -> Option<Vec<usize>> {
        if self.discrete_grid_metric.is_empty() {
            return None;
        }
        let mut starts = Vec::new();
        for flex in &model.flexes {
            let Some(grid) = &flex.grid else { continue };
            if grid.rigid || !grid.has_stretch() {
                continue;
            }
            for &(body_id, _) in &grid.nodes {
                let body = &model.bodies[body_id];
                if body.ancestors.is_empty() {
                    continue;
                }
                if body.simple != 2 || body.ancestors.len() != 3 {
                    return None;
                }
                starts.push(body.ancestors[0]);
            }
        }
        starts.sort_unstable();
        starts.dedup();

        let mut active_starts = Vec::with_capacity(starts.len());
        for start in starts {
            let entries: [Vec<(usize, f64)>; 3] = std::array::from_fn(|axis| {
                self.discrete_grid_metric
                    .range((start + axis, 0)..=(start + axis, usize::MAX))
                    .map(|(&(row, column), &value)| {
                        debug_assert_eq!(row, start + axis);
                        (column, value)
                    })
                    .collect()
            });
            if entries[0].len() % 3 != 0
                || entries[1].len() != entries[0].len()
                || entries[2].len() != entries[0].len()
                || (0..entries[0].len()).any(|index| {
                    entries[0][index].0 != entries[1][index].0
                        || entries[0][index].0 != entries[2][index].0
                        || index % 3 == 0 && entries[0][index].0 % 3 != 0
                        || index % 3 != 0 && entries[0][index].0 != entries[0][index - 1].0 + 1
                })
            {
                return None;
            }
            if entries[0].is_empty() {
                continue;
            }
            active_starts.push(start);
        }
        Some(active_starts)
    }

    pub(in crate::dynamics) fn add_simple_grid_metric_product(
        &self,
        starts: &[usize],
        vector: &[f64],
        product: &mut [f64],
    ) {
        for &start in starts {
            let entries: [Vec<(usize, f64)>; 3] = std::array::from_fn(|axis| {
                self.discrete_grid_metric
                    .range((start + axis, 0)..=(start + axis, usize::MAX))
                    .map(|(&(row, column), &value)| {
                        debug_assert_eq!(row, start + axis);
                        (column, value)
                    })
                    .collect()
            });

            let mut grouped = [0.; 3];
            for block in (0..entries[0].len()).step_by(3) {
                let column = entries[0][block].0;
                let x = [vector[column], vector[column + 1], vector[column + 2]];
                for axis in 0..3 {
                    let values = [
                        entries[axis][block].1,
                        entries[axis][block + 1].1,
                        entries[axis][block + 2].1,
                    ];
                    grouped[axis] += (values[0] * x[0] + values[1] * x[1]) + values[2] * x[2];
                }
            }
            for axis in 0..3 {
                product[start + axis] += grouped[axis];
                #[cfg(test)]
                if start + axis == 432
                    && std::env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some()
                {
                    println!(
                        "PARITY_RUST_GRID_MV\trow=432\tbase={:.17e}\taddition={:.17e}\ttotal={:.17e}",
                        product[start + axis] - grouped[axis],
                        grouped[axis],
                        product[start + axis]
                    );
                }
            }
        }
    }

    pub(in crate::dynamics) fn add_grid_metric_product(&self, vector: &[f64], product: &mut [f64]) {
        let mut current_row = None;
        let mut row_product = 0.;
        for (&(row, column), &value) in &self.discrete_grid_metric {
            if current_row.is_some_and(|current| current != row) {
                product[current_row.unwrap()] += row_product;
                row_product = 0.;
            }
            current_row = Some(row);
            row_product += value * vector[column];
        }
        if let Some(row) = current_row {
            product[row] += row_product;
        }
    }

    pub(in crate::dynamics) fn add_discrete_flex_terms(
        &mut self,
        model: &Model,
        metric: &mut DMatrix<f64>,
    ) {
        let dt = model.timestep;
        let mut metric_without_grid = model
            .flexes
            .iter()
            .any(|flex| {
                flex.grid
                    .as_ref()
                    .is_some_and(|grid| !grid.rigid && grid.has_stretch())
            })
            .then(|| metric.clone());
        for (flex_id, flex) in model
            .flexes
            .iter()
            .enumerate()
            .filter(|(_, flex)| flex.has_elasticity())
        {
            let spring = if model.springs_enabled { dt } else { 0. };
            let damping = if model.dampers_enabled {
                flex.elasticity.damping
            } else {
                0.
            };
            // MuJoCo forms s1 + s2*damping as h*h + h*damping. Preserve
            // that operation order for the rod-chain twist stiffness too.
            let scale = dt * spring + dt * damping;
            if scale == 0. {
                continue;
            }
            if let Some(grid) = &flex.grid {
                let scale = grid_metric_scale(model, flex.elasticity.damping);
                self.add_discrete_grid(model, flex_id, grid, metric, scale, spring);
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
                other_metric: metric_without_grid.as_mut(),
                grid_metric: None,
                flex_diagonal: &mut self.discrete_flex_diagonal,
                flex_stiffness: &mut self.discrete_flex_stiffness,
                rod_bend_diagonal: &mut self.discrete_rod_bend_diagonal,
                rod_twist_dofs: &mut self.discrete_rod_twist_dofs,
                rod_twist_rank1: &mut self.discrete_rod_twist_rank1,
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
                let weights = (dt * spring) * terms.stiffness + (dt * damping) * terms.damping;
                // Upstream forms the full hinge matrix as WJ = W*J and K =
                // J'*WJ before extracting vertex blocks. Match that order.
                let mut weighted_jacobian = [[[0.; 3]; 4]; 4];
                for output in 0..terms.count {
                    for inner in 0..terms.count {
                        let scale = weights[(output, inner)];
                        if scale == 0. {
                            continue;
                        }
                        for vertex in 0..terms.count {
                            for coordinate in 0..3 {
                                weighted_jacobian[output][vertex][coordinate] +=
                                    terms.jacobian[vertex][(inner, coordinate)] * scale;
                            }
                        }
                    }
                }
                for (row, &a) in vertices.iter().enumerate() {
                    for (column, &b) in vertices.iter().enumerate() {
                        let mut metric = Matrix3::zeros();
                        for left_coordinate in 0..3 {
                            for right_coordinate in 0..3 {
                                let mut value = 0.;
                                for output in 0..terms.count {
                                    value += terms.jacobian[row][(output, left_coordinate)]
                                        * weighted_jacobian[output][column][right_coordinate];
                                }
                                metric[(left_coordinate, right_coordinate)] = value;
                            }
                        }
                        assembly.scaled_block(
                            &jacobians[a],
                            &jacobians[b],
                            metric,
                            spring
                                * terms.jacobian[row].transpose()
                                * terms.stiffness
                                * terms.jacobian[column],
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
        if !self.discrete_grid_metric.is_empty() {
            self.discrete_metric_without_grid = metric_without_grid;
            self.discrete_simple_grid_rows = self.simple_grid_metric_rows(model);
        }
    }

    fn add_discrete_grid(
        &mut self,
        model: &Model,
        flex_id: usize,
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
        let rotations = self.cached_grid_rotations(model, flex_id);
        let (force, grid_metric, flex_diagonal, flex_stiffness) = (
            &mut self.smooth_force,
            &mut self.discrete_grid_metric,
            &mut self.discrete_flex_diagonal,
            &mut self.discrete_flex_stiffness,
        );
        let mut assembly = StiffnessAssembly {
            metric,
            force,
            velocity: &self.qvel,
            scale,
            spring,
            other_metric: None,
            grid_metric: Some(grid_metric),
            flex_diagonal,
            flex_stiffness,
            rod_bend_diagonal: &mut self.discrete_rod_bend_diagonal,
            rod_twist_dofs: &mut self.discrete_rod_twist_dofs,
            rod_twist_rank1: &mut self.discrete_rod_twist_rank1,
        };
        for (element, rotation) in grid.elements.iter().zip(rotations) {
            for (row, &a) in element.nodes.iter().enumerate() {
                for (column, &b) in element.nodes.iter().enumerate() {
                    let block = -rotation * element.block(row, column) * rotation.transpose();
                    assembly.block(&jacobians[a], &jacobians[b], block);
                }
            }
        }
    }
}

fn grid_metric_scale(model: &Model, damping: f64) -> f64 {
    let s1 = if model.springs_enabled {
        -model.timestep * model.timestep
    } else {
        0.
    };
    let s2 = if model.dampers_enabled {
        -model.timestep
    } else {
        0.
    };
    -(s1 + s2 * damping)
}

struct StiffnessAssembly<'a> {
    metric: &'a mut DMatrix<f64>,
    force: &'a mut [f64],
    velocity: &'a [f64],
    scale: f64,
    spring: f64,
    other_metric: Option<&'a mut DMatrix<f64>>,
    grid_metric: Option<&'a mut BTreeMap<(usize, usize), f64>>,
    flex_diagonal: &'a mut [f64],
    flex_stiffness: &'a mut DMatrix<f64>,
    rod_bend_diagonal: &'a mut [f64],
    rod_twist_dofs: &'a mut [bool],
    rod_twist_rank1: &'a mut Vec<(Vec<(usize, f64)>, f64)>,
}

impl StiffnessAssembly<'_> {
    fn add_projected_vertex_block(
        &mut self,
        left: &PointJacobian,
        right: &PointJacobian,
        block: Matrix3<f64>,
    ) -> bool {
        let Some(left_start) = left.first().map(|(dof, _)| *dof) else {
            return false;
        };
        let Some(right_start) = right.first().map(|(dof, _)| *dof) else {
            return false;
        };
        if left.len() != 3
            || right.len() != 3
            || left
                .iter()
                .enumerate()
                .any(|(axis, (dof, _))| *dof != left_start + axis)
            || right
                .iter()
                .enumerate()
                .any(|(axis, (dof, _))| *dof != right_start + axis)
        {
            return false;
        }
        let mut right_product = Matrix3::zeros();
        for row in 0..3 {
            for column in 0..3 {
                right_product[(row, column)] = (block[(row, 0)] * right[column].1[0]
                    + block[(row, 1)] * right[column].1[1])
                    + block[(row, 2)] * right[column].1[2];
            }
        }
        for row in 0..3 {
            for column in 0..3 {
                let value = (left[row].1[0] * right_product[(0, column)]
                    + left[row].1[1] * right_product[(1, column)])
                    + left[row].1[2] * right_product[(2, column)];
                self.add_metric(left_start + row, right_start + column, value);
                if let Some(grid_metric) = self.grid_metric.as_deref_mut() {
                    *grid_metric
                        .entry((left_start + row, right_start + column))
                        .or_default() += value;
                }
            }
        }
        true
    }

    fn add_metric(&mut self, row: usize, column: usize, value: f64) {
        self.metric[(row, column)] += value;
        self.flex_stiffness[(row, column)] += value;
        if row == column {
            self.flex_diagonal[row] += value;
        }
        if let Some(other_metric) = self.other_metric.as_deref_mut() {
            other_metric[(row, column)] += value;
        }
    }

    fn rod_chain(
        &mut self,
        hinges: &[ChainHinge],
        joints: &[Option<usize>],
        jacobians: &[PointJacobian],
        timestep: f64,
        damping: f64,
    ) {
        let stiffness_scale = timestep * self.spring;
        let damping_scale = timestep * damping;
        for &dof in joints.iter().flatten() {
            self.rod_twist_dofs[dof] = true;
        }
        for (h, term) in hinges.iter().enumerate() {
            // MuJoCo builds W as s1*Wk + (s2*damping)*Wd before the
            // Jacobian products. Keep those scales separate from the matrix
            // multiplication so the sparse efm_K entries round the same way.
            let weights = stiffness_scale * term.stiffness + damping_scale * term.damping;
            // Match MuJoCo's dense hinge construction: WJ = W*J, followed by
            // K = J'*WJ. Keep its accumulation order before splitting K into
            // the 3x3 vertex blocks.
            let mut weighted_jacobian = [0.; 27];
            for output in 0..3 {
                for inner in 0..3 {
                    let scale = weights[(output, inner)];
                    if scale != 0. {
                        for column in 0..9 {
                            weighted_jacobian[9 * output + column] +=
                                scale * term.jacobian[column / 3][(inner, column % 3)];
                        }
                    }
                }
            }
            // mj_rodChain stores the physical torsion coefficient as `kt`; the
            // upstream metric forms `(s1 + s2*damping) * 2 * kt` in that
            // order. Keep the metric scale and factor of two ahead of the raw
            // coefficient, as in rodHingeTorsionRow.
            let twist_weight = self.scale * 2. * term.twist_torsion;
            let mut stiffness = [0.; 81];
            for output in 0..3 {
                for row in 0..9 {
                    let scale = term.jacobian[row / 3][(output, row % 3)];
                    if scale != 0. {
                        for column in 0..9 {
                            stiffness[9 * row + column] +=
                                scale * weighted_jacobian[9 * output + column];
                        }
                    }
                }
            }
            if twist_weight > 0. {
                for row in 0..9 {
                    for column in 0..9 {
                        stiffness[9 * row + column] += twist_weight
                            * term.twist_row[row / 3][row % 3]
                            * term.twist_row[column / 3][column % 3];
                    }
                }
            }
            if term.twist_stiffness > 0. {
                let mut row = Vec::with_capacity(2);
                if let Some(dof) = joints[h] {
                    row.push((dof, -1.));
                }
                if let Some(dof) = joints[h + 1] {
                    row.push((dof, 1.));
                }
                row.sort_unstable_by_key(|&(dof, _)| dof);
                if !row.is_empty() {
                    self.rod_twist_rank1
                        .push((row, self.scale * term.twist_stiffness));
                }
            }
            for (row, &a) in term.vertices.iter().enumerate() {
                for (column, &b) in term.vertices.iter().enumerate() {
                    let mut metric = Matrix3::zeros();
                    for left_coordinate in 0..3 {
                        for right_coordinate in 0..3 {
                            metric[(left_coordinate, right_coordinate)] = stiffness
                                [9 * (3 * row + left_coordinate) + 3 * column + right_coordinate];
                        }
                    }
                    // MuJoCo includes Bishop torsion in the positive metric,
                    // while its velocity shift applies the bend block alone.
                    let spring = self.spring
                        * term.jacobian[row].transpose()
                        * term.stiffness
                        * term.jacobian[column];
                    if self.add_projected_vertex_block(&jacobians[a], &jacobians[b], metric) {
                        self.scaled_block(&jacobians[a], &jacobians[b], Matrix3::zeros(), spring);
                    } else {
                        self.scaled_block(&jacobians[a], &jacobians[b], metric, spring);
                    }
                }
            }
        }
        // MuJoCo accumulates ktheta by twist edge in mj_rodChain, then scales
        // the completed edge diagonal in mj_flexPassiveBend1D/effDiagDamp.
        // Scale after summing adjacent hinge contributions to preserve qH's
        // floating-point accumulation order.
        let mut bending_diagonal = vec![0.; joints.len()];
        for (h, term) in hinges.iter().enumerate() {
            for side in 0..2 {
                if joints[h + side].is_some() {
                    bending_diagonal[h + side] += term.angle_stiffness[side];
                }
            }
        }
        for (edge, &row) in joints.iter().enumerate() {
            let Some(row) = row else { continue };
            let bending = self.spring * bending_diagonal[edge];
            if bending != 0. {
                let addition = timestep * bending;
                self.add_metric(row, row, addition);
                self.rod_bend_diagonal[row] += addition;
                self.force[row] -= bending * self.velocity[row];
            }
        }
        for (h, term) in hinges.iter().enumerate() {
            for (side, sign) in [(0, -1.), (1, 1.)] {
                let Some(row) = joints[h + side] else {
                    continue;
                };
                for (other, other_sign) in [(0, -1.), (1, 1.)] {
                    if let Some(column) = joints[h + other] {
                        let twist = sign * other_sign * term.twist_stiffness;
                        self.add_metric(row, column, self.scale * twist);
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
                let addition = a.dot(&response);
                self.add_metric(row, column, addition);
                if let Some(grid_metric) = self.grid_metric.as_deref_mut() {
                    *grid_metric.entry((row, column)).or_default() += addition;
                }
                self.force[row] -= a.dot(&shift);
            }
        }
    }
}
