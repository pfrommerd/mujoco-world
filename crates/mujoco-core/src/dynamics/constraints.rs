use super::{ConstraintKind, Data, RowStage, elliptic};
use crate::{ConeHessian, ConstraintRow, ConstraintSource, ConstraintState, ConstraintUpdate};

#[derive(Clone, Copy)]
pub(super) struct DeferredProjection {
    arena_end: usize,
    y_nnz: usize,
    dual: bool,
}

impl Data {
    pub(super) fn check_constraint_arena(
        &mut self, model: &super::Model, stage: RowStage,
    ) -> Result<(), String> {
        let Some(capacity) = model.arena_memory else {
            return Ok(());
        };
        let contact_end = self.contact_loads.len() * super::custom_contact::CONTACT_ARENA_BYTES;
        let metric = if stage != RowStage::MakeConstraint {
            self.effective_metric_arena_bytes(model, stage != RowStage::InversePosition)
        } else {
            super::discrete::EffectiveMetricArena::default()
        };
        if !model.constraints_enabled || model.nv == 0 {
            return self.check_effective_metric_capacity(contact_end, metric, 0, capacity).map(|_| ());
        }
        let rows = self.constraints.len();
        let dense = super::uses_dense_jacobian(model);
        let equalities = model.equalities_enabled && !model.equalities.is_empty();
        let contacts = model.contacts.enabled && !self.contact_loads.is_empty();
        let stack_base = capacity & !7;
        let nv = model.nv;
        // The counting passes run before any of the solver arrays are reserved.
        let counting = if equalities {
            if dense {
                24
            } else {
                let outer = 24 + 8 * nv + 125 * 4;
                if self.strain_equality_scratch.is_empty() {
                    outer
                } else {
                    outer.next_multiple_of(8) + 24 + 8 * nv
                }
            }
        } else {
            0
        };
        let contact_counting = if contacts {
            let outer = 24 + 4 * nv;
            if !dense && self.weighted_contact_rows.iter().any(Option::is_some) {
                outer.next_multiple_of(8) + 24 + 8 * nv
            } else {
                outer
            }
        } else {
            0
        };
        let counting = counting.max(contact_counting);
        if counting != 0 && contact_end + counting > stack_base {
            self.truncate_uninstantiated_constraints(model, 0);
            return Err("mj_stackAlloc: out of memory, stack overflow during constraint counting".into());
        }
        let nnz = if dense {
            self.jacobian.dense().len()
        } else {
            self.constraint_structural_columns
                .iter()
                .enumerate()
                .take(self.jacobian.rows())
                .map(|(row, columns)| {
                    if columns.is_empty() {
                        self.jacobian.nonzero_count(row)
                    } else {
                        columns.len()
                    }
                })
                .sum()
        };
        // The fixed solver arrays in MJDATA_ARENA_POINTERS_SOLVER, in
        // allocation order.
        let allocated_rows = rows + self.dense_skipped_rows;
        let allocated_nnz = nnz + self.dense_skipped_rows * nv;
        let mut used = contact_end;
        for (width, count) in [
            (4, 5 * allocated_rows + allocated_nnz),
            (8, allocated_nnz + 10 * allocated_rows),
            (4, model.tendons.len()),
            (8, 3 * allocated_rows),
            (4, allocated_rows),
            (8, allocated_rows),
        ] {
            used = used.next_multiple_of(width) + width * count;
        }
        if used <= capacity {
            let sparse = usize::from(!dense);
            let equality_scratch = 24 + (144 + 8 * sparse) * nv;
            if equalities && used + equality_scratch <= stack_base {
                let failing = self.strain_equality_scratch.iter().find(|&&(_, nodes, columns)| {
                    // Positions, node Jacobians, chain maps and the buffers
                    // used to contract one eigenmode remain live for the cell.
                    let cell = 24 + 96 * nodes + (12 * nv).next_multiple_of(8)
                        + (4 * nv).next_multiple_of(8) + 24 * nv
                        + 24 * nodes * columns + 8 * columns + 8 * nv * usize::from(dense);
                    used + equality_scratch + cell > stack_base
                });
                if let Some(&(row, _, _)) = failing {
                    self.truncate_uninstantiated_constraints(model, row);
                    return Err("mj_stackAlloc: out of memory, stack overflow at flex strain equality".into());
                }
            }
            let stages = [
                (equalities, equality_scratch, "mj_instantiateEquality"),
                (model.friction_loss_enabled, 24 + 8 * nv, "mj_instantiateFriction"),
                (model.limits_enabled, 24 + 8 * nv, "mj_instantiateLimit"),
                (contacts, 24 + (192 + 4 * sparse) * nv, "mj_instantiateContact"),
            ];
            if let Some((stage, (_, _, name))) = stages.into_iter().enumerate()
                .find(|(_, (enabled, bytes, _))| *enabled && used + *bytes > stack_base)
            {
                let rows = self.constraints.iter().take_while(|row| {
                    let category = match row.kind {
                        ConstraintKind::Equality => 0,
                        ConstraintKind::FrictionLoss(_) => 1,
                        ConstraintKind::Limit => 2,
                        _ => 3,
                    };
                    category < stage
                }).count();
                self.truncate_uninstantiated_constraints(model, rows);
                let error = if used + 24 > stack_base {
                    "mj_stackAlloc: out of memory, stack overflow".into()
                } else {
                    format!("mj_stackAlloc: out of memory, stack overflow at {name}")
                };
                return Err(error);
            }
            if contacts {
                // mj_jacSum holds the outer contact work arrays while building
                // the weighted Jacobian. Rotational contacts need twice the rows.
                let outer = (24 + (192 + 4 * sparse) * nv).next_multiple_of(8);
                let first_failed = self.weighted_contact_rows.into_iter().enumerate()
                    .filter_map(|(rotational, row)| {
                        let axes = 3 * (rotational + 1);
                        let nested = 24 + (8 * axes * (1 + 2 * sparse) + 8 * sparse) * nv;
                        row.filter(|_| used + outer + nested > stack_base)
                    }).min();
                if let Some(row) = first_failed {
                    self.truncate_uninstantiated_constraints(model, row);
                    return Err("mj_stackAlloc: out of memory, stack overflow at mj_jacSum".into());
                }
            }
        }
        let dual = model.solver == super::Solver::ProjectedGaussSeidel || model.noslip_iterations > 0;
        let inverse = stage == RowStage::InversePosition;
        let project = rows != 0 && (model.exact_constraint_diagonal || (!inverse && dual));
        let mut island_count = 0;
        if !inverse && model.islands_enabled && used <= capacity
            && (rows != 0 || (model.sleep && model.integrator == super::Integrator::Discrete))
        {
            let nv = model.nv;
            let projection_bound = if project {
                let entries = rows.saturating_mul(nv.saturating_add(if dual { rows } else { 0 }));
                // Include the largest projection stack buffers in the fast-path bound.
                128usize.saturating_mul(rows.saturating_add(entries).saturating_add(nv)).saturating_add(64)
            } else {
                0
            };
            // Each tree and each island contains at least one DOF.
            let island_bound = island_arena_end(used, nv, nv, nv, nv, rows);
            let later = projection_bound.saturating_add(
                metric.peak.max(metric.factor.map_or(0, |(offset, factor)| {
                    offset + factor.analysis.max(factor.reserve)
                })).max(metric.island_tail_end(nv)),
            );
            if island_bound.saturating_add(later.max(island_stack_bytes(nv, rows) + 8 * (nv + 1)))
                .saturating_add(7)
                <= capacity
            {
                return Ok(());
            }
            let islands = self.connected_constraint_islands(model);
            if !islands.is_empty() {
                island_count = islands.len();
                let trees = self.dof_parents.iter().filter(|parent| parent.is_none()).count();
                let island_dofs = islands.iter().map(|island| island.dofs.len()).sum();
                // The frame is eight-byte aligned at the high end of the arena.
                let stack_base = capacity & !7;
                let building = island_stack_bytes(trees, rows);
                if used.saturating_add(building) > stack_base {
                    return Err("mj_stackAlloc: out of memory, stack overflow at mj_island".into());
                }
                used = island_arena_end(used, trees, nv, islands.len(), island_dofs, rows);
                if used.saturating_add(building) > stack_base {
                    // The persistent allocation failed while the tree scratch was live.
                    used = usize::MAX;
                } else if used.saturating_add(building + 8 * (island_count + 1)) > stack_base {
                    // The two mapping counters are allocated after the island arrays.
                    return Err("mj_stackAlloc: out of memory, stack overflow at mj_island".into());
                }
            }
        }
        let mut projection_nnz = None;
        if used <= capacity && project {
            let projection = if dense {
                let delassus = if dual { rows.saturating_mul(rows) } else { 0 };
                let y_end = used.saturating_add(nnz.saturating_mul(8));
                let end = y_end.saturating_add(delassus.saturating_mul(8));
                if model.integrator != super::Integrator::Discrete {
                    if y_end <= capacity {
                        check_projection_stack(y_end, capacity & !7, 24 + 8 * model.nv, "mj_makeYNumeric")?;
                    }
                    if dual && end <= capacity {
                        check_projection_stack(end, capacity & !7, 24 + 8 * nnz, "mj_makeARNumeric")?;
                    }
                }
                (end <= capacity).then_some((end, nnz))
            } else {
                self.sparse_projection_end(model, used, capacity, dual)?
            };
            if let Some((end, y_nnz)) = projection {
                used = end;
                projection_nnz = Some(y_nnz);
            } else {
                used = usize::MAX;
            }
        }
        if used > capacity {
            if !self.constraint_arena_warning {
                self.record_warning(crate::WarningKind::ConstraintFull, capacity as i32);
                self.constraint_arena_warning = true;
            }
            self.clear_solver_rows();
            self.clear_contact_constraint_rows();
            used = contact_end;
        }
        if self.constraints.is_empty() {
            island_count = 0;
        }
        let arena_end = self.check_effective_metric_capacity(used, metric, island_count, capacity)?;
        if model.integrator == super::Integrator::Discrete {
            self.deferred_projection = projection_nnz.map(|y_nnz| DeferredProjection { arena_end, y_nnz, dual });
        }
        Ok(())
    }

    fn truncate_uninstantiated_constraints(&mut self, _model: &super::Model, rows: usize) {
        if rows == 0 {
            self.clear_solver_rows();
        } else {
            self.constraints.truncate(rows);
            self.jacobian.truncate(rows);
            self.constraint_structural_columns.truncate(rows);
            self.dual_force.resize(rows, 0.);
            self.wrench_rows.equalities.retain(|equality| {
                equality.rows.iter().flatten().all(|&row| row < rows)
            });
            self.wrench_rows.tendons.retain(|&(_, row, _)| row < rows);
            for row in &mut self.joint_limit_rows {
                if row.is_some_and(|(row, _)| row >= rows) {
                    *row = None;
                }
            }
            for tendon in &mut self.tendons {
                if tendon.limit_row.is_some_and(|(row, _)| row >= rows) {
                    tendon.limit_row = None;
                    tendon.limit_impedance = None;
                }
            }
        }
        self.truncate_contact_constraint_rows(rows);
    }

    fn check_effective_metric_capacity(
        &mut self, used: usize, metric: super::discrete::EffectiveMetricArena,
        islands: usize, capacity: usize,
    ) -> Result<usize, String> {
        let start = used.next_multiple_of(8);
        if metric.general_end.is_some_and(|end| start.saturating_add(end) > capacity) {
            return Err("arena overflow in general flex stiffness assembly".into());
        }
        if metric.peak != 0 && start.saturating_add(metric.peak) > capacity {
            return Err("arena overflow in implicit effective metric".into());
        }
        let mut factor_reserved = false;
        let mut persistent = metric.persistent;
        if let Some((offset, factor)) = metric.factor {
            if start + offset + factor.analysis.max(factor.reserve) <= capacity {
                factor_reserved = factor.reserve != 0;
                if factor_reserved {
                    persistent = offset.next_multiple_of(8) + factor.persistent;
                }
            } else if !self.constraint_arena_warning {
                self.record_warning(crate::WarningKind::ConstraintFull, capacity as i32);
                self.constraint_arena_warning = true;
            }
        }
        let island_end = metric.island_tail_end(islands);
        if !factor_reserved && island_end != 0 {
            if start.saturating_add(island_end) > capacity {
                return Err("arena overflow in implicit effective metric".into());
            }
            persistent = island_end;
        }
        Ok(if persistent == 0 { used } else { start + persistent })
    }

    pub(super) fn check_deferred_projection(
        &self, model: &super::Model, forward: bool,
    ) -> Result<(), String> {
        let (Some(capacity), Some(projection)) = (model.arena_memory, self.deferred_projection) else {
            return Ok(());
        };
        let dual = forward && projection.dual;
        if model.exact_constraint_diagonal || dual {
            check_projection_stack(projection.arena_end, capacity & !7, 24 + 8 * model.nv, "mj_makeYNumeric")?;
        }
        if dual {
            if super::uses_dense_jacobian(model) {
                check_projection_stack(
                    projection.arena_end, capacity & !7, 24 + 8 * projection.y_nnz, "mj_makeARNumeric",
                )?;
            } else {
                check_sparse_numeric_projection(
                    projection.arena_end, capacity & !7, model.nv, self.constraints.len(), projection.y_nnz,
                )?;
            }
        }
        Ok(())
    }

    fn sparse_projection_end(
        &self,
        model: &super::Model,
        used: usize,
        capacity: usize,
        dual: bool,
    ) -> Result<Option<(usize, usize)>, String> {
        let rows = self.constraints.len();
        let stack_base = capacity & !7;
        let y_start = used + 8 * rows; // row widths and addresses
        if y_start > capacity {
            return Ok(None);
        }
        check_projection_stack(y_start, stack_base, 24 + 4 * model.nv, "mj_makeYSymbolic")?;
        let mut simple = vec![false; model.nv];
        for body in model.bodies.iter().filter(|body| body.simple != 0) {
            for joint in &model.joints[body.joints.clone()] {
                simple[joint.dofs()].fill(true);
            }
        }

        // Y extends each Jacobian column by the corresponding lower inertia row.
        let mut y_columns = dual.then(|| vec![Vec::new(); model.nv]);
        let mut y_rows = Vec::new();
        let mut y_row_ends = Vec::new();
        let mut visited = vec![usize::MAX; model.nv];
        let mut y_nnz = 0;
        for (row, (columns, values)) in self
            .constraint_structural_columns
            .iter()
            .zip(self.jacobian.dense().chunks_exact(model.nv))
            .enumerate()
        {
            let mut add_column = |column: usize| {
                let mut ancestor = Some(column);
                while let Some(dof) = ancestor {
                    if visited[dof] != row {
                        visited[dof] = row;
                        y_nnz += 1;
                        if let Some(y_columns) = &mut y_columns {
                            y_columns[dof].push(row);
                        }
                        if dual {
                            y_rows.push(dof);
                        }
                    }
                    ancestor = if simple[column] { None } else { self.dof_parents[dof] };
                }
            };
            if columns.is_empty() {
                for (column, &value) in values.iter().enumerate() {
                    if value != 0. {
                        add_column(column);
                    }
                }
            } else {
                for &column in columns {
                    add_column(column);
                }
            }
            if y_start + 12 * y_nnz > capacity {
                return Ok(None);
            }
            if dual {
                y_row_ends.push(y_rows.len());
            }
        }

        let y_end = y_start + 12 * y_nnz;
        let numeric = model.integrator != super::Integrator::Discrete;
        if numeric {
            check_projection_stack(y_end, stack_base, 24 + 8 * model.nv, "mj_makeYNumeric")?;
        }
        let Some(y_columns) = y_columns else {
            return Ok(Some((y_end, y_nnz)));
        };
        // The full sparse Delassus matrix connects rows sharing a Y column.
        let transpose = 24 + 4 * (2 * model.nv + y_nnz);
        let transpose_top = check_projection_stack(y_end, stack_base, transpose, "mj_makeARSymbolic")?;
        let row_end = y_end + 8 * rows;
        if row_end > transpose_top {
            return Ok(None);
        }
        let diagonal_top = check_projection_stack(row_end, transpose_top, 4 * rows, "mj_makeARSymbolic")?;
        let symbolic = 24 + 4 * (2 * rows + model.nv);
        check_projection_stack(row_end, diagonal_top & !7, symbolic, "mju_sqrMatTDSparseSymbolic")?;
        let delassus_start = row_end.next_multiple_of(8);
        if delassus_start > diagonal_top {
            return Ok(None);
        }
        let max_entries = (diagonal_top - delassus_start) / 12;
        let mut visited = vec![usize::MAX; rows];
        let mut entries = 0;
        let mut start = 0;
        for (row, end) in y_row_ends.into_iter().enumerate() {
            for &column in &y_rows[start..end] {
                for &other in &y_columns[column] {
                    if visited[other] != row {
                        visited[other] = row;
                        entries += 1;
                    }
                }
            }
            if entries > max_entries {
                return Ok(None);
            }
            start = end;
        }
        let end = delassus_start + 12 * entries;
        check_projection_stack(end, diagonal_top & !7, symbolic + 4 * rows, "mju_sqrMatTDSparseSymbolic")?;
        if numeric {
            check_sparse_numeric_projection(end, stack_base, model.nv, rows, y_nnz)?;
        }
        Ok(Some((end, y_nnz)))
    }

    pub(super) fn refresh_constraint_velocities(&mut self, model: &super::Model) {
        let dense = super::uses_dense_jacobian(model);
        let discrete = model.integrator == super::Integrator::Discrete;
        for id in 0..self.constraints.len() {
            let row = self.constraints[id];
            let jacobian = &self.jacobian.dense()[id * model.nv..(id + 1) * model.nv];
            let columns = &self.constraint_structural_columns[id];
            let velocity = row.surface_velocity
                + if dense {
                    super::mujoco_dot(jacobian, &self.qvel)
                } else if row.kind.is_contact() || !columns.is_empty() {
                    super::mujoco_sparse_dot(columns.iter().copied(), jacobian, &self.qvel)
                } else {
                    let used = jacobian.iter().enumerate().filter_map(|(i, &value)| {
                        (value != 0.).then_some(i)
                    });
                    super::mujoco_sparse_dot(used, jacobian, &self.qvel)
                };
            let bias = if !discrete {
                row.spatial_bias.map(|(axis, previous)| {
                    let next = self.spatial_constraint_bias(model, row.source, axis);
                    (axis, previous, next)
                })
            } else {
                None
            };
            let row = &mut self.constraints[id];
            if !discrete {
                row.acceleration += row.velocity_gain * (velocity - row.reference_velocity);
                row.reference_velocity = velocity;
                if let Some((axis, previous, next)) = bias {
                    row.acceleration -= (next - previous) * row.reference_scale;
                    row.spatial_bias = Some((axis, next));
                }
            }
            row.velocity = velocity;
        }
    }

    pub(super) fn refresh_discrete_constraint_references(&mut self, model: &super::Model) {
        let regularizer_changes = self.regularize_discrete_constraints(model);
        self.refresh_constraint_velocities(model);
        for (index, change) in regularizer_changes.into_iter().enumerate() {
            let previous = self.constraints[index];
            let spatial_bias = previous.spatial_bias.map(|(axis, old)| {
                (axis, old, self.spatial_constraint_bias(model, previous.source, axis))
            });
            let row = &mut self.constraints[index];
            if let Some(change) = change {
                row.acceleration += row.velocity_gain * (row.velocity - row.reference_velocity)
                    + row.adhesion_reference * change;
            } else {
                row.acceleration = row.position_gain * row.position
                    + row.velocity_gain * row.velocity + row.adhesion_reference * row.regularizer;
            }
            row.reference_velocity = row.velocity;
            if let Some((axis, old, next)) = spatial_bias {
                row.acceleration -= (next - change.map_or(0., |_| old)) * row.reference_scale;
                row.spatial_bias = Some((axis, next));
            }
        }
    }

    fn regularize_discrete_constraints(&mut self, model: &super::Model) -> Vec<Option<f64>> {
        let mut changes = Vec::with_capacity(self.constraints.len());
        let mut id = 0;
        while id < self.constraints.len() {
            let first = self.constraints[id];
            let count = match first.kind {
                ConstraintKind::EllipticContact { dimension, .. } => dimension,
                ConstraintKind::ContactPyramid(_) => self.constraints[id..]
                    .iter()
                    .take_while(|row| row.source == first.source)
                    .count(),
                _ => 1,
            };
            let start = id * model.nv;
            self.joint_row
                .copy_from_slice(&self.jacobian.dense()[start..start + model.nv]);
            let weight = self.constraint_inverse_weight(model, first.approximate_weight);
            let minimum = (1. - 0.9999) * weight / 0.9999;
            let mut regularizer = (((1. - first.impedance) * weight / first.impedance).max(1e-15)
                * first.reference_scale)
                .max(minimum);
            if let ConstraintKind::ContactPyramid(scale) = first.kind {
                regularizer *= scale;
            }
            for row in &mut self.constraints[id..id + count] {
                let scale = if first.regularizer > 0. {
                    row.regularizer / first.regularizer
                } else if let (ConstraintKind::EllipticContact { mu, .. }, ConstraintKind::EllipticFriction(friction)) =
                    (first.kind, row.kind)
                {
                    (mu / friction).powi(2)
                } else {
                    1.
                };
                let next_regularizer = regularizer * scale;
                changes.push((row.regularizer > 0.).then_some(next_regularizer - row.regularizer));
                row.regularizer = next_regularizer;
                row.inverse_regularizer = 1. / next_regularizer;
            }
            id += count;
        }
        changes
    }

    pub(super) fn mark_rows(&mut self, start: usize, source: ConstraintSource) {
        for row in &mut self.constraints[start..] {
            row.source = source;
        }
    }

    pub(crate) fn subtract_constraint_reference(&self, residual: &mut [f64]) {
        for (value, row) in residual.iter_mut().zip(&self.constraints) {
            *value -= row.acceleration;
        }
    }

    pub(crate) fn constraint_rows(&self) -> Vec<ConstraintRow> {
        self.constraints
            .iter()
            .map(|r| ConstraintRow {
                source: r.source,
                position_error: r.position,
                velocity: r.velocity,
                reference_acceleration: r.acceleration,
                regularizer: r.regularizer,
                inverse_regularizer: r.inverse_regularizer,
                impedance: r.impedance,
                friction_loss: match r.kind {
                    ConstraintKind::FrictionLoss(limit) => limit,
                    _ => 0.,
                },
            })
            .collect()
    }

    pub(crate) fn constraint_jacobian(&self) -> crate::SparseJacobian {
        let mut result = crate::SparseJacobian::new(self.qvel.len(), self.nefc());
        for row in self.jacobian.dense().chunks_exact(self.qvel.len().max(1)) {
            result.push(row.iter().copied().enumerate());
        }
        result
    }

    pub(crate) fn constraint_update(
        &mut self,
        residual: &[f64],
        hessians: bool,
    ) -> ConstraintUpdate {
        use ConstraintState::*;
        let mut result = ConstraintUpdate {
            cost: 0.,
            states: vec![Satisfied; residual.len()],
            cone_hessians: Vec::new(),
        };
        self.dual_force.resize(residual.len(), 0.);
        let mut i = 0;
        while i < residual.len() {
            let row = self.constraints[i];
            let x = residual[i];
            if let ConstraintKind::EllipticContact { dimension, .. } = row.kind {
                let block = i..i + dimension;
                let eval =
                    elliptic::evaluate(block.clone().map(|k| (self.constraints[k], residual[k])));
                let state = eval.state;
                result.cost += eval.cost;
                result.states[block.clone()].fill(state);
                for (k, force) in self.dual_force[block].iter_mut().enumerate() {
                    *force = -eval.gradient[k];
                }
                if hessians && state == Cone {
                    let mut values = Vec::with_capacity(dimension * dimension);
                    for r in 0..dimension {
                        for c in 0..dimension {
                            values.push(eval.hessian[(r, c)]);
                        }
                    }
                    result.cone_hessians.push(ConeHessian {
                        first_row: i,
                        dimension,
                        values,
                    });
                }
                i += dimension;
                continue;
            }
            result.states[i] = row.scalar_state(x);
            self.dual_force[i] = -row.derivatives(x).0;
            result.cost += row.cost(x);
            i += 1;
        }
        if !residual.is_empty() {
            self.refresh_constraint_force();
        }
        result
    }
}

fn check_sparse_numeric_projection(
    used: usize, stack_base: usize, nv: usize, rows: usize, y_nnz: usize,
) -> Result<(), String> {
    let transpose_top = check_projection_stack(used, stack_base, 24 + 4 * (2 * nv + y_nnz), "mj_makeARNumeric")?;
    let numeric_top = check_projection_stack(
        used, transpose_top & !7, 8 * y_nnz + 4 * rows, "mj_makeARNumeric",
    )?;
    check_projection_stack(used, numeric_top & !7, 24 + 64 * rows, "mju_sqrMatTDSparseNumeric")?;
    Ok(())
}

fn check_projection_stack(used: usize, top: usize, bytes: usize, stage: &str) -> Result<usize, String> {
    top.checked_sub(bytes).filter(|&next| next >= used).ok_or_else(|| {
        format!("mj_stackAlloc: out of memory, stack overflow at {stage}")
    })
}

fn island_stack_bytes(trees: usize, rows: usize) -> usize {
    // Stack frame, constraint-to-tree map, disjoint-set parents and tree-to-island map.
    24 + 4 * (rows + 2 * trees)
}

// Consecutive allocations of the same scalar width in MJDATA_ARENA_POINTERS_ISLAND.
fn island_arena_end(
    mut used: usize,
    trees: usize,
    nv: usize,
    islands: usize,
    island_dofs: usize,
    rows: usize,
) -> usize {
    for (width, count) in [
        (4, 2 * trees + 3 * nv + 5 * islands),
        (8, 3 * island_dofs),
        (4, 5 * rows + 4 * islands),
        (8, 4 * rows),
        (4, rows),
        (8, rows + island_dofs),
    ] {
        used = used.next_multiple_of(width) + width * count;
    }
    used
}

impl super::Constraint {
    pub(super) fn scalar_state(self, x: f64) -> ConstraintState {
        use ConstraintState::*;
        match self.kind {
            ConstraintKind::Equality => Quadratic,
            ConstraintKind::FrictionLoss(limit) => {
                let threshold = self.regularizer * limit;
                if x <= -threshold {
                    LinearNegative
                } else if x >= threshold {
                    LinearPositive
                } else {
                    Quadratic
                }
            }
            _ if x < 0. => Quadratic,
            _ => Satisfied,
        }
    }
}
