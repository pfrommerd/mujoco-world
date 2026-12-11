use nalgebra::DMatrix;
use std::collections::BTreeSet;

use super::passive::{force_slope, joint_spring_components};
use super::{Data, JointKind, Model, Solver, Vec3, dot};

#[derive(Clone, Copy, Default)]
pub(super) struct FlexStiffnessArena {
    entries: usize,
    general_scratch: Option<usize>,
    covered: usize,
    bend_dofs: usize,
    factor: Option<FlexFactorArena>,
}

#[derive(Clone, Copy)]
pub(super) struct FlexFactorArena {
    pub(super) analysis: usize,
    pub(super) reserve: usize,
    pub(super) persistent: usize,
}

#[derive(Default)]
pub(super) struct EffectiveMetricArena {
    pub(super) peak: usize,
    pub(super) persistent: usize,
    pub(super) general_end: Option<usize>,
    pub(super) factor: Option<(usize, FlexFactorArena)>,
    pub(super) island_tail: Option<(usize, usize)>,
}

impl EffectiveMetricArena {
    pub(super) fn island_tail_end(&self, islands: usize) -> usize {
        if islands == 0 {
            return 0;
        }
        self.island_tail.map_or(0, |(offset, indices)| {
            // efm_L starts with a numeric tag, followed by packed integer lists.
            offset.next_multiple_of(8) + 8 + (4 * (indices + 3 * (islands + 1))).next_multiple_of(8)
        })
    }
}

fn has_metric_actuators(model: &Model) -> bool {
    use crate::mjcf::{BiasKind, GainKind};

    model.actuation_enabled && model.actuators.iter().any(|actuator| {
        matches!(actuator.gain_kind, GainKind::Affine | GainKind::So3 | GainKind::Muscle | GainKind::DcMotor)
            || matches!(actuator.bias_kind, BiasKind::Affine | BiasKind::So3 | BiasKind::Muscle | BiasKind::DcMotor)
    })
}

impl Model {
    pub(super) fn flex_stiffness_arena(&self) -> FlexStiffnessArena {
        use crate::mjb::RodBendKind;

        if self.arena_memory.is_none() || self.integrator != super::Integrator::Discrete {
            return FlexStiffnessArena::default();
        }
        let standard = self.flexes.iter().filter(|flex| !flex.interpolation && !flex.is_rigid());
        let simple = |flex: &crate::mjb::EdgeFlex| {
            flex.vertices.iter().all(|&(body, _)| {
                let body = &self.bodies[self.bodies[body].weld];
                body.ancestors.is_empty()
                    || (body.ancestors.len() == 3 && body.joints.len() == 3
                        && self.joints[body.joints.clone()].iter().enumerate().all(|(i, joint)| {
                            joint.kind == JointKind::Slide
                                && (joint.axis.as_ref() - Vec3::ith(i, 1.)).amax() <= 1e-15
                        }))
            })
        };
        let has_stretch = |flex: &crate::mjb::EdgeFlex| {
            flex.elasticity.stretch.as_ref().and_then(|stretch| stretch.elements.first())
                .is_some_and(|element| element.stiffness[0] != 0.)
        };
        let bend_dofs = 3 * standard.clone()
            .filter(|flex| flex.info.dimension == 2 && !flex.elasticity.bending.is_empty() && simple(flex))
            .flat_map(|flex| flex.vertices.iter().map(|&(body, _)| self.bodies[body].weld))
            .filter(|&body| !self.bodies[body].ancestors.is_empty())
            .collect::<BTreeSet<_>>().len();
        let grids = self.flexes.iter().filter_map(|flex| flex.grid.as_ref())
            .filter(|grid| !grid.rigid && !grid.strain && grid.has_stretch());
        let simple_grids = grids.clone().all(|grid| grid.nodes.iter().all(|&(body, _)| {
            let body = &self.bodies[self.bodies[body].weld];
            body.ancestors.is_empty() || (body.simple == 2 && body.ancestors.len() == 3)
        }));
        let general = self.solver == Solver::Newton && (!simple_grids || standard.clone().any(|flex| {
            (has_stretch(flex) || !flex.elasticity.rod.is_empty() || !flex.elasticity.bending.is_empty())
                && !simple(flex)
        }));
        let assemble_grids = (simple_grids || general) && grids.clone().next().is_some();
        let flexes = standard.filter(|flex| general || simple(flex));
        let assemble_bending = self.solver == Solver::Newton
            || assemble_grids
            || self.flexes.iter().any(|flex| flex.uses_passive_contact())
            || flexes.clone().any(|flex| has_stretch(flex) || !flex.elasticity.rod.is_empty());
        let mut blocks = BTreeSet::new();
        let mut slots = BTreeSet::new();
        let mut candidates = 0;
        let welded_bodies = |attachments: &[(usize, Vec3)]| {
            attachments.iter().map(|&(body, _)| self.bodies[body].weld)
                .collect::<Vec<_>>()
        };
        let mut add_stencil = |bodies: &[usize], vertices: &[usize]| {
            let bodies = vertices.iter().map(|&vertex| bodies[vertex])
                .filter(|&body| !self.bodies[body].ancestors.is_empty());
            for row in bodies.clone() {
                candidates += vertices.len();
                blocks.extend(bodies.clone().map(|column| (row, column)));
            }
        };
        for flex in flexes.filter(|flex| {
            has_stretch(flex) || !flex.elasticity.rod.is_empty()
                || (assemble_bending && !flex.elasticity.bending.is_empty())
        }) {
            let bodies = welded_bodies(&flex.vertices);
            slots.extend(bodies.iter().copied()
                .filter(|&body| !self.bodies[body].ancestors.is_empty()));
            if flex.info.dimension == 1 {
                for hinge in &flex.elasticity.rod {
                    match hinge.kind {
                        RodBendKind::Single { .. } => add_stencil(&bodies, &hinge.vertices),
                        RodBendKind::Pair { last, .. } => {
                            let [a, b, c] = hinge.vertices;
                            add_stencil(&bodies, &[a, b, c, last]);
                        }
                    }
                }
                continue;
            }
            if has_stretch(flex) {
                for element in flex.elements.chunks_exact(flex.info.dimension as usize + 1) {
                    add_stencil(&bodies, element);
                }
            }
            if assemble_bending {
                for (&[a, b], hinge) in flex.info.edges.iter().zip(&flex.elasticity.bending) {
                    if let [Some(c), Some(d)] = hinge.opposite {
                        add_stencil(&bodies, &[a, b, c, d]);
                    }
                }
            }
        }
        if assemble_grids {
            for grid in grids {
                let bodies = welded_bodies(&grid.nodes);
                slots.extend(bodies.iter().copied()
                    .filter(|&body| !self.bodies[body].ancestors.is_empty()));
                for element in &grid.elements {
                    if element.normal.is_some() || element.stiffness.first().is_some_and(|&v| v != 0.) {
                        add_stencil(&bodies, &element.nodes);
                    }
                }
            }
        }
        let simple_triple = |id: usize| {
                let body = &self.bodies[id];
                body.ancestors.len() == 3 && body.joints.len() == 3
                    && (body.simple == 2 || self.joints[body.joints.clone()].iter().enumerate().all(|(i, joint)| {
                        joint.kind == JointKind::Slide
                            && (joint.axis.as_ref() - Vec3::ith(i, 1.)).amax() <= 1e-15
                    }))
        };
        let factor_eligible = !assemble_grids && !self.flexes.iter().any(|flex| {
            flex.info.dimension == 3 && (flex.has_elasticity() || flex.uses_passive_contact())
        });
        if !general || blocks.is_empty() {
            let covered: Vec<_> = blocks.iter().map(|&(row, _)| row).collect::<BTreeSet<_>>()
                .into_iter().filter(|&id| simple_triple(id))
                .map(|id| self.bodies[id].ancestors[0]).collect();
            let factor = if factor_eligible && !covered.is_empty() {
                self.flex_factor_arena(&covered, 3 * blocks.len())
            } else {
                None
            };
            return FlexStiffnessArena {
                entries: 9 * blocks.len(), covered: covered.len(), bend_dofs, factor, general_scratch: None,
            };
        }

        let chain = |body: usize| {
            let body = &self.bodies[body];
            if body.simple != 0 {
                let joints = &self.joints[body.joints.clone()];
                &body.ancestors[body.ancestors.len() - joints.iter().map(|joint| joint.dofs().len()).sum::<usize>()..]
            } else {
                &body.ancestors
            }
        };
        let active_slots: BTreeSet<_> = blocks.iter().map(|&(row, _)| row).collect();
        let mut entries = BTreeSet::new();
        for (row, column) in blocks {
            for &dof in chain(row) {
                entries.extend(chain(column).iter().map(|&other| (dof, other)));
            }
        }
        let chains: usize = slots.iter().map(|&body| chain(body).len()).sum();
        let active_chains: usize = active_slots.iter().map(|&body| chain(body).len()).sum();
        // Slot maps, duplicated adjacency, body chains and row work arrays remain
        // on the stack when the general assembly allocates its CSR arrays.
        let vertices: usize = self.flexes.iter().map(|flex| flex.vertices.len()).sum();
        let nodes: usize = if assemble_grids {
            self.flexes.iter().filter_map(|flex| flex.grid.as_ref()).map(|grid| grid.nodes.len()).sum()
        } else {
            0
        };
        let scratch_ints = self.bodies.len() + vertices + nodes + 6 * slots.len() + 2 * candidates
            + 4 * self.nv + 4 + chains + active_chains;
        let mut covered = Vec::new();
        let mut kcap = 0;
        for (_, body) in self.bodies.iter().enumerate().filter(|(id, _)| simple_triple(*id)) {
            let dof = body.ancestors[0];
            let width = entries.range((dof, 0)..=(dof, usize::MAX)).count();
            if width != 0 {
                covered.push(dof);
                kcap += width;
            }
        }
        let factor = if factor_eligible && !covered.is_empty() {
            self.flex_factor_arena(&covered, kcap)
        } else {
            None
        };
        FlexStiffnessArena {
            entries: entries.len(),
            general_scratch: Some(24 + 4 * scratch_ints),
            covered: covered.len(),
            bend_dofs,
            factor,
        }
    }

    fn flex_factor_arena(
        &self, covered: &[usize], kcap: usize,
    ) -> Option<FlexFactorArena> {
        use crate::mjb::RodBendKind;

        let nb = covered.len();
        if nb > 8192 {
            return None;
        }
        let mut ranks = vec![None; self.nv];
        let mut count = 0;
        let covered_dofs: BTreeSet<_> = covered.iter().copied().collect();
        for dof in crate::mjb::flex_order::vertices(self).into_iter().take_while(|&dof| dof >= 0) {
            let dof = dof as usize;
            if covered_dofs.contains(&dof) {
                ranks[dof] = Some(count);
                count += 1;
            }
        }
        if count != nb {
            return None;
        }
        let mut graph = vec![BTreeSet::new(); nb];
        let mut edge_capacity = 0;
        for flex in &self.flexes {
            let rank = |vertex: usize| {
                let body = &self.bodies[flex.vertices[vertex].0];
                let joints = &self.joints[body.joints.clone()];
                let first = joints.first()?.dof;
                let last = joints.last()?.dofs().end;
                if last - first == 3 { ranks[first] } else { None }
            };
            let mut add_edge = |a, b| {
                edge_capacity += 1;
                if let (Some(a), Some(b)) = (rank(a), rank(b)) && a != b {
                    graph[a.min(b)].insert(a.max(b));
                }
            };
            for &[a, b] in &flex.info.edges {
                add_edge(a, b);
            }
            for hinge in &flex.elasticity.rod {
                let [a, b, c] = hinge.vertices;
                add_edge(a, c);
                if let RodBendKind::Pair { last, .. } = hinge.kind {
                    add_edge(b, last);
                    add_edge(a, last);
                }
            }
        }
        let neighbors = kcap + 2 * edge_capacity;
        let words = nb.div_ceil(64);
        let ints = |n: usize| 4 * n.max(1) + 3;
        let nums = |n: usize| 8 * n.max(1) + 7;
        let frame = 31;
        let analysis = 2 * frame + ints(self.nv) + 8 * ints(nb) + 3 * ints(nb + 1)
            + ints(kcap) + 2 * ints(2 * edge_capacity) + 2 * ints(neighbors)
            + nums(nb * words) + nums(words) + ints(5 * nb + words) + 3 * ints(3 * nb);
        if graph.iter().all(BTreeSet::is_empty) {
            return Some(FlexFactorArena { analysis, reserve: 0, persistent: 0 });
        }
        // Walk the reverse-order block elimination tree to count factor fill.
        let mut parent = vec![None; nb];
        let mut seen = vec![usize::MAX; nb];
        let mut off_diagonal = 0;
        for row in (0..nb).rev() {
            seen[row] = row;
            for &column in &graph[row] {
                let mut column = column;
                while seen[column] != row {
                    seen[column] = row;
                    off_diagonal += 1;
                    if let Some(next) = parent[column] {
                        column = next;
                    } else {
                        parent[column] = Some(row);
                        break;
                    }
                }
            }
        }
        let values = 6 * nb + 9 * off_diagonal;
        let packed = (2 + 8 * nb + values + 2 * off_diagonal).div_ceil(2);
        let reserve = nums(1 + packed + values) + nums(1 + values) + 6 * ints(nb)
            + nums(3 * nb) + frame + nums(9 * nb) + ints(self.nv);
        Some(FlexFactorArena { analysis, reserve, persistent: 8 * (1 + packed + values) })
    }

    pub(super) fn uses_interpolated_stretch(&self) -> bool {
        self.flexes.iter().any(|flex| {
            flex.grid
                .as_ref()
                .is_some_and(|grid| !grid.rigid && grid.has_stretch())
                && (self.springs_enabled || (self.dampers_enabled && flex.elasticity.damping > 0.))
        })
    }
}

impl Data {
    pub(super) fn effective_metric_arena_bytes(
        &self, model: &Model, forward: bool,
    ) -> EffectiveMetricArena {
        if model.integrator != super::Integrator::Discrete {
            return EffectiveMetricArena::default();
        }
        let nv = model.nv;
        let coupled = model.solver != Solver::ProjectedGaussSeidel;
        let passive = model.springs_enabled || model.dampers_enabled;
        let fluid = passive && model.fluid.is_active();
        let twist = passive && coupled && model.flexes.iter().any(|flex| {
            !flex.is_rigid() && flex.elasticity.rod_chain.is_some()
        });
        // efm_c, efm_ck and the two flex CSR row arrays are always reserved.
        let mut bytes = 16 * nv;
        if coupled {
            let actuators = has_metric_actuators(model);
            // The lists reserve space for every compiled tendon or actuator.
            for count in [
                model.tendons.len(),
                if actuators { model.actuators.len() } else { 0 },
            ] {
                bytes = (bytes + 4 * count).next_multiple_of(8) + 16 * count;
            }
            if actuators {
                bytes += 8 * nv; // efm_ca
            }
        }
        if twist || self.reserves_discrete_backbone(model) {
            bytes += 16 * nv; // efm_diag and efm_sdiag
        }
        if fluid {
            // efm_fluid uses the structural size of the compressed inertia.
            let inertia_entries: usize = model.bodies.iter().map(|body| {
                let own_dofs: usize = model.joints[body.joints.clone()]
                    .iter().map(|joint| joint.dofs().len()).sum();
                if body.simple != 0 {
                    own_dofs
                } else {
                    let ancestors = body.ancestors.len() - own_dofs;
                    (ancestors + 1..=body.ancestors.len()).sum()
                }
            }).sum();
            bytes += 8 * inertia_entries;
        }
        bytes += 8 * nv; // efm_K_rownnz and efm_K_rowadr
        let flex = &self.flex_stiffness_arena;
        bytes += (4 * flex.entries).next_multiple_of(8) + 8 * flex.entries;
        let general_end = flex.general_scratch.map(|scratch| bytes + scratch);
        let mut peak = general_end.unwrap_or(bytes);
        let entries = self.passive_contact_arena_entries;
        if entries != 0 {
            // The packed index and value arrays coexist with the position-stage
            // Jacobian scratch, before zero columns are removed.
            let packed = (4 * entries).next_multiple_of(8) + 8 * entries;
            let scratch = 24 + 96 * nv + (4 * (nv + model.flexes.len())).next_multiple_of(8)
                + 8 * self.contact_loads.len();
            bytes += packed;
            peak = peak.max(bytes + scratch);
        }
        let factor = if forward && flex.entries != 0 {
            bytes += 4 * flex.covered.max(1);
            flex.factor.map(|factor| (bytes, factor))
        } else {
            None
        };
        let island_tail = (forward && !model.ipc && !model.flexes.is_empty()).then(|| {
            let indices = if flex.covered == 0 { flex.bend_dofs } else { flex.covered };
            (bytes, 4 + indices + model.flexes.len())
        });
        EffectiveMetricArena { peak: peak.max(bytes), persistent: bytes, general_end, factor, island_tail }
    }

    /// Solve position-stage flex blocks while the rigid backbone is unfactored.
    pub(super) fn solve_startup_flex_blocks(&self, metric: &DMatrix<f64>) -> Option<Vec<f64>> {
        let dofs: Vec<_> = self.discrete_flex_block_order.iter().copied()
            .filter(|&start| {
                (start..start + 3).any(|dof| {
                    self.discrete_flex_stiffness.row(dof).iter().any(|&entry| entry != 0.)
                })
            })
            .flat_map(|start| start..start + 3)
            .collect();
        if dofs.is_empty() {
            return None;
        }
        let matrix = DMatrix::from_fn(dofs.len(), dofs.len(), |i, j| metric[(dofs[i], dofs[j])]);
        let rhs = nalgebra::DVector::from_iterator(
            dofs.len(),
            dofs.iter().map(|&dof| self.smooth_force[dof]),
        );
        let solution = matrix.cholesky()?.solve(&rhs);
        let mut acceleration = vec![0.; self.qvel.len()];
        for (dof, value) in dofs.into_iter().zip(solution.iter().copied()) {
            acceleration[dof] = value;
        }
        Some(acceleration)
    }

    pub(super) fn reserves_discrete_backbone(&self, model: &Model) -> bool {
        use crate::mjcf::Transmission;

        if self.discrete_metric.is_none() {
            return false;
        }
        if (model.springs_enabled || model.dampers_enabled) && model.fluid.is_active() {
            return true;
        }
        if model.dampers_enabled
            && (self.dof_damping.iter().any(|damping| *damping != [0.; 3])
                || model.actuators.iter().any(|actuator| {
                    actuator.has_passive_properties()
                        && matches!(actuator.transmission.target(), Some(Transmission::Joint(_)))
                }))
        {
            return true;
        }
        if model.springs_enabled {
            for joint in &model.joints {
                let mut positive = false;
                joint_spring_components(model, &self.qpos, &self.plastic, joint, |_, _, x| {
                    positive |= force_slope(joint.stiffness, x) > 0.;
                });
                if positive {
                    return true;
                }
            }
        }
        if model.solver == Solver::ProjectedGaussSeidel {
            return false;
        }
        has_metric_actuators(model) || (0..model.tendons.len()).any(|id| {
            let awake = self.sleep.as_ref().is_none_or(|sleep| {
                !sleep.has_sleepers() || sleep.tendon_asleep(id) == Some(false)
            });
            awake && model.tendon_has_metric_terms(id)
        })
    }

    pub(super) fn discrete_qh_diagonal(&self, dof: usize) -> f64 {
        // `discrete_diagonal` is the already accumulated M + efm_sdiag base.
        // Add the flex diagonal once, matching mj_effPrec's treatment of efm_K.
        // Reconstructing efm_sdiag as (base - M) and then adding it back loses
        // bits before the flex term is applied.
        if self.discrete_flex_qh_dof[dof] {
            self.discrete_diagonal[dof] + self.discrete_flex_diagonal[dof]
        } else {
            self.discrete_diagonal[dof]
        }
    }

    pub(super) fn add_passive_flex_contact(
        &mut self,
        model: &Model,
        sides: [&[(usize, f64)]; 2],
        distance: f64,
        jacobian_width: usize,
    ) {
        let Some(metric) = &mut self.discrete_metric else {
            return;
        };
        let mass = sides
            .into_iter()
            .flatten()
            .filter_map(|&(body, _)| {
                let weld = &model.bodies[model.bodies[body].weld];
                let joints = &model.joints[weld.joints.clone()];
                let start = joints.first()?.dof;
                let end = joints.last()?.dofs().end;
                (end - start == 3).then_some(self.mass[(start, start)])
            })
            .filter(|&mass| mass > 0.)
            .reduce(f64::min);
        let Some(mass) = mass else {
            return;
        };
        if jacobian_width != 0 {
            self.passive_contact_arena_entries += 2 + jacobian_width;
        }
        // The contact force activates at zero separation. Every detected passive
        // contact also contributes a rank-one term to the discrete inertia.
        let stiffness = 5e7 * mass;
        let scale = model.timestep.powi(2) * stiffness;
        let force = -stiffness * distance.min(0.);
        let effective_force = force - model.timestep * stiffness * dot(&self.joint_row, &self.qvel);
        let entries = || {
            self.joint_row
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, value)| value != 0.)
        };
        self.prepared_flex_contact_rows.push((stiffness, entries().collect()));
        for (i, value) in entries() {
            // MuJoCo applies the packed rank-one contact rows with fused
            // multiply-adds; preserve the same rounding at each accumulation.
            self.spring_force[i] = force.mul_add(value, self.spring_force[i]);
            let prepared = &mut self.prepared_flex_contact_spring[i];
            *prepared = force.mul_add(value, *prepared);
            self.passive[i] = force.mul_add(value, self.passive[i]);
            self.physical_smooth_force[i] = force.mul_add(value, self.physical_smooth_force[i]);
            self.smooth_force[i] = effective_force.mul_add(value, self.smooth_force[i]);
            self.discrete_coupled_dofs[i] = true;
            for (j, column) in entries() {
                metric[(i, j)] += scale * value * column;
            }
        }
    }

    pub(super) fn apply_prepared_flex_contact_metric(&mut self, model: &Model) {
        let Some(metric) = &mut self.discrete_metric else {
            return;
        };
        let dt = model.timestep;
        for (stiffness, columns) in &self.prepared_flex_contact_rows {
            let speed: f64 = columns.iter().map(|&(dof, j)| j * self.qvel[dof]).sum();
            let effective_force = -dt * stiffness * speed;
            let scale = dt * dt * stiffness;
            for &(i, value) in columns {
                self.smooth_force[i] = effective_force.mul_add(value, self.smooth_force[i]);
                self.discrete_coupled_dofs[i] = true;
                for &(j, column) in columns {
                    metric[(i, j)] += scale * value * column;
                }
            }
        }
    }

    /// Assemble the Newton solve metric and its tree-structured backbone.
    pub(super) fn build_discrete_metric(&mut self, model: &Model, metric: &mut DMatrix<f64>) {
        let dt = model.timestep;
        self.discrete_coupled_dofs.fill(false);
        self.discrete_transmission_dofs.fill(false);
        self.discrete_metric_without_grid = None;
        self.discrete_grid_metric.clear();
        self.discrete_simple_grid_rows = None;
        self.discrete_flex_diagonal.fill(0.);
        self.discrete_flex_stiffness.fill(0.);
        self.discrete_efm_diagonal.fill(0.);
        self.discrete_rod_bend_diagonal.fill(0.);
        self.discrete_rod_twist_dofs.fill(false);
        self.discrete_rod_twist_rank1.clear();
        self.discrete_flex_qh_dof.fill(false);
        metric.copy_from(&self.mass);
        if model.dampers_enabled {
            for (dof, &damping) in self.dof_damping.iter().enumerate() {
                let addition = dt * force_slope(damping, self.qvel[dof].abs()).max(0.);
                metric[(dof, dof)] += addition;
                self.discrete_efm_diagonal[dof] += addition;
            }
        }
        for joint in &model.joints {
            if model.springs_enabled && joint.stiffness != [0.; 3] {
                joint_spring_components(
                    model,
                    &self.qpos,
                    &self.plastic,
                    joint,
                    |start, displacement, coordinate| {
                        let stiffness = dt * force_slope(joint.stiffness, coordinate).max(0.);
                        for dof in start..start + displacement.len() {
                            let addition = dt * stiffness;
                            metric[(dof, dof)] += addition;
                            self.discrete_efm_diagonal[dof] += addition;
                            self.smooth_force[dof] -= stiffness * self.qvel[dof];
                        }
                    },
                );
            }
        }
        if model.solver != Solver::ProjectedGaussSeidel {
            self.add_discrete_tendon_terms(model, metric);
        }
        self.add_discrete_actuator_terms(model, metric);
        self.add_fluid_metric(model, Some(metric));
        // The full Newton metric includes outer products of tendon and actuator
        // moments. Only their diagonals contribute to the Delassus approximation.
        for dof in 0..self.qvel.len() {
            let diagonal = metric[(dof, dof)];
            self.factor[(dof, dof)] = diagonal;
            self.discrete_diagonal[dof] = diagonal;
            self.discrete_backbone_diagonal[dof] = diagonal;
            self.discrete_effective_base_diagonal[dof] = diagonal;
        }
        self.add_discrete_flex_terms(model, metric);
        #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_PARITY_TRACE_FLEX_METRIC").is_some() {
            self.discrete_flex_metric.clear();
            let rod_joint_dofs: std::collections::BTreeSet<_> = model
                .flexes
                .iter()
                .filter_map(|flex| flex.elasticity.rod_chain.as_ref())
                .flat_map(|chain| chain.joints.iter().flatten())
                .map(|&joint| model.joints[joint].dof)
                .collect();
            // Capture the assembled flex stiffness itself. Subtracting the
            // pre-flex metric from the combined metric loses low bits and
            // makes this trace report rounding artifacts instead of the
            // coefficients consumed by the effective-metric operator.
            for row in 0..self.discrete_flex_stiffness.nrows() {
                for column in 0..self.discrete_flex_stiffness.ncols() {
                    // MuJoCo stores DER twist-joint terms outside the
                    // vertex-flex efm_K matrix (efm_sdiag/rank-one coupling).
                    if rod_joint_dofs.contains(&row) || rod_joint_dofs.contains(&column) {
                        continue;
                    }
                    let value = self.discrete_flex_stiffness[(row, column)];
                    if value != 0. {
                        self.discrete_flex_metric.push((row, column, value));
                    }
                }
            }
        }
        // MuJoCo includes the implicit DER joint terms in efm_sdiag. Flex
        // vertex stiffness is held separately in efm_K and must not enter the
        // approximate constraint diagonal.
        for flex in &model.flexes {
            if let Some(chain) = &flex.elasticity.rod_chain {
                for dof in chain
                    .joints
                    .iter()
                    .flatten()
                    .map(|&joint| model.joints[joint].dof)
                {
                    self.discrete_diagonal[dof] = metric[(dof, dof)];
                }
            }
        }
        // The backbone used by the smooth PCG solve and exact Delassus
        // diagonal includes flex stiffness on standalone translation triples.
        for body in &model.bodies {
            let [first, _, last] = body.ancestors.as_slice() else {
                continue;
            };
            if self.dof_roots[*first] != *first || self.dof_roots.get(*last + 1) == Some(first) {
                continue;
            }
            let joints = &model.joints[body.joints.clone()];
            let world_sliders = joints.len() == 3
                && joints
                    .iter()
                    .zip([Vec3::x(), Vec3::y(), Vec3::z()])
                    .all(|(joint, axis)| {
                        joint.kind == JointKind::Slide && (*joint.axis - axis).abs().max() <= 1e-15
                    });
            if body.simple == 2 || world_sliders {
                for dof in *first..=*last {
                    self.factor[(dof, dof)] = metric[(dof, dof)];
                    self.discrete_backbone_diagonal[dof] = metric[(dof, dof)];
                    self.discrete_flex_qh_dof[dof] = true;
                }
            }
        }
        // MuJoCo treats each independent XYZ slider triple belonging to a
        // flex as a covered flex block. Its CG preconditioner folds the flex
        // stiffness diagonal into that triple, even for 3D flexes whose
        // off-diagonal stiffness stays outside qH.
        for body_id in model
            .flexes
            .iter()
            .flat_map(|flex| flex.attachment_bodies())
        {
            let body = &model.bodies[body_id];
            let joints = &model.joints[body.joints.clone()];
            if joints.len() != 3
                || !joints
                    .iter()
                    .zip([Vec3::x(), Vec3::y(), Vec3::z()])
                    .all(|(joint, axis)| {
                        joint.kind == JointKind::Slide && (*joint.axis - axis).norm() <= 1e-15
                    })
            {
                continue;
            }
            let first = joints[0].dof;
            if joints
                .iter()
                .enumerate()
                .any(|(offset, joint)| joint.dof != first + offset)
                || body.ancestors.len() != 3
                || body.ancestors.first() != Some(&first)
                || body.ancestors.last() != Some(&(first + 2))
            {
                continue;
            }
            for dof in first..first + 3 {
                self.factor[(dof, dof)] = metric[(dof, dof)];
                self.discrete_backbone_diagonal[dof] = metric[(dof, dof)];
                self.discrete_flex_qh_dof[dof] = true;
            }
        }
        #[cfg(test)]
        if self.cg_preconditioner_factor_trace.is_empty()
            && std::env::var_os("MUJOCO_PARITY_TRACE_CG_SOLVE").is_some()
        {
            let mut attached = 0;
            let mut xyz_sliders = 0;
            let mut covered = 0;
            for body_id in model
                .flexes
                .iter()
                .flat_map(|flex| flex.attachment_bodies())
            {
                attached += 1;
                let body = &model.bodies[body_id];
                let joints = &model.joints[body.joints.clone()];
                let xyz = joints.len() == 3
                    && joints
                        .iter()
                        .zip([Vec3::x(), Vec3::y(), Vec3::z()])
                        .all(|(joint, axis)| {
                            joint.kind == JointKind::Slide && (*joint.axis - axis).norm() <= 1e-15
                        });
                if xyz {
                    xyz_sliders += 1;
                    covered += usize::from(
                        self.discrete_backbone_diagonal[joints[0].dof]
                            > self.discrete_diagonal[joints[0].dof],
                    );
                }
            }
            println!(
                "PARITY_CG_FLEX_TRIPLES\tattached={attached}\txyz_sliders={xyz_sliders}\tcovered={covered}"
            );
        }
    }

    fn add_discrete_actuator_terms(&mut self, model: &Model, metric: &mut DMatrix<f64>) {
        let dt = model.timestep;
        for (id, actuator) in model.actuators.iter().enumerate() {
            if actuator.instance.is_some() {
                continue;
            }
            if model.solver == Solver::ProjectedGaussSeidel
                || !model.actuation_enabled
                || model.disables_actuator(actuator)
                || self.actuator_asleep(id)
            {
                continue;
            }
            let (velocity, position) = self.actuator_derivatives(model, id);
            let damping = (-velocity).max(0.);
            let stiffness = (-position).max(0.);
            let scale = dt * (damping + dt * stiffness);
            if scale == 0. {
                continue;
            }
            // Joint and tendon transmissions retain their compiled columns
            // even when the current moment is zero.
            match actuator.transmission {
                crate::ActuatorTransmission::Joint { id, .. } => {
                    self.discrete_transmission_dofs[model.joints[id].dofs()].fill(true);
                }
                crate::ActuatorTransmission::Tendon(id) => {
                    for dof in model.tendons[id].columns(model) {
                        self.discrete_transmission_dofs[dof] = true;
                    }
                }
                _ => {}
            }
            for output in actuator.outputs() {
                let moment = &self.actuator_kinematics[output];
                let speed = moment.velocity(&self.qvel);
                moment.add_force(&mut self.smooth_force, -dt * stiffness * speed);
                moment.add_metric(metric, &mut self.discrete_coupled_dofs, scale);
            }
        }
    }
}
