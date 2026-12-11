use nalgebra::DMatrix;

use super::passive::{force_coefficient, force_slope};
use super::{ConstraintKind, Data, Model, Vec3, dot, solve_factored, tendon_wrap};
use crate::{
    Shape, TendonPoint,
    mjcf::{ActuatorTransmission, SpatialWrap, TendonPath, Transmission},
};

pub(super) struct TendonState {
    pub actuator_force: f64,
    pub electrical_actuator_force: f64,
    pub inverse_weight: f64,
    pub limit_row: Option<(usize, f64)>,
    pub limit_impedance: Option<f64>,
    pub length: f64,
    pub speed: f64,
    pub reference_length: f64,
    pub spring_range: [f64; 2],
    pub(super) damping: [f64; 3],
    pub(super) effective_armature: f64,
    pub(super) bias: f64,
    pub(super) moment: Vec<f64>,
    path: Vec<TendonPoint>,
    mass_entries: Vec<(usize, usize)>,
}

impl TendonState {
    pub(super) fn new(model: &Model) -> Vec<Self> {
        if model.tendons.is_empty() {
            return Vec::new();
        }
        let mut parents = vec![None; model.nv];
        for body in &model.bodies {
            for pair in body.ancestors.windows(2) {
                parents[pair[1]] = Some(pair[0]);
            }
        }
        let mut armatures: Vec<_> = model.tendons.iter().map(|tendon| tendon.armature).collect();
        for actuator in &model.actuators {
            if let crate::mjcf::ActuatorTransmission::Tendon(tendon) = actuator.transmission {
                armatures[tendon] += actuator.armature * actuator.gear[0].powi(2);
            }
        }
        model
            .tendons
            .iter()
            .zip(armatures)
            .map(|(tendon, effective_armature)| {
                let columns = tendon.path.columns(model);
                let mut mass_entries = Vec::new();
                // MuJoCo projects tendon inertia and damping onto the body tree's sparse matrix.
                for &row in &columns {
                    mass_entries.push((row, row));
                    let mut parent = parents[row];
                    while let Some(column) = parent {
                        if columns.binary_search(&column).is_ok() {
                            mass_entries.extend([(row, column), (column, row)]);
                        }
                        parent = parents[column];
                    }
                }
                Self {
                    actuator_force: 0.,
                    electrical_actuator_force: 0.,
                    inverse_weight: 0.,
                    limit_row: None,
                    limit_impedance: None,
                    length: 0.,
                    speed: 0.,
                    reference_length: 0.,
                    spring_range: [0.; 2],
                    damping: tendon.damping,
                    effective_armature,
                    bias: 0.,
                    moment: vec![0.; model.nv],
                    path: Vec::new(),
                    mass_entries,
                }
            })
            .collect()
    }

    pub(super) fn add_matrix(&self, matrix: &mut DMatrix<f64>, scale: f64) {
        if scale != 0. {
            for &(left, right) in &self.mass_entries {
                matrix[(left, right)] += scale * self.moment[left] * self.moment[right];
            }
        }
    }
}

impl Data {
    pub(crate) fn tendon_path(&self, id: usize) -> Option<&[TendonPoint]> {
        self.tendons.get(id).map(|state| state.path.as_slice())
    }

    pub(crate) fn tendon_limit_impedance(&self, id: usize) -> Option<f64> {
        self.tendons.get(id)?.limit_impedance
    }

    pub(crate) fn tendon_catenary(
        &self,
        model: &Model,
        id: usize,
        points: u16,
    ) -> Option<Vec<Vec3>> {
        let tendon = model.tendons.get(id)?;
        let TendonPath::Spatial(path) = &tendon.path else {
            return None;
        };
        let [SpatialWrap::Site(_), SpatialWrap::Site(_)] = path.as_slice() else {
            return None;
        };
        let [TendonPoint::Site(start), TendonPoint::Site(end)] = self.tendon_path(id)? else {
            return None;
        };
        let gravity = model.effective_gravity();
        if points < 3
            || gravity.norm() <= 1e-15
            || tendon.damping != [0.; 3]
            || tendon.friction_loss != 0.
            || model.actuators.iter().any(|actuator| {
                matches!(actuator.transmission, ActuatorTransmission::Tendon(target) if id == target)
            })
        {
            return None;
        }
        let length = if tendon.stiffness != [0.; 3] {
            let [lower, upper] = self.tendon_spring_range(id, tendon);
            (lower == 0. && upper > 0.).then_some(upper)?
        } else {
            let [lower, upper] = tendon.range?;
            (lower == 0. && self.tendons[id].length < upper).then_some(upper)?
        };
        Some(catenary(*start, *end, gravity, length, points))
    }

    pub(super) fn initialize_tendon_lengths(&mut self, model: &Model) {
        for (state, tendon) in self.tendons.iter_mut().zip(&model.tendons) {
            state.reference_length = state.length;
            state.spring_range = tendon.spring_range.unwrap_or([state.length; 2]);
        }
        if !model
            .tendons
            .iter()
            .any(|tendon| tendon.spring_range.is_none())
        {
            return;
        }
        if model.qpos_spring != self.qpos {
            let previous = std::mem::replace(&mut self.qpos, model.qpos_spring.clone());
            self.kinematics(model);
            for (state, tendon) in self.tendons.iter_mut().zip(&model.tendons) {
                if tendon.spring_range.is_none() {
                    state.spring_range = [state.length; 2];
                }
            }
            self.qpos = previous;
            self.kinematics(model);
        }
    }

    pub(super) fn tendon_kinematics(&mut self, model: &Model) {
        let mut tendons = std::mem::take(&mut self.tendons);
        for (state, tendon) in tendons.iter_mut().zip(&model.tendons) {
            state.length = 0.;
            state.bias = 0.;
            state.moment.fill(0.);
            state.path.clear();
            match &tendon.path {
                TendonPath::Fixed(terms) => {
                    for &(joint, coefficient) in terms {
                        let joint = &model.joints[joint];
                        state.length += coefficient * self.qpos[joint.qpos];
                        state.moment[joint.dof] = coefficient;
                    }
                }
                TendonPath::Spatial(path) => {
                    self.spatial_tendon(model, path, state.effective_armature != 0., state)
                }
            }
            state.speed = dot(&state.moment, &self.qvel);
        }
        self.tendons = tendons;
    }

    fn spatial_tendon(
        &self,
        model: &Model,
        mut path: &[SpatialWrap],
        bias: bool,
        state: &mut TendonState,
    ) {
        let mut divisor = 1.;
        while let Some((&first, rest)) = path.split_first() {
            path = rest;
            let start = match first {
                SpatialWrap::Site(id) => id,
                SpatialWrap::Pulley(value) => {
                    divisor = value;
                    state.path.push(TendonPoint::Pulley);
                    continue;
                }
                SpatialWrap::Geom { .. } => unreachable!("Wrapping geom must follow a site"),
            };
            let wrap = match path {
                [SpatialWrap::Geom { id, side }, ..] => {
                    path = &path[1..];
                    Some((*id, *side))
                }
                _ => None,
            };
            let a = (
                self.site_poses[start].translation.vector,
                model.sites[start].body,
            );
            state.path.push(TendonPoint::Site(a.0));
            let Some(SpatialWrap::Site(end)) = path.first().copied() else {
                continue;
            };
            let b = (
                self.site_poses[end].translation.vector,
                model.sites[end].body,
            );
            if let Some((id, side)) = wrap {
                let geom = &model.geoms[id];
                let side = side.map(|site| self.site_poses[site].translation.vector);
                if let Some(([entry, exit], arc)) = tendon_wrap::wrap(
                    [a.0, b.0],
                    &self.geom_poses[id],
                    geom.size.x,
                    geom.shape == Shape::Sphere,
                    side,
                ) {
                    state.length += arc / divisor;
                    state.path.extend(
                        [entry, exit].map(|position| TendonPoint::Wrap { position, geom: id }),
                    );
                    self.tendon_segment(model, a, (entry, geom.body), divisor, false, state);
                    self.tendon_segment(model, (exit, geom.body), b, divisor, false, state);
                    continue;
                }
            }
            self.tendon_segment(model, a, b, divisor, bias, state);
        }
    }

    fn tendon_segment(
        &self,
        model: &Model,
        first: (Vec3, usize),
        second: (Vec3, usize),
        divisor: f64,
        bias: bool,
        state: &mut TendonState,
    ) {
        let difference = second.0 - first.0;
        let length = difference.norm();
        state.length += length / divisor;
        if first.1 == second.1 || length < 1e-15 {
            return;
        }
        let direction = difference / length;
        for ((point, body), sign) in [(first, -1.), (second, 1.)] {
            for &dof in &model.bodies[body].ancestors {
                let (linear, _) = self.jacobian_column(dof, point);
                state.moment[dof] += sign * direction.dot(&linear) / divisor;
            }
        }
        if bias {
            let [a, b] = [first, second].map(|(point, body)| {
                self.motion[body].translated(point - self.body_poses[body].translation.vector)
            });
            let velocity = b.velocity - a.velocity;
            let rate = direction.dot(&velocity);
            state.bias += (direction.dot(&(b.acceleration - a.acceleration))
                + (velocity - rate * direction).norm_squared() / length)
                / divisor;
        }
    }

    pub(super) fn transmission_position(&self, model: &Model, target: Transmission) -> f64 {
        match target {
            Transmission::Joint(id) => self.qpos[model.joints[id].qpos],
            Transmission::Tendon(id) => self.tendons[id].length,
        }
    }

    pub(super) fn tendon_passive(&mut self, model: &Model) {
        for (id, tendon) in model.tendons.iter().enumerate() {
            let state = &self.tendons[id];
            let force = self.tendon_passive_force(model, id);
            state.add_matrix(&mut self.mass, tendon.armature);
            for (dof, &coefficient) in state.moment.iter().enumerate() {
                self.passive[dof] += coefficient * force;
                self.bias[dof] += coefficient * tendon.armature * state.bias;
            }
        }
        for actuator in model
            .actuators
            .iter()
            .filter(|actuator| actuator.armature != 0.)
        {
            let gear_squared = actuator.gear[0].powi(2);
            let reflected_mass = actuator.armature * gear_squared;
            match actuator.transmission.target() {
                Some(Transmission::Joint(id)) => {
                    for dof in model.joints[id].dofs() {
                        self.mass[(dof, dof)] += reflected_mass;
                    }
                }
                Some(Transmission::Tendon(id)) => {
                    let tendon = &self.tendons[id];
                    tendon.add_matrix(&mut self.mass, reflected_mass);
                    for (dof, coefficient) in tendon.moment.iter().enumerate() {
                        self.bias[dof] += coefficient * reflected_mass * tendon.bias;
                    }
                }
                None => {}
            }
        }
    }

    pub(super) fn tendon_passive_force(&self, model: &Model, id: usize) -> f64 {
        let tendon = &model.tendons[id];
        let state = &self.tendons[id];
        let displacement = super::plasticity::tendon_spring_displacement(
            state.length,
            self.tendon_spring_range(id, tendon),
        );
        let spring = if model.springs_enabled {
            displacement * force_coefficient(tendon.stiffness, displacement)
        } else {
            0.
        };
        let damper = if model.dampers_enabled {
            state.speed * force_coefficient(state.damping, state.speed.abs())
        } else {
            0.
        };
        -(spring + damper)
    }

    pub(super) fn tendon_weights(&mut self, model: &Model) {
        for id in 0..model.tendons.len() {
            self.candidate.copy_from_slice(&self.tendons[id].moment);
            solve_factored(&self.factor, &mut self.candidate);
            self.tendons[id].inverse_weight = dot(&self.tendons[id].moment, &self.candidate);
        }
    }

    pub(super) fn add_tendon_rows(&mut self, model: &Model) {
        for (id, tendon) in model.tendons.iter().enumerate() {
            let inverse_weight = Some(self.tendons[id].inverse_weight);
            if model.friction_loss_enabled && tendon.friction_loss > 0. {
                self.joint_row.copy_from_slice(&self.tendons[id].moment);
                let row = self.constraints.len();
                self.add_position_row(
                    tendon.friction,
                    0.,
                    model,
                    ConstraintKind::FrictionLoss(tendon.friction_loss),
                    inverse_weight,
                );
                if let Some(loads) = &mut self.wrench_rows
                    && self.constraints.len() > row
                {
                    loads.tendons.push((id, row, 1.));
                }
            }
            if let Some([lower, upper]) = tendon.range.filter(|_| model.limits_enabled) {
                let length = self.tendons[id].length;
                for (distance, sign) in [(length - lower, 1.), (upper - length, -1.)] {
                    if distance >= tendon.limit.margin {
                        continue;
                    }
                    for (row, &coefficient) in
                        self.joint_row.iter_mut().zip(&self.tendons[id].moment)
                    {
                        *row = coefficient * sign;
                    }
                    let index = self.constraints.len();
                    let position = distance - tendon.limit.margin;
                    let impedance = Self::position_impedance(tendon.limit, position);
                    if self
                        .add_position_row_with_impedance(
                            tendon.limit,
                            position,
                            model,
                            ConstraintKind::Limit,
                            inverse_weight,
                            impedance,
                            0.,
                        )
                        .is_some()
                    {
                        self.tendons[id].limit_impedance = Some(impedance);
                        self.tendons[id].limit_row.get_or_insert((index, position));
                        if let Some(loads) = &mut self.wrench_rows {
                            loads.tendons.push((id, index, sign));
                        }
                    }
                }
            }
        }
    }

    pub(super) fn add_implicit_tendon_damping(&mut self, model: &Model) {
        for state in &self.tendons {
            state.add_matrix(
                &mut self.factor,
                model.timestep * force_slope(state.damping, state.speed.abs()),
            );
        }
    }

    pub(super) fn add_discrete_tendon_terms(&mut self, model: &Model, metric: &mut DMatrix<f64>) {
        let dt = model.timestep;
        for (id, tendon) in model.tendons.iter().enumerate() {
            let state = &self.tendons[id];
            let displacement = super::plasticity::tendon_spring_displacement(
                state.length,
                self.tendon_spring_range(id, tendon),
            );
            let stiffness = if model.springs_enabled && displacement != 0. {
                force_slope(tendon.stiffness, displacement).max(0.)
            } else {
                0.
            };
            let damping = if model.dampers_enabled {
                force_slope(state.damping, state.speed.abs()).max(0.)
            } else {
                0.
            };
            let scale = dt * (damping + dt * stiffness);
            if scale != 0. {
                let columns = state
                    .moment
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| **value != 0.);
                for (row, &left) in columns.clone() {
                    self.discrete_coupled_dofs[row] = true;
                    for (column, &right) in columns.clone() {
                        metric[(row, column)] += scale * left * right;
                    }
                }
            }
            let shift = dt * stiffness * state.speed;
            for (force, coefficient) in self.smooth_force.iter_mut().zip(&state.moment) {
                *force -= shift * coefficient;
            }
        }
    }

    pub(super) fn limit_sample(
        &self,
        kind: crate::sensor::SensorKind,
        row: Option<(usize, f64)>,
    ) -> f64 {
        use crate::sensor::SensorKind::*;
        let Some((row, distance)) = row else {
            return 0.;
        };
        let n = self.qvel.len();
        let jacobian = &self.rows[row * n..(row + 1) * n];
        match kind {
            JointLimitPosition | TendonLimitPosition => distance,
            JointLimitVelocity | TendonLimitVelocity => dot(jacobian, &self.qvel),
            _ => {
                if let Some(&force) = self.dual_force.get(row) {
                    return force;
                }
                let constraint = self.constraints[row];
                let residual = dot(jacobian, &self.qacc) - constraint.acceleration;
                -constraint.derivatives(residual).0
            }
        }
    }
}

pub(super) fn add_moment(
    model: &Model,
    tendons: &[TendonState],
    target: Transmission,
    row: &mut [f64],
    scale: f64,
) {
    match target {
        Transmission::Joint(id) => row[model.joints[id].dof] += scale,
        Transmission::Tendon(id) => {
            for (output, &coefficient) in row.iter_mut().zip(&tendons[id].moment) {
                *output += scale * coefficient;
            }
        }
    }
}

fn catenary(start: Vec3, end: Vec3, gravity: Vec3, length: f64, points: u16) -> Vec<Vec3> {
    let displacement = end - start;
    if displacement.norm() >= length {
        return vec![start, end];
    }
    let up = -gravity.normalize();
    let rise = displacement.dot(&up);
    let horizontal = displacement - rise * up;
    let span = horizontal.norm();
    let across = horizontal.try_normalize(1e-15).unwrap_or_default();
    if length > 100. * span {
        let drop = (length * length - span * span).sqrt();
        let y = 0.5 * (rise - drop);
        let x = -span * y / drop;
        return vec![start, start + x * across + y * up, end];
    }

    // With a the catenary scale, x = span/(2a) solves sinh(x)/x = horizontal_length/span.
    let ratio = ((length - rise) * (length + rise)).sqrt() / span;
    if ratio <= 1. {
        return vec![start, end];
    }
    let (mut low, mut high): (f64, f64) = (0., 8.);
    for _ in 0..52 {
        let x = (low + high) * 0.5;
        if x.sinh() / x < ratio {
            low = x;
        } else {
            high = x;
        }
    }
    let a = span / (low + high);
    let center = span * 0.5 - a * (rise / length).atanh();

    let mut curve = Vec::with_capacity(points as usize);
    curve.push(start);
    // Match MuJoCo's horizontal sampling and explicitly retain the endpoints.
    for i in 1..points - 1 {
        let x = span * f64::from(i) / f64::from(points);
        let y = 2. * a * (x / (2. * a)).sinh() * ((0.5 * x - center) / a).sinh();
        curve.push(start + x * across + y * up);
    }
    curve.push(end);
    curve
}
