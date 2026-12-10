use nalgebra::DMatrix;

use super::{ConstraintKind, Data, Model, Vec3, dot, solve_factored, tendon_wrap};
use crate::{
    Shape, TendonPoint,
    mjcf::{SpatialWrap, TendonPath, Transmission},
};

pub(super) struct TendonState {
    pub actuator_force: f64,
    pub inverse_weight: f64,
    pub limit_row: Option<(usize, f64)>,
    pub length: f64,
    pub speed: f64,
    pub reference_length: f64,
    pub spring_range: [f64; 2],
    bias: f64,
    moment: Vec<f64>,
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
        model
            .tendons
            .iter()
            .map(|tendon| {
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
                    inverse_weight: 0.,
                    limit_row: None,
                    length: 0.,
                    speed: 0.,
                    reference_length: 0.,
                    spring_range: [0.; 2],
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
        let mut spring = self.qpos.clone();
        for joint in &model.joints {
            if joint.dofs().len() == 1 {
                spring[joint.qpos] = joint.spring_reference;
            }
        }
        if spring != self.qpos {
            std::mem::swap(&mut self.qpos, &mut spring);
            self.kinematics(model);
            for (state, tendon) in self.tendons.iter_mut().zip(&model.tendons) {
                if tendon.spring_range.is_none() {
                    state.spring_range = [state.length; 2];
                }
            }
            self.qpos = spring;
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
                    self.spatial_tendon(model, path, tendon.armature != 0., state)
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

    pub(super) fn transmission_velocity(&self, model: &Model, target: Transmission) -> f64 {
        match target {
            Transmission::Joint(id) => self.qvel[model.joints[id].dof],
            Transmission::Tendon(id) => self.tendons[id].speed,
        }
    }

    pub(super) fn tendon_passive(&mut self, model: &Model) {
        for (id, tendon) in model.tendons.iter().enumerate() {
            let state = &self.tendons[id];
            let length = state.length;
            let velocity = state.speed;
            let [lower, upper] = state.spring_range;
            let displacement = length - length.clamp(lower, upper);
            let [k0, k1, k2] = tendon.stiffness;
            let [b0, b1, b2] = tendon.damping;
            let spring = displacement * (k0 + displacement * (k1 + displacement * k2));
            let damper = velocity * (b0 + velocity.abs() * (b1 + velocity.abs() * b2));
            state.add_matrix(&mut self.mass, tendon.armature);
            for (dof, &coefficient) in state.moment.iter().enumerate() {
                self.passive[dof] -= coefficient * (spring + damper);
                self.bias[dof] += coefficient * tendon.armature * state.bias;
            }
        }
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
            if tendon.friction_loss > 0. {
                self.joint_row.copy_from_slice(&self.tendons[id].moment);
                self.add_position_row(
                    tendon.friction,
                    0.,
                    model.timestep,
                    ConstraintKind::FrictionLoss(tendon.friction_loss),
                    inverse_weight,
                );
            }
            if let Some([lower, upper]) = tendon.range {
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
                    self.add_position_row(
                        tendon.limit,
                        distance,
                        model.timestep,
                        ConstraintKind::ContactOrLimit,
                        inverse_weight,
                    );
                    if self.constraints.len() > index {
                        self.tendons[id]
                            .limit_row
                            .get_or_insert((index, distance - tendon.limit.margin));
                    }
                }
            }
        }
    }

    pub(super) fn add_implicit_tendon_damping(&mut self, model: &Model) {
        for (id, tendon) in model.tendons.iter().enumerate() {
            let speed = self.tendons[id].speed.abs();
            let [b0, b1, b2] = tendon.damping;
            self.tendons[id].add_matrix(
                &mut self.factor,
                model.timestep * (b0 + speed * (2. * b1 + 3. * speed * b2)),
            );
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
