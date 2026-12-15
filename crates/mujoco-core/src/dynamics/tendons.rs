use nalgebra::DMatrix;

use super::passive::{force_coefficient, force_slope};
use super::{ConstraintKind, Data, Model, Vec3, dot, tendon_wrap};
use crate::{
    Shape, TendonPoint,
    mjcf::{ActuatorTransmission, SpatialWrap, TendonPath, Transmission},
};

fn tendon_constraint_columns(model: &Model, id: usize) -> Vec<usize> {
    if super::uses_dense_jacobian(model) {
        Vec::new()
    } else {
        model.tendons[id].columns(model)
    }
}

#[derive(Clone)]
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
        model
            .tendons
            .iter()
            .zip(model.effective_tendon_armatures())
            .map(|(tendon, effective_armature)| {
                let columns = tendon.columns(model);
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
                    damping: [0., tendon.damping[1], tendon.damping[2]],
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

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
#[test]
fn imported_tendon_jacobian_uses_compiled_columns() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::{Assets, Model, backends::native::Model as NativeModel};
    let assets = Assets::new();
    let xml = r#"<mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
            <body><joint name="first" type="slide"/><geom size=".1"/></body>
            <body pos="1 0 0"><joint type="slide"/><geom size=".1"/></body>
        </worldbody>
        <tendon><fixed name="t"><joint joint="first" coef="2"/></fixed></tendon>
        <actuator><motor tendon="t"/></actuator>
    </mujoco>"#;
    let source = NativeModel::from_xml(xml, &assets).unwrap();
    let mut bytes = source.to_hermetic_mjb().unwrap();
    let image = crate::mjb_bundle::File::read(&bytes).unwrap();
    let offset = image.arrays["ten_J_colind"].as_ptr() as usize - bytes.as_ptr() as usize;
    bytes[offset..offset + 4].copy_from_slice(&1_i32.to_le_bytes());
    let native_model = NativeModel::from_bytes("tendon.mjb", &bytes, &assets).unwrap();
    let rust_model = Model::from_bytes("tendon.mjb", &bytes, &assets).unwrap();
    let mut native = native_model.make_data().unwrap();
    let mut rust = rust_model.make_data().unwrap();
    native.qpos_mut()[0] = 0.25;
    rust.qpos_mut()[0] = 0.25;
    native.qvel_mut()[0] = 0.5;
    rust.qvel_mut()[0] = 0.5;
    native.ctrl_mut()[0] = 1.;
    rust.ctrl_mut()[0] = 1.;
    native.forward().unwrap();
    rust.forward().unwrap();
    assert_eq!(native.ten_length(), [0.5]);
    assert_eq!(rust.ten_length(), [0.5]);
    assert_eq!(native.tendon_jacobian().to_dense(), [0., 0.]);
    assert_eq!(rust.tendon_jacobian().to_dense(), [0., 0.]);
    assert_eq!(native.qfrc_actuator(), &[0., 0.]);
    assert_eq!(rust.qfrc_actuator(), &[0., 0.]);
}

#[cfg(test)]
#[test]
fn cancelling_actuator_damping_preserves_intrinsic_joint_and_tendon_damping() {
    use crate::{Assets, Model, State};

    let xml = r#"<mujoco>
        <option gravity="0 0 0"><flag contact="disable" actuation="disable"/></option>
        <worldbody>
            <body><joint name="j" type="slide" damping="1 .25 .125"/><geom size=".1" mass="1"/></body>
            <body pos="1 0 0"><joint name="k" type="slide"/><geom size=".1" mass="1"/></body>
        </worldbody>
        <tendon><fixed name="t" damping="2 .5 .25"><joint joint="k" coef="1"/></fixed></tendon>
        <actuator>
            <motor joint="j" damping="1e16"/><motor jointinparent="j" damping="-1e16"/>
            <motor tendon="t" damping="1e16"/><motor tendon="t" damping="-1e16"/>
        </actuator>
    </mujoco>"#;
    let assets = Assets::new();
    let source = Model::from_xml(xml, &assets).unwrap();
    let imported =
        Model::from_bytes("damping.mjb", &source.to_hermetic_mjb().unwrap(), &assets).unwrap();
    macro_rules! check {
        ($model:expr) => {{
            let mut data = $model.make_data().unwrap();
            for sign in [-1., 1.] {
                data.set_state(State::Velocity, &[sign * 2.; 2]).unwrap();
                data.forward().unwrap();
                assert_eq!(data.qfrc_damper(), &[-sign * 4., -sign * 8.]);
            }
        }};
    }
    check!(source);
    check!(imported);
    #[cfg(feature = "native-bindings")]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
    }
}

#[cfg(test)]
#[test]
fn cancelling_joint_actuator_armatures_preserve_intrinsic_inertia() {
    use crate::{Assets, Model, State};

    let xml = r#"<mujoco>
        <option gravity="0 0 0"><flag contact="disable"/></option>
        <worldbody>
            <body><joint name="slide" type="slide" armature=".125"/><geom size=".1" mass="1"/></body>
            <body pos="1 0 0"><joint name="hinge" armature=".125"/><geom size=".1" mass="1"/></body>
        </worldbody>
        <actuator>
            <motor joint="slide" armature="1e16"/><motor jointinparent="slide" armature="-1e16"/>
            <motor joint="hinge" armature="1e16"/><motor jointinparent="hinge" armature="-1e16"/>
        </actuator>
    </mujoco>"#;
    let assets = Assets::new();
    let source = Model::from_xml(xml, &assets).unwrap();
    let imported =
        Model::from_bytes("joints.mjb", &source.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let force = [1.125, 0.129];
    macro_rules! check {
        ($model:expr) => {{
            let mut data = $model.make_data().unwrap();
            data.set_state(State::AppliedForce, &force).unwrap();
            data.forward().unwrap();
            assert!(data.qacc().iter().all(|&a| (a - 1.).abs() < 1e-12));
            for (actual, expected) in data.inverse_dynamics(&[1., 1.]).unwrap().into_iter().zip(force) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }};
    }
    check!(source);
    check!(imported);
    #[cfg(feature = "native-bindings")]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
    }
}

#[cfg(test)]
#[test]
fn cancelling_tendon_actuator_armatures_preserve_body_inertia() {
    use crate::{Assets, Model, State};

    let xml = r#"<mujoco>
        <option gravity="0 0 0"><flag contact="disable"/></option>
        <worldbody>
            <site name="a"/>
            <body pos="1 0 0">
                <joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/><site name="b"/>
            </body>
        </worldbody>
        <tendon><spatial name="t"><site site="a"/><site site="b"/></spatial></tendon>
        <actuator><motor tendon="t" armature="1e16"/><motor tendon="t" armature="-1e16"/></actuator>
    </mujoco>"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let mut data = model.make_data().unwrap();
    data.set_state(State::AppliedForce, &[1.]).unwrap();
    data.forward().unwrap();
    assert_eq!(data.qacc(), &[1.]);
    assert_eq!(data.inverse_dynamics(&[1.]).unwrap(), [1.]);

    #[cfg(feature = "native-bindings")]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let mut data = native.make_data().unwrap();
        data.set_state(State::AppliedForce, &[1.]).unwrap();
        data.forward().unwrap();
        assert_eq!(data.qacc(), &[1.]);
        assert_eq!(data.inverse_dynamics(&[1.]).unwrap(), [1.]);
    }
}

impl Data {
    pub(crate) fn tendon_path(&self, id: usize) -> Option<&[TendonPoint]> {
        self.tendons.get(id).map(|state| state.path.as_slice())
    }

    pub(crate) fn tendon_limit_impedance(&self, id: usize) -> Option<f64> {
        self.tendons.get(id)?.limit_impedance
    }

    pub(crate) fn passive_tendon_span(&self, model: &Model, id: usize) -> Option<(f64, Vec3)> {
        let tendon = model.tendons.get(id)?;
        let TendonPath::Spatial(path) = &tendon.path else {
            return None;
        };
        let [SpatialWrap::Site(_), SpatialWrap::Site(_)] = path.as_slice() else {
            return None;
        };
        let [TendonPoint::Site(_), TendonPoint::Site(_)] = self.tendon_path(id)? else {
            return None;
        };
        let gravity = model.effective_gravity();
        if gravity.norm() <= 1e-15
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
        Some((length, gravity))
    }

    pub(super) fn initialize_tendon_lengths(&mut self, model: &Model) {
        for (state, tendon) in self.tendons.iter_mut().zip(&model.tendons) {
            state.reference_length = tendon.compiled_length.unwrap_or(state.length);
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
        for (id, (state, tendon)) in tendons.iter_mut().zip(&model.tendons).enumerate() {
            state.length = 0.;
            state.bias = 0.;
            state.moment.fill(0.);
            if self.sleep.as_ref().and_then(|sleep| sleep.tendon_asleep(id)) == Some(true) {
                state.speed = 0.;
                continue;
            }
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
                    self.spatial_tendon(model, path, true, state)
                }
            }
            if let Some(columns) = &tendon.compiled_columns {
                let mut columns = columns.iter().copied().peekable();
                for (index, value) in state.moment.iter_mut().enumerate() {
                    if columns.peek() == Some(&index) {
                        columns.next();
                    } else {
                        *value = 0.;
                    }
                }
            }
            state.speed = dot(&state.moment, &self.qvel);
        }
        self.tendons = tendons;
    }

    pub(super) fn tendon_velocity_kinematics(&mut self, model: &Model) {
        let mut tendons = std::mem::take(&mut self.tendons);
        for (id, (state, tendon)) in tendons.iter_mut().zip(&model.tendons).enumerate() {
            state.speed = dot(&state.moment, &self.qvel);
            state.bias = 0.;
            if state.effective_armature != 0.
                && let TendonPath::Spatial(path) = &tendon.path
                && self.sleep.as_ref().and_then(|sleep| sleep.tendon_asleep(id)) != Some(true)
            {
                self.spatial_tendon(model, path, false, state);
            }
        }
        self.tendons = tendons;
    }

    fn spatial_tendon(
        &self,
        model: &Model,
        mut path: &[SpatialWrap],
        position: bool,
        state: &mut TendonState,
    ) {
        let mut divisor = 1.;
        while let Some((&first, rest)) = path.split_first() {
            path = rest;
            let start = match first {
                SpatialWrap::Site(id) => id,
                SpatialWrap::Pulley(value) => {
                    divisor = value;
                    if position {
                        state.path.push(TendonPoint::Pulley);
                    }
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
            if position {
                state.path.push(TendonPoint::Site(a.0));
            }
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
                    if position {
                        state.length += arc / divisor;
                        state.path.extend(
                            [entry, exit].map(|position| TendonPoint::Wrap { position, geom: id }),
                        );
                        self.tendon_segment(model, a, (entry, geom.body), divisor, true, false, state);
                        self.tendon_segment(
                            model, (exit, geom.body), b, divisor, true, false, state,
                        );
                    }
                    continue;
                }
            }
            self.tendon_segment(
                model, a, b, divisor, position, state.effective_armature != 0., state,
            );
        }
    }

    fn tendon_segment(
        &self,
        model: &Model,
        first: (Vec3, usize),
        second: (Vec3, usize),
        divisor: f64,
        position: bool,
        bias: bool,
        state: &mut TendonState,
    ) {
        let difference = second.0 - first.0;
        let length = difference.norm();
        if position {
            state.length += length / divisor;
        }
        if first.1 == second.1 {
            return;
        }
        let direction = if length < 1e-15 {
            // MuJoCo uses the world x axis when a segment has no usable direction.
            Vec3::x()
        } else {
            difference / length
        };
        if position {
            for ((point, body), sign) in [(first, -1.), (second, 1.)] {
                for &dof in &model.bodies[body].ancestors {
                    let (linear, _) = self.jacobian_column(dof, point);
                    state.moment[dof] += sign * direction.dot(&linear) / divisor;
                }
            }
        }
        if bias {
            let endpoints = [first, second];
            let raw = endpoints.map(|(point, body)| {
                self.motion[body].translated(point - self.body_poses[body].translation.vector)
            });
            let [a, b] = [0, 1].map(|index| {
                let body = endpoints[index].1;
                if self.sleep.as_ref().is_some_and(|sleep| sleep.body_asleep(model, body)) {
                    super::Motion::default()
                } else {
                    raw[index]
                }
            });
            let velocity = b.velocity - a.velocity;
            let rate = direction.dot(&velocity);
            let curvature = if length > 1e-15 {
                (velocity - rate * direction).dot(&(raw[1].velocity - raw[0].velocity)) / length
            } else {
                0.
            };
            state.bias += (direction.dot(&(b.acceleration - a.acceleration)) + curvature) / divisor;
        }
    }

    pub(super) fn transmission_position(&self, model: &Model, target: Transmission) -> f64 {
        match target {
            Transmission::Joint(id) => self.qpos[model.joints[id].qpos],
            Transmission::Tendon(id) => self.tendons[id].length,
        }
    }

    pub(super) fn add_tendon_inertia(&mut self) {
        for tendon in &self.tendons {
            if tendon.effective_armature != 0. {
                // Tendon inertia couples DOFs outside the tree pattern.
                self.mass_pattern_exact = false;
            }
            tendon.add_matrix(&mut self.mass, tendon.effective_armature);
        }
    }

    pub(super) fn tendon_passive(&mut self, model: &Model) {
        self.add_tendon_inertia();
        self.tendon_passive_forces(model);
    }

    pub(super) fn tendon_passive_forces(&mut self, model: &Model) {
        for (id, state) in self.tendons.iter().enumerate() {
            let (spring, damper) = self.tendon_passive_components(model, id);
            let force = spring + damper;
            let bias = state.effective_armature * state.bias;
            for (dof, &coefficient) in state.moment.iter().enumerate() {
                self.spring_force[dof] += coefficient * spring;
                self.damper_force[dof] += coefficient * damper;
                self.passive[dof] += coefficient * force;
                if self.sleep.as_ref().is_none_or(|sleep| !sleep.dof_asleep(dof)) {
                    self.bias[dof] += coefficient * bias;
                }
            }
        }
    }

    pub(super) fn tendon_passive_force(&self, model: &Model, id: usize) -> f64 {
        let (spring, damper) = self.tendon_passive_components(model, id);
        spring + damper
    }

    fn tendon_passive_components(&self, model: &Model, id: usize) -> (f64, f64) {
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
        (-spring, -damper)
    }

    pub(super) fn tendon_weights(&mut self, model: &Model) {
        for (state, tendon) in self.tendons.iter_mut().zip(&model.tendons) {
            if let Some(weight) = tendon.compiled_inverse_weight {
                state.inverse_weight = weight;
                continue;
            }
            self.candidate.copy_from_slice(&state.moment);
            self.inertia_factor.solve(&self.factor, &mut self.candidate);
            state.inverse_weight = dot(&state.moment, &self.candidate);
        }
    }

    pub(super) fn add_tendon_friction_rows(&mut self, model: &Model) {
        if !model.friction_loss_enabled {
            return;
        }
        for (id, tendon) in model.tendons.iter().enumerate() {
            if self
                .sleep
                .as_ref()
                .is_some_and(|s| s.tendon_asleep(id) == Some(true))
            {
                continue;
            }
            let inverse_weight = Some(self.tendons[id].inverse_weight);
            if tendon.friction_loss > 0. {
                self.joint_row.copy_from_slice(&self.tendons[id].moment);
                let row = self.constraints.len();
                let position = -tendon.friction.margin;
                self.add_position_row_with_columns(
                    tendon.friction,
                    position,
                    model,
                    ConstraintKind::FrictionLoss(tendon.friction_loss),
                    inverse_weight,
                    Self::position_impedance(tendon.friction, position),
                    0.,
                    tendon_constraint_columns(model, id),
                );
                self.mark_rows(row, crate::ConstraintSource::TendonFriction(id));
                if self.constraints.len() > row {
                    self.wrench_rows.tendons.push((id, row, 1.));
                }
            }
        }
    }

    pub(super) fn add_tendon_limit_rows(&mut self, model: &Model) {
        for (id, tendon) in model.tendons.iter().enumerate() {
            if self
                .sleep
                .as_ref()
                .is_some_and(|s| s.tendon_asleep(id) == Some(true))
            {
                continue;
            }
            let inverse_weight = Some(self.tendons[id].inverse_weight);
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
                        .add_position_row_with_columns(
                            tendon.limit,
                            position,
                            model,
                            ConstraintKind::Limit,
                            inverse_weight,
                            impedance,
                            0.,
                            tendon_constraint_columns(model, id),
                        )
                        .is_some()
                    {
                        self.mark_rows(index, crate::ConstraintSource::TendonLimit(id));
                        self.tendons[id].limit_impedance = Some(impedance);
                        self.tendons[id].limit_row.get_or_insert((index, position));
                        self.wrench_rows.tendons.push((id, index, sign));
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
                for dof in tendon.columns(model) {
                    self.discrete_transmission_dofs[dof] = true;
                }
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
        let jacobian = &self.jacobian.dense()[row * n..(row + 1) * n];
        match kind {
            JointLimitPosition | TendonLimitPosition => distance,
            JointLimitVelocity | TendonLimitVelocity => self.constraints[row].velocity,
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
