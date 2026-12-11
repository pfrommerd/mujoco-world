//! Post-constraint wrench balance for the force and torque sensors.

use nalgebra::{Quaternion, UnitQuaternion};

use super::{Data, Model, Vec3};
use crate::{
    TendonPoint,
    mjcf::{ActuatorTransmission, SpatialWrap, TendonPath},
};

/// A world-oriented force and its moment about the root subtree center.
#[derive(Clone, Copy, Default)]
pub(super) struct Wrench {
    origin: Vec3,
    force: Vec3,
    moment: Vec3,
}

impl Wrench {
    pub(super) fn add_at(&mut self, point: Vec3, force: Vec3, torque: Vec3) {
        self.force += force;
        self.moment += torque + (point - self.origin).cross(&force);
    }

    pub(super) fn at_site(self, pose: &crate::Pose, torque: bool) -> Vec3 {
        let vector = if torque {
            self.moment - (pose.translation.vector - self.origin).cross(&self.force)
        } else {
            self.force
        };
        pose.inverse_transform_vector(&vector)
    }
}

#[derive(Clone)]
pub(in crate::dynamics) struct EqualityLoad {
    pub bodies: [usize; 2],
    pub points: [Vec3; 2],
    pub weld: Option<(UnitQuaternion<f64>, UnitQuaternion<f64>, f64)>,
    pub rows: [Option<usize>; 6],
    pub unprojected: [f64; 6],
}

impl EqualityLoad {
    fn add_wrenches(&self, solved: &[f64], bodies: &mut [Wrench]) {
        let [fx, fy, fz, rx, ry, rz] =
            std::array::from_fn(|i| self.rows[i].map_or(self.unprojected[i], |row| solved[row]));
        let force = Vec3::new(fx, fy, fz);
        let torque = self
            .weld
            .map_or_else(Vec3::zeros, |(first, second, scale)| {
                let multiplier = Quaternion::from_parts(0., Vec3::new(rx, ry, rz));
                (second.into_inner() * multiplier * first.inverse().into_inner()).imag()
                    * (0.5 * scale)
            });
        for ((body, point), sign) in self.bodies.into_iter().zip(self.points).zip([1., -1.]) {
            bodies[body].add_at(point, sign * force, sign * torque);
        }
    }
}

#[derive(Clone)]
pub(in crate::dynamics) struct WrenchRows {
    roots: Vec<usize>,
    pub equalities: Vec<EqualityLoad>,
    pub tendons: Vec<(usize, usize, f64)>,
}

impl WrenchRows {
    pub(in crate::dynamics) fn new(model: &Model) -> Self {
        let mut roots = vec![0; model.bodies.len()];
        for (id, body) in model.bodies.iter().enumerate().skip(1) {
            roots[id] = if body.parent == 0 {
                id
            } else {
                roots[body.parent]
            };
        }
        Self {
            roots,
            equalities: Vec::new(),
            tendons: Vec::new(),
        }
    }

    pub(in crate::dynamics) fn clear(&mut self) {
        self.equalities.clear();
        self.tendons.clear();
    }
}

#[derive(Clone)]
pub(in crate::dynamics) struct PostConstraint {
    pub(super) acceleration: Vec<f64>,
    internal: Vec<Wrench>,
    external: Vec<Wrench>,
}

impl Data {
    pub(super) fn post_constraint(&self, model: &Model) -> &PostConstraint {
        self.post_constraint.get_or_init(|| {
            let acceleration = self.spatial_accelerations(model, true);
            let (internal, external) = self.wrench_balance(model, &acceleration);
            PostConstraint { acceleration, internal, external }
        })
    }

    pub(super) fn body_wrenches(&self, model: &Model) -> Vec<Wrench> {
        let mut internal = self.post_constraint(model).internal.clone();
        for (wrench, &root) in internal.iter_mut().zip(&self.wrench_rows.roots) {
            wrench.origin = self.body_subtree_centers[root];
        }
        internal
    }

    pub(crate) fn rne_post_constraint(&mut self, model: &Model) -> Vec<crate::BodyDynamics> {
        self.post_constraint.take();
        let post = self.post_constraint(model);
        let spatial = |w: Wrench| {
            [
                w.moment.x, w.moment.y, w.moment.z, w.force.x, w.force.y, w.force.z,
            ]
        };
        post.internal
            .iter().copied()
            .zip(post.external.iter().copied())
            .zip(post.acceleration.chunks_exact(6))
            .map(|((i, e), a)| crate::BodyDynamics {
                acceleration: a.try_into().unwrap(),
                internal: spatial(i),
                external: spatial(e),
            })
            .collect()
    }

    fn wrench_balance(&self, model: &Model, acceleration: &[f64]) -> (Vec<Wrench>, Vec<Wrench>) {
        let rows = &self.wrench_rows;
        let mut internal: Vec<_> = rows
            .roots
            .iter()
            .map(|&root| Wrench {
                origin: self.body_subtree_centers[root],
                ..Wrench::default()
            })
            .collect();
        let mut external = internal.clone();
        for contact in &self.contact_loads {
            contact.add_rigid_wrenches(&self.dual_force, &mut external);
        }
        for equality in &rows.equalities {
            equality.add_wrenches(&self.dual_force, &mut external);
        }
        self.add_spatial_tendon_wrenches(model, rows, &mut external);

        for (id, body) in model.bodies.iter().enumerate().skip(1).rev() {
            let pose = &self.body_poses[id];
            let center = pose.transform_point(&body.inertia.center.into()).coords;
            let [fx, fy, fz, tx, ty, tz] = self.applied_body_wrenches[id];
            external[id].add_at(center, Vec3::new(fx, fy, fz), Vec3::new(tx, ty, tz));
            let (alpha, linear) = self.acceleration_at(model, id, center, acceleration);
            let (angular, _) = self.cached_velocity_at(model, id, center);
            let inertia_times = |value| {
                let local = pose.inverse_transform_vector(&value);
                pose.transform_vector(&(body.inertia.tensor * local))
            };
            let force = body.inertia.mass * linear;
            let torque =
                inertia_times(alpha) + angular.cross(&inertia_times(angular));
            internal[id].add_at(center, force, torque);
            internal[id].force -= external[id].force;
            internal[id].moment -= external[id].moment;
            let wrench = internal[id];
            internal[body.parent].force += wrench.force;
            internal[body.parent].moment += wrench.moment;
        }
        external[0] = Wrench::default();
        (internal, external)
    }

    fn add_spatial_tendon_wrenches(
        &self,
        model: &Model,
        rows: &WrenchRows,
        external: &mut [Wrench],
    ) {
        if model.tendons.is_empty() {
            return;
        }
        let mut forces = vec![0.; model.tendons.len()];
        for &(tendon, row, sign) in &rows.tendons {
            forces[tendon] += sign * self.dual_force[row];
        }
        for actuator in &model.actuators {
            if let ActuatorTransmission::Tendon(tendon) = actuator.transmission {
                forces[tendon] += self.actuator_force[actuator.output_start] * actuator.gear[0];
            }
        }
        for (id, tendon) in model.tendons.iter().enumerate() {
            let TendonPath::Spatial(authored) = &tendon.path else {
                continue;
            };
            if self
                .sleep
                .as_ref()
                .is_some_and(|s| s.tendon_asleep(id) == Some(true))
            {
                continue;
            }
            let state = &self.tendons[id];
            let acceleration = state.bias + super::super::dot(&state.moment, &self.qacc);
            let force = forces[id] + self.tendon_passive_force(model, id)
                - state.effective_armature * acceleration;
            if force == 0. {
                continue;
            }

            let mut sites = authored.iter().filter_map(|wrap| match *wrap {
                SpatialWrap::Site(id) => Some(model.sites[id].body),
                _ => None,
            });
            let mut pulleys = authored.iter().filter_map(|wrap| match *wrap {
                SpatialWrap::Pulley(divisor) => Some(divisor),
                _ => None,
            });
            let mut divisor = 1.;
            let mut previous: Option<(usize, Vec3)> = None;
            for &point in self.tendon_path(id).unwrap() {
                let (body, point) = match point {
                    TendonPoint::Site(point) => (sites.next().unwrap(), point),
                    TendonPoint::Wrap { position, geom } => (model.geoms[geom].body, position),
                    TendonPoint::Pulley => {
                        divisor = pulleys.next().unwrap();
                        previous = None;
                        continue;
                    }
                };
                if let Some((other, start)) = previous
                    && body != other
                    && let Some(direction) = (point - start).try_normalize(1e-15)
                {
                    let load = direction * (force / divisor);
                    external[body].add_at(point, load, Vec3::zeros());
                    external[other].add_at(start, -load, Vec3::zeros());
                }
                previous = Some((body, point));
            }
        }
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, State, native::Library};

    fn compare_wrenches(xml: &str, velocity: &[f64], controls: &[f64], steps: usize) -> Vec<f64> {
        let assets = Assets::new();
        let library = Library::open_installed().unwrap();
        let native = library
            .load_bundle("load.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let imported =
            Model::from_bytes("load.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();

        let mut source = rust.make_data().unwrap();
        let mut reloaded = imported.make_data().unwrap();
        let mut compiled = exported.make_data().unwrap();
        let mut baseline = native.make_data().unwrap();
        for values in [
            source.qvel_mut(),
            reloaded.qvel_mut(),
            compiled.qvel_mut(),
            baseline.qvel_mut(),
        ] {
            values.copy_from_slice(velocity);
        }
        for values in [
            source.ctrl_mut(),
            reloaded.ctrl_mut(),
            compiled.ctrl_mut(),
            baseline.ctrl_mut(),
        ] {
            values.copy_from_slice(controls);
        }

        let mut initial = Vec::new();
        for step in 0..steps {
            baseline.forward();
            compiled.forward();
            source.forward().unwrap();
            reloaded.forward().unwrap();
            let expected = baseline.sensordata();
            if step == 0 {
                initial.extend_from_slice(expected);
            }
            for (backend, actual) in [
                ("Rust XML", source.sensordata()),
                ("Rust MJB", reloaded.sensordata()),
                ("native MJB", compiled.sensordata()),
            ] {
                assert_eq!(actual.len(), expected.len());
                for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 3e-6 * (1. + expected.abs()),
                        "{backend}, step {step}, value {i}: {actual} vs {expected}"
                    );
                }
            }
            baseline.step();
            compiled.step();
            source.step().unwrap();
            reloaded.step().unwrap();
        }
        initial
    }

    #[test]
    fn applied_body_wrenches_match_native_dynamics_and_force_sensors() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = Assets::new();
        let library = Library::open_installed().unwrap();
        let template = r#"<mujoco>
            <option integrator="INTEGRATOR" gravity=".2 -.5 -3" timestep=".0025" tolerance="1e-14"/>
            <worldbody>
                <body name="arm" pos=".23 .1 .54" euler="-12 14 7">
                    <freejoint/>
                    <inertial pos="-.013 .032 -.01" mass=".9" diaginertia=".04 .052 .067"/>
                    <body name="probe" pos=".1 -.2 .3" euler="11 0 5">
                        <inertial pos=".04 .02 -.01" mass=".2" diaginertia=".01 .011 .012"/>
                        <site name="probe_site" pos="-.04 .04 .05" euler="25 -10 23"/>
                        <body name="tip" pos=".35 .04 .02">
                            <joint name="hinge" type="hinge" axis=".3 .1 .8" damping=".04"/>
                            <inertial pos=".06 .02 -.01" mass=".31" diaginertia=".016 .019 .021"/>
                            <site name="tip_site" pos=".12 -.04 .02" euler="11 -4 16"/>
                            <body name="load_point" pos=".06 -.03 .09"/>
                        </body>
                    </body>
                </body>
            </worldbody>
            <sensor>
                <force site="probe_site"/><torque site="probe_site"/>
                <force site="tip_site"/><torque site="tip_site"/>
            </sensor>
        </mujoco>"#;
        for integrator in ["Euler", "RK4", "implicit", "implicitfast", "discrete"] {
            let xml = template.replace("INTEGRATOR", integrator);
            let native = library
                .load_bundle("loads.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let imported =
                Model::from_bytes("loads.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            for (case, native, rust) in [
                ("XML", &native, &rust),
                ("native MJB", &native, &imported),
                ("Rust MJB", &exported, &rust),
            ] {
                let probe = rust.body_id("probe").unwrap();
                let load_point = rust.body_id("load_point").unwrap();
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                let initial = [0.12, 0.08, -0.21, 0.37, -0.17, 0.29, -0.11];
                native.qvel_mut().copy_from_slice(&initial);
                rust.qvel_mut().copy_from_slice(&initial);
                let mut applied = [[0.; 6]; 5];
                applied[0] = [1.; 6];
                applied[probe] = [0.3, 0.16, -0.7, 0.04, 0.08, -0.10];
                applied[load_point] = [1.1, -0.7, 0.3, -0.61, 0.17, 0.61];
                for step in 0..10 {
                    applied[probe][1] = 0.16 - 0.01 * f64::from(step);
                    let wrenches = applied.as_flattened();
                    native
                        .set_state(State::AppliedBodyWrench, wrenches)
                        .unwrap();
                    rust.set_state(State::AppliedBodyWrench, wrenches).unwrap();
                    native.forward();
                    rust.forward().unwrap();
                    assert_eq!(rust.state(State::AppliedBodyWrench), wrenches);
                    let force = [0.12, -0.2, 0.51].into();
                    let torque = [0.13, 0.08, -0.11].into();
                    let point = [0.42, -0.18, 0.93].into();
                    let mut native_projection = [0.17; 7];
                    let mut rust_projection = native_projection;
                    native.apply_force_torque(
                        load_point,
                        force,
                        torque,
                        point,
                        &mut native_projection,
                    );
                    rust.apply_force_torque(load_point, force, torque, point, &mut rust_projection)
                        .unwrap();
                    for (&a, &b) in rust_projection.iter().zip(&native_projection) {
                        assert!(
                            (a - b).abs() < 1e-10,
                            "{integrator}, {case}, step {step}, wrench projection"
                        );
                    }
                    for (field, actual, expected) in [
                        ("acceleration", rust.qacc(), native.qacc()),
                        ("force and torque", rust.sensordata(), native.sensordata()),
                    ] {
                        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                            assert!(
                                (a - b).abs() < 2e-8,
                                "{integrator}, {case}, step {step}, {field}[{i}]: native {b}, Rust {a}"
                            );
                        }
                    }
                    native.step();
                    rust.step().unwrap();
                    for (&actual, &expected) in rust.qvel().iter().zip(native.qvel()) {
                        assert!(
                            (actual - expected).abs() < 1e-9,
                            "{integrator}, {case}, step {step}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn force_and_torque_preserve_an_unnamed_welded_body_during_fusion() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <compiler fusestatic="true"/>
            <option gravity="0 0 -10"/>
            <worldbody>
                <body name="base" pos="0 0 .17">
                    <body pos=".24 0 0">
                        <inertial mass="2" pos=".1 0 0" diaginertia=".1 .12 .13"/>
                        <site name="joint_load" pos=".02 0 0"/>
                        <body pos=".2 .3 .02">
                            <inertial mass="3" pos="0 0 0" diaginertia=".1 .1 .1"/>
                        </body>
                    </body>
                </body>
            </worldbody>
            <sensor><force site="joint_load"/><torque site="joint_load"/></sensor>
        </mujoco>"#;
        let readings = compare_wrenches(xml, &[], &[], 2);
        let expected = [0., 0., 50., 9., -7., 0.];
        for (actual, expected) in readings.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn force_and_torque_match_native_contact_wrenches_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let template = r#"<mujoco>
            <option OPTIONS timestep=".003" tolerance="1e-13"/>
            <worldbody>
                <geom name="floor" type="plane" size="0 0 .1"/>
                <body pos="0 0 .092">
                    <freejoint/>
                    <inertial pos="-.03 .02 .01" mass="1.4" diaginertia=".07 .08 .09"/>
                    <body name="probe">
                        <geom name="ball" size=".1" mass=".6"/>
                        <site name="joint_load" pos=".033 -.044 .021" euler="8 -15 33"/>
                        <site name="contact" size=".12"/>
                    </body>
                </body>
            </worldbody>
            <contact>
                <pair geom1="floor" geom2="ball" condim="6" adhesion="1.4"
                    friction=".71 .71 .034 .005 .005"/>
            </contact>
            <sensor>
                <force site="joint_load"/>
                <torque site="joint_load"/>
                <force site="joint_load" nsample="4" interp="linear" delay=".0045"/>
                <touch site="contact"/>
            </sensor>
        </mujoco>"#;
        for options in [
            r#"solver="Newton" cone="elliptic""#,
            r#"solver="CG" cone="pyramidal""#,
            r#"solver="PGS" cone="pyramidal" iterations="100""#,
            r#"solver="Newton" cone="elliptic" noslip_iterations="4" integrator="discrete""#,
        ] {
            let xml = template.replace("OPTIONS", options);
            let values = compare_wrenches(&xml, &[0.17, -0.09, -0.11, 0.19, 0.08, -0.43], &[], 7);
            assert!(values[..3].iter().any(|value| value.abs() > 1.));
            assert!(values[3..6].iter().any(|value| value.abs() > 0.01));
            assert_eq!(values[6..9], [0.; 3]);
            assert!(values[9] > 1.);
        }
    }

    #[test]
    fn force_and_torque_match_native_weld_connect_and_spatial_tendon_loads() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let template = r#"<mujoco>
            <option gravity=".2 -.5 -3" timestep=".0025" tolerance="1e-14"/>
            <worldbody>
                <site name="fixed" pos="-.07 .22 .84" euler="18 8 -11"/>
                <site name="pulley_anchor" pos="-.17 -.33 .85"/>
                <body name="arm" pos=".23 .1 .54" euler="-12 14 7">
                    <freejoint/>
                    <inertial pos="-.013 .032 -.01" quat=".98 .07 -.16 .06"
                        mass=".9" diaginertia=".04 .052 .067"/>
                    <site name="probe" pos="-.04 .04 .05" euler="25 -10 23"/>
                    <site name="attachment" pos="-.035 .017 .09" euler="-4 15 3"/>
                    <site name="branch1" pos=".085 -.096 .13"/>
                    <site name="branch2" pos="-.064 .034 .08"/>
                </body>
            </worldbody>
            EQUALITY
            <tendon>
                <spatial name="cable" stiffness="9" damping=".6" armature=".08"
                    springlength=".28" frictionloss=".12" limited="true" range=".11 .43">
                    <site site="fixed"/><site site="branch1"/>
                    <pulley divisor="2.5"/>
                    <site site="pulley_anchor"/><site site="branch2"/>
                </spatial>
            </tendon>
            <actuator><motor tendon="cable" gear="-1.1"/></actuator>
            <sensor><force site="probe"/><torque site="probe"/></sensor>
        </mujoco>"#;
        for equality in [
            "",
            r#"<equality><connect site1="attachment" site2="fixed" solref=".09 1.4"/></equality>"#,
            r#"<equality><weld site1="attachment" site2="fixed" torquescale=".61" solref=".1 1.3"/></equality>"#,
            r#"<equality><weld body1="arm" anchor=".14 .03 .04" torquescale=".52" solref=".1 1.3"/></equality>"#,
        ] {
            let xml = template.replace("EQUALITY", equality);
            let wrench = compare_wrenches(&xml, &[0.12, 0.08, -0.21, 0.37, -0.17, 0.29], &[0.4], 5);
            // A free body has no parent-joint reaction when all its forces are resolved.
            assert!(wrench.into_iter().all(|value| value.abs() < 0.5));
        }
        let reflected_armature = template
            .replace("EQUALITY", "")
            .replace(r#"armature=".08""#, "")
            .replace(r#"gear="-1.1""#, r#"gear="-1.1" armature=".065""#);
        compare_wrenches(
            &reflected_armature,
            &[0.12, 0.08, -0.21, 0.37, -0.17, 0.29],
            &[0.4],
            5,
        );
    }

    #[test]
    fn force_and_torque_include_reaction_on_blocked_equality_axes() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <worldbody>
                <site name="left" pos="1 0 0"/>
                <body pos=".2 0 0">
                    <joint type="slide" axis="0 0 1"/>
                    <geom size=".1" mass="1"/>
                    <site name="right"/>
                    <site name="probe" pos="0 .05 0"/>
                </body>
            </worldbody>
            <equality><connect site1="left" site2="right"/></equality>
            <sensor><force site="probe"/><torque site="probe"/></sensor>
        </mujoco>"#;
        let reading = compare_wrenches(xml, &[0.], &[], 4);
        assert!((reading[0] + 40000.).abs() < 1e-8);
        assert!((reading[5] + 2000.).abs() < 1e-8);
    }

    #[test]
    fn force_and_torque_on_world_match_native_root_center_convention() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 -10"/>
            <worldbody>
                <site name="probe"/>
                <body pos=".2 0 0"><geom size=".1" mass="1"/></body>
                <body pos=".8 0 .2">
                    <joint name="drive" type="slide" axis="0 0 1"/>
                    <geom size=".1" mass="2"/>
                </body>
            </worldbody>
            <actuator><motor joint="drive"/></actuator>
            <sensor><force site="probe"/><torque site="probe"/></sensor>
        </mujoco>"#;
        let reading = compare_wrenches(xml, &[0.], &[5.], 5);
        assert!((reading[2] - 15.).abs() < 1e-12);
        assert!((reading[4] + 9.).abs() < 1e-12);
    }
}
