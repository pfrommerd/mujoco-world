use crate::{Assets, Data, Model, State, StateMask};
use std::{cell::Cell, rc::Rc};

fn oscillator(method: &str) -> Data {
    let xml = format!(
        r#"<mujoco>
        <option timestep=".02" integrator="{method}"/>
        <worldbody><body><joint name="axis" type="slide" axis="1 0 0"
            stiffness="40" damping="2"/><geom size=".1" mass="1"/></body></worldbody>
        <actuator><general joint="axis" dyntype="filter" dynprm=".1"/></actuator>
    </mujoco>"#
    );
    let model = Model::from_xml(&xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.set_state(
        State::Position | State::Velocity | State::Activation | State::Control,
        &[0.3, -0.4, 0.2, 0.7],
    )
    .unwrap();
    data
}

#[test]
fn direct_integrators_match_step() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for method in ["Euler", "RK4", "implicit", "implicitfast"] {
        let mut direct = oscillator(method);
        let mut stepped = direct.try_clone().unwrap();
        let calls = Rc::new(Cell::new(0));
        let counter = calls.clone();
        direct.set_control_callback(move |_, _| counter.set(counter.get() + 1));
        for i in 1..=5 {
            stepped.step().unwrap();
            direct.forward().unwrap();
            match method {
                "Euler" => direct.euler(),
                "RK4" => direct.runge_kutta(),
                _ => direct.implicit(),
            }
            .unwrap();
            assert_eq!(calls.get(), i * if method == "RK4" { 4 } else { 1 });
            assert_eq!(
                direct.state(StateMask::INTEGRATION),
                stepped.state(StateMask::INTEGRATION),
                "{method} step {i}"
            );
        }
    }
}

#[test]
fn direct_integrator_override_is_local_to_one_step() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut euler = oscillator("Euler");
    let mut rk = oscillator("RK4");
    euler.forward().unwrap();
    let initial = euler.state(StateMask::INTEGRATION);
    assert!(euler.implicit().is_err());
    assert_eq!(initial, euler.state(StateMask::INTEGRATION));
    euler.runge_kutta().unwrap();
    rk.step().unwrap();
    assert_eq!(
        euler.state(StateMask::PHYSICS),
        rk.state(StateMask::PHYSICS)
    );
    euler.step().unwrap();
    rk.forward().unwrap();
    rk.euler().unwrap();
    assert_eq!(
        euler.state(StateMask::PHYSICS),
        rk.state(StateMask::PHYSICS)
    );
}

#[test]
fn integration_refreshes_tendon_path_and_preserves_dynamics_outputs() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for (integrator, flags, advance) in [
        ("Euler", "", Data::euler as fn(&mut Data) -> Result<(), String>),
        ("discrete", r#"<flag ipc="enable"/>"#, Data::step),
    ] {
        let xml = format!(
            r#"<mujoco><option timestep=".1" gravity="0 0 0" integrator="{integrator}">{flags}</option>
                <worldbody><body><joint type="slide" name="x"/><geom size=".1" mass="1"/></body></worldbody>
                <tendon><fixed name="t"><joint joint="x" coef="2"/></fixed></tendon>
                <actuator><motor tendon="t"/></actuator>
            </mujoco>"#
        );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.qpos_mut()[0] = 0.2;
        data.qvel_mut()[0] = 0.3;
        data.qfrc_applied_mut()[0] = 2.;
        data.forward().unwrap();
        let tendon_velocity = data.ten_velocity();
        let actuator_length = data.actuator_length();
        let actuator_velocity = data.actuator_velocity().to_vec();
        advance(&mut data).unwrap();
        assert!((data.qpos()[0] - 0.25).abs() < 1e-12, "{integrator}");
        assert!((data.ten_length()[0] - 0.5).abs() < 1e-12, "{integrator}");
        assert_eq!(data.ten_velocity(), tendon_velocity, "{integrator}");
        assert_eq!(data.actuator_length(), actuator_length, "{integrator}");
        assert_eq!(data.actuator_velocity(), actuator_velocity, "{integrator}");
        data.fwd_position().unwrap();
        data.fwd_velocity().unwrap();
        assert!((data.actuator_length()[0] - 0.5).abs() < 1e-12, "{integrator}");
        assert!((data.ten_velocity()[0] - 1.).abs() < 1e-12, "{integrator}");
        assert!((data.actuator_velocity()[0] - 1.).abs() < 1e-12, "{integrator}");
    }
}

#[test]
fn kinematics_updates_tendon_geometry_without_recomputing_transmission() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco>
            <worldbody><body><joint type="slide" name="x"/><geom size=".1"/></body></worldbody>
            <tendon><fixed name="t"><joint joint="x" coef="2"/></fixed></tendon>
            <actuator><motor tendon="t"/></actuator>
        </mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    data.qpos_mut()[0] = 0.25;
    data.qvel_mut()[0] = 0.5;
    data.forward().unwrap();
    assert_eq!(data.actuator_length(), [0.5]);
    assert_eq!(data.ten_velocity(), [1.]);
    data.qpos_mut()[0] = 0.5;
    data.qvel_mut()[0] = 1.;
    data.kinematics();
    assert_eq!(data.ten_length(), [1.]);
    assert_eq!(data.actuator_length(), [0.5]);
    assert_eq!(data.ten_velocity(), [1.]);
    data.transmission();
    assert_eq!(data.actuator_length(), [1.]);
    data.fwd_velocity().unwrap();
    assert_eq!(data.ten_velocity(), [2.]);
    assert_eq!(data.actuator_velocity(), [2.]);
}

#[test]
fn euler_accepts_edited_derivatives() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><option timestep=".1"/>
      <worldbody><body><joint type="slide" name="x"/><geom size=".1"/></body></worldbody>
      <actuator><general joint="x" dyntype="integrator"/></actuator></mujoco>"#;
    let mut data = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    data.forward().unwrap();
    data.qacc_mut()[0] = 2.;
    data.act_dot_mut()[0] = -3.;
    data.euler().unwrap();
    let state = data.state(State::Position | State::Velocity | State::Activation);
    for (value, expected) in state.iter().zip([0.02, 0.2, -0.3]) {
        assert!((value - expected).abs() < 1e-12);
    }
}
