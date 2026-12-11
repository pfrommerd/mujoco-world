use crate::{Assets, Model, State};

const XML: &str = r#"<mujoco>
<option integrator="Euler" solver="Newton" viscosity=".01" density="1.2"/>
<worldbody><geom name="floor" type="plane" size="1 1 .1"/>
<body pos="0 0 .09" gravcomp=".25">
<joint type="slide" name="z" stiffness="3" damping=".5"/>
<geom name="ball" size=".1" mass="2"/></body>
</worldbody>
<contact><pair geom1="floor" geom2="ball" condim="1" adhesion="1.5"/></contact>
<actuator><general joint="z" gear="2" dyntype="filter" dynprm=".1"/></actuator>
</mujoco>"#;

fn close(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}");
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-7 * (1. + y.abs()), "{label}: {x} vs {y}");
    }
}

#[test]
fn force_balance_without_sensors() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut d = Model::from_xml(XML, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    d.qfrc_applied_mut()[0] = 1.25;
    d.set_state(State::Activation, &[0.5]).unwrap();
    d.ctrl_mut()[0] = 0.75;
    d.qvel_mut()[0] = -0.1;
    d.forward().unwrap();
    close("applied", &d.state(State::AppliedForce), &[1.25]);
    close("bias", d.qfrc_bias(), &[19.62]);
    close("gravity", d.qfrc_gravcomp(), &[4.905]);
    close("actuator", d.qfrc_actuator(), &[1.]);
    close("rate", d.act_dot(), &[2.5]);
    close("adhesion", d.qfrc_adhesion(), &[-1.5]);
    assert!(d.qfrc_fluid()[0] > 0.);
    close(
        "smooth",
        d.qfrc_smooth(),
        &[d.qfrc_passive()[0] - 19.62 + 2.25],
    );
    close(
        "smooth acceleration",
        d.qacc_smooth(),
        &[d.qfrc_smooth()[0] / 2.],
    );
    close("constraint", &d.qfrc_constraint(), d.efc_force());
    close(
        "acceleration",
        d.qacc(),
        &[(d.qfrc_smooth()[0] + d.qfrc_constraint()[0]) / 2.],
    );
    let inverse = d.inverse_dynamics(&[0.2]).unwrap();
    close("inverse", d.qfrc_inverse(), &inverse);
    d.qpos_mut()[0] = 0.5;
    d.forward().unwrap();
    assert!(d.efc_force().is_empty());
    close("released", &d.qfrc_constraint(), &[0.]);
    close("released adhesion", d.qfrc_adhesion(), &[0.]);
}

#[cfg(all(
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
#[test]
fn physical_forces_match_native_across_solvers() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for (mode, solver) in [
        ("Euler", "Newton"),
        ("implicit", "PGS"),
        ("implicitfast", "CG"),
        ("discrete", "Newton"),
    ] {
        let xml = XML.replace("Euler", mode).replace("Newton", solver);
        let mut a = Model::from_xml(&xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        let mut b = crate::backends::native::Model::from_xml(&xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        a.qpos_mut()[0] = 0.002;
        a.qvel_mut()[0] = -0.12;
        a.ctrl_mut()[0] = 0.6;
        a.qfrc_applied_mut()[0] = 0.7;
        a.applied_body_wrenches_mut()[1][2] = 1.3;
        a.set_state(State::Activation, &[0.2]).unwrap();
        b.set_state(
            crate::StateMask::INTEGRATION,
            &a.state(crate::StateMask::INTEGRATION),
        )
        .unwrap();
        a.forward().unwrap();
        b.forward().unwrap();
        macro_rules! compare {($($name:ident),*)=>{$(close(&format!("{mode} {}",stringify!($name)),&a.$name(),&b.$name());)*};}
        compare!(
            qfrc_applied,
            qfrc_bias,
            qfrc_passive,
            qfrc_spring,
            qfrc_damper,
            qfrc_actuator,
            qfrc_gravcomp,
            qfrc_adhesion,
            qfrc_fluid,
            qfrc_smooth,
            qacc_smooth,
            act_dot,
            efc_force,
            qfrc_constraint
        );
    }
}

#[cfg(all(
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
#[test]
fn tendon_and_flex_components_match_native() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for xml in [
        r#"<mujoco><worldbody><body><joint name="slide" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
<tendon><fixed stiffness="5" damping=".3" springlength="0"><joint joint="slide" coef="2"/></fixed></tendon></mujoco>"#,
        r#"<mujoco><worldbody><flexcomp name="sheet" type="grid" count="3 3 1" spacing=".1 .1 .1" dim="2" mass=".04" radius=".01">
<contact selfcollide="none"/><elasticity young="1000" poisson=".3" thickness=".01" elastic2d="both" damping=".01"/>
</flexcomp></worldbody></mujoco>"#,
    ] {
        let mut a = Model::from_xml(xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        let mut b = crate::backends::native::Model::from_xml(xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        a.qpos_mut()[0] += 0.003;
        a.qvel_mut()[0] = 0.04;
        b.set_state(
            crate::StateMask::INTEGRATION,
            &a.state(crate::StateMask::INTEGRATION),
        )
        .unwrap();
        a.forward().unwrap();
        b.forward().unwrap();
        assert!(a.qfrc_spring().iter().any(|x| x.abs() > 1e-6));
        assert!(a.qfrc_damper().iter().any(|x| x.abs() > 1e-6));
        close("spring", a.qfrc_spring(), b.qfrc_spring());
        close("damper", a.qfrc_damper(), b.qfrc_damper());
    }
}

#[test]
fn rigid_inertia_excludes_armature() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody><body><joint type="slide" armature="3"/><geom size=".1" mass="2"/></body></worldbody></mujoco>"#;
    let mut d = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    d.forward().unwrap();
    close("bias", &d.rne(false), &[19.62]);
    close("inertia", &d.rne(true), &[2. * (9.81 + d.qacc()[0])]);
    let body = d.rne_post_constraint()[1];
    close(
        "load",
        &body.internal,
        &[0., 0., 0., 0., 0., d.rne(true)[0]],
    );
}

#[cfg(all(
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
#[test]
fn recursive_dynamics_matches_upstream_without_sensors() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let chain = r#"<mujoco><worldbody><body pos=".1 0 1"><freejoint/><geom size=".2" mass="2"/>
    <body pos=".4 0 0"><joint axis="0 1 0" armature=".2"/><geom pos=".2 0 0" size=".1" mass="1"/></body>
    </body></worldbody></mujoco>"#;
    for (xml, v) in [
        (XML, &[0.2][..]),
        (chain, &[0.1, -0.2, 0.3, 0.4, 0.5, -0.6, 0.7][..]),
    ] {
        let mut a = Model::from_xml(xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        let mut b = crate::backends::native::Model::from_xml(xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        let applied = [1., 2., 3., 0.1, -0.2, 0.3];
        a.applied_body_wrenches_mut()[1] = applied;
        b.applied_body_wrenches_mut()[1] = applied;
        a.set_state(State::Velocity, v).unwrap();
        b.set_state(State::Velocity, v).unwrap();
        a.forward().unwrap();
        b.forward().unwrap();
        for acc in [false, true] {
            close("rne", &a.rne(acc), &b.rne(acc));
        }
        let rust = a.rne_post_constraint();
        let native = b.rne_post_constraint();
        assert_eq!(rust.len(), native.len());
        for (i, (r, n)) in rust.iter().zip(native).enumerate() {
            close(&format!("cacc {i}"), &r.acceleration, &n.acceleration);
            close(&format!("cfrc_ext {i}"), &r.external, &n.external);
            close(&format!("cfrc_int {i}"), &r.internal, &n.internal);
        }
    }
}

#[test]
fn position_energy_sensor_reuses_cache_until_position_stage() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <option gravity="0 0 0"/>
        <worldbody><body><joint type="slide" stiffness="4"/><geom size=".1"/></body></worldbody>
        <sensor><e_potential/></sensor>
    </mujoco>"#;
    let mut d = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    d.qpos_mut()[0] = 0.5;
    close("explicit energy", &[d.energy_pos()], &[0.5]);
    d.qpos_mut()[0] = 1.;
    d.evaluate_sensor_stage(crate::SensorStage::Position).unwrap();
    close("cached energy", d.sensordata(), &[0.5]);
    d.fwd_position().unwrap();
    d.evaluate_sensor_stage(crate::SensorStage::Position).unwrap();
    close("refreshed energy", d.sensordata(), &[2.]);
    d.qpos_mut()[0] = 1.5;
    d.evaluate_sensor_stage(crate::SensorStage::Position).unwrap();
    close("sensor cache", d.sensordata(), &[2.]);
}

#[test]
fn split_step_keeps_prepared_constraint_rows() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for integrator in ["Euler", "discrete"] {
        let xml = format!(
            r#"<mujoco><option integrator="{integrator}" gravity="0 0 0"/>
                <worldbody><body>
                    <joint type="slide" range="-1 1"/><geom size=".1" mass="1"/>
                </body></worldbody>
            </mujoco>"#
        );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut edited = model.make_data().unwrap();
        let mut reference = model.make_data().unwrap();
        for data in [&mut edited, &mut reference] {
            data.qpos_mut()[0] = 1.2;
            data.qvel_mut()[0] = 0.5;
            data.step1().unwrap();
        }
        edited.qpos_mut()[0] = 0.;
        edited.fwd_acceleration().unwrap();
        reference.fwd_acceleration().unwrap();
        assert_eq!(edited.constraint_jacobian().row(0), Some(&[(0, -1.)][..]));
        close("unconstrained acceleration", edited.qacc_smooth(), reference.qacc_smooth());
        edited.step2().unwrap();
        reference.step2().unwrap();
        assert_eq!(edited.constraint_jacobian().row(0), Some(&[(0, -1.)][..]));
        close("split acceleration", edited.qacc(), reference.qacc());
    }
}

#[test]
fn skipping_position_keeps_prepared_constraint_rows_during_solves() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for integrator in ["Euler", "discrete"] {
        let xml = format!(
            r#"<mujoco><option integrator="{integrator}" gravity="0 0 0"/>
                <worldbody><body>
                    <joint type="slide" range="-1 1"/><geom size=".1" mass="1"/>
                </body></worldbody>
            </mujoco>"#,
        );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        for inverse in [false, true] {
            let mut edited = model.make_data().unwrap();
            let mut reference = model.make_data().unwrap();
            for data in [&mut edited, &mut reference] {
                data.qpos_mut()[0] = 1.2;
                data.fwd_position().unwrap();
                data.qvel_mut()[0] = 0.5;
            }
            edited.qpos_mut()[0] = 0.;
            let solve = |data: &mut crate::Data| {
                if inverse {
                    data.inverse_skip(&[0.], crate::DynamicsSkip::Position, true)
                        .unwrap()
                } else {
                    data.forward_skip(crate::ForwardSkip::Position, true).unwrap();
                    data.qacc().to_vec()
                }
            };
            close("staged solve", &solve(&mut edited), &solve(&mut reference));
            assert_eq!(edited.constraint_jacobian().row(0), Some(&[(0, -1.)][..]));
            close("limit velocity", &[edited.constraint_rows()[0].velocity], &[-0.5]);
        }
    }
}

#[test]
fn discrete_flex_velocity_stage_keeps_prepared_rows_and_springs() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <option integrator="discrete" gravity="0 0 0" timestep=".001"/>
        <worldbody>
            <geom type="plane" size="1 1 .1"/>
            <body pos="1 0 1">
                <joint type="slide" range="-.1 .1"/><geom size=".1"/>
            </body>
            <flexcomp name="cloth" type="grid" dim="2" count="2 2 1"
                      spacing=".1 .1 .1" pos="0 0 .02" radius=".04">
                <contact passive="true"/>
            </flexcomp>
        </worldbody>
    </mujoco>"#;
    let mut d = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    d.qpos_mut()[0] = 0.2;
    d.fwd_position().unwrap();
    let jacobian = d.constraint_jacobian().to_dense();
    assert!(jacobian.contains(&-1.));
    d.qpos_mut()[0] = 0.;
    d.fwd_velocity().unwrap();
    close("prepared rows", &d.constraint_jacobian().to_dense(), &jacobian);
    assert!(d.qfrc_spring()[1..].iter().any(|&force| force > 0.));
    let spring = d.qfrc_spring().to_vec();
    d.fwd_velocity().unwrap();
    close("prepared flex springs", d.qfrc_spring(), &spring);
}

#[test]
fn contact_velocity_sensor_preserves_prepared_constraints() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <worldbody>
            <geom type="plane" size="1 1 .1"/>
            <body><joint type="slide" range="-.1 .1"/><geom size=".3"/></body>
        </worldbody>
        <sensor><contact data="found linvel"/></sensor>
    </mujoco>"#;
    let mut d = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    d.qpos_mut()[0] = 0.2;
    d.fwd_position().unwrap();
    let jacobian = d.constraint_jacobian().to_dense();
    assert!(jacobian.contains(&-1.));
    d.qpos_mut()[0] = 0.;
    d.qvel_mut()[0] = 0.5;
    d.fwd_velocity().unwrap();
    d.evaluate_sensor_stage(crate::SensorStage::Velocity).unwrap();
    close("prepared rows", &d.constraint_jacobian().to_dense(), &jacobian);
    assert_eq!(d.sensordata()[0], 1.);
    let speed = d.sensordata()[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
    close("contact speed", &[speed], &[0.5]);
}

#[test]
fn velocity_stage_keeps_position_constraint_rows() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <worldbody><body>
            <joint type="slide" range="-1 1"/><geom size=".1" mass="1"/>
        </body></worldbody>
    </mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut d = model.make_data().unwrap();
    let mut expected = model.make_data().unwrap();
    for data in [&mut d, &mut expected] {
        data.qpos_mut()[0] = 1.2;
        data.fwd_position().unwrap();
        data.qvel_mut()[0] = 0.5;
    }
    d.qpos_mut()[0] = 0.;
    d.fwd_velocity().unwrap();
    expected.fwd_velocity().unwrap();
    assert_eq!(d.constraint_jacobian().row(0), Some(&[(0, -1.)][..]));
    let rows = d.constraint_rows();
    assert_eq!(rows.len(), 1);
    close("limit position", &[rows[0].position_error], &[-0.2]);
    close("limit velocity", &[rows[0].velocity], &[-0.5]);
    close(
        "limit reference",
        &[rows[0].reference_acceleration],
        &[expected.constraint_rows()[0].reference_acceleration],
    );
}

#[test]
fn explicit_energy_and_unconstrained_comparison() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody><body pos="0 0 1"><joint type="slide" stiffness="4" armature="1"/><geom size=".1" mass="2"/></body></worldbody></mujoco>"#;
    let mut d = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    d.set_state(State::Position, &[0.5]).unwrap();
    d.set_state(State::Velocity, &[2.]).unwrap();
    d.forward().unwrap();
    assert_eq!(d.energy(), [0.; 2]);
    close("kinetic", &[d.energy_vel()], &[6.]);
    close("cached", &d.energy(), &[0., 6.]);
    close("potential", &[d.energy_pos()], &[3. * 9.81 + 0.5]);
    close("both", &d.energy(), &[3. * 9.81 + 0.5, 6.]);
    let inverse = d.inverse_dynamics(&[1.]).unwrap();
    assert_eq!(d.compare_fwd_inv().unwrap(), [0.; 2]);
    assert_eq!(d.qfrc_inverse(), inverse);
}

#[cfg(all(
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
#[test]
fn compare_after_forward_preserves_solver_loads() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for integrator in ["Euler", "implicitfast", "discrete"] {
        let xml = XML.replace("Euler", integrator);
        let mut a = Model::from_xml(&xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        let mut b = crate::backends::native::Model::from_xml(&xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        macro_rules! run {
            ($d:ident) => {{
                $d.set_state(State::Velocity, &[-0.1]).unwrap();
                $d.set_state(State::Activation, &[0.7]).unwrap();
                $d.qfrc_applied_mut()[0] = 1.2;
                $d.applied_body_wrenches_mut()[1][2] = 0.5;
                $d.forward().unwrap();
                let rows = $d.efc_force().to_vec();
                assert!(!rows.is_empty());
                let force = $d.qfrc_constraint();
                $d.qfrc_applied_mut()[0] += 3.;
                let errors = $d.compare_fwd_inv().unwrap();
                assert_eq!($d.solver_fwdinv(), errors);
                assert_eq!($d.efc_force(), rows);
                assert_eq!($d.qfrc_constraint(), force);
                errors
            }};
        }
        close(integrator, &run!(a), &run!(b));
        close("inverse", a.qfrc_inverse(), b.qfrc_inverse());
    }
}

#[test]
fn removing_user_sensor_callback_clears_all_evaluated_stages() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><sensor>
        <user needstage="pos" dim="1" cutoff=".5"/>
        <user needstage="vel" dim="1"/>
        <user needstage="acc" dim="1"/>
        </sensor></mujoco>"#;
    let assets = Assets::new();
    macro_rules! check {
        ($model:expr) => {{
            let mut data = $model.make_data().unwrap();
            data.set_user_sensor_callback(|context, output| output[0] = context.sensor_id as f64 + 1.);
            data.forward().unwrap();
            assert_eq!(data.sensordata(), &[0.5, 2., 3.]);
            data.clear_user_sensor_callback();
            data.forward().unwrap();
            assert_eq!(data.sensordata(), &[0.; 3]);
        }};
    }
    check!(Model::from_xml(xml, &assets).unwrap());
    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
    }
}

#[test]
fn forward_skip_reuses_sensor_stages_and_calls_control() {
    use crate::{ForwardSkip, SensorStage::*};
    use std::{cell::RefCell, rc::Rc};
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><option><flag energy="enable"/></option><worldbody><body><joint name="z" type="slide"/><geom size=".1" mass="2"/></body></worldbody>
    <actuator><motor joint="z"/></actuator>
    <sensor><user needstage="pos" dim="1"/><user needstage="vel" dim="1"/><user needstage="acc" dim="1"/></sensor></mujoco>"#;
    let mut d = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    let log = Rc::new(RefCell::new(Vec::new()));
    let sensors = log.clone();
    d.set_user_sensor_callback(move |ctx, y| {
        sensors.borrow_mut().push(Some(ctx.stage));
        y[0] = ctx.ctrl[0];
    });
    let control = log.clone();
    d.set_control_callback(move |_, out| {
        control.borrow_mut().push(None);
        out.ctrl[0] += 1.;
    });
    d.forward().unwrap();
    assert_eq!(
        log.take(),
        [Some(Position), Some(Velocity), None, Some(Acceleration)]
    );
    d.set_state(State::Velocity, &[2.]).unwrap();
    d.forward_skip(ForwardSkip::Position, false).unwrap();
    assert_eq!(log.take(), [Some(Velocity), None, Some(Acceleration)]);
    assert_eq!(d.sensordata(), [0., 1., 2.]);
    close("energy", &d.energy(), &[0., 4.]);
    d.forward_skip(ForwardSkip::Velocity, false).unwrap();
    assert_eq!(log.take(), [None, Some(Acceleration)]);
    assert_eq!(d.sensordata(), [0., 1., 3.]);
    for skip in [
        ForwardSkip::Velocity,
        ForwardSkip::Position,
        ForwardSkip::None,
    ] {
        d.forward_skip(skip, true).unwrap();
        assert_eq!(log.take(), [None]);
        assert_eq!(d.sensordata(), [0., 1., 3.]);
    }
    close("control", d.qacc(), &[-9.81 + 3.]);
    assert_eq!(d.time(), 0.);
}

#[cfg(all(
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
#[test]
fn forward_skip_contact_repeated_solves_match_upstream() {
    use crate::ForwardSkip;
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for integrator in ["Euler", "implicitfast", "discrete"] {
        let xml = XML.replace("Euler", integrator);
        let mut a = Model::from_xml(&xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        let mut b = crate::backends::native::Model::from_xml(&xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        a.forward().unwrap();
        b.forward().unwrap();
        for v in [-0.2, 0.15] {
            a.set_state(State::Velocity, &[v]).unwrap();
            b.set_state(State::Velocity, &[v]).unwrap();
            a.forward_skip(ForwardSkip::Position, false).unwrap();
            b.forward_skip(ForwardSkip::Position, false).unwrap();
            for f in [1., 2., -3.] {
                a.qfrc_applied_mut()[0] = f;
                b.qfrc_applied_mut()[0] = f;
                a.forward_skip(ForwardSkip::Velocity, false).unwrap();
                b.forward_skip(ForwardSkip::Velocity, false).unwrap();
                close("passive", a.qfrc_passive(), b.qfrc_passive());
                close("constraint", a.efc_force(), b.efc_force());
                close(integrator, a.qacc(), b.qacc());
            }
        }
    }
}

#[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
#[test]
fn flex_contact_stages_reuse_prepared_data() {
    use crate::{DynamicsSkip, ForwardSkip, backends::native::Model as Native};

    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for integrator in ["Euler", "discrete"] {
        let xml = format!(
            r#"<mujoco><option integrator="{integrator}" timestep=".002"/>
                <worldbody>
                    <geom type="plane" size="1 1 .1" condim="1"/>
                    <flexcomp name="sheet" type="grid" dim="2" count="2 2 1"
                              spacing=".2 .2 .2" radius=".01" mass="1" pos="0 0 .008">
                        <contact condim="1"/>
                        <elasticity young="30" poisson=".2" thickness=".02" elastic2d="stretch" damping=".01"/>
                    </flexcomp>
                </worldbody>
            </mujoco>"#
        );
        let mut rust = Model::from_xml(&xml, &assets).unwrap().make_data().unwrap();
        let mut native = Native::from_xml(&xml, &assets).unwrap().make_data().unwrap();
        rust.forward().unwrap();
        native.forward().unwrap();
        assert!(native.ncon() > 0, "{integrator}");
        for velocity in [-0.1, 0.05] {
            rust.qvel_mut()[2] = velocity;
            native.qvel_mut()[2] = velocity;
            rust.forward_skip(ForwardSkip::Position, false).unwrap();
            native.forward_skip(ForwardSkip::Position, false).unwrap();
            for force in [0.3, -0.5] {
                rust.qfrc_applied_mut()[2] = force;
                native.qfrc_applied_mut()[2] = force;
                rust.forward_skip(ForwardSkip::Velocity, false).unwrap();
                native.forward_skip(ForwardSkip::Velocity, false).unwrap();
                close(integrator, rust.qacc(), native.qacc());
                close("flex forward constraint forces", rust.efc_force(), native.efc_force());
            }
        }
        let mut acceleration = vec![0.; native.qvel().len()];
        for (skip, velocity) in [
            (DynamicsSkip::None, -0.1),
            (DynamicsSkip::Position, 0.05),
            (DynamicsSkip::Velocity, 0.05),
        ] {
            rust.qvel_mut()[2] = velocity;
            native.qvel_mut()[2] = velocity;
            acceleration[2] += 0.2;
            let rust_force = rust.inverse_skip(&acceleration, skip, false).unwrap();
            let native_force = native.inverse_skip(&acceleration, skip, false).unwrap();
            close(integrator, &rust_force, &native_force);
            close("flex inverse constraint forces", rust.efc_force(), native.efc_force());
        }
    }
}

#[test]
fn inverse_skip_sensor_stages_and_stored_acceleration() {
    use crate::{DynamicsSkip, SensorStage::*};
    use std::{cell::RefCell, rc::Rc};
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><option><flag energy="enable"/></option><worldbody><body pos="0 0 1"><joint type="slide"/><geom size=".1" mass="2"/></body></worldbody>
    <sensor><user dim="1" needstage="pos"/><user dim="1" needstage="vel"/><user dim="1" needstage="acc"/></sensor></mujoco>"#;
    let mut d = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    d.forward().unwrap();
    let saved = d.qacc().to_vec();
    d.set_control_callback(|_, _| panic!("inverse dynamics called control"));
    let log = Rc::new(RefCell::new(Vec::new()));
    let sensors = log.clone();
    d.set_user_sensor_callback(move |ctx, out| {
        sensors.borrow_mut().push(ctx.stage);
        out[0] = match ctx.stage {
            Position => ctx.qpos[0],
            Velocity => ctx.qvel[0],
            Acceleration => ctx.qacc.unwrap()[0],
        };
    });
    d.set_state(State::Position, &[0.5]).unwrap();
    d.inverse_skip(&[1.], DynamicsSkip::None, false).unwrap();
    assert_eq!(log.take(), [Position, Velocity, Acceleration]);
    d.set_state(State::Velocity, &[-2.]).unwrap();
    d.inverse_skip(&[2.], DynamicsSkip::Position, false)
        .unwrap();
    assert_eq!(log.take(), [Velocity, Acceleration]);
    close("inverse energy", &d.energy(), &[3. * 9.81, 4.]);
    let force = d
        .inverse_skip(&[3.], DynamicsSkip::Velocity, false)
        .unwrap();
    assert_eq!(log.take(), [Acceleration]);
    assert_eq!(d.sensordata(), [0.5, -2., 3.]);
    close("inverse force", &force, &[2. * (9.81 + 3.)]);
    assert_eq!(d.qfrc_inverse(), force);
    d.inverse_skip(&[4.], DynamicsSkip::Velocity, true).unwrap();
    assert!(log.take().is_empty());
    assert_eq!(d.sensordata(), [0.5, -2., 3.]);
    assert_eq!(d.qacc(), saved);
    assert!(d.inverse_skip(&[], DynamicsSkip::None, false).is_err());
    d.set_user_sensor_callback(|ctx, _| {
        if ctx.stage == Acceleration {
            panic!("test")
        }
    });
    assert!(
        d.inverse_skip(&[7.], DynamicsSkip::Velocity, false)
            .is_err()
    );
    assert_eq!(d.qacc(), saved);
}

#[cfg(all(
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
#[test]
fn inverse_skip_contact_and_sensor_results_match_native() {
    use crate::DynamicsSkip::*;
    for integrator in ["Euler", "implicitfast", "discrete"] {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml=XML.replace("Euler",integrator).replace("<joint type=",r#"<site name="imu"/><joint type="#).replace("</mujoco>",r#"<sensor><jointpos joint="z"/><jointvel joint="z"/><accelerometer site="imu"/><force site="imu"/></sensor></mujoco>"#);
        let mut a = Model::from_xml(&xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        let mut b = crate::backends::native::Model::from_xml(&xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        for (stage, v, acc) in [(None, 0., 1.), (Position, 0.2, -1.), (Velocity, 0.2, 0.4)] {
            a.set_state(State::Velocity, &[v]).unwrap();
            b.set_state(State::Velocity, &[v]).unwrap();
            let x = a.inverse_skip(&[acc], stage, false).unwrap();
            let y = b.inverse_skip(&[acc], stage, false).unwrap();
            close(integrator, &x, &y);
            close("inverse contact", a.efc_force(), b.efc_force());
            close("inverse sensors", a.sensordata(), b.sensordata());
        }
    }
}

#[test]
fn inverse_skip_static_body_sensors() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody><site name="imu" pos="1 2 3"/></worldbody><sensor>
        <framepos objtype="site" objname="imu"/><accelerometer site="imu"/></sensor></mujoco>"#;
    let mut d = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    assert!(
        d.inverse_skip(&[], crate::DynamicsSkip::None, false)
            .unwrap()
            .is_empty()
    );
    close(
        "static sensors",
        d.sensordata(),
        &[1., 2., 3., 0., 0., 9.81],
    );
}

#[test]
fn forward_stages_reuse_position_and_match_full_evaluation() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = XML.replace("<actuator>", r#"<tendon><fixed name="t" armature=".03" damping=".1"><joint joint="z" coef="2"/></fixed></tendon><actuator>"#)
        .replace("</mujoco>", r#"<sensor><jointpos joint="z"/><jointvel joint="z"/><actuatorfrc actuator="a"/></sensor></mujoco>"#)
        .replace("<general joint=", r#"<general name="a" joint="#);
    let model = Model::from_xml(&xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.set_control_callback(|_, _| panic!("unexpected control evaluation"));
    for position in [0.05, -0.004, 0.02] {
        let old_speed = data.ten_velocity();
        let old_passive = data.qfrc_passive().to_vec();
        let old_contacts = data.ncon();
        data.set_state(
            State::Position | State::Velocity | State::Activation | State::Control,
            &[position, 0.12, 0.23, 0.45],
        )
        .unwrap();
        let mut full = data.try_clone().unwrap();
        full.forward().unwrap();
        data.fwd_kinematics().unwrap();
        assert_eq!(data.body_poses(), full.body_poses());
        assert_eq!(data.ten_length(), full.ten_length());
        assert_eq!(data.ncon(), old_contacts);
        data.fwd_position().unwrap();
        assert_eq!(data.ten_velocity(), old_speed);
        assert_eq!(data.qfrc_passive(), old_passive);
        assert_eq!(data.ncon(), full.ncon());
        assert_eq!(data.constraint_rows().len(), full.constraint_rows().len());
        close("mass", &data.full_m(), &full.full_m());
        close("length", &data.actuator_length(), &full.actuator_length());
        for velocity in [0.12, -0.21] {
            data.set_state(State::Velocity, &[velocity]).unwrap();
            full.set_state(State::Velocity, &[velocity]).unwrap();
            full.forward().unwrap();
            data.fwd_velocity().unwrap();
            close("speed", &data.ten_velocity(), &full.ten_velocity());
            close(
                "actuator velocity",
                data.actuator_velocity(),
                full.actuator_velocity(),
            );
            close("bias", data.qfrc_bias(), full.qfrc_bias());
            close("passive", data.qfrc_passive(), full.qfrc_passive());
            data.fwd_actuation().unwrap();
            data.fwd_acceleration().unwrap();
            data.fwd_constraint().unwrap();
            close("acceleration", data.qacc(), full.qacc());
            close("forces", data.efc_force(), full.efc_force());
            assert_eq!(data.sensordata(), &[0.; 3]);
            assert_eq!(data.time(), 0.);
        }
    }
}

#[test]
fn staged_actuation_reads_cached_transmission_velocity() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <worldbody><body><joint name="slide" type="slide"/><geom size=".1"/></body></worldbody>
        <actuator><velocity name="servo" joint="slide" kv="2"/></actuator>
        <sensor><actuatorfrc actuator="servo"/></sensor>
    </mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.qvel_mut()[0] = 0.3;
    data.forward().unwrap();
    close("initial actuator force", data.actuator_force(), &[-0.6]);

    data.qvel_mut()[0] = -0.7;
    data.fwd_actuation().unwrap();
    data.evaluate_sensor_stage(crate::SensorStage::Acceleration).unwrap();
    close("force from cached velocity", data.sensordata(), &[-0.6]);
    close("generalized force from cached velocity", data.qfrc_actuator(), &[-0.6]);

    data.fwd_velocity().unwrap();
    data.fwd_actuation().unwrap();
    data.evaluate_sensor_stage(crate::SensorStage::Acceleration).unwrap();
    close("force from refreshed velocity", data.sensordata(), &[1.4]);
}

#[test]
fn staged_subtree_sensors_keep_velocity_cache_until_velocity_pass() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
        <worldbody><body name="root">
            <joint type="slide" axis="1 0 0"/><geom/>
            <body pos="1 0 0">
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><geom/>
            </body>
        </body></worldbody>
        <sensor><subtreeangmom body="root"/><subtreecom body="root"/></sensor>
    </mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.qvel_mut()[2] = 1.;
    data.forward().unwrap();
    close("initial subtree readings", data.sensordata(), &[0., 0., 0.5, 0.5, 0., 0.]);

    data.qpos_mut()[1] = 1.;
    data.fwd_position().unwrap();
    data.evaluate_sensor_stage(crate::SensorStage::Position).unwrap();
    data.evaluate_sensor_stage(crate::SensorStage::Velocity).unwrap();
    close("updated center with cached momentum", data.sensordata(), &[0., 0., 0.5, 1., 0., 0.]);

    data.fwd_velocity().unwrap();
    data.evaluate_sensor_stage(crate::SensorStage::Velocity).unwrap();
    close("refreshed momentum", data.sensordata(), &[0., 0., 1., 1., 0., 0.]);
}

#[test]
fn staged_limit_velocity_sensors_read_cached_constraint_velocity() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <worldbody><body>
            <joint name="slide" type="slide" range="-.1 .1"/>
            <geom size=".1"/>
        </body></worldbody>
        <tendon><fixed name="t" frictionloss=".1" range="-.1 .1"><joint joint="slide" coef="1"/></fixed></tendon>
        <sensor><jointlimitvel joint="slide"/><tendonlimitvel tendon="t"/></sensor>
    </mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.qpos_mut()[0] = 0.2;
    data.qvel_mut()[0] = 0.3;
    data.forward().unwrap();
    close("initial limit velocities", data.sensordata(), &[-0.3, -0.3]);

    data.qvel_mut()[0] = -0.7;
    data.evaluate_sensor_stage(crate::SensorStage::Velocity).unwrap();
    close("cached limit velocities", data.sensordata(), &[-0.3, -0.3]);
    data.fwd_velocity().unwrap();
    data.evaluate_sensor_stage(crate::SensorStage::Velocity).unwrap();
    close("refreshed limit velocities", data.sensordata(), &[0.7, 0.7]);
}

#[test]
fn delayed_energy_sensors_record_valid_cached_values() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <option timestep=".01" gravity="0 0 0"/>
        <worldbody><body><joint type="slide" stiffness="4"/><geom size=".1" mass="2"/></body></worldbody>
        <sensor>
            <e_potential nsample="3" delay=".01"/>
            <e_kinetic nsample="3" delay=".01"/>
        </sensor>
    </mujoco>"#;
    let mut d = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    d.qpos_mut()[0] = 0.5;
    d.qvel_mut()[0] = 1.;
    d.step1().unwrap();
    close("explicit potential energy", &[d.energy_pos()], &[0.5]);
    close("explicit kinetic energy", &[d.energy_vel()], &[1.]);
    d.qpos_mut()[0] = 1.;
    d.qvel_mut()[0] = 2.;
    d.step2().unwrap();
    close("potential history", &d.read_sensor(0, 0.01, None).unwrap(), &[0.5]);
    close("kinetic history", &d.read_sensor(1, 0.01, None).unwrap(), &[1.]);
}

#[test]
fn split_step_preserves_energy_stage_order() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for energy in ["disable", "enable"] {
        let xml = format!(
            r#"<mujoco><option gravity="0 0 0"><flag energy="{energy}"/></option>
                <worldbody><body><joint type="slide"/><geom size=".1" mass="2"/></body></worldbody>
                <sensor><e_kinetic/></sensor></mujoco>"#
        );
        let mut d = Model::from_xml(&xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        d.fwd_position().unwrap();
        d.qvel_mut()[0] = 1.;
        close("explicit kinetic energy", &[d.energy_vel()], &[1.]);
        d.qvel_mut()[0] = 2.;
        d.step1().unwrap();
        close("position sensor before velocity stage", d.sensordata(), &[1.]);
        let stored = if energy == "enable" { 4. } else { 0. };
        close("automatic energy after step1", &d.energy(), &[0., stored]);
        d.qvel_mut()[0] = 3.;
        if energy == "disable" {
            d.evaluate_sensor_stage(crate::SensorStage::Position).unwrap();
            close("kinetic cache invalidated by step1", d.sensordata(), &[9.]);
        }
        let before = d.energy();
        d.step2().unwrap();
        close("step2 retains cached energy", &d.energy(), &before);
    }
}

#[test]
fn staged_energy_sensors_follow_changed_position_and_velocity() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><option><flag energy="enable"/></option>
    <worldbody><body><joint type="slide"/><geom size=".1" mass="2"/></body></worldbody>
    <sensor><e_potential/><e_kinetic/></sensor></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    for (height, speed) in [(0.5, 1.), (0.2, 3.)] {
        data.set_state(State::Position | State::Velocity, &[height, speed])
            .unwrap();
        data.fwd_position().unwrap();
        data.fwd_velocity().unwrap();
        data.evaluate_sensor_stage(crate::SensorStage::Position)
            .unwrap();
        close(
            "energy readings",
            data.sensordata(),
            &[2. * 9.81 * height, speed * speed],
        );
        close("stored energy", &data.energy(), data.sensordata());
    }
}

#[test]
fn control_callback_preserves_sensor_energy_with_automatic_energy_disabled() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <worldbody><body><joint type="slide"/><geom size=".1" mass="2"/></body></worldbody>
        <sensor><e_potential/></sensor>
    </mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.set_control_callback(|context, _| {
        assert!(context.sensordata[0] > 0.);
    });
    for height in [0.5, 0.2] {
        data.set_state(State::Position, &[height]).unwrap();
        data.forward().unwrap();
        close(
            "potential energy reading",
            data.sensordata(),
            &[2. * 9.81 * height],
        );
        close("stored energy", &data.energy(), &[2. * 9.81 * height, 0.]);
    }
}

#[test]
fn inverse_preserves_kinetic_sensor_energy_without_automatic_energy() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <worldbody><body><joint type="slide"/><geom size=".1" mass="2"/></body></worldbody>
        <sensor><e_kinetic/></sensor>
    </mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    for speed in [1., 3.] {
        data.set_state(State::Velocity, &[speed]).unwrap();
        data.inverse_skip(&[0.], crate::DynamicsSkip::None, false)
            .unwrap();
        close("kinetic sensor", data.sensordata(), &[speed * speed]);
        close("stored kinetic energy", &data.energy(), &[0., speed * speed]);
    }
}

#[test]
fn staged_inverse_reuses_rows_and_preserves_requested_acceleration() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for cone in ["pyramidal", "elliptic"] {
        let xml = XML
            .replace("condim=\"1\"", "condim=\"3\"")
            .replace("<option ", &format!("<option cone=\"{cone}\" "))
            .replace(
                "</mujoco>",
                r#"<sensor><jointpos joint="z"/></sensor></mujoco>"#,
            );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut staged = model.make_data().unwrap();
        let mut full = model.make_data().unwrap();
        let previous = staged.inverse_dynamics(&[0.7]).unwrap();
        staged.set_control_callback(|_, _| panic!("unexpected control callback"));
        for position in [-0.01, 0.04] {
            staged.set_state(State::Position, &[position]).unwrap();
            full.set_state(State::Position, &[position]).unwrap();
            staged.inv_position().unwrap();
            assert_eq!(staged.ncon(), usize::from(position < 0.));
            for speed in [-0.3, 0.5] {
                staged.set_state(State::Velocity, &[speed]).unwrap();
                full.set_state(State::Velocity, &[speed]).unwrap();
                staged.inv_velocity().unwrap();
                for acc in [-1.5, 3.5, 500.] {
                    full.inverse_dynamics(&[acc]).unwrap();
                    staged.qacc_mut()[0] = acc;
                    staged.inv_constraint().unwrap();
                    assert_eq!(staged.qacc(), &[acc]);
                    assert_eq!(staged.qfrc_inverse(), previous);
                    assert_eq!(staged.time(), 0.);
                    assert_eq!(staged.sensordata(), &[0.]);
                    close("inverse mass", &staged.full_m(), &full.full_m());
                    close(
                        "inverse passive",
                        staged.qfrc_passive(),
                        full.qfrc_passive(),
                    );
                    close("inverse bias", staged.qfrc_bias(), full.qfrc_bias());
                    close("inverse rows", staged.efc_force(), full.efc_force());
                    close(
                        "inverse generalized constraint",
                        &staged.qfrc_constraint(),
                        &full.qfrc_constraint(),
                    );
                    if position > 0. {
                        assert_eq!(staged.qfrc_constraint(), [0.]);
                    }
                }
            }
        }
    }
}
