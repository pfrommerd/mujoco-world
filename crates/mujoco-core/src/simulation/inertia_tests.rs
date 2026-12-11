use crate::{Assets, Model};

pub(super) const ARM: &str = r#"<mujoco>
  <option integrator="Euler" gravity="0 0 0"/>
  <worldbody>
    <body>
      <joint type="hinge" axis="0 1 0" armature=".05"/>
      <geom type="box" pos=".3 0 0" size=".3 .03 .04" mass="1"/>
      <body pos=".6 0 0">
        <joint type="ball" armature=".02"/>
        <geom type="box" pos=".2 .1 0" size=".2 .03 .05" mass="1.3"/>
      </body>
    </body>
    <body pos="2 0 0">
      <joint type="slide"/><geom size=".1" mass="2"/>
    </body>
  </worldbody>
</mujoco>"#;
const RHS: [f64; 10] = [0.3, -0.6, 0.5, 1.2, 0.4, -0.1, 0.7, 0.2, -1., 0.8];

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (x, y)) in actual.iter().zip(expected).enumerate() {
        assert!((x - y).abs() < 1e-10, "entry {i}: {x} vs {y}")
    }
}

#[test]
fn rne_uses_velocities_from_the_last_velocity_stage() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco><option gravity="0 0 0"/>
            <worldbody><body><freejoint/>
                <geom type="box" size=".1 .2 .3" mass="1"/>
            </body></worldbody>
        </mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    data.qvel_mut()[3..].copy_from_slice(&[1., 2., 3.]);
    close(&data.rne(false), &[0.; 6]);
    data.fwd_velocity().unwrap();
    close(&data.rne(false), &[0., 0., 0., -0.1, 0.08, -0.02]);
    data.qpos_mut()[3..].copy_from_slice(&[0.8, 0., 0.6, 0.]);
    data.kinematics();
    close(&data.rne(false), &[0., 0., 0., -0.06, -0.1248, 0.052]);
    data.fwd_velocity().unwrap();
    close(&data.rne(false), &[0., 0., 0., -0.1, 0.08, -0.02]);
}

#[test]
fn elastic_flex_contact_startup_solves_independent_flex_block() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco><option integrator="discrete" gravity="0 0 0" timestep=".002"/>
            <worldbody>
                <geom type="plane" size="1 1 .1"/>
                <body pos="0 0 2"><joint type="slide" damping="2"/><geom size=".1" mass="1"/></body>
                <flexcomp name="cloth" type="grid" dim="2" count="2 2 1" mass="1"
                          spacing=".1 .1 .1" pos="0 0 .02" radius=".04">
                    <elasticity young="1000" poisson=".3" thickness=".02" elastic2d="stretch"/>
                    <contact passive="true"/>
                </flexcomp>
            </worldbody>
        </mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    data.qfrc_applied_mut().fill(1.);
    data.fwd_position().unwrap();
    data.fwd_acceleration().unwrap();
    close(&data.qacc_smooth()[..1], &[0.]);
    let normal = 1. / (0.25 + 0.002f64.powi(2) * 5e7 * 0.25);
    for velocity in data.qacc_smooth()[1..].chunks_exact(3) {
        close(velocity, &[4., 4., normal]);
    }
    data.forward().unwrap();
    close(&data.qacc_smooth()[..1], &[1. / 1.004]);
}

#[test]
fn elastic_flex_startup_solves_away_from_contact_after_velocity_stage() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco><option integrator="discrete" gravity="0 0 0" timestep=".002"/>
            <worldbody>
                <geom type="plane" size="1 1 .1"/>
                <body pos="0 0 2"><joint type="slide" damping="2"/><geom size=".1" mass="1"/></body>
                <flexcomp name="cloth" type="grid" dim="2" count="2 2 1" mass="1"
                          spacing=".1 .1 .1" pos="0 0 .2" radius=".04">
                    <elasticity young="1000" poisson=".3" thickness=".02" elastic2d="stretch"/>
                    <contact passive="true"/>
                </flexcomp>
            </worldbody>
        </mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    data.qfrc_applied_mut().fill(1.);
    data.fwd_position().unwrap();
    data.fwd_velocity().unwrap();
    data.fwd_acceleration().unwrap();
    close(&data.qacc_smooth()[..1], &[0.]);
    close(&data.qacc_smooth()[1..], &[4.; 12]);
}

#[test]
fn discrete_passive_flex_startup_uses_prepared_contact_metric() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco><option integrator="discrete" gravity="0 0 0" timestep=".002"/>
            <worldbody>
                <geom type="plane" size="1 1 .1"/>
                <flexcomp name="cloth" type="grid" dim="2" count="2 2 1"
                          spacing=".1 .1 .1" pos="0 0 .02" radius=".04" mass="1">
                    <contact passive="true"/>
                </flexcomp>
            </worldbody>
        </mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    data.qfrc_applied_mut()[2] = 1.;
    data.qvel_mut()[2] = 0.5;
    data.fwd_position().unwrap();
    data.fwd_acceleration().unwrap();
    // Rust prepares the passive flex metric even for a standalone acceleration
    // call. Native requires the velocity stage to fill its passive-force cache.
    #[cfg(feature = "rust-engine")]
    {
        let expected = 1. / (0.25 + 0.002f64.powi(2) * 5e7 * 0.25);
        close(&data.qacc_smooth()[2..3], &[expected]);
    }
    data.fwd_velocity().unwrap();
    data.fwd_acceleration().unwrap();
    let mut full = model.make_data().unwrap();
    full.qfrc_applied_mut()[2] = 1.;
    full.qvel_mut()[2] = 0.5;
    full.forward().unwrap();
    close(data.qacc_smooth(), full.qacc_smooth());
}

#[test]
fn discrete_metric_reservation_tracks_tendons_and_actuator_types() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for (extra, expected) in [
        (r#"<actuator><motor joint="slide"/></actuator>"#, 1.),
        (r#"<actuator><position joint="slide" kp="10"/></actuator>"#, 0.),
        (r#"<tendon><fixed stiffness="10"><joint joint="slide" coef="1"/></fixed></tendon>"#, 0.),
    ] {
        let xml = format!(r#"<mujoco>
            <option integrator="discrete" gravity="0 0 0"/>
            <worldbody><body><joint name="slide" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
            {extra}
        </mujoco>"#);
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.qpos_mut()[0] = 1.;
        data.qvel_mut()[0] = 2.;
        data.qfrc_applied_mut()[0] = 1.;
        data.fwd_position().unwrap();
        data.fwd_acceleration().unwrap();
        close(data.qacc_smooth(), &[expected]);
        data.fwd_velocity().unwrap();
        data.fwd_acceleration().unwrap();
        close(data.qacc_smooth(), &[expected]);
        data.reset();
        data.qpos_mut()[0] = 1.;
        data.qvel_mut()[0] = 2.;
        data.qfrc_applied_mut()[0] = 1.;
        data.step1().unwrap();
        data.fwd_acceleration().unwrap();
        close(data.qacc_smooth(), &[expected]);
        data.step2().unwrap();
        assert_eq!(data.time(), model.timestep());
    }
}

#[test]
fn discrete_position_and_velocity_leave_first_backbone_unfactored() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco><option integrator="discrete" gravity="0 0 0" timestep=".01"/>
            <worldbody><body>
                <joint type="slide" stiffness="10" damping="10"/><geom size=".1" mass="1"/>
            </body></worldbody>
        </mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    data.qpos_mut()[0] = 1.;
    data.qvel_mut()[0] = 2.;
    data.qfrc_applied_mut()[0] = 1.;
    data.fwd_position().unwrap();
    data.fwd_acceleration().unwrap();
    close(data.qfrc_smooth(), &[1.]);
    close(data.qacc_smooth(), &[0.]);
    data.fwd_velocity().unwrap();
    data.fwd_acceleration().unwrap();
    close(data.qfrc_smooth(), &[-29.]);
    close(data.qacc_smooth(), &[0.]);
    data.forward().unwrap();
    close(data.qacc_smooth(), &[-29.2 / 1.101]);
    data.fwd_acceleration().unwrap();
    close(data.qacc_smooth(), &[-29.2 / 1.101]);
}

#[test]
fn discrete_acceleration_reuses_prepared_effective_metric() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco><option integrator="discrete" gravity="0 0 0" timestep=".01"/>
            <worldbody><body>
                <joint type="slide" stiffness="10"/><geom size=".1" mass="1"/>
            </body></worldbody>
        </mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    data.qpos_mut()[0] = 1.;
    data.qvel_mut()[0] = 2.;
    data.forward().unwrap();
    let prepared = data.qacc_smooth()[0];
    data.qpos_mut()[0] = 2.;
    data.qvel_mut()[0] = 3.;
    data.qfrc_applied_mut()[0] = 1.;
    data.fwd_acceleration().unwrap();
    close(data.qfrc_smooth(), &[-9.]);
    close(data.qacc_smooth(), &[prepared + 1. / 1.001]);
    data.fwd_velocity().unwrap();
    data.fwd_acceleration().unwrap();
    close(data.qfrc_smooth(), &[-19.]);
    close(data.qacc_smooth(), &[-19.3 / 1.001]);
}

#[test]
fn discrete_acceleration_uses_physical_factor_before_position_stage() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco><option integrator="discrete" gravity="0 0 0" timestep=".01"/>
            <worldbody><body>
                <joint type="slide" damping="10"/><geom size=".1" mass="1"/>
            </body></worldbody>
        </mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    for _ in 0..2 {
        data.qvel_mut()[0] = 2.;
        data.qfrc_applied_mut()[0] = 1.;
        data.make_m().unwrap();
        data.factor_m().unwrap();
        data.fwd_acceleration().unwrap();
        close(data.qfrc_smooth(), &[1.]);
        close(data.qacc_smooth(), &[1.]);
        data.fwd_constraint().unwrap();
        close(data.qacc(), &[1.]);
        data.reset();
    }
}

#[test]
fn mass_products_use_the_last_explicit_factor() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(ARM, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    let rhs = &RHS[..5];
    data.make_m().unwrap();
    close(&data.solve_m(rhs).unwrap(), &[0.; 5]);
    close(&data.mul_m2(rhs).unwrap(), &[0.; 5]);
    close(&data.solve_m2(rhs, None).unwrap(), &[0.; 5]);
    close(&data.solve_m2(rhs, Some(&[2.; 5])).unwrap(), &rhs.iter().map(|x| 2. * x).collect::<Vec<_>>());
    data.factor_m().unwrap();
    let solved = data.solve_m(rhs).unwrap();
    let product = data.mul_m2(rhs).unwrap();
    let mass = data.full_m();
    data.qpos_mut()[1..5].copy_from_slice(&[0.8, 0., 0.6, 0.]);
    data.kinematics();
    data.make_m().unwrap();
    assert!((mass[0] - data.full_m()[0]).abs() > 0.01);
    close(&data.solve_m(rhs).unwrap(), &solved);
    close(&data.mul_m2(rhs).unwrap(), &product);
    data.qfrc_applied_mut().copy_from_slice(rhs);
    data.fwd_acceleration().unwrap();
    close(data.qacc_smooth(), &solved);
    data.factor_m().unwrap();
    let updated = data.solve_m(rhs).unwrap();
    close(&data.mul_m(&updated).unwrap(), rhs);
    assert!((updated[0] - solved[0]).abs() > 0.01);
}

#[test]
fn acceleration_and_constraint_stages_after_reset() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco><worldbody><body>
            <joint type="slide"/><geom size=".1" mass="1"/>
        </body></worldbody></mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    for _ in 0..2 {
        data.qfrc_applied_mut()[0] = 2.;
        data.fwd_acceleration().unwrap();
        close(data.qfrc_smooth(), &[2.]);
        close(data.qacc_smooth(), &[0.]);
        data.fwd_constraint().unwrap();
        close(data.qacc(), &[0.]);
        close(&data.qfrc_constraint(), &[0.]);
        assert_eq!(data.warning(crate::WarningKind::Inertia).count, 0);
        data.fwd_position().unwrap();
        data.fwd_acceleration().unwrap();
        close(data.qacc_smooth(), &[2.]);
        data.fwd_constraint().unwrap();
        close(data.qacc(), &[2.]);
        data.reset();
    }
}

#[test]
fn skipping_position_preserves_the_prepared_mass() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(ARM, &Assets::new()).unwrap();
    for inverse in [false, true] {
        let mut data = model.make_data().unwrap();
        data.fwd_position().unwrap();
        let prepared = data.full_m();
        data.qpos_mut()[1..5].copy_from_slice(&[0.8, 0., 0.6, 0.]);
        data.kinematics();
        data.qvel_mut()[0] = 0.75;
        if inverse {
            data.inverse_skip(&[0.; 5], crate::DynamicsSkip::Position, true)
                .unwrap();
        } else {
            data.forward_skip(crate::ForwardSkip::Position, true).unwrap();
        }
        close(&data.full_m(), &prepared);
        close(&[data.energy_vel()], &[0.5 * 0.75f64.powi(2) * prepared[0]]);
        data.fwd_position().unwrap();
        assert!((data.full_m()[0] - prepared[0]).abs() > 0.01);
    }
}

#[test]
fn velocity_stage_leaves_mass_to_position_stage() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco>
            <worldbody><body>
                <joint name="slide" type="slide"/><geom size=".1" mass="1"/>
            </body></worldbody>
            <tendon><fixed armature=".5"><joint joint="slide" coef="2"/></fixed></tendon>
        </mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    data.qvel_mut()[0] = 2.;
    data.fwd_velocity().unwrap();
    close(&data.full_m(), &[0.]);
    close(&[data.energy_vel()], &[0.]);
    data.fwd_position().unwrap();
    data.fwd_velocity().unwrap();
    close(&data.full_m(), &[3.]);
    close(&[data.energy_vel()], &[6.]);
}

#[test]
fn reset_keeps_reference_dynamics_out_of_runtime_outputs() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco>
            <worldbody><body gravcomp=".5">
                <joint name="slide" type="slide" ref=".25" springref="0" stiffness="4"/>
                <geom size=".1" mass="1"/>
            </body></worldbody>
            <tendon><fixed><joint joint="slide" coef="1"/></fixed></tendon>
        </mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    for _ in 0..2 {
        close(&data.full_m(), &[0.]);
        close(data.qfrc_bias(), &[0.]);
        close(data.qfrc_passive(), &[0.]);
        close(data.qfrc_spring(), &[0.]);
        close(data.qfrc_gravcomp(), &[0.]);
        data.fwd_position().unwrap();
        close(&data.full_m(), &[1.]);
        close(data.qfrc_bias(), &[0.]);
        close(data.qfrc_passive(), &[0.]);
        data.fwd_velocity().unwrap();
        close(data.qfrc_bias(), &[9.81]);
        close(data.qfrc_spring(), &[-1.]);
        close(data.qfrc_gravcomp(), &[4.905]);
        close(data.qfrc_passive(), &[3.905]);
        data.reset();
    }
}

#[test]
fn mass_products_and_batched_solves_are_consistent() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut data = Model::from_xml(ARM, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    data.qpos_mut()[0] = 0.4;
    data.forward().unwrap();
    let dense = data.full_m();
    assert_eq!(dense.len(), 25);
    assert!(dense[2].abs() > 0.01);
    let solution = data.solve_m(&RHS).unwrap();
    let half = data.solve_m2(&RHS, None).unwrap();
    for ((x, b), y) in solution
        .chunks_exact(5)
        .zip(RHS.chunks_exact(5))
        .zip(half.chunks_exact(5))
    {
        close(&data.mul_m(x).unwrap(), b);
        close(&data.mul_m2(x).unwrap(), y);
        let product = dense
            .chunks_exact(5)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect::<Vec<f64>>();
        close(&product, b);
    }
    assert!(data.solve_m(&RHS[..7]).is_err());
    assert!(data.mul_m(&RHS).is_err());
    assert!(data.solve_m2(&RHS, Some(&[1.; 4])).is_err());
    let mut empty = Model::from_xml("<mujoco/>", &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    empty.forward().unwrap();
    assert!(empty.full_m().is_empty());
    assert!(empty.solve_m(&[]).unwrap().is_empty());
    assert!(empty.mul_m2(&[]).unwrap().is_empty());
}

#[cfg(all(
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
#[test]
fn articulated_mass_operations_match_native() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for method in ["Euler", "implicitfast", "discrete"] {
        let xml = ARM.replace("Euler", method);
        let rust = Model::from_xml(&xml, &Assets::new()).unwrap();
        let native = crate::backends::native::Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut a = rust.make_data().unwrap();
        let mut b = native.make_data().unwrap();
        rust.integrate_pos(a.qpos_mut(), &RHS[..5], 0.34).unwrap();
        b.qpos_mut().copy_from_slice(a.qpos());
        a.forward().unwrap();
        b.forward().unwrap();
        close(&a.full_m(), &b.full_m());
        close(&a.mul_m(&RHS[..5]).unwrap(), &b.mul_m(&RHS[..5]).unwrap());
        close(&a.mul_m2(&RHS[..5]).unwrap(), &b.mul_m2(&RHS[..5]).unwrap());
        close(&a.solve_m(&RHS).unwrap(), &b.solve_m(&RHS).unwrap());
        for scale in [None, Some(&RHS[..5])] {
            close(
                &a.solve_m2(&RHS, scale).unwrap(),
                &b.solve_m2(&RHS, scale).unwrap(),
            );
        }
    }
}
