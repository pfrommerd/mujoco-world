use crate::{Assets, Model, ObjectType::*};

const ROTOR: &str = r#"<mujoco>
<worldbody><body><joint axis="0 0 1"/>
<inertial pos=".3 .1 0" quat=".70710678 0 0 .70710678" mass="2" diaginertia=".1 .2 .2"/>
<geom type="box" size=".1 .2 .3" pos=".2 .4 0" euler="15 25 5"/>
<site pos="1 0 0" euler="0 0 90"/>
<camera pos="0 1 1" euler="30 20 10"/>
</body></worldbody></mujoco>"#;

fn close(a: [f64; 6], b: [f64; 6]) {
    for (x, y) in a.into_iter().zip(b) {
        assert!((x - y).abs() < 1e-8, "{a:?} vs {b:?}");
    }
}

#[test]
fn acceleration_sensors_reuse_post_constraint_results_until_refreshed() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut d = Model::from_xml(
        r#"<mujoco><option gravity="0 0 0"/><worldbody><body>
            <joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/><site name="tip"/>
        </body></worldbody><sensor>
            <accelerometer site="tip"/><force site="tip"/>
        </sensor></mujoco>"#,
        &Assets::new(),
    )
    .unwrap()
    .make_data()
    .unwrap();
    d.forward().unwrap();
    d.qacc_mut()[0] = 2.;
    assert!(d.object_acceleration(Site, 1, false).is_none());
    assert!(d.object_acceleration(Joint, 0, false).is_none());
    d.evaluate_sensor_stage(crate::SensorStage::Acceleration).unwrap();
    close(d.sensordata().try_into().unwrap(), [0.; 6]);
    close(d.object_acceleration(Site, 0, false).unwrap(), [0., 0., 0., 2., 0., 0.]);
    d.evaluate_sensor_stage(crate::SensorStage::Acceleration).unwrap();
    close(d.sensordata().try_into().unwrap(), [2., 0., 0., 2., 0., 0.]);
    d.forward().unwrap();
    close(d.sensordata().try_into().unwrap(), [0.; 6]);
}

#[test]
fn wrench_queries_use_cached_spatial_velocity_after_kinematics() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut d = Model::from_xml(
        r#"<mujoco><option gravity="0 0 0"/><worldbody><body>
            <freejoint/><geom size=".1" pos="1 0 0" mass="1"/><site name="tip"/>
        </body></worldbody><sensor><force site="tip"/><torque site="tip"/></sensor></mujoco>"#,
        &Assets::new(),
    )
    .unwrap()
    .make_data()
    .unwrap();
    d.qvel_mut()[5] = 2.;
    d.forward().unwrap();
    d.qacc_mut().fill(0.);
    let half = std::f64::consts::FRAC_1_SQRT_2;
    d.qpos_mut()[3..].copy_from_slice(&[half, 0., 0., half]);
    d.kinematics();
    close(d.rne_post_constraint()[1].internal, [0., 0., 0., -4., 0., 0.]);
    d.evaluate_sensor_stage(crate::SensorStage::Acceleration).unwrap();
    close(d.sensordata().try_into().unwrap(), [0., 4., 0., 0., 0., 4.]);
    d.fwd_velocity().unwrap();
    d.rne_post_constraint();
    d.evaluate_sensor_stage(crate::SensorStage::Acceleration).unwrap();
    close(d.sensordata().try_into().unwrap(), [-4., 0., 0., 0., 0., 0.]);
}

#[test]
fn object_acceleration_translates_cached_motion_with_gravity_disabled() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut d = Model::from_xml(
        r#"<mujoco><option><flag gravity="disable"/></option><worldbody><body>
            <freejoint/><geom size=".1" pos="1 0 0" mass="1"/><site name="tip"/>
        </body></worldbody><sensor><accelerometer site="tip"/></sensor></mujoco>"#,
        &Assets::new(),
    )
    .unwrap()
    .make_data()
    .unwrap();
    d.qvel_mut()[5] = 2.;
    d.forward().unwrap();
    d.qacc_mut().fill(0.);
    close(d.object_acceleration(Site, 0, false).unwrap(), [0.; 6]);
    let half = std::f64::consts::FRAC_1_SQRT_2;
    d.qpos_mut()[3..].copy_from_slice(&[half, 0., 0., half]);
    d.kinematics();
    close(d.object_acceleration(Site, 0, false).unwrap(), [0., 0., 0., -4., 4., 0.]);
    d.evaluate_sensor_stage(crate::SensorStage::Acceleration).unwrap();
    close([d.sensordata()[0], d.sensordata()[1], d.sensordata()[2], 0., 0., 0.],
          [4., 4., 0., 0., 0., 0.]);
    d.fwd_velocity().unwrap();
    close(d.object_acceleration(Site, 0, false).unwrap(), [0.; 6]);
}

#[test]
fn frame_velocity_sensors_use_cached_motion_in_refreshed_frames() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut d = Model::from_xml(
        r#"<mujoco><option gravity="0 0 0"/><worldbody>
            <body><freejoint/><geom size=".1" pos="1 0 0" mass="1" contype="0"/><site name="tip"/></body>
            <body><freejoint/><geom size=".1" mass="1" contype="0"/><site name="reference"/></body>
        </worldbody><sensor>
            <framelinvel objtype="site" objname="tip" reftype="site" refname="reference"/>
            <frameangvel objtype="site" objname="tip" reftype="site" refname="reference"/>
            <velocimeter site="tip"/>
        </sensor></mujoco>"#,
        &Assets::new(),
    )
    .unwrap()
    .make_data()
    .unwrap();
    d.qvel_mut()[5] = 2.;
    d.qvel_mut()[6] = 1.;
    d.qvel_mut()[11] = 0.5;
    d.forward().unwrap();
    let half = std::f64::consts::FRAC_1_SQRT_2;
    d.qpos_mut()[3..7].copy_from_slice(&[half, 0., 0., half]);
    d.kinematics();
    d.evaluate_sensor_stage(crate::SensorStage::Velocity).unwrap();
    close(d.sensordata()[..6].try_into().unwrap(), [1., 2., 0., 0., 0., 1.5]);
    close([d.sensordata()[6], d.sensordata()[7], d.sensordata()[8], 0., 0., 0.],
          [2., -2., 0., 0., 0., 0.]);
}

#[test]
fn object_velocity_translates_cached_spatial_motion_to_current_frame() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut d = Model::from_xml(
        r#"<mujoco><option gravity="0 0 0"/><worldbody><body>
            <freejoint/><geom size=".1" pos="1 0 0" mass="1"/><site/>
        </body></worldbody></mujoco>"#,
        &Assets::new(),
    )
    .unwrap()
    .make_data()
    .unwrap();
    d.qvel_mut()[5] = 2.;
    d.forward().unwrap();
    close(d.object_velocity(Site, 0, false).unwrap(), [0., 0., 2., 0., 0., 0.]);
    let half = std::f64::consts::FRAC_1_SQRT_2;
    d.qpos_mut()[3..].copy_from_slice(&[half, 0., 0., half]);
    d.kinematics();
    close(d.object_velocity(Site, 0, false).unwrap(), [0., 0., 2., 2., 2., 0.]);
    close(d.object_velocity(Site, 0, true).unwrap(), [0., 0., 2., 2., -2., 0.]);
    d.fwd_velocity().unwrap();
    close(d.object_velocity(Site, 0, false).unwrap(), [0., 0., 2., 0., 0., 0.]);
}

#[test]
fn rotating_site_and_static_world() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut d = Model::from_xml(ROTOR, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    d.qvel_mut()[0] = 2.;
    d.forward().unwrap();
    close(
        d.object_velocity(Site, 0, false).unwrap(),
        [0., 0., 2., 0., 2., 0.],
    );
    close(
        d.object_velocity(Site, 0, true).unwrap(),
        [0., 0., 2., 2., 0., 0.],
    );
    close(
        d.object_acceleration(Site, 0, false).unwrap(),
        [0., 0., 0., -4., 0., 9.81],
    );
    close(
        d.object_acceleration(Site, 0, true).unwrap(),
        [0., 0., 0., 0., 4., 9.81],
    );
    close(d.object_velocity(Body, 0, false).unwrap(), [0.; 6]);
    close(
        d.object_acceleration(Body, 0, false).unwrap(),
        [0., 0., 0., 0., 0., 9.81],
    );
    assert!(d.object_velocity(Joint, 0, true).is_none());
    assert!(d.object_acceleration(Geom, usize::MAX, false).is_none());
}

#[cfg(all(
    feature = "native-bindings",
    feature = "rust-engine",
    not(target_arch = "wasm32")
))]
#[test]
fn moving_frames_match_native_without_sensors() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = ROTOR.replace("0 0 1\"/>", "0 1 1\" damping=\".3\"/>");
    let mut a = Model::from_xml(&xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    let mut b = crate::backends::native::Model::from_xml(&xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    a.qpos_mut()[0] = 0.45;
    b.qpos_mut()[0] = 0.45;
    a.qvel_mut()[0] = 1.7;
    b.qvel_mut()[0] = 1.7;
    a.forward().unwrap();
    b.forward().unwrap();
    for (kind, id) in [(Body, 1), (XBody, 1), (Geom, 0), (Site, 0), (Camera, 0)] {
        for local in [false, true] {
            close(
                a.object_velocity(kind, id, local).unwrap(),
                b.object_velocity(kind, id, local).unwrap(),
            );
            close(
                a.object_acceleration(kind, id, local).unwrap(),
                b.object_acceleration(kind, id, local).unwrap(),
            );
        }
    }
}

#[cfg(all(
    feature = "native-bindings",
    feature = "rust-engine",
    not(target_arch = "wasm32")
))]
#[test]
fn branching_subtree_motion_matches_native() {
    let xml = super::inertia_tests::ARM;
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut a = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    let mut b = crate::backends::native::Model::from_xml(xml, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    let v = [0.2, -0.3, 0.5, 0.6, -0.7];
    a.qvel_mut().copy_from_slice(&v);
    b.qvel_mut().copy_from_slice(&v);
    a.forward().unwrap();
    b.forward().unwrap();
    let actual = a.subtree_vel();
    let expected = b.subtree_vel();
    assert_eq!(actual.len(), 4);
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        for (u, v) in [
            (a.center_of_mass, b.center_of_mass),
            (a.linear_velocity, b.linear_velocity),
            (a.angular_momentum, b.angular_momentum),
        ] {
            for (x, y) in u.into_iter().zip(v) {
                assert!((x - y).abs() < 1e-9, "{a:?} vs {b:?}");
            }
        }
    }
}
