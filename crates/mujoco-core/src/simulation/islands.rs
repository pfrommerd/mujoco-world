/// Compiled sleep policy of a kinematic tree.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum SleepPolicy {
    Auto = 0,
    AutoNever = 1,
    AutoAllowed = 2,
    Never = 3,
    Allowed = 4,
    Init = 5,
}

impl SleepPolicy {
    pub(crate) fn from_code(value: i32) -> Result<Self, String> {
        match value {
            0 => Ok(Self::Auto),
            1 => Ok(Self::AutoNever),
            2 => Ok(Self::AutoAllowed),
            3 => Ok(Self::Never),
            4 => Ok(Self::Allowed),
            5 => Ok(Self::Init),
            _ => Err(format!("Invalid MJB sleep policy {value}")),
        }
    }
}

/// Model indices belonging to one articulated tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KinematicTree {
    pub bodies: std::ops::Range<usize>,
    pub dofs: std::ops::Range<usize>,
    pub sleep_policy: SleepPolicy,
}

/// Global indices in a connected component of the constraint system.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConstraintIsland {
    pub trees: Vec<usize>,
    pub dofs: Vec<usize>,
    /// Indices into Data::constraint_rows().
    pub rows: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum SleepState {
    Static = -1,
    Asleep = 0,
    Awake = 1,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SleepStatus {
    pub tree_awake: Vec<bool>,
    pub body_states: Vec<SleepState>,
    pub awake_dofs: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Model, SleepState::*, State};

    #[test]
    fn inverse_position_assembles_rows_without_publishing_islands() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <worldbody><body><joint name="a"/><geom size=".1"/></body></worldbody>
            <equality><joint joint1="a"/></equality>
        </mujoco>"#;
        let assets = Assets::new();
        macro_rules! check {
            ($model:expr) => {{
                let model = $model;
                let mut data = model.make_data().unwrap();
                assert!(data.islands().is_empty());
                data.forward().unwrap();
                assert_eq!(data.islands()[0].dofs, [0]);
                data.inverse_dynamics(&[0.]).unwrap();
                assert_eq!(data.nefc(), 1);
                assert!(data.islands().is_empty());
                data.make_constraint().unwrap();
                assert_eq!(data.islands()[0].rows, [0]);
                data.inv_position().unwrap();
                assert_eq!(data.nefc(), 1);
                assert!(data.islands().is_empty());
            }};
        }
        check!(Model::from_xml(xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    #[cfg(feature = "rust-engine")]
    fn discrete_sleep_requires_islands() {
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <option integrator="discrete"><flag sleep="enable" island="disable"/></option>
            <worldbody><body><freejoint/><geom size=".1"/></body></worldbody>
        </mujoco>"#;
        let error = Model::from_xml(xml, &assets).err().unwrap();
        assert!(error.contains("requires islands"), "{error}");
        for valid in [
            xml.replace("discrete", "Euler"),
            xml.replace(r#"island="disable""#, r#"island="enable""#),
        ] {
            let mut data = Model::from_xml(&valid, &assets).unwrap().make_data().unwrap();
            data.forward().unwrap();
        }
        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
            let bytes = native.to_hermetic_mjb().unwrap();
            let error = Model::from_bytes("sleep.mjb", &bytes, &assets).err().unwrap();
            assert!(error.contains("requires islands"), "{error}");
        }
    }

    #[test]
    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    fn staged_dynamics_reuses_preparation_after_sleeping_tree_wakes() {
        use crate::{DynamicsSkip, ForwardSkip, backends::native::Model as Native};

        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable"/></option>
            <default><joint type="slide" damping=".2"/><geom size=".1" mass="1"/></default>
            <worldbody>
                <body sleep="init"><joint/><geom/></body>
                <body sleep="init" pos="1 0 0"><joint/><geom/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let mut rust = Model::from_xml(xml, &assets).unwrap().make_data().unwrap();
        let mut native = Native::from_xml(xml, &assets).unwrap().make_data().unwrap();
        for awake in [false, true] {
            if awake {
                rust.qpos_mut()[0] = 0.1;
                native.qpos_mut()[0] = 0.1;
            }
            rust.forward().unwrap();
            native.forward().unwrap();
            assert_eq!(rust.sleep_status().tree_awake, [awake, false]);
            assert_eq!(rust.sleep_status(), native.sleep_status());
            for force in [0.2, -0.1] {
                if awake {
                    rust.qfrc_applied_mut()[0] = force;
                    native.qfrc_applied_mut()[0] = force;
                }
                rust.forward_skip(ForwardSkip::Velocity, true).unwrap();
                native.forward_skip(ForwardSkip::Velocity, true).unwrap();
                assert_eq!(rust.qacc(), native.qacc());
                assert_eq!(rust.sleep_status(), native.sleep_status());
            }
            rust.inv_position().unwrap();
            native.inv_position().unwrap();
            let velocity = if awake { 0.25 } else { 0. };
            rust.qvel_mut()[0] = velocity;
            native.qvel_mut()[0] = velocity;
            for (skip, acceleration) in [
                (DynamicsSkip::Position, [0., 0.]),
                (DynamicsSkip::Velocity, [if awake { 0.3 } else { 0. }, 0.]),
            ] {
                let actual = rust.inverse_skip(&acceleration, skip, true).unwrap();
                let expected = native.inverse_skip(&acceleration, skip, true).unwrap();
                assert_eq!(actual, expected);
                assert_eq!(rust.sleep_status(), native.sleep_status());
            }
        }
    }

    #[test]
    fn sleeping_tree_compares_evaluated_pose_after_quaternion_edits() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable"/></option>
            <worldbody><body sleep="init"><freejoint/><geom size=".1"/></body></worldbody>
        </mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let evaluations: [fn(&mut crate::Data); 4] = [
            crate::Data::kinematics,
            |data| data.forward().unwrap(),
            |data| data.inv_position().unwrap(),
            |data| {
                data.inverse_dynamics(&[0.; 6]).unwrap();
            },
        ];
        for evaluate in evaluations {
            let mut data = model.make_data().unwrap();
            assert_eq!(data.sleep_status().tree_awake, [false]);
            data.qpos_mut()[3] = 2.;
            evaluate(&mut data);
            assert_eq!(data.sleep_status().tree_awake, [false]);
            data.qpos_mut()[3] = -1.;
            evaluate(&mut data);
            assert_eq!(data.sleep_status().tree_awake, [true]);
        }
    }

    #[test]
    fn kinematics_and_inverse_position_wake_a_perturbed_sleeping_tree() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 0"><flag sleep="enable"/></option>
            <default><joint type="slide"/><geom size=".1" contype="0" conaffinity="0"/></default>
            <worldbody>
                <body sleep="init"><joint/><geom/></body>
                <body sleep="init" pos="1 0 0"><joint/><geom/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        macro_rules! check {
            ($model:expr) => {{
                let model = $model;
                for (state, value) in [
                    (State::Position, 0.1),
                    (State::Velocity, 0.1),
                    (State::AppliedForce, 0.1),
                    // MuJoCo's sleep gate tests the bytes of velocities and applied forces.
                    (State::Velocity, -0.0),
                    (State::AppliedForce, -0.0),
                ] {
                    for inverse in [false, true] {
                        let mut data = model.make_data().unwrap();
                        data.kinematics();
                        assert_eq!(data.sleep_status().tree_awake, [false, false]);
                        data.set_state(state, &[value, 0.]).unwrap();
                        if inverse {
                            data.inv_position().unwrap();
                        } else {
                            data.kinematics();
                        }
                        assert_eq!(data.sleep_status().tree_awake, [true, false], "{state:?}");
                        assert_eq!(data.time(), 0.);
                    }
                }
            }};
        }
        let source = Model::from_xml(xml, &assets).unwrap();
        let bytes = source.to_hermetic_mjb().unwrap();
        check!(source);
        check!(Model::from_bytes("sleep.mjb", &bytes, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    fn sparse_tendon_constraints_keep_all_zero_rows() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (jacobian, count) in [("dense", 0), ("sparse", 2)] {
            let xml = format!(
                r#"<mujoco>
                    <option jacobian="{jacobian}"/>
                    <default><joint type="slide"/><geom size=".1" contype="0" conaffinity="0"/></default>
                    <worldbody>
                        <body><joint name="a"/><geom/></body>
                        <body pos="1 0 0"><joint name="b"/><geom/></body>
                    </worldbody>
                    <tendon><fixed frictionloss=".1" range=".1 .3"><joint joint="a" coef="0"/><joint joint="b" coef="0"/></fixed></tendon>
                </mujoco>"#
            );
            let assets = Assets::new();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let binary = model.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("zero-tendon.mjb", &binary, &assets).unwrap();
            for model in [&model, &imported] {
                let mut data = model.make_data().unwrap();
                data.forward().unwrap();
                assert_eq!(data.nefc(), count);
                assert_eq!(data.qfrc_constraint(), [0.; 2]);
                if count != 0 {
                    use crate::ConstraintSource::{TendonFriction, TendonLimit};
                    let rows = data.constraint_rows();
                    assert_eq!(rows[0].source, TendonFriction(0));
                    assert_eq!(rows[1].source, TendonLimit(0));
                    let islands = data.islands();
                    assert_eq!(islands.len(), 1);
                    assert_eq!(islands[0].rows, [0, 1]);
                    assert_eq!(islands[0].trees, [0, 1]);
                }
            }
        }
    }

    #[test]
    fn sparse_scalar_equalities_keep_structural_trees() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (equality, dense_trees) in [
            (r#"<joint joint1="a" joint2="b" polycoef="0 0 1 0 0"/>"#, vec![0]),
            (r#"<tendon tendon1="t"/>"#, vec![]),
        ] {
            for (jacobian, expected) in [("dense", dense_trees), ("sparse", vec![0, 1])] {
                let xml = format!(
                    r#"<mujoco><option jacobian="{jacobian}"/>
                        <default><joint type="slide"/><geom size=".1" contype="0" conaffinity="0"/></default>
                        <worldbody>
                            <body><joint name="a"/><geom/></body>
                            <body pos="1 0 0"><joint name="b"/><geom/></body>
                        </worldbody>
                        <tendon><fixed name="t"><joint joint="a" coef="0"/><joint joint="b" coef="0"/></fixed></tendon>
                        <equality>{equality}</equality>
                    </mujoco>"#
                );
                let assets = Assets::new();
                let model = Model::from_xml(&xml, &assets).unwrap();
                let binary = model.to_hermetic_mjb().unwrap();
                let imported = Model::from_bytes("equality.mjb", &binary, &assets).unwrap();
                for model in [&model, &imported] {
                    let mut data = model.make_data().unwrap();
                    data.forward().unwrap();
                    let islands = data.islands();
                    assert_eq!(islands.len(), usize::from(!expected.is_empty()));
                    assert_eq!(data.nefc(), usize::from(!expected.is_empty()));
                    if let Some(island) = islands.first() {
                        assert_eq!(island.rows, [0]);
                        assert_eq!(island.trees, expected, "{jacobian}, {equality}");
                        assert_eq!(island.dofs, expected, "{jacobian}, {equality}");
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_tendon_constraint_islands_include_zero_columns() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (jacobian, expected) in [("dense", vec![0]), ("sparse", vec![0, 1])] {
            let xml = format!(
                r#"<mujoco>
                    <option jacobian="{jacobian}"/>
                    <default><joint type="slide"/><geom size=".1" contype="0" conaffinity="0"/></default>
                    <worldbody>
                        <body><joint name="a"/><geom/></body>
                        <body pos="1 0 0"><joint name="b"/><geom/></body>
                    </worldbody>
                    <tendon><fixed frictionloss=".1" range="-.1 .1"><joint joint="a" coef="1"/><joint joint="b" coef="0"/></fixed></tendon>
                </mujoco>"#
            );
            let assets = Assets::new();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let binary = model.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("tendon.mjb", &binary, &assets).unwrap();
            for model in [&model, &imported] {
                let mut data = model.make_data().unwrap();
                for (position, rows) in [(0., &[0][..]), (0.2, &[0, 1][..])] {
                    data.qpos_mut()[0] = position;
                    data.forward().unwrap();
                    let islands = data.islands();
                    assert_eq!(islands.len(), 1);
                    assert_eq!(islands[0].rows, rows);
                    assert_eq!(islands[0].trees, expected, "{jacobian}");
                    assert_eq!(islands[0].dofs, expected, "{jacobian}");
                }
            }
        }
    }

    #[test]
    fn discrete_islands_include_structural_actuator_trees() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for transmission in [r#"site="a" refsite="b""#, r#"tendon="t""#] {
            for (actuation, expected) in [("enable", vec![0, 1]), ("disable", vec![0])] {
                let xml = format!(
                    r#"<mujoco>
                        <option integrator="discrete"><flag actuation="{actuation}"/></option>
                        <default><joint type="slide"/><geom size=".1" contype="0" conaffinity="0"/></default>
                        <worldbody>
                            <body><joint name="a" frictionloss=".1"/><geom/><site name="a"/></body>
                            <body pos="1 0 0"><joint name="b"/><geom/><site name="b"/></body>
                        </worldbody>
                        <tendon><fixed name="t"><joint joint="a" coef="1"/><joint joint="b" coef="0"/></fixed></tendon>
                        <actuator><general {transmission} gaintype="affine" gainprm="1 1 0"/></actuator>
                    </mujoco>"#
                );
                let assets = Assets::new();
                let model = Model::from_xml(&xml, &assets).unwrap();
                let binary = model.to_hermetic_mjb().unwrap();
                let imported = Model::from_bytes("actuator.mjb", &binary, &assets).unwrap();
                for model in [&model, &imported] {
                    let mut data = model.make_data().unwrap();
                    data.forward().unwrap();
                    assert_eq!(data.actuator_force(), &[0.]);
                    let islands = data.islands();
                    assert_eq!(islands.len(), 1);
                    assert_eq!(islands[0].rows, [0]);
                    assert_eq!(islands[0].trees, expected, "{transmission}, {actuation}");
                    assert_eq!(islands[0].dofs, expected, "{transmission}, {actuation}");
                }
            }
        }
    }

    #[test]
    #[cfg(all(feature = "rust-engine", feature = "native-bindings", not(target_arch = "wasm32")))]
    fn imported_tendon_tree_count_controls_discrete_island_merging() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let xml = r#"<mujoco>
            <option integrator="discrete"/>
            <default><joint type="slide"/><geom size=".1" contype="0" conaffinity="0"/></default>
            <worldbody>
                <body><joint name="a" frictionloss=".1"/><geom/></body>
                <body pos="1 0 0"><joint name="b"/><geom/></body>
            </worldbody>
            <tendon><fixed stiffness="10"><joint joint="a" coef="1"/><joint joint="b" coef="0"/></fixed></tendon>
        </mujoco>"#;
        let assets = Assets::new();
        let source = NativeModel::from_xml(xml, &assets).unwrap();
        let mut bytes = source.to_hermetic_mjb().unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let count = image.arrays["tendon_treenum"].as_ptr() as usize - bytes.as_ptr() as usize;
        let ids = image.arrays["tendon_treeid"].as_ptr() as usize - bytes.as_ptr() as usize;
        for expected in [&[0, 1][..], &[0][..]] {
            let native = NativeModel::from_bytes("tendon.mjb", &bytes, &assets).unwrap();
            let rust = Model::from_bytes("tendon.mjb", &bytes, &assets).unwrap();
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.forward().unwrap();
            rust.forward().unwrap();
            assert_eq!(native.islands()[0].trees, expected);
            assert_eq!(rust.islands(), native.islands());
            bytes[count..count + 4].copy_from_slice(&1_i32.to_le_bytes());
            bytes[ids + 4..ids + 8].copy_from_slice(&(-1_i32).to_le_bytes());
        }
    }

    #[test]
    fn discrete_islands_include_structural_tendon_trees() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (solver, spring, expected) in [
            ("Newton", "enable", vec![0, 1]),
            ("CG", "enable", vec![0, 1]),
            ("Newton", "disable", vec![0]),
            ("PGS", "enable", vec![0]),
        ] {
            let xml = format!(
                r#"<mujoco>
                    <option integrator="discrete" solver="{solver}"><flag spring="{spring}"/></option>
                    <default><joint type="slide"/><geom size=".1" contype="0" conaffinity="0"/></default>
                    <worldbody>
                        <body><joint name="a" frictionloss=".1"/><geom/></body>
                        <body pos="1 0 0"><joint name="b"/><geom/></body>
                    </worldbody>
                    <tendon><fixed stiffness="10"><joint joint="a" coef="1"/><joint joint="b" coef="0"/></fixed></tendon>
                </mujoco>"#
            );
            let assets = Assets::new();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let binary = model.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("tendon.mjb", &binary, &assets).unwrap();
            for model in [&model, &imported] {
                let mut data = model.make_data().unwrap();
                data.forward().unwrap();
                let islands = data.islands();
                assert_eq!(islands.len(), 1);
                assert_eq!(islands[0].rows, [0]);
                assert_eq!(islands[0].trees, expected, "{solver}, spring {spring}");
                assert_eq!(islands[0].dofs, expected, "{solver}, spring {spring}");
            }
        }
    }

    #[test]
    fn standalone_and_inverse_constraint_assembly_do_not_wake_equalities() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option><flag sleep="enable"/></option>
            <default><joint type="slide"/><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
            <worldbody>
                <body sleep="init"><joint name="a"/><geom/></body>
                <body sleep="init" pos="1 0 0"><joint name="b"/><geom/></body>
            </worldbody>
            <equality><joint joint1="a" joint2="b" active="false"/></equality>
        </mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.fwd_position().unwrap();
        assert_eq!(data.sleep_status().tree_awake, [false, false]);
        data.set_state(State::EqualityActive, &[1.]).unwrap();
        data.make_constraint().unwrap();
        assert_eq!(data.sleep_status().tree_awake, [false, false]);
        assert_eq!(data.nefc(), 0);
        data.inv_position().unwrap();
        assert_eq!(data.sleep_status().tree_awake, [false, false]);
        assert_eq!(data.nefc(), 0);
        data.inverse_dynamics(&[0.; 2]).unwrap();
        assert_eq!(data.sleep_status().tree_awake, [false, false]);
        assert_eq!(data.nefc(), 0);
        data.fwd_position().unwrap();
        assert_eq!(data.sleep_status().tree_awake, [true, true]);
        assert_eq!(data.nefc(), 1);
    }

    #[test]
    fn forward_sleeping_rejects_active_tendon_equality() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><option><flag sleep="enable"/></option>
            <worldbody><body><joint name="x"/><geom size=".1"/></body></worldbody>
            <tendon><fixed name="t"><joint joint="x" coef="1"/></fixed></tendon>
            <equality><tendon tendon1="t"/></equality></mujoco>"#;
        let assets = Assets::new();
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                data.inv_position().unwrap();
                assert_eq!(data.nefc(), 1);
                let state = data.state(crate::StateMask::INTEGRATION);
                for result in [
                    data.fwd_position(),
                    data.forward(),
                    data.step1(),
                    data.step(),
                    data.runge_kutta(),
                ] {
                    assert!(result.unwrap_err().contains("Tendon equality"));
                }
                assert_eq!(data.state(crate::StateMask::INTEGRATION), state);
                data.set_state(State::EqualityActive, &[0.]).unwrap();
                data.step1().unwrap();
                data.step2().unwrap();
                assert!(data.time() > 0.);
            }};
        }
        check!(Model::from_xml(xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    fn forward_kinematics_wakes_tendon_coupled_tree() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option><flag sleep="enable"/></option>
            <default><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
            <worldbody>
                <body sleep="init"><joint name="a"/><geom/></body>
                <body sleep="init" pos="1 0 0"><joint name="b"/><geom/></body>
            </worldbody>
            <tendon><fixed range="-.1 .1"><joint joint="a" coef="1"/><joint joint="b" coef="1"/></fixed></tendon>
        </mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        assert_eq!(data.sleep_status().tree_awake, [false, false]);
        data.qpos_mut()[0] = 0.05;
        data.fwd_kinematics().unwrap();
        assert_eq!(data.sleep_status().tree_awake, [true, false]);
        data.qpos_mut()[0] = 0.2;
        data.fwd_kinematics().unwrap();
        assert_eq!(data.sleep_status().tree_awake, [true, true]);
        assert_eq!(data.time(), 0.);
    }

    const XML: &str = r#"<mujoco><option><flag sleep="enable"/></option>
<worldbody>
<body><joint name="a"/><geom size=".1"/><body><geom size=".05"/></body></body>
<body pos="1 0 0"><joint name="b"/><geom size=".1"/></body>
<body pos="2 0 0"><joint frictionloss=".2"/><geom size=".1"/></body>
<body pos="3 0 0" sleep="init"><joint/><geom size=".1"/></body>
</worldbody><equality><joint joint1="a" joint2="b"/></equality></mujoco>"#;

    #[test]
    fn tree_membership_and_wake() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(XML, &Assets::new()).unwrap();
        assert_eq!(model.kinematic_trees()[0].bodies, 1..3);
        let mut d = model.make_data().unwrap();
        d.forward().unwrap();
        assert_eq!(
            d.sleep_status().body_states,
            [Static, Awake, Awake, Awake, Awake, Asleep]
        );
        assert_eq!(d.sleep_status().awake_dofs, [0, 1, 2]);
        let islands = d.islands();
        assert_eq!(islands.len(), 2);
        assert_eq!(islands[0].trees, [0, 1]);
        assert_eq!(islands[0].rows, [0]);
        assert_eq!(islands[1].dofs, [2]);
        assert_eq!(islands[1].rows, [1]);
        d.set_state(State::Velocity, &[0., 0., 0., 1.]).unwrap();
        d.forward().unwrap();
        assert_eq!(d.sleep_status().tree_awake, [true; 4]);
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn compare_upstream() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for xml in [
            XML.to_string(),
            XML.replace("sleep=\"enable\"", "island=\"disable\"")
                .replace("sleep=\"init\"", ""),
        ] {
            let a = Model::from_xml(&xml, &Assets::new()).unwrap();
            let b = crate::backends::native::Model::from_xml(&xml, &Assets::new()).unwrap();
            assert_eq!(a.kinematic_trees(), b.kinematic_trees());
            let mut a = a.make_data().unwrap();
            let mut b = b.make_data().unwrap();
            for _ in 0..20 {
                a.step().unwrap();
                b.step().unwrap();
                assert_eq!(a.islands(), b.islands());
                assert_eq!(a.sleep_status(), b.sleep_status());
            }
        }
    }
}

/// Convergence history for one solver island, including no-slip refinement.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SolverStats {
    /// Matrix storage count for the backend's solver representation.
    pub nonzeros: usize,
    /// Total accepted iterations, including those beyond the history limit.
    pub iterations: usize,
    /// The first 200 iterations in execution order.
    pub history: Vec<SolverIteration>,
}

/// Diagnostics for one completed solver iteration.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolverIteration {
    /// Scaled objective improvement.
    pub improvement: f64,
    /// Scaled gradient norm after the step.
    pub gradient: f64,
    /// Normalized slope at the accepted line search point.
    pub line_slope: f64,
    /// Number of active scalar constraints.
    pub active: usize,
    /// Scalar constraints whose state changed during the iteration.
    pub changes: usize,
    /// Line search function evaluations.
    pub evaluations: usize,
    /// Newton Hessian updates from quadratic transitions and cone rows.
    pub updates: usize,
}

#[cfg(test)]
mod solver_stats_tests {
    use crate::{Assets, Model};
    const XML: &str = r#"<mujoco><option solver="SOLVER" iterations="4" tolerance="0" noslip_iterations="SLIP" noslip_tolerance="0"><flag warmstart="disable"/></option>
    <worldbody><geom type="plane" size="1 1 .1"/>
    <body pos="0 0 .08"><joint type="slide"/><geom size=".1" mass="2"/></body>
    <body pos=".4 0 .09"><joint type="slide"/><geom size=".1" mass="1"/></body>
    </worldbody></mujoco>"#;

    #[test]
    fn island_limit_and_monolithic_slot() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let bodies=(0..23).map(|i|format!(r#"<body pos="{i} 0 0"><joint frictionloss="1"/><geom size=".1" mass="1"/></body>"#)).collect::<String>();
        for (flag, count) in [("enable", 20), ("disable", 1)] {
            let xml = format!(
                r#"<mujoco><option solver="PGS" iterations="1"><flag island="{flag}"/></option><worldbody>{bodies}</worldbody></mujoco>"#
            );
            let mut d = Model::from_xml(&xml, &Assets::new())
                .unwrap()
                .make_data()
                .unwrap();
            d.forward().unwrap();
            let stats = d.solver_stats();
            assert_eq!(stats.len(), count);
            assert!(
                stats
                    .iter()
                    .all(|s| s.iterations == 1 && s.history.len() == 1)
            );
        }
    }

    #[test]
    fn capped_history_and_empty_solve() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = XML
            .replace("SOLVER", "PGS")
            .replace("SLIP", "0")
            .replace("iterations=\"4\"", "iterations=\"205\"");
        let mut d = Model::from_xml(&xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        d.forward().unwrap();
        let stats = d.solver_stats();
        assert_eq!(stats.len(), 2);
        for island in stats {
            assert_eq!(island.iterations, 205);
            assert_eq!(island.history.len(), 200);
        }
        d.set_state(crate::State::Position, &[1., 1.]).unwrap();
        d.forward().unwrap();
        assert!(d.solver_stats().is_empty());
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn matches_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for solver in ["Newton", "CG", "PGS"] {
            for slip in ["0", "2"] {
                let xml = XML.replace("SOLVER", solver).replace("SLIP", slip);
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
                let rust = a.solver_stats();
                let native = b.solver_stats();
                assert_eq!(rust.len(), native.len());
                for (x, y) in rust.iter().zip(native) {
                    assert_eq!(x.nonzeros, y.nonzeros, "{solver} {slip}");
                    assert_eq!(x.iterations, y.iterations, "{solver} {slip} {x:?} {y:?}");
                    for (u, v) in x.history.iter().zip(y.history) {
                        let close = |l: f64, r: f64| (l - r).abs() < 1e-7 * (1. + r.abs());
                        assert!(
                            close(u.improvement, v.improvement)
                                && close(u.gradient, v.gradient)
                                && close(u.line_slope, v.line_slope),
                            "{solver} {slip} {u:?} {v:?}"
                        );
                        assert_eq!(
                            (u.active, u.changes, u.evaluations, u.updates),
                            (v.active, v.changes, v.evaluations, v.updates),
                            "{solver} {slip} {u:?} {v:?}"
                        );
                    }
                }
            }
        }
    }
}
