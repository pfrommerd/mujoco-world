//! Inverse-dynamics derivatives in MuJoCo's transposed convention.

/// Row-major Jacobians of inverse forces, sensors and the physical inertia.
/// Row i corresponds to perturbing velocity DOF i or its associated
/// position increment or acceleration. Columns correspond to outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct InverseDerivatives {
    /// Number of rows in each matrix and columns in each force derivative.
    pub nv: usize,
    /// Number of scalar sensor outputs.
    pub ns: usize,
    /// Row and column of each inertia entry in the order used by `dm_dq`.
    pub mass_entries: Vec<[usize; 2]>,
    /// Force derivatives with respect to generalized position increments.
    pub df_dq: Vec<f64>,
    /// Force derivatives with respect to generalized velocities.
    pub df_dv: Vec<f64>,
    /// Force derivatives with respect to generalized accelerations.
    pub df_da: Vec<f64>,
    /// Sensor derivatives with respect to generalized position increments.
    pub ds_dq: Vec<f64>,
    /// Sensor derivatives with respect to generalized velocities.
    pub ds_dv: Vec<f64>,
    /// Sensor derivatives with respect to generalized accelerations.
    pub ds_da: Vec<f64>,
    /// Packed lower-triangle inertia derivatives, `nv × mass_entries.len()`.
    pub dm_dq: Vec<f64>,
}

impl InverseDerivatives {
    pub(crate) fn zeros(
        nv: usize,
        ns: usize,
        mass_entries: Vec<[usize; 2]>,
    ) -> Result<Self, String> {
        use super::derivative_matrix;
        Ok(Self {
            nv,
            ns,
            df_dq: derivative_matrix(nv, nv)?,
            df_dv: derivative_matrix(nv, nv)?,
            df_da: derivative_matrix(nv, nv)?,
            ds_dq: derivative_matrix(nv, ns)?,
            ds_dv: derivative_matrix(nv, ns)?,
            ds_da: derivative_matrix(nv, ns)?,
            dm_dq: derivative_matrix(nv, mass_entries.len())?,
            mass_entries,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Model, StateMask};
    const SLIDE: &str = r#"<mujoco><option gravity="0 0 0" integrator="Euler"/>
<worldbody><body><joint name="x" type="slide" axis="1 0 0" stiffness="3" damping=".4"/>
<geom size=".1" mass="2"/><site name="imu"/></body></worldbody>
<actuator><position name="drive" joint="x" kp="7" kv="1.2"/></actuator>
<sensor><jointpos joint="x"/><jointvel joint="x"/><actuatorfrc actuator="drive"/><accelerometer site="imu"/></sensor></mujoco>"#;

    #[test]
    fn slide_derivatives_preserve_data() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let mut d = Model::from_xml(SLIDE, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        d.qpos_mut()[0] = 0.2;
        d.qvel_mut()[0] = -0.1;
        d.ctrl_mut()[0] = 0.6;
        d.forward().unwrap();
        let state = d.state(StateMask::INTEGRATION);
        let sensors = d.sensordata().to_vec();
        for subtract in [false, true] {
            let x = d.inverse_fd(&[0.3], 1e-6, subtract).unwrap();
            let k = if subtract { 7. } else { 0. };
            let b = if subtract { 1.2 } else { 0. };
            assert_eq!(x.mass_entries, [[0, 0]]);
            for (actual, expected) in [
                (x.df_dq[0], 3. + k),
                (x.df_dv[0], 0.4 + b),
                (x.df_da[0], 2.),
                (x.ds_dq[0], 1.),
                (x.ds_dv[1], 1.),
                (x.ds_da[3], 1.),
                (x.ds_dq[2], -k),
                (x.ds_dv[2], -b),
            ] {
                assert!((actual - expected).abs() < 1e-7, "{actual} vs {expected}");
            }
            assert_eq!(state, d.state(StateMask::INTEGRATION));
            assert_eq!(sensors, d.sensordata());
        }
        assert!(d.inverse_fd(&[], 1e-6, false).is_err());
        assert!(d.inverse_fd(&[0.], f64::NAN, false).is_err());
    }

    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    #[test]
    fn inverse_fd_sensor_callbacks_match_native() {
        use crate::{SensorStage, backends::native::Model as Native};
        use std::{cell::RefCell, rc::Rc};

        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = SLIDE.replace(
            "</sensor>",
            r#"<user dim="1" needstage="pos"/><user dim="1" needstage="vel"/>
            <user dim="1" needstage="acc"/></sensor>"#,
        );
        let assets = Assets::new();
        macro_rules! sample {
            ($data:ident, $subtract:expr) => {{
                let stages = Rc::new(RefCell::new(Vec::new()));
                let recorded = stages.clone();
                $data.set_user_sensor_callback(move |ctx, output| {
                    recorded.borrow_mut().push(ctx.stage);
                    output[0] = match ctx.stage {
                        SensorStage::Position => 2. * ctx.qpos[0],
                        SensorStage::Velocity => 3. * ctx.qvel[0],
                        SensorStage::Acceleration => 4. * ctx.qacc.unwrap()[0],
                    };
                });
                $data.qpos_mut()[0] = 0.2;
                $data.qvel_mut()[0] = -0.1;
                $data.forward().unwrap();
                stages.borrow_mut().clear();
                let state = $data.state(StateMask::INTEGRATION);
                let readings = $data.sensordata().to_vec();
                let derivatives = $data.inverse_fd(&[0.3], 1e-6, $subtract).unwrap();
                assert_eq!($data.state(StateMask::INTEGRATION), state);
                assert_eq!($data.sensordata(), readings);
                (stages, derivatives)
            }};
        }
        let discrete = xml.replace(
            r#"integrator="Euler"/>"#,
            r#"integrator="discrete"><flag invdiscrete="enable"/></option>"#,
        );
        for source in [xml, discrete] {
            let mut rust = Model::from_xml(&source, &assets).unwrap().make_data().unwrap();
            let mut native = Native::from_xml(&source, &assets).unwrap().make_data().unwrap();
            for subtract in [false, true] {
                let (actual_stages, actual) = sample!(rust, subtract);
                let (expected_stages, expected) = sample!(native, subtract);
                assert_eq!(*actual_stages.borrow(), *expected_stages.borrow());
                for (actual, expected) in [
                    (&actual.ds_dq, &expected.ds_dq),
                    (&actual.ds_dv, &expected.ds_dv),
                    (&actual.ds_da, &expected.ds_da),
                ] {
                    assert_eq!(actual.len(), expected.len());
                    for (&actual, &expected) in actual.iter().zip(expected) {
                        assert!((actual - expected).abs() < 1e-8, "{actual} vs {expected}");
                    }
                }
            }
        }
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn articulated_inverse_matches_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let arm=super::super::inertia_tests::ARM.replace("type=\"ball\"","name=\"b\" type=\"ball\"").replace("<geom type=\"box\" pos=\".2","<site name=\"imu\"/><geom type=\"box\" pos=\".2").replace("</mujoco>",r#"<actuator><motor joint="b"/></actuator><sensor><ballquat joint="b"/><gyro site="imu"/><accelerometer site="imu"/></sensor></mujoco>"#);
        for integrator in ["Euler", "implicit", "implicitfast", "discrete"] {
            let xml = arm.replace("Euler", integrator);
            let m = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut a = m.make_data().unwrap();
            let mut b = crate::backends::native::Model::from_xml(&xml, &Assets::new())
                .unwrap()
                .make_data()
                .unwrap();
            let v = [0.1, -0.2, 0.3, 0.6, -0.7];
            m.integrate_pos(a.qpos_mut(), &v, 0.17).unwrap();
            a.qvel_mut().copy_from_slice(&v);
            a.ctrl_mut()[0] = 0.35;
            b.set_state(StateMask::INTEGRATION, &a.state(StateMask::INTEGRATION))
                .unwrap();
            for subtract in [true, false] {
                let x = a.inverse_fd(&v, 1e-6, subtract).unwrap();
                let y = b.inverse_fd(&v, 1e-6, subtract).unwrap();
                assert_eq!(x.mass_entries, y.mass_entries);
                assert!(x.dm_dq.iter().any(|v| v.abs() > 0.01));
                for (label, left, right) in [
                    ("fq", x.df_dq, y.df_dq),
                    ("fv", x.df_dv, y.df_dv),
                    ("fa", x.df_da, y.df_da),
                    ("sq", x.ds_dq, y.ds_dq),
                    ("sv", x.ds_dv, y.ds_dv),
                    ("sa", x.ds_da, y.ds_da),
                    ("mq", x.dm_dq, y.dm_dq),
                ] {
                    assert_eq!(left.len(), right.len());
                    for (i, (l, r)) in left.into_iter().zip(right).enumerate() {
                        assert!(
                            (l - r).abs() < 1e-5 * (1. + r.abs()),
                            "{integrator} {label}[{i}] {l} vs {r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn inverse_sensor_stages_and_contact_forces() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><worldbody>
<geom type="plane" size="1 1 .1" condim="1"/>
<body pos="0 0 .09"><joint type="slide" axis="0 0 1"/>
<geom size=".1" mass="2" condim="1"/><site name="pad" size=".15"/></body>
</worldbody><sensor><touch site="pad"/><user dim="1" needstage="vel"/></sensor></mujoco>"#;
        let mut d = Model::from_xml(xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        d.set_user_sensor_callback(|ctx, out| out[0] = 3. * ctx.qvel[0]);
        let x = d.inverse_fd(&[0.], 1e-6, false).unwrap();
        assert!(x.ds_da[0] < -0.1, "{x:?}");
        assert!((x.df_da[0] + x.ds_da[0] - 2.).abs() < 1e-5);
        assert!((x.df_dq[0] + x.ds_dq[0]).abs() < 1e-4);
        assert!((x.ds_dv[1] - 3.).abs() < 1e-7);
        d.qvel_mut()[0] = 0.5;
        d.forward().unwrap();
        assert_eq!(d.sensordata()[1], 1.5);
    }
}
