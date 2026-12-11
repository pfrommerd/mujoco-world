/// Warning categories in MuJoCo's mjtWarning order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum WarningKind {
    Inertia = 0,
    ContactFull = 1,
    ConstraintFull = 2,
    BadPosition = 3,
    BadVelocity = 4,
    BadAcceleration = 5,
    BadControl = 6,
}

/// Warning history since the last data reset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarningStat {
    pub count: u32,
    /// For invalid state or control inputs, the first offending component index.
    pub last_info: i32,
}

#[cfg(test)]
mod tests {
    use super::{WarningKind::*, WarningStat};
    use crate::{Assets, Model, State};

    const XML: &str = r#"<mujoco><option gravity="0 0 0"><flag autoreset="enable"/></option>
    <size nuserdata="1"/><worldbody><body>
    <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
    <geom size=".1" mass="1"/></body></worldbody>
    <actuator><motor joint="x" ctrlrange="-2 2"/><motor joint="y"/></actuator></mujoco>"#;

    fn available() -> bool {
        cfg!(feature = "rust-engine") || std::env::var_os("MUJOCO_CORE_LIBRARY").is_some()
    }

    #[test]
    fn invalid_input_zeros_all_effective_controls_after_clamping() {
        if !available() {
            return;
        }
        let mut d = Model::from_xml(XML, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        d.ctrl_mut().copy_from_slice(&[1e12, 3.]);
        d.forward().unwrap();
        assert_eq!(d.actuator_force(), [2., 3.]);
        assert_eq!(d.warning(BadControl).count, 0);
        d.ctrl_mut()[1] = f64::NAN;
        d.forward().unwrap();
        assert_eq!(d.actuator_force(), [0.; 2]);
        assert_eq!(
            d.warning(BadControl),
            WarningStat {
                count: 1,
                last_info: 1
            }
        );
        assert!(d.ctrl()[1].is_nan());
        d.ctrl_mut()[0] = f64::NAN;
        d.forward().unwrap();
        assert_eq!(
            d.warning(BadControl),
            WarningStat {
                count: 2,
                last_info: 0
            }
        );
        d.reset();
        assert_eq!(d.warning(BadControl), WarningStat::default());
    }

    #[test]
    fn state_checks_preserve_warning_across_automatic_reset() {
        if !available() {
            return;
        }
        let mut d = Model::from_xml(XML, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        d.record_warning(ContactFull, 42);
        assert_eq!(
            d.warning(ContactFull),
            WarningStat {
                count: 1,
                last_info: 42
            }
        );
        d.set_state(State::UserData, &[4.]).unwrap();
        d.qpos_mut()[1] = 1e10;
        d.check_pos();
        assert_eq!(d.warning(BadPosition).count, 0);
        d.qpos_mut()[1] = f64::NAN;
        d.check_pos();
        assert_eq!(d.state(State::UserData), [0.]);
        assert_eq!(d.qpos(), [0.; 2]);
        assert_eq!(
            d.warning(BadPosition),
            WarningStat {
                count: 1,
                last_info: 1
            }
        );
        assert_eq!(d.warning(ContactFull).count, 0);
        d.qvel_mut()[1] = 1.1e10;
        d.step1().unwrap();
        assert_eq!(
            d.warning(BadVelocity),
            WarningStat {
                count: 1,
                last_info: 1
            }
        );
        assert_eq!(d.qvel(), [0.; 2]);
        d.step2().unwrap();
        d.qfrc_applied_mut()[1] = 2e10;
        d.forward().unwrap();
        d.set_control_callback(|_, out| out.ctrl[0] = 1.);
        d.check_acc().unwrap();
        assert_eq!(d.time(), 0.);
        assert_eq!(
            d.warning(BadAcceleration),
            WarningStat {
                count: 1,
                last_info: 1
            }
        );
        assert_eq!(d.qacc(), [1., 0.]);
    }

    #[test]
    fn disabled_autoreset_still_counts_warnings() {
        if !available() {
            return;
        }
        let mut d = Model::from_xml(&XML.replace("enable", "disable"), &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        d.qvel_mut()[0] = -2e10;
        d.check_vel();
        d.check_vel();
        assert_eq!(d.warning(BadVelocity).count, 2);
        assert_eq!(d.qvel()[0], -2e10);
        d.step().unwrap();
        assert_eq!(d.warning(BadVelocity).count, 3);
    }

    #[test]
    fn redundant_hinges_warn_and_continue() {
        if !available() {
            return;
        }
        let xml = r#"<mujoco><worldbody><body><joint/><joint/><geom pos=".1 0 0" size=".1" mass="1"/></body></worldbody></mujoco>"#;
        let mut d = Model::from_xml(xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        d.qfrc_applied_mut().fill(1.);
        d.forward().unwrap();
        assert_eq!(
            d.warning(Inertia),
            WarningStat {
                count: 1,
                last_info: 0
            }
        );
        assert!(d.qacc().iter().all(|x| x.is_finite()));
    }
}
