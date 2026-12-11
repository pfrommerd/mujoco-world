#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActuatorTransmission {
    Joint {
        id: usize,
        parent: bool,
    },
    Tendon(usize),
    Body(usize),
    BallOrientation(usize),
    SiteOrientation {
        site: usize,
        reference: usize,
    },
    Site {
        site: usize,
        reference: Option<usize>,
    },
    SliderCrank {
        crank: usize,
        slider: usize,
        length: f64,
    },
}

/// Compiled actuator layout. The three ranges index separate vectors.
#[derive(Clone, Debug, PartialEq)]
pub struct ActuatorInfo {
    pub group: i32,
    pub transmission: ActuatorTransmission,
    pub controls: std::ops::Range<usize>,
    pub outputs: std::ops::Range<usize>,
    /// Slots in Data::act, absent for a stateless actuator.
    pub activation: Option<std::ops::Range<usize>>,
    /// One optional bound per control input, in local input order.
    pub control_limits: Vec<Option<[f64; 2]>>,
    pub activation_limit: Option<[f64; 2]>,
    pub force_limit: Option<[f64; 2]>,
    /// Feasible length ranges in local output order.
    pub length_ranges: Vec<[f64; 2]>,
}

/// Snapshot of a sparse Jacobian with one column per velocity coordinate.
/// Rows store (DOF, coefficient) pairs, omitting zero coefficients.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseJacobian {
    nv: usize,
    offsets: Vec<usize>,
    entries: Vec<(usize, f64)>,
}
impl SparseJacobian {
    pub(crate) fn new(nv: usize, rows: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        Self {
            nv,
            offsets,
            entries: Vec::new(),
        }
    }
    pub(crate) fn push(&mut self, row: impl Iterator<Item = (usize, f64)>) {
        let start = self.entries.len();
        self.entries.extend(row.filter(|&(_, x)| x != 0.));
        self.entries[start..].sort_unstable_by_key(|&(i, _)| i);
        self.offsets.push(self.entries.len());
    }
    pub fn nrows(&self) -> usize {
        self.offsets.len() - 1
    }
    pub fn ncols(&self) -> usize {
        self.nv
    }
    pub fn row(&self, id: usize) -> Option<&[(usize, f64)]> {
        if id >= self.nrows() {
            return None;
        }
        Some(&self.entries[self.offsets[id]..self.offsets[id + 1]])
    }
    /// Expand to row-major order.
    pub fn to_dense(&self) -> Vec<f64> {
        let mut out = vec![0.; self.nrows() * self.nv];
        for i in 0..self.nrows() {
            for &(j, x) in self.row(i).unwrap() {
                out[i * self.nv + j] += x;
            }
        }
        out
    }
    /// Map generalized velocities to output velocities.
    pub fn mul(&self, velocity: &[f64]) -> Result<Vec<f64>, String> {
        crate::simulation::validate_state(self.nv, velocity)?;
        Ok(self
            .offsets
            .windows(2)
            .map(|o| {
                self.entries[o[0]..o[1]]
                    .iter()
                    .map(|&(i, x)| velocity[i] * x)
                    .sum()
            })
            .collect())
    }
    /// Project one scalar force per row into generalized coordinates.
    pub fn mul_transpose(&self, forces: &[f64]) -> Result<Vec<f64>, String> {
        crate::simulation::validate_state(self.nrows(), forces)?;
        let mut out = vec![0.; self.nv];
        for (o, &force) in self.offsets.windows(2).zip(forces) {
            for &(i, x) in &self.entries[o[0]..o[1]] {
                out[i] += x * force;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use crate::{ActuatorTransmission, Assets, Model, State};
    const XML: &str = r#"<mujoco>
<option gravity="0 0 0"/>
<worldbody>
<site name="anchor" pos="0 1 0"/>
<body pos="1 0 0"><joint type="slide" name="x" axis="1 0 0"/><geom size=".1" mass="1"/>
<site name="tip"/>
<body pos=".4 0 0"><joint type="ball" name="b"/><geom size=".1" mass="1"/><site name="end" pos=".1 .2 0"/></body>
</body></worldbody>
<tendon>
<fixed name="fixed"><joint joint="x" coef="-2"/></fixed>
<spatial name="rope"><site site="anchor"/><site site="tip"/></spatial>
</tendon>
<actuator>
<general name="filtered" tendon="fixed" gear="3" dyntype="filter" dynprm=".05" actrange="-1 1" ctrlrange="-2 2" forcerange="-3 3"/>
<orientation name="turn" joint="b" input="quat" kp=".4" kv=".1"/>
<motor name="rope_motor" tendon="rope" gear="1.5"/>
<motor site="end" refsite="anchor" gear="1 0 0 0 0 .2"/>
</actuator>
<sensor><actuatorvel actuator="filtered"/><tendonvel tendon="rope"/></sensor>
</mujoco>"#;
    fn close(x: &[f64], y: &[f64]) {
        assert_eq!(x.len(), y.len());
        for (a, b) in x.iter().zip(y) {
            assert!((a - b).abs() < 1e-9, "{x:?} vs {y:?}");
        }
    }
    #[test]
    fn actuator_transmission_starts_uncomputed_after_reset() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(
            r#"<mujoco>
                <worldbody><body>
                    <joint name="slide" type="slide" ref=".25"/><geom size=".1"/>
                </body></worldbody>
                <actuator><motor joint="slide"/></actuator>
                <keyframe><key qpos=".75"/></keyframe>
            </mujoco>"#,
            &Assets::new(),
        )
        .unwrap();
        let mut d = model.make_data().unwrap();
        for _ in 0..2 {
            close(&d.actuator_length(), &[0.]);
            assert!(d.actuator_moment().row(0).unwrap().is_empty());
            d.kinematics();
            close(&d.actuator_length(), &[0.]);
            assert!(d.actuator_moment().row(0).unwrap().is_empty());
            d.transmission();
            close(&d.actuator_length(), &[0.25]);
            assert_eq!(d.actuator_moment().row(0).unwrap(), &[(0, 1.)]);
            d.reset();
        }
        d.reset_keyframe(0).unwrap();
        close(&d.actuator_length(), &[0.]);
        assert!(d.actuator_moment().row(0).unwrap().is_empty());
        d.transmission();
        close(&d.actuator_length(), &[0.75]);
    }

    #[test]
    fn skip_position_uses_last_tendon_position() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(XML, &Assets::new()).unwrap();
        for inverse in [false, true] {
            let mut d = model.make_data().unwrap();
            d.qpos_mut()[0] = 0.25;
            d.forward().unwrap();
            let lengths = d.ten_length();
            let jacobian = d.tendon_jacobian();
            d.qpos_mut()[0] = 0.75;
            d.qvel_mut()[0] = 0.5;
            if inverse {
                d.inverse_skip(&[0.; 4], crate::DynamicsSkip::Position, true)
                    .unwrap();
            } else {
                d.forward_skip(crate::ForwardSkip::Position, true).unwrap();
            }
            assert_eq!(d.qpos()[0], 0.75);
            close(&d.ten_length(), &lengths);
            close(&d.tendon_jacobian().to_dense(), &jacobian.to_dense());
            close(&d.ten_velocity(), &jacobian.mul(d.qvel()).unwrap());
        }
    }

    #[test]
    fn velocity_stage_uses_last_tendon_position() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(XML, &Assets::new()).unwrap();
        let mut d = model.make_data().unwrap();
        d.qpos_mut()[0] = 0.25;
        d.fwd_position().unwrap();
        let length = d.ten_length();
        let jacobian = d.tendon_jacobian();
        let moment = d.actuator_moment();
        d.qpos_mut()[0] = 0.75;
        d.qvel_mut()[0] = 0.5;
        d.fwd_velocity().unwrap();
        assert_eq!(d.qpos()[0], 0.75);
        close(&d.ten_length(), &length);
        close(&d.tendon_jacobian().to_dense(), &jacobian.to_dense());
        close(&d.ten_velocity(), &jacobian.mul(d.qvel()).unwrap());
        close(d.actuator_velocity(), &moment.mul(d.qvel()).unwrap());
    }

    #[test]
    fn sleeping_tendon_clears_position_outputs_until_wake() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(
            r#"<mujoco>
                <option gravity="0 0 0"><flag sleep="enable"/></option>
                <worldbody><body sleep="init">
                    <joint name="slide" type="slide" axis="1 0 0" ref=".25"/>
                    <geom size=".1"/>
                </body></worldbody>
                <tendon><fixed name="rope"><joint joint="slide" coef="2"/></fixed></tendon>
                <actuator><motor tendon="rope"/></actuator>
            </mujoco>"#,
            &Assets::new(),
        )
        .unwrap();
        let mut d = model.make_data().unwrap();
        close(&d.ten_length(), &[0.]);
        d.fwd_position().unwrap();
        close(&d.ten_length(), &[0.]);
        assert!(d.tendon_jacobian().row(0).unwrap().is_empty());
        close(&d.actuator_length(), &[0.5]);
        assert!(d.actuator_moment().row(0).unwrap().is_empty());
        d.qpos_mut()[0] = 0.75;
        d.fwd_position().unwrap();
        close(&d.ten_length(), &[1.5]);
        assert_eq!(d.tendon_jacobian().row(0).unwrap(), &[(0, 2.)]);
        close(&d.actuator_length(), &[1.5]);
        assert_eq!(d.actuator_moment().row(0).unwrap(), &[(0, 2.)]);
    }

    #[test]
    fn coincident_tendon_sites_keep_transmission() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(
            r#"<mujoco>
                <worldbody>
                    <site name="anchor"/>
                    <body>
                        <joint type="slide" axis="1 0 0"/>
                        <geom size=".1"/>
                        <site name="moving"/>
                    </body>
                </worldbody>
                <tendon><spatial name="rope" armature=".1">
                    <site site="anchor"/><site site="moving"/>
                </spatial></tendon>
                <actuator><motor tendon="rope"/></actuator>
            </mujoco>"#,
            &Assets::new(),
        )
        .unwrap();
        let mut d = model.make_data().unwrap();
        d.qvel_mut()[0] = 0.5;
        d.ctrl_mut()[0] = 2.;
        d.forward().unwrap();
        close(&d.ten_length(), &[0.]);
        assert_eq!(d.tendon_jacobian().row(0).unwrap(), &[(0, 1.)]);
        close(&d.ten_velocity(), &[0.5]);
        close(d.qfrc_actuator(), &[2.]);
    }

    #[test]
    fn transmission_layout_and_virtual_work() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(XML, &Assets::new()).unwrap();
        let info = model.actuator_info(0).unwrap();
        assert_eq!(info.transmission, ActuatorTransmission::Tendon(0));
        assert_eq!(info.activation, Some(0..1));
        assert_eq!(info.activation_limit, Some([-1., 1.]));
        assert_eq!(info.control_limits, [Some([-2., 2.])]);
        assert_eq!(info.force_limit, Some([-3., 3.]));
        let orient = model.actuator_info(1).unwrap();
        assert_eq!(orient.controls, 1..5);
        assert_eq!(orient.outputs, 1..4);
        assert!(model.actuator_info(4).is_none());
        let mut d = model.make_data().unwrap();
        d.act_mut()[0] = 0.5;
        assert_eq!(d.state(State::Activation), d.act());
        d.qpos_mut()[0] = 0.25;
        d.qvel_mut().copy_from_slice(&[0.3, 0.1, -0.4, 0.5]);
        d.ctrl_mut()
            .copy_from_slice(&[0.2, 1., 0., 0., 0., 0.5, 0.4]);
        d.forward().unwrap();
        let moment = d.actuator_moment();
        assert_eq!((moment.nrows(), moment.ncols()), (6, 4));
        assert_eq!(moment.row(0).unwrap(), &[(0, -6.)]);
        assert!(moment.row(6).is_none());
        assert!(moment.mul(&[]).is_err());
        assert!(moment.mul_transpose(&[]).is_err());
        close(&moment.mul(d.qvel()).unwrap(), d.actuator_velocity());
        close(
            &moment.mul_transpose(d.actuator_force()).unwrap(),
            d.qfrc_actuator(),
        );
        close(
            &d.tendon_jacobian().mul(d.qvel()).unwrap(),
            &d.ten_velocity(),
        );
        close(&d.ten_length(), &[-0.5, 1.25f64.hypot(1.)]);
        close(&d.actuator_length()[..1], &[-1.5]);
        let before = d.actuator_velocity().to_vec();
        d.step().unwrap();
        close(&before, d.actuator_velocity());
        d.qpos_mut()[0] = 0.5;
        d.kinematics();
        d.transmission();
        close(&d.actuator_length()[..1], &[-3.]);
        close(&before, d.actuator_velocity());
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn compiled_transmissions_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for disable in [false, true] {
            let xml = if disable {
                XML.replace(
                    "gravity=\"0 0 0\"/>",
                    "gravity=\"0 0 0\"><flag actuation=\"disable\"/></option>",
                )
            } else {
                XML.into()
            };
            let assets = Assets::new();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let native = crate::backends::native::Model::from_xml(&xml, &assets).unwrap();
            let loaded =
                Model::from_bytes("model.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            for model in [&rust, &loaded] {
                for i in 0..4 {
                    assert_eq!(model.actuator_info(i), native.actuator_info(i));
                }
                let mut a = model.make_data().unwrap();
                let mut b = native.make_data().unwrap();
                let v = [0.2, 0.4, -0.6, 0.8];
                model.integrate_pos(a.qpos_mut(), &v, 0.2).unwrap();
                a.qvel_mut().copy_from_slice(&v);
                b.set_state(
                    crate::StateMask::INTEGRATION,
                    &a.state(crate::StateMask::INTEGRATION),
                )
                .unwrap();
                a.forward().unwrap();
                b.forward().unwrap();
                close(&a.actuator_length(), &b.actuator_length());
                close(a.actuator_velocity(), b.actuator_velocity());
                close(&a.ten_length(), &b.ten_length());
                close(&a.ten_velocity(), &b.ten_velocity());
                close(
                    &a.actuator_moment().to_dense(),
                    &b.actuator_moment().to_dense(),
                );
                close(
                    &a.tendon_jacobian().to_dense(),
                    &b.tendon_jacobian().to_dense(),
                );
                close(a.sensordata(), b.sensordata());
            }
        }
    }
}
