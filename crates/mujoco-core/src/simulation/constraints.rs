//! Constraint rows and updates in the assembled solver order.

/// The index is local to the indicated object table. Contact indices refer
/// to Data::contact and may repeat across a multi-row contact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstraintSource {
    Equality(usize),
    DofFriction(usize),
    TendonFriction(usize),
    JointLimit(usize),
    TendonLimit(usize),
    FrictionlessContact(usize),
    PyramidalContact(usize),
    EllipticContact(usize),
    /// A temporary solver row without a compiled object ID.
    Internal,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintRow {
    pub source: ConstraintSource,
    /// Signed constraint position minus the activation margin.
    pub position_error: f64,
    pub velocity: f64,
    pub reference_acceleration: f64,
    pub regularizer: f64,
    pub inverse_regularizer: f64,
    pub impedance: f64,
    pub friction_loss: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ConstraintState {
    Satisfied = 0,
    Quadratic = 1,
    LinearNegative = 2,
    LinearPositive = 3,
    Cone = 4,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConeHessian {
    pub first_row: usize,
    pub dimension: usize,
    /// Row-major square block in constraint residual coordinates.
    pub values: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConstraintUpdate {
    pub cost: f64,
    pub states: Vec<ConstraintState>,
    /// Only middle-zone elliptic cones require a coupled Hessian.
    pub cone_hessians: Vec<ConeHessian>,
}

#[cfg(test)]
mod tests {
    use crate::{Assets, ConstraintSource::*, ConstraintState::*, Model};

    const XML: &str = r#"<mujoco>
<option jacobian="dense" cone="elliptic"/>
<worldbody><geom type="plane" size="2 2 .1" condim="6"/>
<body pos="0 0 .09"><freejoint/><geom size=".1" mass="1" condim="6"/></body>
<body pos="1 0 1"><joint type="slide" name="x" range="-.1 .1" frictionloss=".2"/><geom size=".1" mass="2"/></body>
</worldbody>
<tendon><fixed name="t" range="-.1 .1" frictionloss=".3"><joint joint="x" coef="2"/></fixed></tendon>
<equality><joint joint1="x"/></equality>
</mujoco>"#;

    fn close(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() < 1e-7 * (1. + y.abs()),
                "entry {i}: {x} vs {y}"
            );
        }
    }

    #[test]
    fn update_changes_forces_without_advancing_state() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let mut d = Model::from_xml(XML, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        d.qpos_mut()[7] = 0.15;
        d.forward().unwrap();
        let rows = d.constraint_rows();
        assert_eq!(rows.len(), 11);
        assert_eq!(
            rows.iter().map(|r| r.source).take(5).collect::<Vec<_>>(),
            [
                Equality(0),
                DofFriction(6),
                TendonFriction(0),
                JointLimit(1),
                TendonLimit(0)
            ]
        );
        assert!(rows[5..].iter().all(|r| r.source == EllipticContact(0)));
        let qacc = d.qacc().to_vec();
        let residual = d.constraint_residual(&qacc).unwrap();
        let solved = d.efc_force().to_vec();
        d.constraint_update(&residual, false).unwrap();
        close(d.efc_force(), &solved);
        let jac = d.constraint_jacobian();
        close(&jac.mul(&qacc).unwrap(), &d.mul_jac_vec(&qacc).unwrap());
        let residual = [0.2, -2., 2., 1., -1., 0., 1., 0.3, 0., 0., 0.];
        let update = d.constraint_update(&residual, true).unwrap();
        assert_eq!(
            update.states[..5],
            [
                Quadratic,
                LinearNegative,
                LinearPositive,
                Satisfied,
                Quadratic
            ]
        );
        assert_eq!(update.states[5..], [Cone; 6]);
        assert_eq!(update.cone_hessians[0].first_row, 5);
        assert_eq!(update.cone_hessians[0].values.len(), 36);
        close(&d.efc_force()[1..4], &[0.2, -0.3, 0.]);
        close(
            &jac.mul_transpose(d.efc_force()).unwrap(),
            &d.qfrc_constraint(),
        );
        assert_eq!(qacc, d.qacc());
        let forces = d.efc_force().to_vec();
        assert!(d.constraint_update(&[], false).is_err());
        assert!(d.constraint_update(&[f64::NAN; 11], false).is_err());
        assert_eq!(forces, d.efc_force());
        let update = d.constraint_update(&[0.; 11], false).unwrap();
        assert!(update.cone_hessians.is_empty());
        assert_eq!(update.cost, 0.);
        assert_eq!(d.contact_force(0), [0.; 6]);
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn update_and_matrices_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for mode in ["dense", "sparse"] {
            for cone in ["elliptic", "pyramidal"] {
                let xml = XML.replace("dense", mode).replace("elliptic", cone);
                let mut a = Model::from_xml(&xml, &Assets::new())
                    .unwrap()
                    .make_data()
                    .unwrap();
                let mut b = crate::backends::native::Model::from_xml(&xml, &Assets::new())
                    .unwrap()
                    .make_data()
                    .unwrap();
                a.qpos_mut()[7] = 0.15;
                a.qvel_mut()
                    .copy_from_slice(&[0.1, -0.1, 0.2, 0.3, 0.4, 0.5, -0.2]);
                b.set_state(
                    crate::StateMask::INTEGRATION,
                    &a.state(crate::StateMask::INTEGRATION),
                )
                .unwrap();
                a.forward().unwrap();
                b.forward().unwrap();
                assert_eq!(a.nefc(), b.nefc());
                close(
                    &a.constraint_jacobian().to_dense(),
                    &b.constraint_jacobian().to_dense(),
                );
                for (x, y) in a.constraint_rows().iter().zip(b.constraint_rows()) {
                    assert_eq!(x.source, y.source);
                    close(
                        &[
                            x.position_error,
                            x.velocity,
                            x.reference_acceleration,
                            x.regularizer,
                            x.inverse_regularizer,
                            x.impedance,
                            x.friction_loss,
                        ],
                        &[
                            y.position_error,
                            y.velocity,
                            y.reference_acceleration,
                            y.regularizer,
                            y.inverse_regularizer,
                            y.impedance,
                            y.friction_loss,
                        ],
                    );
                }
                for normal in [-10., 0., 10.] {
                    let mut residual = vec![0.2; a.nefc()];
                    residual[5] = normal;
                    let x = a.constraint_update(&residual, true).unwrap();
                    let y = b.constraint_update(&residual, true).unwrap();
                    close(&[x.cost], &[y.cost]);
                    assert_eq!(x.states, y.states);
                    close(a.efc_force(), b.efc_force());
                    close(&a.qfrc_constraint(), &b.qfrc_constraint());
                    assert_eq!(x.cone_hessians.len(), y.cone_hessians.len());
                    for (l, r) in x.cone_hessians.iter().zip(y.cone_hessians) {
                        close(&l.values, &r.values);
                    }
                }
            }
        }
    }
}
