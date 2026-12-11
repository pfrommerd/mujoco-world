/// One side of a custom contact. Vertex and element indices are local to the flex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactSide {
    Geom(usize),
    FlexVertex { flex: usize, vertex: usize },
    FlexElement { flex: usize, element: usize },
}

#[cfg(feature = "rust-engine")]
impl ContactSide {
    pub(crate) fn vertex_in_flex(self, id: usize) -> Option<usize> {
        match self {
            Self::FlexVertex { flex, vertex } if flex == id => Some(vertex),
            _ => None,
        }
    }
}

/// Contact geometry and solver inputs for Data::add_contact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactSpec {
    pub sides: [ContactSide; 2],
    pub position: [f64; 3],
    /// Orthonormal rows, normal from side 0 to side 1 followed by two tangents.
    pub frame: [[f64; 3]; 3],
    pub distance: f64,
    pub include_margin: f64,
    /// One of 1, 3, 4 or 6.
    pub dimension: usize,
    pub friction: [f64; 5],
    pub solref: [f64; 2],
    pub solreffriction: [f64; 2],
    pub solimp: [f64; 5],
    /// Adhesive pull. Solver contributions require an authored adhesive geom or pair.
    pub adhesion: f64,
    /// Tangential speeds and spin in the contact frame. The solver uses these
    /// only when the model has a geom with nonzero surface velocity.
    pub surface_velocity: [f64; 3],
    /// Retain the contact for inspection without generating solver rows.
    pub excluded: bool,
}

impl ContactSpec {
    pub fn new(
        sides: [ContactSide; 2],
        position: [f64; 3],
        frame: [[f64; 3]; 3],
        distance: f64,
    ) -> Self {
        Self {
            sides,
            position,
            frame,
            distance,
            include_margin: 0.,
            dimension: 3,
            friction: [1., 1., 0.005, 0.0001, 0.0001],
            solref: [0.02, 1.],
            solreffriction: [0.; 2],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.],
            adhesion: 0.,
            surface_velocity: [0.; 3],
            excluded: false,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        if !matches!(self.dimension, 1 | 3 | 4 | 6)
            || self.sides[0] == self.sides[1]
            || !self
                .position
                .iter()
                .chain(self.frame.iter().flatten())
                .chain(&self.friction)
                .chain(&self.solref)
                .chain(&self.solreffriction)
                .chain(&self.solimp)
                .chain(&self.surface_velocity)
                .chain(&[self.distance, self.include_margin, self.adhesion])
                .all(|v| v.is_finite())
            || self.friction.iter().any(|&f| f < 0.)
            || self.adhesion < 0.
            || self.solimp[2] < 0.
            || self.solimp[4] < 1.
            || [self.solref, self.solreffriction]
                .iter()
                .any(|r| (r[0] > 0.) != (r[1] > 0.))
        {
            return Err("Invalid contact parameters".into());
        }
        let [n, u, v] = self.frame.map(nalgebra::Vector3::from);
        if [n, u, v]
            .iter()
            .any(|x| (x.norm_squared() - 1.).abs() > 1e-7)
            || (n.cross(&u) - v).norm() > 1e-7
            || n.dot(&u).abs() > 1e-7
        {
            return Err("Expected a right-handed orthonormal contact frame".into());
        }
        Ok(())
    }
}

/// A contact from the last collision pass, including contacts in the gap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactInfo {
    /// Geom IDs in contact order. A flex side has no geom ID.
    pub geoms: [Option<usize>; 2],
    /// Signed separation, negative for penetration.
    pub distance: f64,
    /// World-space contact midpoint.
    pub position: [f64; 3],
    /// World-space axes of the contact frame, normal first, then tangents.
    pub frame: [[f64; 3]; 3],
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Model};
    const BALL: &str = r#"<mujoco><option cone="pyramidal" tolerance="1e-13"/>
<worldbody><geom name="floor" type="plane" size="1 1 .1"/>
<body pos="0 0 .09"><freejoint/><geom name="ball" size=".1" mass="1"/></body></worldbody>
<contact><pair geom1="floor" geom2="ball" condim="6" gap=".02" adhesion="2.2"
 friction=".53 .67 .027 .003 .006"/></contact></mujoco>"#;

    #[test]
    fn solver_queries_and_pair_limits() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (options, sparse, pyramidal, dual) in [
            ("", false, true, false),
            (r#"jacobian="dense" solver="PGS""#, false, true, true),
            (
                r#"jacobian="sparse" cone="elliptic" noslip_iterations="2""#,
                true,
                false,
                true,
            ),
        ] {
            let xml = format!(
                r#"<mujoco><option {options}/><worldbody>
                <geom type="box" size=".1 .1 .1"/><geom type="capsule" size=".1 .2"/>
                </worldbody></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            assert_eq!(
                (model.is_sparse(), model.is_pyramidal(), model.is_dual()),
                (sparse, pyramidal, dual)
            );
            assert_eq!(model.max_contact(0, 0, false), Some(8));
            assert_eq!(model.max_contact(0, 1, true), Some(4));
            assert_eq!(model.max_contact(1, 1, false), Some(2));
            assert_eq!(model.max_contact(2, 0, false), None);
            assert_eq!(model.max_contact(0, usize::MAX, true), None);
        }
        let body = r#"<body><freejoint/><geom size=".1"/></body>"#;
        for count in [9, 10] {
            let xml = format!(
                "<mujoco><worldbody>{}</worldbody></mujoco>",
                body.repeat(count)
            );
            assert_eq!(
                Model::from_xml(&xml, &Assets::new()).unwrap().is_sparse(),
                count == 10
            );
        }
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn pair_limits_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (flags, points) in [
            ("", 7),
            (r#"multiccd="disable""#, 75),
            (r#"nativeccd="disable""#, 0),
        ] {
            let xml = format!(
                r#"<mujoco>
            <option sdf_initpoints="{points}"><flag {flags}/></option>
            <asset>
              <mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
              <hfield name="terrain" nrow="2" ncol="2" size=".3 .4 .15 .08" elevation="0 1 .5 .3"/>
            </asset>
            <worldbody>
              <geom type="plane" size="1 1 .1"/><geom type="hfield" hfield="terrain"/>
              <geom type="sphere" size=".1"/><geom type="capsule" size=".1 .2"/>
              <geom type="ellipsoid" size=".1 .2 .3"/><geom type="cylinder" size=".1 .2"/>
              <geom type="box" size=".1 .2 .3"/><geom type="mesh" mesh="tet"/>
              <geom type="sdf" mesh="tet"/>
            </worldbody></mujoco>"#
            );
            let rust = Model::from_xml(&xml, &Assets::new()).unwrap();
            let native = crate::backends::native::Model::from_xml(&xml, &Assets::new()).unwrap();
            assert_eq!(rust.geoms().len(), 9);
            for a in 0..9 {
                for b in 0..9 {
                    for margin in [false, true] {
                        assert_eq!(
                            rust.max_contact(a, b, margin),
                            native.max_contact(a, b, margin),
                            "{flags} {a} {b} {margin}"
                        );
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
    fn detected_contact_parameters_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (height, adhesion) in [(".09", "2.2"), (".11", "2.2"), (".11", "0")] {
            let xml = BALL
                .replace(".09", height)
                .replace("2.2", adhesion)
                .replace(
                    "condim=",
                    r#"solreffriction=".03 .7" solref=".04 .8" condim="#,
                );
            let xml = xml.replace(
                r#"type="plane""#,
                r#"type="plane" surfacevel=".13 -.24 0 0 0 .35""#,
            );
            let mut rust = Model::from_xml(&xml, &Assets::new())
                .unwrap()
                .make_data()
                .unwrap();
            let mut native = crate::backends::native::Model::from_xml(&xml, &Assets::new())
                .unwrap()
                .make_data()
                .unwrap();
            rust.forward().unwrap();
            native.forward().unwrap();
            for rebuild in [false, true] {
                if rebuild {
                    rust.make_constraint().unwrap();
                    native.make_constraint().unwrap();
                } else {
                    rust.collision().unwrap();
                    native.collision().unwrap();
                    assert_eq!(rust.nefc(), 0);
                    assert_eq!(native.nefc(), 0);
                }
                let a = rust.contact_spec(0).unwrap();
                let b = native.contact_spec(0).unwrap();
                assert_eq!(a.sides, b.sides);
                assert_eq!(a.dimension, b.dimension);
                assert_eq!(a.excluded, b.excluded);
                assert_eq!(a.friction, b.friction);
                assert_eq!(a.solref, b.solref);
                assert_eq!(a.solreffriction, b.solreffriction);
                assert_eq!(a.solimp, b.solimp);
                assert_eq!(a.include_margin, b.include_margin);
                assert_eq!(a.adhesion, b.adhesion);
                assert!(a.surface_velocity.iter().any(|value| *value != 0.));
                for (actual, expected) in a.surface_velocity.into_iter().zip(b.surface_velocity) {
                    assert!((actual - expected).abs() < 1e-12);
                }
                assert_eq!(rust.contact_row_range(0), native.contact_row_range(0));
            }
        }
    }

    #[test]
    fn rigid_contact_sensor_reads_body_velocity_before_constraint_assembly() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = BALL.replace(
            "</mujoco>",
            r#"<sensor><contact geom1="floor" geom2="ball" data="found linvel angvel"/></sensor></mujoco>"#,
        );
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                data.qvel_mut()[2] = -0.25;
                data.qvel_mut()[5] = 0.5;
                data.forward().unwrap();
                let expected = [1., -0.25, 0., 0., 0.5, 0., 0.];
                assert_eq!(data.sensor(0).unwrap(), &expected);
                data.collision().unwrap();
                assert_eq!(data.nefc(), 0);
                data.qvel_mut().fill(0.);
                data.evaluate_sensor_stage(crate::SensorStage::Velocity).unwrap();
                assert_eq!(data.sensor(0).unwrap(), &expected);
            }};
        }
        let assets = Assets::new();
        check!(Model::from_xml(&xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(&xml, &assets).unwrap());
        }
    }

    #[test]
    fn constraint_rebuild_does_not_discover_new_flex_contacts() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><worldbody>
            <geom type="plane" size="0 0 .1"/>
            <body name="a" pos="-.1 0 1"><joint type="slide"/>
                <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
            <body name="b" pos=".15 0 1"><joint type="slide"/>
                <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
            </worldbody><deformable>
            <flex name="line" dim="1" body="a b" element="0 1" radius=".035">
                <contact condim="1"/>
            </flex></deformable></mujoco>"#;
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                data.forward().unwrap();
                assert_eq!((data.ncon(), data.nefc()), (0, 0));
                data.qpos_mut().fill(-0.98);
                data.fwd_kinematics().unwrap();
                data.make_constraint().unwrap();
                assert_eq!((data.ncon(), data.nefc()), (0, 0));
                data.collision().unwrap();
                assert!(data.ncon() > 0);
                let contacts: Vec<_> = (0..data.ncon()).map(|id| data.contact(id)).collect();
                data.make_constraint().unwrap();
                assert!(data.nefc() > 0);
                let rows = data.nefc();
                data.qpos_mut().fill(0.);
                data.fwd_kinematics().unwrap();
                for _ in 0..2 {
                    data.make_constraint().unwrap();
                    assert_eq!(data.ncon(), contacts.len());
                    assert_eq!(data.nefc(), rows);
                    for (id, &contact) in contacts.iter().enumerate() {
                        assert_eq!(data.contact(id), contact);
                    }
                }
                data.collision().unwrap();
                assert_eq!((data.ncon(), data.nefc()), (0, 0));
            }};
        }
        let assets = Assets::new();
        check!(Model::from_xml(xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    fn collision_invalidates_rows_until_rebuilt() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let flex = r#"<mujoco><worldbody>
            <geom type="plane" size="0 0 .1"/>
            <body name="a" pos="-.1 0 .023"><joint type="slide"/>
                <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
            <body name="b" pos=".15 0 .029"><joint type="slide"/>
                <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
            </worldbody><deformable>
            <flex name="line" dim="1" body="a b" element="0 1" radius=".035">
                <contact condim="1"/>
            </flex></deformable></mujoco>"#;
        for xml in [BALL, flex] {
            let model = Model::from_xml(xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            let full = data.try_clone().unwrap();
            assert!(full.nefc() > 0 && full.ncon() > 0);
            let initial = data.state(crate::StateMask::INTEGRATION);
            data.fwd_kinematics().unwrap();
            data.make_m().unwrap();
            data.factor_m().unwrap();
            assert_eq!(data.full_m(), full.full_m());
            let rhs = vec![1.; data.qvel().len()];
            let solved = data.solve_m(&rhs).unwrap();
            for value in data.mul_m(&solved).unwrap() {
                assert!((value - 1.).abs() < 1e-9);
            }
            let solved_force = full.qfrc_constraint();
            assert!(solved_force.iter().any(|value| *value != 0.));
            for _ in 0..2 {
                data.collision().unwrap();
                assert_eq!(data.qfrc_constraint(), solved_force);
                assert_eq!(data.state(crate::StateMask::INTEGRATION), initial);
                assert_eq!(data.ncon(), full.ncon());
                assert_eq!(data.nefc(), 0);
                assert!(data.efc_force().is_empty());
                assert!(data.islands().is_empty());
                for i in 0..data.ncon() {
                    assert_eq!(data.contact(i), full.contact(i));
                    assert_eq!(data.contact_spec(i), full.contact_spec(i));
                    assert_eq!(data.contact_row_range(i), None);
                    assert!(full.contact_row_range(i).is_some());
                    assert_eq!(data.contact_force(i), [0.; 6]);
                }
                data.make_constraint().unwrap();
                assert_eq!(data.nefc(), full.nefc());
                assert_eq!(data.islands(), full.islands());
                assert_eq!(
                    data.mul_jac_vec(&rhs).unwrap(),
                    full.mul_jac_vec(&rhs).unwrap()
                );
            }
            let mut q = data.state(crate::State::Position);
            if xml == BALL {
                q[2] = 2.;
            } else {
                q.fill(2.);
            }
            data.set_state(crate::State::Position, &q).unwrap();
            data.fwd_kinematics().unwrap();
            data.collision().unwrap();
            assert_eq!(data.ncon(), 0);
            assert_eq!(data.nefc(), 0);
        }
    }

    #[test]
    fn explicit_fixed_pair_tracks_mocap_and_solver_exclusions() {
        use crate::view::DataView;
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (extra, excluded) in [
            ("", false),
            (
                r#"<body><joint/><geom size=".1" pos="3 0 0"/></body>"#,
                true,
            ),
        ] {
            let xml = format!(
                r#"<mujoco><worldbody>
                <geom name="a" size=".1"/>
                <body mocap="true" pos=".1 0 0"><geom name="b" size=".1"/></body>
                {extra}</worldbody><contact><pair geom1="a" geom2="b"/></contact></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut d = model.make_data().unwrap();
            let check = |d: &crate::Data| {
                assert_eq!(d.ncon(), 1);
                assert_eq!(d.contacts()[0].exclude, excluded);
                assert!(d.constraint_rows().is_empty());
            };
            d.forward().unwrap();
            check(&d);
            d.step1().unwrap();
            check(&d);
            d.step2().unwrap();
            check(&d);
            d.mocap_pos_mut()[0] = 1.;
            d.forward().unwrap();
            assert!(d.contacts().is_empty());
        }
    }

    #[test]
    fn staged_collision_uses_current_velocity_for_speculative_sweeps() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option timestep=".01" gravity="0 0 0"><flag speculative="enable"/></option>
            <worldbody>
                <body><geom type="box" size=".015 .18 .22"/></body>
                <body pos=".45 0 0"><freejoint/><geom type="sphere" size=".04"/></body>
            </worldbody>
        </mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        for pass in [
            crate::Data::collision,
            crate::Data::fwd_position,
            crate::Data::inv_position,
            crate::Data::step1,
        ] {
            let mut data = model.make_data().unwrap();
            data.fwd_kinematics().unwrap();
            data.qvel_mut()[0] = -50.;
            pass(&mut data).unwrap();
            assert_eq!(data.ncon(), 1);
            assert_eq!(data.time(), 0.);

            // Prime the velocity-stage cache with the approaching velocity,
            // then reverse qvel without refreshing that cache.
            data.forward().unwrap();
            data.qvel_mut()[0] = 50.;
            pass(&mut data).unwrap();
            assert_eq!(data.ncon(), 0);
        }
    }

    #[test]
    fn non_tree_collision_paths_do_not_apply_leaf_bounds() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (midphase, pair, expected) in [
            ("enable", "", 0),
            ("disable", "", 1),
            ("enable", r#"<contact><pair geom1="floor" geom2="ball"/></contact>"#, 1),
        ] {
            // The test point is beyond the finite x extent used by the
            // collision BVH, but still lies on the infinite plane.
            let xml = format!(
                r#"<mujoco><option><flag midphase="{midphase}"/></option>
                <worldbody>
                    <geom name="floor" type="plane" size="0 0 .1"/>
                    <geom size=".1" pos="0 0 -3"/>
                    <body pos="2e10 0 .05"><freejoint/><geom name="ball" size=".1"/></body>
                </worldbody>{pair}</mujoco>"#
            );
            let mut data = Model::from_xml(&xml, &Assets::new()).unwrap().make_data().unwrap();
            data.forward().unwrap();
            assert_eq!(data.ncon(), expected, "{midphase} {pair}");
        }
    }

    #[test]
    fn predefined_world_pair_requires_another_body_or_flex() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (body, expected) in [("", 0), (r#"<body mocap="true"/>"#, 1)] {
            let xml = format!(
                r#"<mujoco><worldbody>
                    <geom name="a" size=".1" contype="0" conaffinity="0"/>
                    <geom name="b" size=".1" pos=".1 0 0" contype="0" conaffinity="0"/>
                    {body}
                </worldbody><contact><pair geom1="a" geom2="b"/></contact></mujoco>"#
            );
            let assets = Assets::new();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let binary = model.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("pair.mjb", &binary, &assets).unwrap();
            for model in [&model, &imported] {
                let mut data = model.make_data().unwrap();
                data.collision().unwrap();
                assert_eq!(data.ncon(), expected);
                data.forward().unwrap();
                assert_eq!(data.ncon(), expected);
            }
        }
    }

    #[test]
    fn contacts_without_sensors() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let mut d = Model::from_xml(&BALL.replace("2.2", "0"), &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        assert_eq!(d.ncon(), 0);
        d.forward().unwrap();
        assert_eq!(d.ncon(), 1);
        let c = d.contact(0).unwrap();
        assert_eq!(c.geoms, [Some(0), Some(1)]);
        assert_eq!(c.frame[0], [0., 0., 1.]);
        assert!((c.distance + 0.01).abs() < 1e-10);
        assert!(d.contact_force(0)[0] > 0.);
        assert!(d.contact(1).is_none());
        assert_eq!(d.contact_force(usize::MAX), [0.; 6]);
        d.qpos_mut()[2] = 0.11;
        d.forward().unwrap();
        assert!(d.contact(0).unwrap().distance > 0.);
        assert_eq!(d.contact_force(0), [0.; 6]);
        d.reset();
        assert_eq!(d.ncon(), 0);
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn contact_frame_and_wrench_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for cone in ["pyramidal", "elliptic"] {
            for dim in [1, 3, 4, 6] {
                let xml = BALL
                    .replace("pyramidal", cone)
                    .replace("condim=\"6\"", &format!("condim=\"{dim}\""));
                let mut a = Model::from_xml(&xml, &Assets::new())
                    .unwrap()
                    .make_data()
                    .unwrap();
                let mut b = crate::backends::native::Model::from_xml(&xml, &Assets::new())
                    .unwrap()
                    .make_data()
                    .unwrap();
                let v = [0.12, -0.23, -0.03, 0.31, 0.52, -0.64];
                a.qvel_mut().copy_from_slice(&v);
                b.qvel_mut().copy_from_slice(&v);
                a.forward().unwrap();
                b.forward().unwrap();
                assert_eq!(a.ncon(), b.ncon());
                let x = a.contact(0).unwrap();
                let y = b.contact(0).unwrap();
                assert_eq!(x.frame, y.frame);
                assert_eq!(x.geoms, y.geoms);
                for (u, w) in x
                    .position
                    .into_iter()
                    .zip(y.position)
                    .chain(a.contact_force(0).into_iter().zip(b.contact_force(0)))
                {
                    assert!(
                        (u - w).abs() < 1e-5 * (1. + w.abs()),
                        "{cone} {dim}: {u} vs {w}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod injection_tests {
    use crate::{Assets, ContactSide::*, ContactSpec, Model};
    const FRAME: [[f64; 3]; 3] = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]];
    const RIGID: &str = r#"<mujoco><option cone="elliptic"/>
      <worldbody><geom type="plane" size="1 1 .1"/>
      <body pos="0 0 .5"><freejoint/><geom size=".1" mass="1"/></body>
      </worldbody></mujoco>"#;

    #[test]
    fn constraint_arena_overflow_keeps_contacts_and_drops_rows() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = RIGID.replace(
            r#"<mujoco><option cone="elliptic"/>"#,
            r#"<mujoco><size memory="1024"/><option cone="pyramidal"/>"#,
        );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        let contact = ContactSpec::new([Geom(0), Geom(1)], [0., 0., 0.4], FRAME, -0.01);
        assert_eq!(data.add_contact(contact).unwrap(), 0);
        data.make_constraint().unwrap();
        assert_eq!(data.ncon(), 1);
        assert_eq!(data.nefc(), 0);
        assert_eq!(data.contact_row_range(0), None);
        let warning = data.warning(crate::WarningKind::ConstraintFull);
        assert_eq!((warning.count, warning.last_info), (1, 1024));
    }

    #[test]
    fn arena_overflow_preserves_last_generalized_constraint_force() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = RIGID
            .replace("<mujoco>", r#"<mujoco><size memory="8192"/>"#)
            .replace(r#"cone="elliptic""#, r#"cone="pyramidal" jacobian="dense""#)
            .replace("0 0 .5", "0 0 .09");
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                data.forward().unwrap();
                let solved = data.qfrc_constraint();
                assert!(solved.iter().any(|&value| value != 0.));
                assert_eq!(data.ncon(), 1);
                let mut contact = ContactSpec::new([Geom(0), Geom(1)], [0.; 3], FRAME, -0.01);
                contact.dimension = 6;
                for id in 1..=4 {
                    assert_eq!(data.add_contact(contact).unwrap(), id);
                }
                data.make_constraint().unwrap();
                assert_eq!((data.ncon(), data.nefc()), (5, 0));
                let warning = data.warning(crate::WarningKind::ConstraintFull);
                assert_eq!((warning.count, warning.last_info), (1, 8192));
                assert_eq!(data.qfrc_constraint(), solved);
                for id in 0..data.ncon() {
                    assert_eq!(data.contact_row_range(id), None);
                    assert_eq!(data.contact_force(id), [0.; 6]);
                }
                let result = data.constraint_update(&[], false).unwrap();
                assert_eq!(result.cost, 0.);
                assert!(result.states.is_empty());
                assert_eq!(data.qfrc_constraint(), solved);
                let mut inverse = data.try_clone().unwrap();
                let acceleration = inverse.qacc().to_vec();
                inverse.inv_constraint().unwrap();
                assert_eq!(inverse.qacc(), acceleration);
                assert!(inverse.qfrc_constraint().iter().all(|&value| value == 0.));

                data.fwd_velocity().unwrap();
                data.fwd_actuation().unwrap();
                data.fwd_acceleration().unwrap();
                let smooth = data.qacc_smooth().to_vec();
                data.fwd_constraint().unwrap();
                assert_eq!(data.qacc(), smooth);
                assert!(data.qfrc_constraint().iter().all(|&value| value == 0.));
            }};
        }
        let assets = Assets::new();
        check!(Model::from_xml(&xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(&xml, &assets).unwrap());
        }
    }

    #[test]
    fn ball_limit_with_margin_at_identity_uses_native_fallback_axis() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for jacobian in ["dense", "sparse"] {
            let xml = format!(
                r#"<mujoco><compiler angle="radian"/>
                  <option jacobian="{jacobian}" gravity="0 0 0"/>
                  <worldbody><body>
                    <joint type="ball" limited="true" range="0 .1" margin=".2"/>
                    <geom size=".1" mass="1"/>
                  </body></worldbody>
                </mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            let (sin, cos) = 0.05_f64.sin_cos();
            for (quaternion, expected, position) in [
                ([1., 0., 0., 0.], [-1., 0., 0.], -0.1),
                ([-1., 0., 0., 0.], [-1., 0., 0.], -0.1),
                ([cos, 0., 0., sin], [0., 0., -1.], -0.2),
                ([-cos, 0., 0., -sin], [0., 0., -1.], -0.2),
            ] {
                data.set_state(crate::State::Position, &quaternion).unwrap();
                data.fwd_position().unwrap();
                assert_eq!(data.nefc(), 1, "{jacobian}, {quaternion:?}");
                assert_eq!(data.constraint_jacobian().to_dense(), expected);
                let row = data.constraint_rows()[0];
                assert_eq!(row.source, crate::ConstraintSource::JointLimit(0));
                assert!((row.position_error - position).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn dense_zero_flex_rows_still_reserve_arena_space() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let equalities = r#"<flex flex="line" active="false"/>"#.repeat(80);
        for (memory, warning) in [(4000, 1), (16000, 0)] {
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                <option jacobian="dense"><flag contact="disable" island="disable"/></option>
                <worldbody>
                  <body name="a"><joint type="slide" axis="0 0 1"/><geom size=".02" mass="1"/></body>
                  <body name="b" pos="1 0 0"><joint type="slide" axis="0 0 1"/><geom size=".02" mass="1"/></body>
                </worldbody>
                <deformable><flex name="line" dim="1" body="a b" element="0 1" radius=".01"/></deformable>
                <equality>{equalities}</equality></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.set_state(crate::State::EqualityActive, &[1.; 80]).unwrap();
            data.fwd_position().unwrap();
            assert_eq!(data.nefc(), 0);
            assert_eq!(data.warning(crate::WarningKind::ConstraintFull).count, warning);
        }
    }

    #[test]
    fn spatial_equality_keeps_zero_axes_of_a_nonzero_block() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for jacobian in ["dense", "sparse"] {
            let xml = format!(
                r#"<mujoco><option jacobian="{jacobian}"/>
                <worldbody><site name="anchor"/>
                  <body><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/><site name="point"/></body>
                </worldbody>
                <equality><connect site1="anchor" site2="point"/></equality>
                </mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.set_state(crate::State::Position, &[0.1]).unwrap();
            data.fwd_position().unwrap();
            assert_eq!(data.nefc(), 3, "{jacobian}");
            assert_eq!(data.constraint_rows().len(), 3);
        }
    }

    #[test]
    fn flex_edge_equality_retains_zero_rows_only_in_sparse_mode() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (jacobian, rest_rows) in [("sparse", 1), ("dense", 0)] {
            let xml = format!(
                r#"<mujoco><option jacobian="{jacobian}"><flag contact="disable"/></option>
                <worldbody>
                  <body name="a"><joint type="slide" axis="0 0 1"/><geom size=".02" mass="1"/></body>
                  <body name="b" pos="1 0 0"><joint type="slide" axis="0 0 1"/><geom size=".02" mass="1"/></body>
                </worldbody>
                <deformable><flex name="line" dim="1" body="a b" element="0 1" radius=".01"/></deformable>
                <equality><flex flex="line"/></equality>
                </mujoco>"#
            );
            let source = Model::from_xml(&xml, &Assets::new()).unwrap();
            let compiled = source.to_hermetic_mjb().unwrap();
            let reloaded = Model::from_bytes("edge.mjb", &compiled, &Assets::new()).unwrap();
            for model in [&source, &reloaded] {
                let mut data = model.make_data().unwrap();
                data.fwd_position().unwrap();
                assert_eq!(data.nefc(), rest_rows, "{jacobian}");
                data.set_state(crate::State::Position, &[0., 0.1]).unwrap();
                data.fwd_position().unwrap();
                assert_eq!(data.nefc(), 1, "{jacobian}");
            }
        }
    }

    #[test]
    fn flex_strain_uses_structural_columns_and_cell_workspace() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (memory, rows, warning, error) in [
            (5000, 0, 1, None),
            (16000, 0, 0, Some("stack overflow at flex strain equality")),
            (24000, 18, 0, None),
        ] {
            // Native's default runtime error handler terminates the process.
            if error.is_some() && !cfg!(feature = "rust-engine") {
                continue;
            }
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option jacobian="sparse"><flag island="disable" contact="disable"/></option>
                  <worldbody>
                    <flexcomp name="soft" type="box" dim="3" count="3 3 3" spacing=".1 .1 .1"
                              dof="trilinear" cellcount="1 1 1">
                      <edge equality="strain"/>
                    </flexcomp>
                  </worldbody>
                </mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            let result = data.fwd_position();
            if let Some(error) = error {
                assert!(result.unwrap_err().contains(error), "memory={memory}");
            } else {
                result.unwrap();
            }
            assert_eq!(data.nefc(), rows, "memory={memory}");
            assert_eq!(data.warning(crate::WarningKind::ConstraintFull).count, warning);
        }
    }

    #[test]
    fn weighted_flex_contact_stack_overflow_preserves_earlier_rows() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let bodies: String = [("a", "-.2 -.2 0"), ("b", ".2 -.2 0"), ("c", "0 .2 0")]
            .into_iter().map(|(name, pos)| format!(
                r#"<body name="{name}" pos="{pos}"><joint name="j{name}" type="slide" axis="1 0 0"/>
                    <joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
                    <geom size=".02" mass="1" contype="0" conaffinity="0"/>
                </body>"#
            )).collect();
        let equalities = r#"<joint joint1="ja" active="false"/>"#.repeat(150);
        for (memory, fits) in [(28000, false), (28500, true)] {
            // Native's default runtime error handler terminates the process.
            if !fits && !cfg!(feature = "rust-engine") {
                continue;
            }
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option jacobian="sparse"><flag island="disable"/></option>
                  <worldbody><body pos="0 0 1"><freejoint/><geom size=".08" mass="1"/></body>{bodies}</worldbody>
                  <deformable><flex name="f" dim="2" body="a b c" element="0 1 2" radius=".02">
                    <contact contype="1" conaffinity="1" selfcollide="none"/>
                  </flex></deformable>
                  <equality>{equalities}</equality></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            let mut positions = [0.; 16];
            positions[2] = 0.05;
            positions[3] = 1.;
            data.set_state(crate::State::Position, &positions).unwrap();
            data.set_state(crate::State::EqualityActive, &[1.; 150]).unwrap();
            let result = data.fwd_position();
            if fits {
                result.unwrap();
            } else {
                assert!(result.unwrap_err().contains("stack overflow at mj_jacSum"));
            }
            assert_eq!(data.ncon(), 1);
            assert_eq!(data.nefc(), if fits { 154 } else { 150 });
            assert_eq!(data.contact_row_range(0), fits.then_some(150..154));
            assert_eq!(data.warning(crate::WarningKind::ConstraintFull).count, 0);
        }
    }

    #[test]
    fn constraint_instantiation_reports_stack_exhaustion_after_reserving_rows() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (memory, rows, warning, error) in [
            (1400, 0, 1, None),
            (1500, 0, 0, Some("stack overflow at mj_instantiateFriction")),
            (1800, 0, 0, Some("stack overflow at mj_instantiateContact")),
            (2700, 4, 0, None),
        ] {
            // Native's default runtime error handler terminates the process.
            if error.is_some() && !cfg!(feature = "rust-engine") {
                continue;
            }
            let xml = RIGID.replace(
                r#"<mujoco><option cone="elliptic"/>"#,
                &format!(r#"<mujoco><size memory="{memory}"/><option><flag island="disable"/></option>"#),
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.set_state(crate::State::Position, &[0., 0., 0.08, 1., 0., 0., 0.]).unwrap();
            let result = data.fwd_position();
            if let Some(error) = error {
                assert!(result.unwrap_err().contains(error), "memory={memory}");
            } else {
                result.unwrap();
            }
            assert_eq!(data.ncon(), 1);
            assert_eq!(data.nefc(), rows, "memory={memory}");
            assert_eq!(data.contact_row_range(0), (rows != 0).then_some(0..rows));
            assert_eq!(data.warning(crate::WarningKind::ConstraintFull).count, warning);
        }
    }

    #[test]
    fn discrete_projection_reports_numeric_stack_exhaustion_after_step1() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let equalities = r#"<joint joint1="j" active="false"/>"#.repeat(40);
        for (memory, fits) in [(27500, false), (30000, true)] {
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option integrator="discrete" timestep=".002" solver="PGS" jacobian="sparse">
                    <flag island="disable"/>
                  </option>
                  <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
                  <equality>{equalities}</equality></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.set_state(crate::State::EqualityActive, &[1.; 40]).unwrap();
            data.step1().unwrap();
            assert_eq!(data.nefc(), 40);
            assert_eq!(data.time(), 0.);
            // Native's default runtime error handler terminates the process.
            if fits {
                data.step2().unwrap();
                assert_eq!(data.time(), 0.002);
            } else if cfg!(feature = "rust-engine") {
                let error = "stack overflow at mju_sqrMatTDSparseNumeric";
                assert!(data.step2().unwrap_err().contains(error));
                assert_eq!(data.time(), 0.);
                assert_eq!(data.nefc(), 40);
                assert!(data.forward().unwrap_err().contains(error));
            }
        }
    }

    #[test]
    fn sparse_projection_distinguishes_arena_and_stack_exhaustion() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let equalities = r#"<joint joint1="j" active="false"/>"#.repeat(40);
        for (memory, rows, warning, error) in [
            (26450, 0, 1, None),
            (27000, 40, 0, Some("stack overflow at mju_sqrMatTDSparseSymbolic")),
            (27500, 40, 0, Some("stack overflow at mju_sqrMatTDSparseNumeric")),
            (35000, 40, 0, None),
        ] {
            // Native's default runtime error handler terminates the process.
            if error.is_some() && !cfg!(feature = "rust-engine") {
                continue;
            }
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option solver="PGS" jacobian="sparse"><flag island="disable"/></option>
                  <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
                  <equality>{equalities}</equality></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.set_state(crate::State::EqualityActive, &[1.; 40]).unwrap();
            let result = data.fwd_position();
            if let Some(error) = error {
                assert!(result.unwrap_err().contains(error), "memory={memory}");
            } else {
                result.unwrap();
            }
            assert_eq!(data.nefc(), rows, "memory={memory}");
            assert_eq!(data.warning(crate::WarningKind::ConstraintFull).count, warning);
        }
    }

    #[test]
    fn discrete_flex_island_lists_respect_the_configured_arena() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let bodies: String = (0..40).map(|i| {
            format!(r#"<body pos="{i} 0 0"><joint name="j{i}"/><geom size=".02" mass="1"/></body>"#)
        }).collect();
        let equalities: String = (0..40).map(|i| {
            format!(r#"<joint joint1="j{i}" active="false"/>"#)
        }).collect();
        for (memory, forward, rows, warning, error) in [
            (12500, true, 0, 1, None),
            (12600, true, 40, 0, Some("stack overflow at mj_island")),
            (13200, false, 40, 0, None),
            (13200, true, 40, 0, Some("arena overflow in implicit effective metric")),
            (13500, true, 40, 0, None),
        ] {
            // Native's default runtime error handler terminates the process.
            if error.is_some() && !cfg!(feature = "rust-engine") {
                continue;
            }
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option integrator="discrete" jacobian="sparse"><flag contact="disable"/></option>
                  <worldbody>{bodies}</worldbody>
                  <deformable><flex name="sheet" dim="2" body="world"
                      vertex="0 0 0 .1 0 0 0 .1 0" element="0 1 2">
                    <contact contype="0" conaffinity="0"/>
                  </flex></deformable>
                  <equality>{equalities}</equality></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.set_state(crate::State::EqualityActive, &[1.; 40]).unwrap();
            let result = if forward { data.fwd_position() } else { data.inv_position() };
            if let Some(error) = error {
                assert!(result.unwrap_err().contains(error));
            } else {
                result.unwrap();
            }
            assert_eq!(data.nefc(), rows, "memory={memory}");
            assert_eq!(data.warning(crate::WarningKind::ConstraintFull).count, warning);
        }
    }

    #[test]
    fn interpolated_flex_stiffness_counts_shared_node_storage() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let equalities = r#"<joint joint1="j" active="false"/>"#.repeat(100);
        for (memory, fits) in [(90000, false), (240000, true)] {
            // Native's default runtime error handler terminates the process.
            if !fits && !cfg!(feature = "rust-engine") {
                continue;
            }
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option integrator="discrete" jacobian="sparse"><flag contact="disable" island="disable"/></option>
                  <worldbody>
                    <body><joint name="j"/><geom size=".1"/></body>
                    <flexcomp name="soft" type="box" dim="3" count="5 5 5" spacing=".1 .1 .1"
                              dof="trilinear" cellcount="3 3 3">
                      <contact contype="0" conaffinity="0"/>
                      <elasticity young="370" poisson=".27"/>
                    </flexcomp>
                  </worldbody>
                  <equality>{equalities}</equality></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.set_state(crate::State::EqualityActive, &[1.; 100]).unwrap();
            let result = data.inv_position();
            if fits {
                result.unwrap();
            } else {
                assert!(result.unwrap_err().contains("arena overflow in implicit effective metric"));
            }
            assert_eq!(data.nefc(), 100);
        }
    }

    #[test]
    fn flex_stiffness_counts_structural_arena_entries() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for (articulated, mixed, tight, roomy, error) in [
            (false, false, 16000, 23000, "arena overflow in implicit effective metric"),
            (true, false, 18000, 37000, "arena overflow in general flex stiffness assembly"),
            (false, true, 30000, 40000, ""),
        ] {
            let mut bodies = String::new();
            let mut vertices = Vec::new();
            let mut elements = Vec::new();
            let count = if articulated { 10 } else { 20 };
            for i in 0..count {
                let angle = i as f64 * std::f64::consts::TAU / (count - 1) as f64;
                let (x, y) = if i == 0 { (0., 0.) } else { (angle.cos(), angle.sin()) };
                let joints = if articulated {
                    "<freejoint/>".into()
                } else {
                    format!(r#"<joint name="j{i}" type="slide" axis="1 0 0"/>
                        <joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>"#)
                };
                bodies.push_str(&format!(
                    r#"<body name="v{i}" pos="{x} {y} .15">
                        {joints}<geom size=".02" mass="1" contype="0" conaffinity="0"/>
                    </body>"#
                ));
                vertices.push(format!("v{i}"));
                if i > 0 {
                    elements.push(format!("0 {i} {}", i % (count - 1) + 1));
                }
            }
            if articulated {
                bodies.push_str(r#"<body pos="2 2 2"><joint name="j0"/>
                    <geom size=".02" contype="0" conaffinity="0"/></body>"#);
            }
            let vertices = vertices.join(" ");
            let elements = elements.join(" ");
            let equalities = r#"<joint joint1="j0" active="false"/>"#.repeat(40);
            let stretch = r#"<elasticity elastic2d="stretch" young="1000" poisson=".2" thickness=".01"/>"#;
            let mut extra_flex = String::new();
            let mut cases = if mixed {
                for (i, [x, y]) in [[0, 0], [1, 0], [0, 1]].into_iter().enumerate() {
                    bodies.push_str(&format!(r#"<body name="w{i}" pos="{x} {y} 1">
                        <freejoint/><geom size=".02" mass="1" contype="0" conaffinity="0"/>
                    </body>"#));
                }
                extra_flex = format!(r#"<flex name="free" dim="2" body="w0 w1 w2" element="0 1 2" radius=".04">
                    <contact contype="0" conaffinity="0"/>{stretch}
                </flex>"#);
                vec![(stretch, tight, true, true, 1), (stretch, roomy, true, true, 0)]
            } else {
                vec![
                    ("", tight, true, false, 0),
                    (stretch, tight, false, false, 0),
                    (stretch, roomy, true, false, 0),
                ]
            };
            if !articulated && !mixed {
                cases.extend([(stretch, 23000, true, true, 1), (stretch, 40000, true, true, 0)]);
            }
            for (elasticity, memory, fits, forward, warnings) in cases {
                // Native's default runtime error handler terminates the process.
                if !fits && !cfg!(feature = "rust-engine") {
                    continue;
                }
                let xml = format!(
                    r#"<mujoco><size memory="{memory}"/>
                      <option integrator="discrete" jacobian="sparse"><flag contact="disable" island="disable"/></option>
                      <worldbody>{bodies}</worldbody>
                      <deformable><flex name="sheet" dim="2" body="{vertices}" element="{elements}" radius=".04">
                        <contact contype="0" conaffinity="0"/>{elasticity}
                      </flex>{extra_flex}</deformable>
                      <equality>{equalities}</equality></mujoco>"#
                );
                let model = Model::from_xml(&xml, &Assets::new()).unwrap();
                let mut data = model.make_data().unwrap();
                data.set_state(crate::State::EqualityActive, &[1.; 40]).unwrap();
                let result = if forward { data.fwd_position() } else { data.inv_position() };
                if fits {
                    result.unwrap();
                } else {
                    assert!(result.unwrap_err().contains(error));
                }
                assert_eq!(data.nefc(), 40);
                assert_eq!(data.warning(crate::WarningKind::ConstraintFull).count, warnings);
            }
        }
    }

    #[test]
    fn passive_flex_contacts_count_packed_arena_storage() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let bodies: String = (0..12).map(|i| {
            let x = (i / 3) as f64 + if i % 3 == 1 { 0.2 } else { 0. };
            let y = if i % 3 == 2 { 0.2 } else { 0. };
            format!(
                r#"<body name="v{i}" pos="{x} {y} .15">
                    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
                    <joint type="slide" axis="0 0 1"/>
                    <geom size=".02" mass="1" contype="0" conaffinity="0"/>
                </body>"#
            )
        }).collect();
        let flexes: String = (0..4).map(|i| {
            let (a, b, c) = (3 * i, 3 * i + 1, 3 * i + 2);
            format!(
                r#"<flex dim="2" name="f{i}" body="v{a} v{b} v{c}" element="0 1 2" radius=".04">
                    <contact passive="true" selfcollide="none"/>
                </flex>"#
            )
        }).collect();
        for (jacobian, memory, fits) in
            [("sparse", 16000, true), ("dense", 16000, false), ("dense", 20000, true)]
        {
            // Native's default runtime error handler terminates the process.
            if !fits && !cfg!(feature = "rust-engine") {
                continue;
            }
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option integrator="discrete" jacobian="{jacobian}"><flag island="disable"/></option>
                  <worldbody><geom type="plane" size="0 0 .1"/>{bodies}</worldbody>
                  <deformable>{flexes}</deformable></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            let positions: [f64; 36] = std::array::from_fn(|i| if i % 3 == 2 { -0.13 } else { 0. });
            data.set_state(crate::State::Position, &positions).unwrap();
            let result = data.fwd_position();
            if fits {
                result.unwrap();
            } else {
                assert!(result.unwrap_err().contains("arena overflow in implicit effective metric"));
            }
            assert_eq!(data.ncon(), 12);
            assert_eq!(data.nefc(), 0);
        }
    }

    #[test]
    fn discrete_fluid_buffer_counts_articulated_inertia_entries() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let bodies: String = (0..30).map(|i| {
            format!(r#"<body pos="0 0 .2"><joint name="j{i}"/><geom size=".1"/>"#)
        }).collect::<String>() + &"</body>".repeat(30);
        let equalities = r#"<joint joint1="j29" active="false"/>"#.repeat(40);
        for (viscosity, memory, fits) in [(0, 24400, true), (1, 24400, false), (1, 24760, true)] {
            // Native's default runtime error handler terminates the process.
            if !fits && !cfg!(feature = "rust-engine") {
                continue;
            }
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option integrator="discrete" viscosity="{viscosity}" jacobian="dense">
                    <flag contact="disable" island="disable"/>
                  </option>
                  <worldbody>{bodies}</worldbody><equality>{equalities}</equality></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.set_state(crate::State::EqualityActive, &[1.; 40]).unwrap();
            let result = data.fwd_position();
            if fits {
                result.unwrap();
            } else {
                assert!(result.unwrap_err().contains("arena overflow in implicit effective metric"));
            }
            assert_eq!(data.nefc(), 40);
        }
    }

    #[test]
    fn discrete_effective_metric_reports_arena_overflow() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let equalities = r#"<joint joint1="j" active="false"/>"#.repeat(40);
        let tendons = r#"<fixed><joint joint="j" coef="1"/></fixed>"#.repeat(200);
        for (integrator, memory, fits) in
            [("Euler", 9000, true), ("discrete", 9000, false), ("discrete", 13000, true)]
        {
            // Native's default runtime error handler terminates the process.
            if !fits && !cfg!(feature = "rust-engine") {
                continue;
            }
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option integrator="{integrator}" iterations="0" jacobian="dense">
                    <flag island="disable"/>
                  </option>
                  <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
                  <equality>{equalities}</equality><tendon>{tendons}</tendon></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.set_state(crate::State::EqualityActive, &[1.; 40]).unwrap();
            let result = data.fwd_position();
            if fits {
                result.unwrap();
            } else {
                assert!(result.unwrap_err().contains("arena overflow in implicit effective metric"));
            }
            assert_eq!(data.nefc(), 40);
        }
    }

    #[test]
    fn constraint_island_storage_respects_the_configured_arena() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let equalities = r#"<joint joint1="j"/>"#.repeat(40);
        for (flag, memory, expected_rows, expected_islands) in
            [("disable", 8100, 40, 0), ("enable", 8100, 0, 0), ("enable", 12000, 40, 1)]
        {
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option iterations="0" jacobian="dense"><flag island="{flag}"/></option>
                  <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
                  <equality>{equalities}</equality></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.fwd_position().unwrap();
            assert_eq!(data.nefc(), expected_rows, "island={flag}, memory={memory}");
            assert_eq!(data.islands().len(), expected_islands);
            let warning = data.warning(crate::WarningKind::ConstraintFull);
            if expected_rows == 0 {
                assert_eq!((warning.count, warning.last_info), (1, memory));
            } else {
                assert_eq!(warning.count, 0);
            }
        }
    }

    #[test]
    fn dense_dual_projection_respects_the_configured_arena() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let equalities = r#"<joint joint1="j"/>"#.repeat(40);
        for (solver, memory, expected_rows) in
            [("Newton", 10000, 40), ("PGS", 10000, 0), ("PGS", 35000, 40)]
        {
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option solver="{solver}" jacobian="dense"><flag island="disable"/></option>
                  <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
                  <equality>{equalities}</equality></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.fwd_position().unwrap();
            assert_eq!(data.nefc(), expected_rows, "{solver} with {memory} bytes");
            let warning = data.warning(crate::WarningKind::ConstraintFull);
            if expected_rows == 0 {
                assert_eq!((warning.count, warning.last_info), (1, memory));
            } else {
                assert_eq!(warning.count, 0);
            }
        }
    }

    #[test]
    fn sparse_dual_projection_accounts_for_articulated_support() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let equalities = r#"<joint joint1="j"/>"#.repeat(20)
            + &r#"<joint joint1="k"/>"#.repeat(20);
        let second = r#"<body pos="0 0 1"><joint name="k"/><geom size=".1"/></body>"#;
        for (nested, memory, expected_rows) in
            [(false, 22000, 40), (true, 22000, 0), (true, 35000, 40)]
        {
            let (child, sibling) = if nested { (second, "") } else { ("", second) };
            let xml = format!(
                r#"<mujoco><size memory="{memory}"/>
                  <option solver="PGS" jacobian="sparse"><flag island="disable"/></option>
                  <worldbody><body><joint name="j"/><geom size=".1"/>{child}</body>{sibling}</worldbody>
                  <equality>{equalities}</equality></mujoco>"#
            );
            let model = Model::from_xml(&xml, &Assets::new()).unwrap();
            let mut data = model.make_data().unwrap();
            data.fwd_position().unwrap();
            assert_eq!(data.nefc(), expected_rows, "nested={nested}, memory={memory}");
            let warning = data.warning(crate::WarningKind::ConstraintFull);
            if expected_rows == 0 {
                assert_eq!((warning.count, warning.last_info), (1, memory));
            } else {
                assert_eq!(warning.count, 0);
            }
        }
    }

    #[test]
    fn automatic_collision_limits_contact_storage_to_the_arena() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let model = Model::from_xml(
            r#"<mujoco><size memory="2300"/><worldbody>
                <geom type="plane" size="0 0 .1"/>
                <body pos="0 0 .08"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
            </worldbody></mujoco>"#,
            &Assets::new(),
        )
        .unwrap();
        let mut data = model.make_data().unwrap();
        data.kinematics();
        for count in 1..=2 {
            data.collision().unwrap();
            assert_eq!(data.ncon(), 3);
            let warning = data.warning(crate::WarningKind::ContactFull);
            assert_eq!((warning.count, warning.last_info), (count, 4));
        }
    }

    #[test]
    fn contact_sensor_preserves_injected_contact_order_and_ties() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><worldbody>
            <geom size=".1" pos="0 0 2"/><geom size=".1" pos="0 0 4"/><geom size=".1" pos="0 0 6"/>
            </worldbody><sensor>
              <contact num="2" data="found pos"/>
              <contact num="2" data="found pos" reduce="mindist"/>
              <contact num="2" data="found force pos" reduce="maxforce"/>
            </sensor></mujoco>"#;
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                data.forward().unwrap();
                for (pair, x) in [([Geom(1), Geom(2)], 3.), ([Geom(0), Geom(1)], 1.)] {
                    let mut contact = ContactSpec::new(pair, [x, 0., 0.], FRAME, -0.01);
                    contact.excluded = true;
                    data.add_contact(contact).unwrap();
                }
                data.make_constraint().unwrap();
                data.evaluate_sensor_stage(crate::SensorStage::Position).unwrap();
                data.evaluate_sensor_stage(crate::SensorStage::Acceleration).unwrap();
                assert_eq!(data.sensor(0).unwrap(), &[2., 3., 0., 0., 2., 1., 0., 0.]);
                assert_eq!(data.sensor(1), data.sensor(0));
                assert_eq!(
                    data.sensor(2).unwrap(),
                    &[2., 0., 0., 0., 3., 0., 0., 2., 0., 0., 0., 1., 0., 0.]
                );
            }};
        }
        let assets = Assets::new();
        check!(Model::from_xml(xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    fn disabled_constraints_preserve_injected_static_contact_metadata() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = Assets::new();
        for flag in ["constraint", "contact"] {
            let xml = format!(
                r#"<mujoco><option><flag {flag}="disable"/></option>
                <worldbody><geom type="plane" size="1 1 .1"/>
                  <geom size=".1" pos="0 0 .5"/>
                  <body pos="1 0 1"><freejoint/><geom size=".1"/></body>
                </worldbody></mujoco>"#,
            );
            macro_rules! check {
                ($model:expr) => {{
                    let mut data = $model.make_data().unwrap();
                    data.forward().unwrap();
                    let contact = ContactSpec::new([Geom(0), Geom(1)], [0., 0., 0.], FRAME, -0.01);
                    let id = data.add_contact(contact).unwrap();
                    data.make_constraint().unwrap();
                    assert_eq!(data.contact_spec(id), Some(contact));
                    assert_eq!(data.contact_row_range(id), None);
                    assert_eq!(data.contact_force(id), [0.; 6]);
                }};
            }
            check!(Model::from_xml(&xml, &assets).unwrap());
            #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                check!(crate::backends::native::Model::from_xml(&xml, &assets).unwrap());
            }
        }
    }

    #[test]
    fn injecting_contact_invalidates_previously_solved_contact_force() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = RIGID.replace("0 0 .5", "0 0 .09");
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                data.forward().unwrap();
                assert_eq!(data.ncon(), 1);
                assert!(data.contact_force(0)[0] > 0.);
                let geometry = data.contact(0);
                let previous_force = data.qfrc_constraint();
                let mut spec = ContactSpec::new([Geom(1), Geom(0)], [0.; 3], FRAME, 0.);
                spec.excluded = true;
                assert_eq!(data.add_contact(spec).unwrap(), 1);
                assert_eq!(data.contact(0), geometry);
                assert_eq!(data.contact_row_range(0), None);
                assert_eq!(data.contact_force(0), [0.; 6]);
                assert_eq!(data.qfrc_constraint(), previous_force);
                data.make_constraint().unwrap();
                assert!(data.contact_row_range(0).is_some());
                assert_eq!(data.contact_row_range(1), None);
                assert_eq!(data.contact_force(1), [0.; 6]);
            }};
        }
        let assets = Assets::new();
        check!(Model::from_xml(&xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(&xml, &assets).unwrap());
        }
    }

    #[test]
    fn injected_contacts_respect_the_configured_arena() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = RIGID.replace("<mujoco>", r#"<mujoco><size memory="1024"/>"#);
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let compiled = model.to_hermetic_mjb().unwrap();
        let reloaded = Model::from_bytes("contact.mjb", &compiled, &Assets::new()).unwrap();
        for model in [&model, &reloaded] {
            let mut data = model.make_data().unwrap();
            let contact = ContactSpec::new([Geom(0), Geom(1)], [0., 0., 0.4], FRAME, -0.01);
            for _ in 0..2 {
                assert_eq!(data.add_contact(contact).unwrap(), 0);
                assert_eq!(data.add_contact(contact).unwrap_err(), "Contact buffer full");
                assert_eq!(data.ncon(), 1);
                let warning = data.warning(crate::WarningKind::ContactFull);
                assert_eq!((warning.count, warning.last_info), (1, 1));
                data.reset();
            }
        }
    }

    #[test]
    fn rod_vertex_contact_jacobians_match_native() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><option jacobian="sparse" cone="elliptic"/>
          <worldbody><geom type="plane" size="1 1 .1"/>
            <geom type="sphere" size=".1" pos="0 0 3"/>
            <flexcomp name="cable" type="grid" dim="1" count="4 1 1" spacing=".1 1 1"
                      pos="0 0 1" radius=".01" mass="1">
              <contact selfcollide="none"/>
              <elasticity young="4e6" shear="1e7" damping=".005"/>
            </flexcomp>
          </worldbody><sensor><contact data="found linvel angvel"/></sensor></mujoco>"#;
        macro_rules! check {
            ($model:expr) => {{
                let model = $model;
                let twist = model.joint_id("cable_twist_0").unwrap();
                let mut data = model.make_data().unwrap();
                data.forward().unwrap();
                let mut velocity = vec![0.; data.qvel().len()];
                velocity[model.joint_dofs(twist).unwrap().start] = 1.;
                let mut contact = ContactSpec::new(
                    [Geom(0), FlexElement { flex: 0, element: 0 }],
                    [-0.13, 0.01, 1.],
                    FRAME,
                    -0.01,
                );
                contact.dimension = 6;
                data.add_contact(contact).unwrap();
                assert_eq!(data.nefc(), 0);
                data.qvel_mut().copy_from_slice(&velocity);
                data.evaluate_sensor_stage(crate::SensorStage::Velocity).unwrap();
                assert_eq!(&data.sensor(0).unwrap()[4..7], &[0., 1., 0.]);
                data.make_constraint().unwrap();
                assert!(
                    data.mul_jac_vec(&velocity)
                        .unwrap()
                        .iter()
                        .any(|&x| x.abs() > 0.001)
                );
                data.qvel_mut().copy_from_slice(&velocity);
                data.fwd_velocity().unwrap();
                data.evaluate_sensor_stage(crate::SensorStage::Velocity).unwrap();
                assert_eq!(&data.sensor(0).unwrap()[4..7], &[0., 1., 0.]);
                data.collision().unwrap();
                contact.sides[0] = FlexVertex { flex: 0, vertex: 0 };
                let id = data.add_contact(contact).unwrap();
                data.make_constraint().unwrap();
                let rows = data.contact_row_range(id).unwrap();
                assert_eq!(rows.len(), 6);
                let projected = data.mul_jac_vec(&velocity).unwrap();
                // The vertex side retains its twist. The element side must
                // omit its equal and opposite contribution.
                assert!((projected[rows.start + 4] + 1.).abs() < 1e-12);
                for (geom, expected) in [(0, -0.015), (1, -0.02)] {
                    data.collision().unwrap();
                    contact.sides = [Geom(geom), FlexVertex { flex: 0, vertex: 0 }];
                    contact.position[1] = 0.;
                    contact.position[2] = 1.02;
                    let id = data.add_contact(contact).unwrap();
                    data.make_constraint().unwrap();
                    let rows = data.contact_row_range(id).unwrap();
                    let projected = data.mul_jac_vec(&velocity).unwrap();
                    assert!((projected[rows.start + 2] - expected).abs() < 1e-12);
                    data.qvel_mut().copy_from_slice(&velocity);
                    data.fwd_velocity().unwrap();
                    let actual = data.constraint_rows();
                    for row in rows {
                        assert!((actual[row].velocity - projected[row]).abs() < 1e-12);
                    }
                    data.evaluate_sensor_stage(crate::SensorStage::Velocity).unwrap();
                    assert_eq!(data.sensor(0).unwrap(), &[1., 0., 0., 0., 0., 0., 0.]);
                }
            }};
        }
        let assets = Assets::new();
        check!(Model::from_xml(xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    fn rebuilt_flex_element_contact_uses_current_vertex_weights() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
          <option jacobian="sparse"/>
          <worldbody><geom type="plane" size="1 1 .1"/>
            <body name="a" pos="0 0 1"><joint type="slide" axis="0 0 1"/>
              <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
            <body name="b" pos="2 0 1"><joint type="slide" axis="0 0 1"/>
              <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
          </worldbody>
          <deformable><flex name="line" dim="1" body="a b" element="0 1" radius=".035"/></deformable>
        </mujoco>"#;
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                data.forward().unwrap();
                let mut contact = ContactSpec::new(
                    [Geom(0), FlexElement { flex: 0, element: 0 }],
                    [1., 0., 1.],
                    FRAME,
                    -0.01,
                );
                contact.dimension = 1;
                let id = data.add_contact(contact).unwrap();
                data.make_constraint().unwrap();
                assert_eq!(
                    data.constraint_jacobian().row(0),
                    Some([(0, 0.5), (1, 0.5)].as_slice())
                );
                data.qpos_mut()[1] = 2.;
                data.fwd_kinematics().unwrap();
                data.make_constraint().unwrap();
                assert_eq!(data.contact_spec(id), Some(contact));
                assert_eq!(
                    data.constraint_jacobian().row(0),
                    Some([(0, 0.75), (1, 0.25)].as_slice())
                );
                data.collision().unwrap();
                contact.sides[0] = FlexVertex { flex: 0, vertex: 0 };
                data.add_contact(contact).unwrap();
                data.make_constraint().unwrap();
                assert_eq!(
                    data.constraint_jacobian().row(0),
                    Some([(0, -1.), (1, 1.)].as_slice())
                );
            }};
        }
        let assets = Assets::new();
        check!(Model::from_xml(xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    fn inverse_and_explicit_rebuild_reject_sleeping_flex_contacts() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><option gravity="0 0 0"><flag sleep="enable"/></option>
          <worldbody>
          <body name="a" sleep="init" pos="0 0 1"><freejoint/>
            <geom size=".03" contype="0" conaffinity="0"/></body>
          <body name="b" sleep="init" pos="1 0 1"><freejoint/>
            <geom size=".03" contype="0" conaffinity="0"/></body>
          <body name="ball" sleep="never" pos="0 0 2"><freejoint name="ballj"/>
            <geom size=".1"/></body>
          </worldbody><deformable>
            <flex name="line" dim="1" body="a b" element="0 1" radius=".035"/>
          </deformable></mujoco>"#;
        macro_rules! check {
            ($model:expr) => {{
                let model = $model;
                let mut data = model.make_data().unwrap();
                data.forward().unwrap();
                let sleep = data.sleep_status();
                let joint = model.joint_id("ballj").unwrap();
                data.qpos_mut()[model.joint_qpos(joint).unwrap().start + 2] = 1.05;
                assert!(data.inv_position().unwrap_err().contains("involves sleeping flex"));
                assert_eq!(data.sleep_status(), sleep);
                assert!(data.ncon() > 0);
                assert!(data.make_constraint().unwrap_err().contains("involves sleeping flex"));
                assert_eq!(data.sleep_status(), sleep);
                assert!(data.inverse_dynamics(&vec![0.; data.qvel().len()]).unwrap_err()
                    .contains("involves sleeping flex"));
                data.fwd_position().unwrap();
                assert!(data.ncon() > 0 && data.nefc() > 0);
                assert_ne!(data.sleep_status(), sleep);
            }};
        }
        let assets = Assets::new();
        check!(Model::from_xml(xml, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    fn injected_flex_contacts_check_sleep_on_each_side() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
          <option gravity="0 0 0"><flag sleep="enable"/></option>
          <worldbody><geom type="plane" size="1 1 .1"/>
            <body name="a" pos="0 0 1" sleep="init"><freejoint/><geom size=".1"/></body>
            <body name="b" pos="1 0 1" sleep="never"><freejoint/><geom size=".1"/></body>
          </worldbody>
          <deformable><flex name="line" dim="1" body="a b" element="0 1" radius=".035"/></deformable>
        </mujoco>"#;
        macro_rules! check {
            ($model:expr) => {{
                let mut data = $model.make_data().unwrap();
                data.forward().unwrap();
                let awake = FlexVertex { flex: 0, vertex: 1 };
                let sleeping = FlexVertex { flex: 0, vertex: 0 };
                let mixed = FlexElement { flex: 0, element: 0 };
                let mut contact = ContactSpec::new([Geom(0), awake], [0.; 3], FRAME, -0.01);
                assert_eq!(data.add_contact(contact).unwrap(), 0);
                for side in [sleeping, mixed] {
                    contact.sides[1] = side;
                    assert!(data.add_contact(contact).is_err());
                }
                assert_eq!(data.ncon(), 1);
                contact.excluded = true;
                contact.sides = [Geom(2), sleeping];
                let sleep = data.sleep_status();
                assert_eq!(data.add_contact(contact).unwrap(), 1);
                assert_eq!(data.contact_spec(1), Some(contact));
                for _ in 0..2 {
                    data.make_constraint().unwrap();
                    assert_eq!(data.ncon(), 2);
                    assert_eq!(data.contact_spec(1), Some(contact));
                    assert_eq!(data.contact_row_range(1), None);
                    assert_eq!(data.sleep_status(), sleep);
                }
            }};
        }
        let assets = Assets::new();
        let model = Model::from_xml(xml, &assets).unwrap();
        check!(model);
        let bytes = model.to_hermetic_mjb().unwrap();
        check!(Model::from_bytes("sleeping-flex.mjb", &bytes, &assets).unwrap());
        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            check!(crate::backends::native::Model::from_xml(xml, &assets).unwrap());
        }
    }

    #[test]
    fn injected_contacts_solve_and_expire() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for cone in ["elliptic", "pyramidal"] {
            let model = Model::from_xml(&RIGID.replace("elliptic", cone), &Assets::new()).unwrap();
            for dim in [1, 3, 4, 6] {
                let mut d = model.make_data().unwrap();
                d.forward().unwrap();
                assert_eq!(d.ncon(), 0);
                let mut input = ContactSpec::new([Geom(0), Geom(1)], [0., 0., 0.4], FRAME, -0.015);
                input.dimension = dim;
                assert_eq!(d.add_contact(input).unwrap(), 0);
                assert_eq!(d.contact_spec(0), Some(input));
                input.excluded = true;
                input.sides.reverse();
                assert_eq!(d.add_contact(input).unwrap(), 1);
                let records = crate::view::DataView::contacts(&d);
                assert_eq!(records.len(), 2);
                assert_eq!(records[0].geoms, [0, 1]);
                assert!(!records[0].exclude);
                assert_eq!(records[1].geoms, [1, 0]);
                assert!(records[1].exclude);
                assert_eq!(d.contact_spec(1), Some(input));
                assert_eq!(d.contact_row_range(0), None);
                assert_eq!(d.contact(1).unwrap().geoms, [Some(1), Some(0)]);
                assert_eq!(d.contact(0).unwrap().frame, FRAME);
                assert_eq!(d.nefc(), 0);
                d.make_constraint().unwrap();
                d.fwd_velocity().unwrap();
                d.fwd_actuation().unwrap();
                d.fwd_acceleration().unwrap();
                d.fwd_constraint().unwrap();
                let count = if cone == "elliptic" || dim == 1 {
                    dim
                } else {
                    2 * (dim - 1)
                };
                assert_eq!(d.nefc(), count);
                assert_eq!(d.contact_row_range(0), Some(0..count));
                assert_eq!(d.contact_row_range(1), None);
                assert_eq!(d.contact_row_range(2), None);
                assert_eq!(d.contact_spec(2), None);
                assert!(d.contact_force(0)[0] > 0.);
                assert_eq!(d.contact_force(1), [0.; 6]);
                let mut invalid = input;
                invalid.sides[0] = Geom(usize::MAX);
                assert!(d.add_contact(invalid).is_err());
                invalid = input;
                invalid.frame[0] = [0.; 3];
                assert!(d.add_contact(invalid).is_err());
                assert_eq!(d.ncon(), 2);
                assert_eq!(d.nefc(), count);
                let copy = d.try_clone().unwrap();
                d.collision().unwrap();
                assert_eq!(d.ncon(), 0);
                assert_eq!(copy.ncon(), 2);
            }
        }
    }

    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    #[test]
    fn injected_surface_velocity_follows_the_compiled_model_flag() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for cone in ["elliptic", "pyramidal"] {
            for enabled in [false, true] {
                let xml = RIGID.replace("elliptic", cone);
                let xml = if enabled {
                    xml.replace("1 1 .1", r#"1 1 .1" surfacevel=".1 0 0 0 0 0"#)
                } else {
                    xml
                };
                let assets = Assets::new();
                let mut rust = Model::from_xml(&xml, &assets).unwrap().make_data().unwrap();
                let mut native = crate::backends::native::Model::from_xml(&xml, &assets)
                    .unwrap()
                    .make_data()
                    .unwrap();
                let mut contact =
                    ContactSpec::new([Geom(0), Geom(1)], [0., 0., 0.4], FRAME, -0.015);
                contact.dimension = 4;
                contact.surface_velocity = [0.3, -0.2, 0.1];

                macro_rules! evaluate {
                    ($data:expr) => {{
                        $data.forward().unwrap();
                        let id = $data.add_contact(contact).unwrap();
                        $data.make_constraint().unwrap();
                        $data.fwd_velocity().unwrap();
                        assert_eq!(
                            $data.contact_spec(id).unwrap().surface_velocity,
                            contact.surface_velocity
                        );
                        $data
                            .constraint_rows()
                            .iter()
                            .map(|row| row.velocity)
                            .collect::<Vec<_>>()
                    }};
                }

                let actual = evaluate!(rust);
                let expected = evaluate!(native);
                assert_eq!(expected.iter().any(|value| *value != 0.), enabled);
                assert_eq!(actual.len(), expected.len());
                for (actual, expected) in actual.into_iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() < 1e-12,
                        "{cone}, enabled={enabled}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    #[test]
    fn injected_adhesion_follows_the_compiled_model_flag() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for cone in ["elliptic", "pyramidal"] {
            for (authored, excluded) in ["none", "geom", "pair"]
                .into_iter()
                .flat_map(|authored| [false, true].map(|excluded| (authored, excluded)))
            {
                let xml = RIGID.replace("elliptic", cone);
                let xml = match authored {
                    "geom" => xml.replace("1 1 .1", r#"1 1 .1" adhesion=".1"#),
                    "pair" => xml.replace(
                        "</mujoco>",
                        r#"<contact><pair geom1="floor" geom2="ball" adhesion=".1"/></contact></mujoco>"#,
                    ).replace(r#"type="plane""#, r#"type="plane" name="floor""#)
                     .replace(r#"mass="1""#, r#"mass="1" name="ball""#),
                    _ => xml,
                };
                let xml = xml.replace(
                    "</mujoco>",
                    r#"<sensor><contact data="found linvel"/></sensor></mujoco>"#,
                );
                let assets = Assets::new();
                let mut rust = Model::from_xml(&xml, &assets).unwrap().make_data().unwrap();
                let mut native = crate::backends::native::Model::from_xml(&xml, &assets)
                    .unwrap()
                    .make_data()
                    .unwrap();
                let mut contact =
                    ContactSpec::new([Geom(0), Geom(1)], [0., 0., 0.4], FRAME, -0.015);
                contact.adhesion = 2.;
                contact.excluded = excluded;

                macro_rules! evaluate {
                    ($data:expr) => {{
                        $data.qvel_mut()[2] = 0.25;
                        $data.forward().unwrap();
                        let id = $data.add_contact(contact).unwrap();
                        $data.make_constraint().unwrap();
                        $data.fwd_velocity().unwrap();
                        assert_eq!($data.contact_row_range(id).is_none(), excluded);
                        assert_eq!($data.contact_spec(id).unwrap().adhesion, contact.adhesion);
                        let mut result = $data.qfrc_adhesion().to_vec();
                        result.extend(
                            $data
                                .constraint_rows()
                                .iter()
                                .map(|row| row.reference_acceleration),
                        );
                        $data.fwd_acceleration().unwrap();
                        $data.fwd_constraint().unwrap();
                        result.extend($data.contact_force(id));
                        $data
                            .evaluate_sensor_stage(crate::SensorStage::Velocity)
                            .unwrap();
                        assert_eq!($data.sensordata(), &[1., 0.25, 0., 0.]);
                        result
                    }};
                }

                let expected = evaluate!(native);
                assert_eq!(expected[2], if authored == "none" { 0. } else { -2. });
                let actual = evaluate!(rust);
                assert_eq!(actual.len(), expected.len());
                for (actual, expected) in actual.into_iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() < 1e-8,
                        "{cone}, {authored}, excluded={excluded}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    #[test]
    fn injected_contacts_with_disabled_constraint_or_contact_flags() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for flag in ["constraint", "contact"] {
            let xml = RIGID
                .replace(
                    "/>\n      <worldbody>",
                    &format!(r#"><flag {flag}="disable"/></option><worldbody>"#),
                )
                .replace("1 1 .1", r#"1 1 .1" adhesion=".1"#)
                .replace(
                    "</mujoco>",
                    r#"<sensor><contact data="found linvel"/></sensor></mujoco>"#,
                );
            let assets = Assets::new();
            let mut rust = Model::from_xml(&xml, &assets).unwrap().make_data().unwrap();
            let mut native = crate::backends::native::Model::from_xml(&xml, &assets)
                .unwrap()
                .make_data()
                .unwrap();
            let mut contact = ContactSpec::new([Geom(0), Geom(1)], [0., 0., 0.4], FRAME, -0.015);
            contact.adhesion = 2.;

            macro_rules! evaluate {
                ($data:expr) => {{
                    $data.qvel_mut()[2] = 0.25;
                    $data.forward().unwrap();
                    let id = $data.add_contact(contact).unwrap();
                    $data.make_constraint().unwrap();
                    $data.fwd_velocity().unwrap();
                    assert_eq!($data.contact_row_range(id), None);
                    assert_eq!($data.contact_spec(id).unwrap().adhesion, contact.adhesion);
                    $data
                        .evaluate_sensor_stage(crate::SensorStage::Velocity)
                        .unwrap();
                    assert_eq!($data.sensordata(), &[1., 0.25, 0., 0.]);
                    $data.qfrc_adhesion()[2]
                }};
            }

            let expected = evaluate!(native);
            assert_eq!(expected, if flag == "constraint" { -2. } else { 0. });
            assert_eq!(evaluate!(rust), expected);
        }
    }

    #[test]
    fn injected_contact_drives_adhesion_transmission() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = RIGID
            .replace("<body pos", r#"<body name="pad" pos"#)
            .replace(
                "</mujoco>",
                r#"<actuator><adhesion body="pad" ctrlrange="0 1" gain="10"/></actuator></mujoco>"#,
            );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut d = model.make_data().unwrap();
        d.forward().unwrap();
        let spec = ContactSpec::new([Geom(0), Geom(1)], [0., 0., 0.4], FRAME, -0.01);
        d.add_contact(spec).unwrap();
        d.make_constraint().unwrap();
        d.transmission();
        assert_eq!(d.actuator_moment().row(0).unwrap(), &[(2, -1.)]);
        d.ctrl_mut()[0] = 0.5;
        d.fwd_velocity().unwrap();
        d.fwd_actuation().unwrap();
        assert_eq!(d.qfrc_actuator()[2], -5.);
    }

    #[test]
    fn injected_flex_contacts_use_local_indices() {
        if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><worldbody>
            <geom type="plane" size="0 0 .1"/>
            <body name="a" pos="-.1 0 .5"><joint type="slide"/>
                <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
            <body name="b" pos=".1 0 .5"><joint type="slide"/>
                <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
            </worldbody><deformable>
            <flex name="line" dim="1" body="a b" element="0 1" radius=".035"/>
            </deformable></mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        for (side, expected) in [
            (FlexVertex { flex: 0, vertex: 1 }, [0., 1.]),
            (
                FlexElement {
                    flex: 0,
                    element: 0,
                },
                [0.5, 0.5],
            ),
        ] {
            let mut d = model.make_data().unwrap();
            d.forward().unwrap();
            let mut spec = ContactSpec::new([Geom(0), side], [0., 0., 0.5], FRAME, -0.01);
            spec.dimension = 1;
            d.add_contact(spec).unwrap();
            d.make_constraint().unwrap();
            assert_eq!(d.nefc(), 1);
            assert_eq!(d.contact_spec(0), Some(spec));
            assert_eq!(d.contact_row_range(0), Some(0..1));
            let row = d.mul_jac_t_vec(&[1.]).unwrap();
            for (a, b) in row.into_iter().zip(expected) {
                assert!((a - b).abs() < 1e-10);
            }
            spec.sides[1] = FlexElement {
                flex: 0,
                element: 1,
            };
            assert!(d.add_contact(spec).is_err());
        }
    }
}
