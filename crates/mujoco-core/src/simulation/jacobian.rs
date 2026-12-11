macro_rules! jacobian_methods {
    ($rust:meta, $native:meta) => {
        /// Number of scalar constraint rows from the latest constraint assembly.
        pub fn nefc(&self) -> usize {
            self.inner.nefc()
        }

        /// Multiply the current constraint Jacobian by an nv-vector.
        pub fn mul_jac_vec(&self, vector: &[f64]) -> Result<Vec<f64>, String> {
            validate_state(self.qvel().len(), vector)?;
            Ok(self.inner.mul_jac_vec(vector))
        }

        /// Project nefc constraint forces into nv generalized forces.
        pub fn mul_jac_t_vec(&self, vector: &[f64]) -> Result<Vec<f64>, String> {
            validate_state(self.nefc(), vector)?;
            Ok(self.inner.mul_jac_t_vec(vector))
        }

        fn check_jac_matrix(&self, matrix: &[f64]) -> Result<(), String> {
            if matrix.len() != 3 * self.qvel().len() {
                return Err("Expected a row-major 3-by-nv matrix".into());
            }
            Ok(())
        }

        fn frame_jac(
            &self,
            kind: crate::ObjectType,
            id: usize,
            linear: &mut [f64],
            angular: &mut [f64],
        ) -> Result<(), String> {
            #[cfg($rust)]
            use crate::ObjectType::*;
            self.check_jac_matrix(linear)?;
            self.check_jac_matrix(angular)?;
            #[cfg($rust)]
            {
                let (body, point) = match kind {
                    XBody | Body => {
                        let pose = self.body_poses().get(id).ok_or("Unknown body")?;
                        let point = if kind == Body {
                            pose.transform_point(&self.model.bodies[id].inertia.center.into())
                                .coords
                        } else {
                            pose.translation.vector
                        };
                        (id, point)
                    }
                    Geom => (
                        self.model.geoms.get(id).ok_or("Unknown geom")?.body,
                        self.geom_poses()[id].translation.vector,
                    ),
                    Site => (
                        self.model.sites.get(id).ok_or("Unknown site")?.body,
                        self.site_poses()[id].translation.vector,
                    ),
                    _ => unreachable!(),
                };
                self.jac(point.into(), body, linear, angular)
            }
            #[cfg($native)]
            self.inner.frame_jac(kind, id, linear, angular)
        }

        /// World-space linear and angular Jacobians of the body frame origin.
        pub fn jac_body(
            &self,
            body: usize,
            linear: &mut [f64],
            angular: &mut [f64],
        ) -> Result<(), String> {
            self.frame_jac(crate::ObjectType::XBody, body, linear, angular)
        }

        /// World-space Jacobians at the body's own center of mass.
        pub fn jac_body_com(
            &self,
            body: usize,
            linear: &mut [f64],
            angular: &mut [f64],
        ) -> Result<(), String> {
            self.frame_jac(crate::ObjectType::Body, body, linear, angular)
        }

        /// World-space Jacobians at the geom frame origin.
        pub fn jac_geom(
            &self,
            geom: usize,
            linear: &mut [f64],
            angular: &mut [f64],
        ) -> Result<(), String> {
            self.frame_jac(crate::ObjectType::Geom, geom, linear, angular)
        }

        /// World-space Jacobians at the site frame origin.
        pub fn jac_site(
            &self,
            site: usize,
            linear: &mut [f64],
            angular: &mut [f64],
        ) -> Result<(), String> {
            self.frame_jac(crate::ObjectType::Site, site, linear, angular)
        }

        /// Jacobians of a world-space point and direction attached to a body.
        /// The second output maps generalized velocities to changes in the direction.
        pub fn jac_point_axis(
            &self,
            point: [f64; 3],
            axis: [f64; 3],
            body: usize,
            linear: &mut [f64],
            direction: &mut [f64],
        ) -> Result<(), String> {
            validate_state(3, &axis)?;
            self.jac(point, body, linear, direction)?;
            let nv = self.qvel().len();
            let axis = nalgebra::Vector3::from(axis);
            for i in 0..nv {
                let w =
                    nalgebra::Vector3::new(direction[i], direction[nv + i], direction[2 * nv + i]);
                let rate = w.cross(&axis);
                for k in 0..3 {
                    direction[k * nv + i] = rate[k];
                }
            }
            Ok(())
        }

        /// Time derivative of both point Jacobians. Call forward after state changes.
        pub fn jac_dot(
            &self,
            point: [f64; 3],
            body: usize,
            linear: &mut [f64],
            angular: &mut [f64],
        ) -> Result<(), String> {
            self.check_jac_matrix(linear)?;
            self.check_jac_matrix(angular)?;
            validate_state(3, &point)?;
            if body >= self.body_poses().len() {
                return Err("Unknown body".into());
            }
            #[cfg($rust)]
            self.inner
                .jac_dot(&self.model, body, point.into(), linear, angular);
            #[cfg($native)]
            self.inner.jac_dot(body, point, linear, angular);
            Ok(())
        }

        /// Row-major 3-by-nv Jacobian of the subtree center of mass.
        pub fn jac_subtree_com(&mut self, body: usize, out: &mut [f64]) -> Result<(), String> {
            self.subtree_matrix(body, false, out)
        }

        /// Row-major 3-by-nv map from generalized velocities to subtree angular
        /// momentum about its center of mass.
        pub fn angmom_mat(&mut self, body: usize, out: &mut [f64]) -> Result<(), String> {
            self.subtree_matrix(body, true, out)
        }

        fn subtree_matrix(
            &mut self,
            body: usize,
            angular: bool,
            out: &mut [f64],
        ) -> Result<(), String> {
            self.check_jac_matrix(out)?;
            if body >= self.body_poses().len() {
                return Err("Unknown body".into());
            }
            #[cfg($rust)]
            self.inner.subtree_matrix(&self.model, body, angular, out);
            #[cfg($native)]
            self.inner.subtree_matrix(body, angular, out);
            Ok(())
        }

        /// Accumulate a world-space force and torque at a body point into nv generalized forces.
        pub fn apply_ft(
            &mut self,
            force: [f64; 3],
            torque: [f64; 3],
            point: [f64; 3],
            body: usize,
            target: &mut [f64],
        ) -> Result<(), String> {
            self.apply_force_torque(body, force.into(), torque.into(), point.into(), target)
        }
    };
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Model};

    fn close(x: &[f64], y: &[f64]) {
        assert_eq!(x.len(), y.len());
        for (i, (a, b)) in x.iter().zip(y).enumerate() {
            assert!((a - b).abs() < 1e-8, "entry {i}: {a} vs {b}");
        }
    }

    #[cfg(all(feature = "rust-engine", feature = "native-bindings", not(target_arch = "wasm32")))]
    #[test]
    fn subtree_jacobian_respects_compiled_subtree_mass() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let xml = r#"<mujoco><worldbody>
            <body name="slider"><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body>
        </worldbody><sensor>
            <subtreecom body="slider"/>
            <subtreelinvel body="slider"/>
            <subtreeangmom body="slider"/>
        </sensor></mujoco>"#;
        let assets = Assets::new();
        let source = NativeModel::from_xml(xml, &assets).unwrap();
        let body = source.body_id("slider").unwrap();
        let mut bytes = source.to_hermetic_mjb().unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let offset = image.arrays["body_subtreemass"].as_ptr() as usize - bytes.as_ptr() as usize
            + 8 * body;
        bytes[offset..offset + 8].copy_from_slice(&2_f64.to_le_bytes());
        let native_model = NativeModel::from_bytes("mass.mjb", &bytes, &assets).unwrap();
        let rust_model = Model::from_bytes("mass.mjb", &bytes, &assets).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = rust_model.make_data().unwrap();
        native.qpos_mut()[0] = 2.;
        rust.qpos_mut()[0] = 2.;
        native.qvel_mut()[0] = 2.;
        rust.qvel_mut()[0] = 2.;
        native.forward().unwrap();
        rust.forward().unwrap();
        let (mut actual, mut expected) = ([0.; 3], [0.; 3]);
        native.jac_subtree_com(body, &mut expected).unwrap();
        rust.jac_subtree_com(body, &mut actual).unwrap();
        close(&expected, &[0.5, 0., 0.]);
        close(&actual, &expected);
        close(native.sensordata(), &[1., 0., 0., 1., 0., 0., 0., 0., 0.]);
        close(rust.sensordata(), native.sensordata());
        let expected = native.subtree_vel();
        let actual = rust.subtree_vel();
        close(&actual[body].center_of_mass, &expected[body].center_of_mass);
        close(&actual[body].linear_velocity, &expected[body].linear_velocity);
    }

    #[test]
    fn jacobian_derivative_uses_last_velocity_stage() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><worldbody>
            <body><joint type="hinge" axis="0 0 1"/><geom size=".1" mass="1"/>
                <body pos="1 0 0"><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body>
            </body>
        </worldbody></mujoco>"#;
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.qvel_mut().copy_from_slice(&[0.5, 0.3]);
        data.forward().unwrap();
        let point = [1., 0., 0.];
        let derivative = |data: &crate::Data| {
            let mut linear = [0.; 6];
            let mut angular = [0.; 6];
            data.jac_dot(point, 2, &mut linear, &mut angular).unwrap();
            linear
        };
        let before = derivative(&data);
        close(&before, &[-0.5, 0., 0.3, 0.5, 0., 0.]);
        data.qvel_mut()[1] = -0.4;
        close(&derivative(&data), &before);
        data.fwd_velocity().unwrap();
        close(&derivative(&data), &[-0.5, 0., -0.4, 0.5, 0., 0.]);
    }

    #[test]
    fn point_axis_and_force_projection() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><worldbody><body><joint/><geom size=".1" mass="1" pos="1 0 0"/><site pos="2 0 0"/></body></worldbody></mujoco>"#;
        let mut d = Model::from_xml(xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        d.qvel_mut()[0] = 3.;
        d.forward().unwrap();
        let (mut p, mut r) = ([0.; 3], [0.; 3]);
        d.jac_site(0, &mut p, &mut r).unwrap();
        close(&p, &[0., 2., 0.]);
        close(&r, &[0., 0., 1.]);
        let point = [2., 0., 0.];
        d.jac_point_axis(point, [0., 2., 0.], 1, &mut p, &mut r)
            .unwrap();
        close(&r, &[-2., 0., 0.]);
        d.jac_dot(point, 1, &mut p, &mut r).unwrap();
        close(&p, &[-6., 0., 0.]);
        close(&r, &[0.; 3]);
        let mut target = [1.];
        d.apply_ft([0., 3., 0.], [0., 0., 2.], point, 1, &mut target)
            .unwrap();
        close(&target, &[9.]);
        assert!(d.jac_site(1, &mut p, &mut r).is_err());
        assert!(d.jac_subtree_com(0, &mut []).is_err());
        assert!(d.jac_dot(point, 2, &mut p, &mut r).is_err());
        assert!(d.apply_ft([0.; 3], [0.; 3], point, 1, &mut []).is_err());
    }

    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    #[test]
    fn articulated_matrices_match_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><option jacobian="sparse"/><worldbody>
 <body><freejoint/><geom type="box" size=".2 .1 .15" mass="1"/>
 <body pos=".6 0 0"><joint type="ball" pos=".03 .04 .05"/><geom type="box" pos=".2 .15 0" size=".1 .05 .07" mass="1.5"/>
 <body pos=".6 .1 0"><joint axis="1 2 3"/><joint type="slide" axis="0 1 1"/><geom size=".1" pos="0 .1 .2" mass="2"/>
 <body pos=".3 0 0" euler="15 25 35"><site pos=".1 .1 .2"/><geom size=".08" mass=".2"/></body>
 </body></body></body>
 <body pos="3 0 0"><joint type="slide"/><geom size=".1" mass="1"/></body>
 </worldbody></mujoco>"#;
        let m = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut a = m.make_data().unwrap();
        let mut b = crate::backends::native::Model::from_xml(xml, &Assets::new())
            .unwrap()
            .make_data()
            .unwrap();
        let v = [
            0.3, -0.2, 0.1, 0.7, -0.8, 0.9, -0.6, 0.7, 0.8, 0.1, 0.3, -0.2,
        ];
        m.integrate_pos(a.qpos_mut(), &v, 0.2).unwrap();
        b.qpos_mut().copy_from_slice(a.qpos());
        a.qvel_mut().copy_from_slice(&v);
        b.qvel_mut().copy_from_slice(&v);
        a.forward().unwrap();
        b.forward().unwrap();
        let point = [1.4, 0.2, -0.6];
        let (mut p, mut r, mut q, mut s) = ([0.; 36], [0.; 36], [0.; 36], [0.; 36]);
        macro_rules! compare {($method:ident,$($arg:expr),+)=>{{
 a.$method($($arg,)+&mut p,&mut r).unwrap();
 b.$method($($arg,)+&mut q,&mut s).unwrap();
 close(&p,&q);close(&r,&s);
 }}}
        compare!(jac_site, 0);
        let actual = a.object_velocity(crate::ObjectType::Site, 0, false).unwrap();
        let expected = b.object_velocity(crate::ObjectType::Site, 0, false).unwrap();
        close(&actual, &expected);
        for (row, axis) in p.chunks_exact(v.len()).zip(0..3) {
            let from_jacobian: f64 = row.iter().zip(v).map(|(j, velocity)| j * velocity).sum();
            close(&[from_jacobian], &[expected[3 + axis]]);
        }
        compare!(jac_geom, 2);
        for body in 0..6 {
            compare!(jac_body, body);
            compare!(jac_body_com, body);
            compare!(jac_point_axis, point, [0.2, -0.3, 1.4], body);
            compare!(jac_dot, point, body);
            a.jac_subtree_com(body, &mut p).unwrap();
            b.jac_subtree_com(body, &mut q).unwrap();
            close(&p, &q);
            a.angmom_mat(body, &mut p).unwrap();
            b.angmom_mat(body, &mut q).unwrap();
            close(&p, &q);
            let mut left = v;
            let mut right = v;
            let f = [0.2, 0.4, 0.1];
            let t = [-0.1, 0.3, 0.5];
            a.apply_ft(f, t, point, body, &mut left).unwrap();
            b.apply_ft(f, t, point, body, &mut right).unwrap();
            close(&left, &right);
        }
    }

    #[test]
    fn constraint_products_handle_active_and_empty_sets() {
        if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        for mode in ["dense", "sparse"] {
            let xml = format!(
                r#"<mujoco><option jacobian="{mode}"/><worldbody>
 <geom type="plane" size="1 1 .1" condim="1"/>
 <body pos="0 0 .09"><joint type="slide" axis="0 0 1"/><geom size=".1" mass="1" condim="1"/></body>
 </worldbody></mujoco>"#
            );
            let mut d = Model::from_xml(&xml, &Assets::new())
                .unwrap()
                .make_data()
                .unwrap();
            d.forward().unwrap();
            assert_eq!(d.nefc(), 1);
            close(&d.mul_jac_vec(&[1.5]).unwrap(), &[1.5]);
            close(&d.mul_jac_t_vec(&[-2.]).unwrap(), &[-2.]);
            assert!(d.mul_jac_vec(&[]).is_err());
            d.qpos_mut()[0] = 1.;
            d.forward().unwrap();
            assert_eq!(d.nefc(), 0);
            assert!(d.mul_jac_vec(&[1.]).unwrap().is_empty());
            close(&d.mul_jac_t_vec(&[]).unwrap(), &[0.]);
            assert!(d.mul_jac_t_vec(&[1.]).is_err());
        }
    }
}
