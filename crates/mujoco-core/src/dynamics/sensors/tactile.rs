use super::{Data, Model, Vec3};
use crate::{Shape, mjcf::mesh_sdf_distance, sensor::Sensor};

impl Data {
    pub(super) fn sample_tactile(
        &self,
        model: &Model,
        sensor: &Sensor,
        result: &mut [f64],
    ) -> Result<(), String> {
        result.fill(0.);
        let frame = sensor.reference.unwrap().id;
        let weld = model.bodies[model.geoms[frame].body].weld;
        let mut seen = vec![false; model.geoms.len()];
        let mut opponents = Vec::new();
        for contact in &self.contact_loads {
            for side in 0..2 {
                if model.bodies[contact.bodies[side]].weld == weld
                    && let Some(other) = contact.geoms[1 - side]
                    && other != frame
                    && !std::mem::replace(&mut seen[other], true)
                {
                    opponents.push(other);
                }
            }
        }
        if opponents.is_empty() {
            return Ok(());
        }

        let pose = self.geom_poses[frame];
        let vertices = &model.meshes[sensor.object.id].vertices;
        let tangents = &model.mesh_frames[sensor.object.id].tangents;
        let count = vertices.len();
        for (vertex, local) in vertices.iter().enumerate() {
            let point = pose.transform_point(&(*local).into());
            let pad_velocity = self.motion_at(weld, point.coords).velocity;
            for &other in &opponents {
                let geom = &model.geoms[other];
                let relative_point = self.geom_poses[other].inverse_transform_point(&point);
                let depth = match (geom.shape, &geom.sdf) {
                    (Shape::Mesh(id), Some(field)) if field.plugin().is_some() => {
                        let point = model.mesh_frames[id].pose.transform_point(&relative_point);
                        -field.distance(point.coords)
                    }
                    (_, Some(field)) => -field.distance(relative_point.coords),
                    (Shape::Mesh(id), None) => {
                        let octree = &model.mesh_frames[id].octree;
                        if octree.is_empty() {
                            continue;
                        }
                        -mesh_sdf_distance(octree, relative_point.coords)
                    }
                    (Shape::HeightField(_), None) => {
                        return Err("Tactile sensor cannot sample a heightfield contact".into());
                    }
                    (shape, None) => -crate::collision::sdf::primitive_distance(
                        shape,
                        geom.size,
                        relative_point.coords,
                    ),
                };
                if depth <= 0. {
                    continue;
                }
                result[vertex] = result[vertex].max(depth);
                if let Some(frame) = tangents.get(vertex) {
                    let relative_velocity = pose.rotation.inverse_transform_vector(
                        &(pad_velocity - self.motion_at(geom.body, point.coords).velocity),
                    );
                    for (channel, tangent) in frame.iter().enumerate() {
                        let tangent = Vec3::from(tangent.map(f64::from));
                        result[(channel + 1) * count + vertex] +=
                            relative_velocity.dot(&tangent).abs();
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, State, mjb, mjcf, native::Library};

    #[test]
    fn tactile_plugin_uses_the_imported_mesh_reference_pose() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = br#"<mujoco>
            <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
            <asset>
                <mesh name="ring"><plugin instance="ring"/></mesh>
                <mesh name="taxels" builtin="plate" params="2 2" scale=".01 .01 .01"/>
            </asset>
            <worldbody>
                <geom type="sdf" mesh="ring"><plugin instance="ring"/></geom>
                <body pos=".18 0 0">
                    <freejoint/><geom size=".06"/>
                    <geom name="pad" type="mesh" mesh="taxels" contype="0" conaffinity="0" density="0"/>
                </body>
            </worldbody>
            <sensor><tactile geom="pad" mesh="taxels"/></sensor>
        </mujoco>"#;
        let source = library.load_bundle("tactile.xml", xml, &assets).unwrap();
        let mut bytes = source.to_hermetic_mjb().unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let positions = image.arrays["mesh_pos"];
        let offset = positions.as_ptr() as usize - bytes.as_ptr() as usize;
        let mut previous: Option<Vec<f64>> = None;
        for translation in [0_f64, 0.03] {
            bytes[offset..offset + 8].copy_from_slice(&translation.to_le_bytes());
            let native = library.load_mjb(&bytes).unwrap();
            let rust = Model::from_bytes("tactile.mjb", &bytes, &assets).unwrap();
            let mut reference = native.make_data().unwrap();
            let mut data = rust.make_data().unwrap();
            reference.forward();
            data.forward().unwrap();
            assert!(reference.ncon() > 0);
            for (actual, expected) in data.sensordata().iter().zip(reference.sensordata()) {
                assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
            }
            let reading = reference.sensordata().to_vec();
            if let Some(previous) = previous.replace(reading.clone()) {
                assert_ne!(reading, previous);
            }
        }
    }

    #[test]
    fn tactile_mesh_sdf_survives_native_mjb_transfer() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = br#"<mujoco>
            <asset>
                <mesh name="taxels" builtin="plate" params="3 4" scale=".04 .04 .045"/>
                <mesh name="obstacle" vertex="-.08 -.07 -.06 .08 -.07 -.06 .08 .07 -.06 -.08 .07 -.06
                      -.08 -.07 .06 .08 -.07 .06 .08 .07 .06 -.08 .07 .06"/>
            </asset>
            <worldbody>
                <geom type="mesh" mesh="obstacle"/>
                <body pos="0 0 .10">
                    <freejoint/>
                    <geom type="sphere" size=".06"/>
                    <geom name="surface" type="mesh" mesh="taxels" contype="0" conaffinity="0" density="0"/>
                </body>
            </worldbody>
            <sensor><tactile geom="surface" mesh="taxels"/></sensor>
        </mujoco>"#;
        let noisy = std::str::from_utf8(xml)
            .unwrap()
            .replace("<tactile ", r#"<tactile noise=".1" "#);
        assert!(mjcf::Model::from_xml(&noisy, &assets).is_err());
        assert!(
            library
                .load_bundle("noisy.xml", noisy.as_bytes(), &assets)
                .is_err()
        );
        let mut model = mjcf::Model::from_bytes("tactile.xml", xml, &assets).unwrap();
        let scene = model.take_scene();
        let plane = |x, y, z| -0.095 + 0.1 * x - 0.2 * y + 0.3 * z;
        let tree = |with_children| {
            let mut nodes = vec![mjcf::MeshSdfNode {
                depth: 0,
                children: if with_children {
                    [1, 2, 3, 4, 5, 6, 7, 8]
                } else {
                    [-1; 8]
                },
                bounds: [0., 0., 0., 0.4, 0.4, 0.4],
                coefficients: [0.; 8],
            }];
            if with_children {
                for octant in 0..8 {
                    let center =
                        [0, 1, 2].map(|axis| if octant & (1 << axis) == 0 { -0.2 } else { 0.2 });
                    nodes.push(mjcf::MeshSdfNode {
                        depth: 1,
                        children: [-1; 8],
                        bounds: [center[0], center[1], center[2], 0.2, 0.2, 0.2],
                        coefficients: std::array::from_fn(|corner| {
                            let [x, y, z] = [0, 1, 2].map(|axis| {
                                center[axis] + if corner & (1 << axis) == 0 { -0.2 } else { 0.2 }
                            });
                            plane(x, y, z)
                        }),
                    });
                }
            }
            nodes
        };
        // A preceding tree exercises mesh-relative child ids in a nonzero MJB address range.
        model.mesh_frames[0].octree = tree(false).into();
        model.mesh_frames[1].octree = tree(true).into();
        let compiled = library
            .load_mjb(&mjb::write(&model, &scene).unwrap())
            .unwrap();
        let native_mjb = compiled.to_hermetic_mjb().unwrap();
        let mut decoded = mjb::read(&native_mjb).unwrap();
        let decoded_scene = decoded.take_scene();
        assert_eq!(decoded.mesh_frames[0].octree.len(), 1);
        assert_eq!(decoded.mesh_frames[1].octree.len(), 9);
        let rust_mjb = mjb::write(&decoded, &decoded_scene).unwrap();
        let rust = Model::from_bytes("tactile.mjb", &native_mjb, &assets).unwrap();
        let exported = library.load_mjb(&rust_mjb).unwrap();
        let mut reference = compiled.make_data().unwrap();
        let mut roundtrip = exported.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        for lateral in [-0.03, 0., 0.03] {
            let pos = [lateral, 0., 0.10, 1., 0., 0., 0.];
            reference.set_state(State::Position, &pos).unwrap();
            roundtrip.set_state(State::Position, &pos).unwrap();
            rust.set_state(State::Position, &pos).unwrap();
            reference.forward();
            roundtrip.forward();
            rust.forward().unwrap();
            let depth = &reference.sensordata()[..12];
            assert!(depth.iter().all(|&value| value > 0.));
            assert!(depth.iter().any(|&value| (value - depth[0]).abs() > 0.001));
            for actual in [rust.sensordata(), roundtrip.sensordata()] {
                for (actual, expected) in actual.iter().zip(reference.sensordata()) {
                    assert!((actual - expected).abs() < 1e-10, "{actual} vs {expected}");
                }
            }
        }
    }

    #[test]
    fn tactile_matches_native_for_mjcf_and_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <compiler angle="radian"/>
            <option timestep=".004" gravity="0 0 0"/>
            <asset><mesh name="taxels" MESH/></asset>
            <worldbody>
                <geom type="plane" size="1 1 .02"/>
                <geom type="OBSTACLE" size="SIZE" pos=".018 -.015 -.023" euler=".13 -.09 .2"/>
                <body pos="0 0 .04">
                    <freejoint/>
                    <geom type="box" size=".045 .052 .055" mass=".6"/>
                    <geom name="surface" type="mesh" mesh="taxels" density="0" pos="0 0 -.011"
                          euler=".08 -.12 .13" contype="0" conaffinity="0"/>
                    <body pos=".021 -.018 0">
                        <geom size=".042" mass=".08"/>
                    </body>
                </body>
            </worldbody>
            <sensor>
                <tactile name="live" geom="surface" mesh="taxels"/>
                <tactile name="lag" geom="surface" mesh="taxels" cutoff=".09" nsample="6"
                         delay=".007" interval=".006 0" interp="linear"/>
            </sensor>
        </mujoco>"#;
        let plate = r#"builtin="plate" params="4 5" scale=".032 .040 .055""#;
        let wedge = r#"builtin="wedge" params="5 6 35 30 .37" scale=".061 .064 .064""#;
        let explicit = r#"vertex="-.02 -.024 -.053 .02 -.024 -.054 0 .025 -.049 0 0 -.04""#;
        for (mesh, obstacle, size, has_frames) in [
            (plate, "sphere", ".069", true),
            (plate, "box", ".064 .06 .06", true),
            (plate, "capsule", ".051 .027", true),
            (plate, "cylinder", ".065 .038", true),
            (wedge, "ellipsoid", ".071 .053 .063", true),
            (explicit, "sphere", ".069", false),
        ] {
            let xml = xml
                .replace("MESH", mesh)
                .replace("OBSTACLE", obstacle)
                .replace("SIZE", size);
            let upstream = library
                .load_bundle("tactile.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_bytes("tactile.xml", xml.as_bytes(), &assets).unwrap();
            let from_native =
                Model::from_bytes("tactile.mjb", &upstream.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            let from_rust = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let mut native = [
                upstream.make_data().unwrap(),
                from_rust.make_data().unwrap(),
            ];
            let mut rust = [rust.make_data().unwrap(), from_native.make_data().unwrap()];
            let mut saw_slide = false;
            let mut saw_depth = false;
            let mut saw_delay = false;
            for step in 0..18 {
                let height = if step % 7 == 6 {
                    0.7
                } else {
                    0.035 + step as f64 * 0.001
                };
                let position = [0.002 * step as f64, 0., height, 1., 0., 0., 0.];
                let velocity = [0.26, -0.34, 0.04, -0.2, 0.33, 0.51];
                for data in &mut native {
                    data.set_state(State::Position, &position).unwrap();
                    data.set_state(State::Velocity, &velocity).unwrap();
                    data.step();
                }
                for data in &mut rust {
                    data.set_state(State::Position, &position).unwrap();
                    data.set_state(State::Velocity, &velocity).unwrap();
                    data.step().unwrap();
                }
                let expected = native[0].sensordata();
                let (live, delayed) = expected.split_at(expected.len() / 2);
                let (depth, slide) = live.split_at(live.len() / 3);
                saw_depth |= depth.iter().any(|&reading| reading > 0.001);
                saw_slide |= slide.iter().any(|&reading| reading > 0.001);
                saw_delay |= delayed.iter().any(|&reading| reading > 0.001);
                if height == 0.7 {
                    assert!(live.iter().all(|&reading| reading == 0.));
                }
                for (source, actual) in [
                    ("Rust MJCF", rust[0].sensordata()),
                    ("native MJB in Rust", rust[1].sensordata()),
                    ("Rust MJB in native", native[1].sensordata()),
                ] {
                    assert_eq!(actual.len(), expected.len());
                    for (channel, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (actual - expected).abs() < 2e-6,
                            "{mesh} against {obstacle}, {source}, step {step}, channel {channel}: {actual} vs {expected}"
                        );
                    }
                }
            }
            assert!(saw_depth && saw_delay, "{mesh} against {obstacle}");
            assert_eq!(saw_slide, has_frames, "{mesh} against {obstacle}");
        }
    }
}
