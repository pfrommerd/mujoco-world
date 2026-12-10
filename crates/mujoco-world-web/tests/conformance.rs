#![cfg(not(target_arch = "wasm32"))]

use std::{env, fs, path::Path};

use mujoco_core::Assets;
use mujoco_world_web::World;
use serde_json::Value;

fn assets(root: &Path, path: &Path, out: &mut Assets) {
    if !path.exists() {
        return;
    }
    for entry in fs::read_dir(path).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            assets(root, &path, out);
        } else {
            out.insert(
                path.strip_prefix(root).unwrap().to_str().unwrap().into(),
                fs::read(path).unwrap(),
            );
        }
    }
}

fn check(actual: &[f64], expected: &Value, epsilon: f64) {
    let expected = expected.as_array().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let expected = expected.as_f64().unwrap();
        assert!(
            (actual - expected).abs() <= epsilon,
            "coordinate {index}: expected {expected:.12}, got {actual:.12} (tolerance {epsilon})"
        );
    }
}

fn check_meshes(world: &World, meshes: &Value) {
    for (name, expected) in meshes.as_object().unwrap() {
        let geom = world.model.geom_id(name).unwrap();
        let mujoco_core::Shape::Mesh(id) = world.model.geoms()[geom].shape else {
            panic!("{name:?} did not load as a mesh");
        };
        let mesh = &world.model.meshes()[id];
        let attributes = &world.model.mesh_attributes()[id];
        let pose = &world.data.geom_poses()[geom];
        let actual: Vec<_> = mesh
            .vertices
            .iter()
            .map(|&vertex| pose.transform_point(&vertex.into()))
            .collect();
        let vertices = expected["vertices"].as_array().unwrap();
        assert_eq!(actual.len(), vertices.len(), "{name}");
        let mut vertex_ids = Vec::new();
        for vertex in vertices {
            let vertex: [f64; 3] = serde_json::from_value(vertex.clone()).unwrap();
            let index = actual
                .iter()
                .position(|point| (point - nalgebra::Point3::from(vertex)).norm() < 1e-7)
                .unwrap_or_else(|| panic!("{name}: missing {vertex:?} in {actual:?}"));
            vertex_ids.push(index as u32);
        }
        let faces: Vec<[usize; 3]> = serde_json::from_value(expected["faces"].clone()).unwrap();
        let normals: Vec<[[f64; 3]; 3]> =
            serde_json::from_value(expected["normals"].clone()).unwrap();
        let texcoords: Option<Vec<[[f64; 2]; 3]>> =
            serde_json::from_value(expected["texcoords"].clone()).unwrap();
        assert_eq!(mesh.faces.len(), faces.len(), "{name}");
        for (reference_face, face) in faces.iter().enumerate() {
            let vertices = face.map(|i| vertex_ids[i]);
            let (face, &corners) = mesh
                .faces
                .iter()
                .enumerate()
                .find(|(_, corners)| vertices.iter().all(|v| corners.contains(v)))
                .unwrap_or_else(|| panic!("{name}: missing face {vertices:?}"));
            for (reference_corner, vertex) in vertices.into_iter().enumerate() {
                let corner = corners.iter().position(|&v| v == vertex).unwrap();
                let normal = attributes.normals[attributes.face_normals[face][corner] as usize];
                let actual = pose.rotation * nalgebra::Vector3::from(normal.map(f64::from));
                let wanted = nalgebra::Vector3::from(normals[reference_face][reference_corner]);
                assert!(
                    (actual - wanted).norm() < 2e-6,
                    "{name} normal {actual:?}, wanted {wanted:?}"
                );
                if let Some(texcoords) = &texcoords {
                    let actual =
                        attributes.texcoords[attributes.face_texcoords[face][corner] as usize];
                    let wanted = texcoords[reference_face][reference_corner];
                    assert!(
                        actual
                            .iter()
                            .zip(wanted)
                            .all(|(&a, b)| (f64::from(a) - b).abs() < 1e-6),
                        "{name} UV {actual:?}, wanted {wanted:?}"
                    );
                } else {
                    assert_eq!(attributes.face_texcoords[face][corner], -1);
                }
            }
        }
    }
}

#[test]
fn portable_worlds_match_reference() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root);
    for name in ["stock", "controllers", "pusht"] {
        let path = root.join(name);
        let xml = fs::read_to_string(path.join("model.xml")).unwrap();
        let mut files = Assets::new();
        assets(&path, &path.join("assets"), &mut files);
        let expected: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        for expected in expected.as_array().unwrap() {
            println!("{name}, seed {}", expected["seed"]);
            let seed = expected["seed"].as_str().unwrap().parse().unwrap();
            let mut world = World::load(&xml, &files, "", seed).unwrap();
            let reset = &expected["reset"];
            check(world.data.qpos(), &reset["qpos"], 1e-12);
            check(world.data.qvel(), &reset["qvel"], 1e-12);
            check(world.data.ctrl(), &reset["ctrl"], 1e-12);
            for (control, value) in world
                .data
                .ctrl_mut()
                .iter_mut()
                .zip(expected["controls"].as_array().unwrap())
            {
                *control = value.as_f64().unwrap();
            }
            world.data.forward().unwrap();
            check(world.data.actuator_force(), &expected["first_forces"], 1e-8);
            for step in 0..expected["steps"].as_u64().unwrap() as usize {
                world.data.step().unwrap();
                if let Some(checkpoint) = expected["checkpoints"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|item| item[0].as_u64() == Some(step as u64))
                {
                    world.data.forward().unwrap();
                    check(world.data.qacc(), &checkpoint[2], 1e-7);
                    check(world.data.actuator_force(), &checkpoint[3], 1e-7);
                    check(world.data.qvel(), &checkpoint[1]["qvel"], 1e-7);
                }
                if let Some((task, run)) = &mut world.task {
                    let actual = task.record_tick(&world.model, &world.data, run).unwrap();
                    let expected = &expected["outputs"][step];
                    let observed = actual
                        .observation
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|value| value.as_f64().unwrap())
                        .collect::<Vec<_>>();
                    check(&observed, &expected["observation"], 1e-5);
                    assert!((actual.reward - expected["reward"].as_f64().unwrap()).abs() <= 1e-5);
                    assert_eq!(actual.success, expected["success"].as_bool().unwrap());
                    assert_eq!(actual.terminated, expected["terminated"].as_bool().unwrap());
                    assert_eq!(actual.truncated, expected["truncated"].as_bool().unwrap());
                    assert_eq!(
                        actual.reset_valid,
                        expected["reset_valid"].as_bool().unwrap()
                    );
                }
            }
            let end = &expected["final"];
            assert!((world.data.time() - end["time"].as_f64().unwrap()).abs() < 1e-12);
            check(world.data.qpos(), &end["qpos"], 3e-5);
            check(world.data.qvel(), &end["qvel"], 2e-4);
            world.reset().unwrap();
            check(world.data.qpos(), &reset["qpos"], 1e-12);
        }
    }
}

#[test]
fn mixed_joint_states_match_upstream() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root);
    for (name, xml_path) in [
        ("mixed-joints", "mixed-joints/model.xml"),
        ("mixed-joints-rk4", "mixed-joints-rk4.xml"),
    ] {
        let xml = fs::read(root.join(xml_path)).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        let binary = fs::read(root.join(format!("{name}.mjb"))).unwrap();
        for (entry, bytes) in [
            ("model.xml", xml.as_slice()),
            ("model.mjb", binary.as_slice()),
        ] {
            let world = World::load_bytes(entry, bytes, &Assets::new(), "", 0).unwrap();
            check_mixed_joint_states(world, &expected);
        }
    }
}

#[test]
fn compiled_meshes_load_without_source_assets() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root);
    let mut binary = fs::read(root.join("stock.mjb")).unwrap();
    let mut world = World::load_bytes("stock.mjb", &binary, &Assets::new(), "", 0).unwrap();
    assert_eq!(world.model.name(), "two_sliders");
    assert_eq!(world.model.meshes().len(), 2);
    assert!(
        world
            .model
            .meshes()
            .iter()
            .all(|mesh| !mesh.faces.is_empty())
    );
    world.data.ctrl_mut().copy_from_slice(&[0.2, -0.13]);
    for _ in 0..120 {
        world.data.step().unwrap();
    }
    let expected: Value =
        serde_json::from_slice(&fs::read(root.join("stock.json")).unwrap()).unwrap();
    check(world.data.qpos(), &expected[0]["final"]["qpos"], 3e-5);
    binary.truncate(86);
    assert!(World::load_bytes("stock.mjb", &binary, &Assets::new(), "", 0).is_err());
}

#[test]
fn selected_backend_writes_reloadable_models_with_tasks() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root);
    let names = if cfg!(feature = "rust-engine") || env::var_os("MUJOCO_CORE_PLUGINS").is_some() {
        &["stock", "controllers", "pusht"][..]
    } else {
        &["stock"][..]
    };
    for name in names {
        let path = root.join(name);
        let xml = fs::read_to_string(path.join("model.xml")).unwrap();
        let mut files = Assets::new();
        assets(&path, &path.join("assets"), &mut files);
        let mut original = World::load(&xml, &files, "", 7).unwrap();
        let bytes = original.model.to_hermetic_mjb().unwrap();
        let mut loaded = World::load_bytes("model.mjb", &bytes, &Assets::new(), "", 7).unwrap();
        assert_eq!(loaded.model.name(), original.model.name());
        assert_eq!(
            loaded.model.custom_text(mujoco_core::TASK_TEXT),
            original.model.custom_text(mujoco_core::TASK_TEXT)
        );
        assert_eq!(loaded.model.meshes().len(), original.model.meshes().len());
        assert_eq!(loaded.task.is_some(), original.task.is_some());
        assert_eq!(loaded.data.qpos(), original.data.qpos());
        assert_eq!(loaded.data.ctrl(), original.data.ctrl());
        original.data.ctrl_mut()[0] += 0.005;
        loaded.data.ctrl_mut()[0] += 0.005;
        original.data.step().unwrap();
        loaded.data.step().unwrap();
        for (actual, expected) in loaded.data.qpos().iter().zip(original.data.qpos()) {
            assert!(
                (actual - expected).abs() < 1e-10,
                "{name}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn mjz_resolves_the_model_and_meshes_from_a_nested_bundle() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let binary = fs::read(Path::new(&root).join("stock.mjz")).unwrap();
    let mut world = World::load_bytes("stock.mjz", &binary, &Assets::new(), "", 0).unwrap();
    assert_eq!(world.model.name(), "two_sliders");
    assert!(!world.model.meshes().is_empty());
    world.data.step().unwrap();
    assert_eq!(world.data.time(), 0.002);
}

fn check_mixed_joint_states(mut world: World, expected: &Value) {
    check(world.data.qpos(), &expected["reset"]["qpos"], 1e-12);
    for (id, name) in ["floating", "ball", "hinge"].into_iter().enumerate() {
        assert_eq!(world.model.joint_id(name), Some(id));
        assert_eq!(
            world.model.joint_qpos(id).unwrap().start as u64,
            expected["qpos_addresses"][id].as_u64().unwrap()
        );
        assert_eq!(
            world.model.joint_dofs(id).unwrap().start as u64,
            expected["dof_addresses"][id].as_u64().unwrap()
        );
    }
    for (slot, value) in world
        .data
        .qvel_mut()
        .iter_mut()
        .zip(expected["velocity"].as_array().unwrap())
    {
        *slot = value.as_f64().unwrap();
    }
    world.data.ctrl_mut()[0] = 0.025;
    let mut tick = 0;
    for expected in expected["checkpoints"].as_array().unwrap() {
        while tick < expected["tick"].as_u64().unwrap() {
            world.data.step().unwrap();
            tick += 1;
        }
        world.data.forward().unwrap();
        check(world.data.qacc(), &expected["qacc"], 1e-9);
        check(world.data.qpos(), &expected["qpos"], 1e-9);
        check(world.data.qvel(), &expected["qvel"], 1e-9);
        let positions: Vec<_> = world
            .data
            .body_poses()
            .iter()
            .flat_map(|pose| [pose.translation.x, pose.translation.y, pose.translation.z])
            .collect();
        check(&positions, &expected["xpos"], 1e-9);
    }
    world.reset().unwrap();
    check(world.data.qpos(), &expected["reset"]["qpos"], 1e-12);
    assert!(world.data.reset_keyframe(1).is_err());
    let key = world.model.keyframe_id("ready").unwrap();
    world.data.reset_keyframe(key).unwrap();
    check(world.data.qpos(), &expected["keyframe"]["qpos"], 1e-12);
    check(world.data.qvel(), &expected["keyframe"]["qvel"], 1e-12);
    check(world.data.ctrl(), &expected["keyframe"]["ctrl"], 1e-12);
    assert_eq!(
        world.data.time(),
        expected["keyframe"]["time"].as_f64().unwrap()
    );
}

#[test]
fn sphere_contact_and_joint_limit_match_reference() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root);
    for name in ["sphere_plane", "joint_limit"] {
        println!("{name}");
        let xml = fs::read_to_string(root.join(format!("{name}.xml"))).unwrap();
        let mut world = World::load(&xml, &Assets::new(), "", 0).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        if name == "joint_limit" {
            world.data.ctrl_mut()[0] = 8.;
        }
        for _ in 0..160 {
            world.data.step().unwrap();
        }
        check(world.data.qpos(), &expected["qpos"], 1e-6);
        check(world.data.qvel(), &expected["qvel"], 1e-5);
    }
}

#[test]
fn pusht_block_settles_after_a_push() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root);
    let push: Value =
        serde_json::from_slice(&fs::read(root.join("pusht-push.json")).unwrap()).unwrap();
    let poses = |key| {
        push[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let ticks = |key| push[key].as_u64().unwrap();
    for (name, coasting) in [("pusht", false), ("pusht-coasting", true)] {
        let xml = fs::read_to_string(root.join(name).join("model.xml")).unwrap();
        let mut world = World::load(&xml, &Assets::new(), "", 0).unwrap();
        world.data.qpos_mut().copy_from_slice(&poses("qpos"));
        world.data.ctrl_mut().copy_from_slice(&poses("ctrl"));
        for _ in 0..ticks("push_ticks") {
            world.data.step().unwrap();
        }
        assert!(world.data.qpos()[2] > 0.01);
        world.data.ctrl_mut()[0] = push["retract_x"].as_f64().unwrap();
        for _ in 0..ticks("retract_ticks") {
            world.data.step().unwrap();
        }
        let linear = world.data.qvel()[2].hypot(world.data.qvel()[3]);
        let angular = world.data.qvel()[4].abs();
        assert!(linear.min(angular) > 1e-3);
        for _ in 0..ticks("coast_ticks") {
            world.data.step().unwrap();
        }
        let linear_ratio = world.data.qvel()[2].hypot(world.data.qvel()[3]) / linear;
        let angular_ratio = world.data.qvel()[4].abs() / angular;
        assert!(
            if coasting {
                linear_ratio.min(angular_ratio) > 0.9
            } else {
                linear_ratio.max(angular_ratio) < 0.01
            },
            "{name}: linear speed ratio {linear_ratio}, angular speed ratio {angular_ratio}",
        );
    }
}

#[test]
fn urdf_matches_upstream_and_round_trips_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("urdf");
    let mut files = Assets::new();
    assets(&root, &root.join("assets"), &mut files);
    let xml = fs::read(root.join("arm.urdf")).unwrap();
    let binary = fs::read(root.join("upstream.mjb")).unwrap();
    let expected: Value =
        serde_json::from_slice(&fs::read(root.join("reference.json")).unwrap()).unwrap();
    let source = World::load_bytes("arm.urdf", &xml, &files, "", 0).unwrap();
    let encoded = source.model.to_hermetic_mjb().unwrap();
    for mut world in [
        source,
        World::load_bytes("upstream.mjb", &binary, &Assets::new(), "", 0).unwrap(),
        World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
    ] {
        assert_eq!(world.model.joint_id("sweep"), Some(0));
        assert_eq!(world.model.joint_id("follow"), Some(1));
        assert_eq!(world.model.body_id("base"), None);
        assert_eq!(world.model.body_id("tip"), None);
        for (id, name) in expected["body_names"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            assert_eq!(world.model.body_id(name.as_str().unwrap()), Some(id));
        }
        for name in expected["geom_names"].as_array().unwrap() {
            assert!(world.model.geom_id(name.as_str().unwrap()).is_some());
        }
        world.data.forward().unwrap();
        check_meshes(&world, &expected["meshes"]);
        world.data.qpos_mut().copy_from_slice(&[0.08, 0.15]);
        world.data.qvel_mut().copy_from_slice(&[0.13, -0.08]);
        world
            .data
            .set_state(mujoco_core::State::AppliedForce, &[1., -0.2])
            .unwrap();
        let mut tick = 0;
        for expected in expected["checkpoints"].as_array().unwrap() {
            while tick < expected["tick"].as_u64().unwrap() {
                world.data.step().unwrap();
                tick += 1;
            }
            world.data.forward().unwrap();
            check(world.data.qpos(), &expected["qpos"], 1e-8);
            check(world.data.qvel(), &expected["qvel"], 1e-8);
            check(world.data.qacc(), &expected["qacc"], 1e-7);
            let positions: Vec<_> = world
                .data
                .body_poses()
                .iter()
                .flat_map(|pose| [pose.translation.x, pose.translation.y, pose.translation.z])
                .collect();
            check(&positions, &expected["xpos"], 1e-8);
        }
    }
}

#[test]
fn inline_and_msh_assets_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("mesh-assets");
    let mut files = Assets::new();
    assets(&root, &root.join("assets"), &mut files);
    let xml = fs::read_to_string(root.join("model.xml")).unwrap();
    let binary = fs::read(root.join("upstream.mjb")).unwrap();
    let expected: Value =
        serde_json::from_slice(&fs::read(root.join("reference.json")).unwrap()).unwrap();
    let source = World::load(&xml, &files, "", 0).unwrap();
    let encoded = source.model.to_hermetic_mjb().unwrap();
    for mut world in [
        source,
        World::load_bytes("upstream.mjb", &binary, &Assets::new(), "", 0).unwrap(),
        World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
    ] {
        world.data.forward().unwrap();
        check_meshes(&world, &expected["meshes"]);
        check(world.data.qacc(), &expected["qacc"], 1e-6);
    }
}

#[test]
fn sensor_samples_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("sensors");
    let xml = fs::read_to_string(root.join("model.xml")).unwrap();
    let binary = fs::read(root.join("upstream.mjb")).unwrap();
    let expected: Value =
        serde_json::from_slice(&fs::read(root.join("reference.json")).unwrap()).unwrap();
    let source = World::load(&xml, &Assets::new(), "", 0).unwrap();
    let encoded = source.model.to_hermetic_mjb().unwrap();
    for mut world in [
        source,
        World::load_bytes("upstream.mjb", &binary, &Assets::new(), "", 0).unwrap(),
        World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
    ] {
        let sensors = expected["sensors"].as_array().unwrap();
        assert_eq!(world.model.sensors().len(), sensors.len());
        for (id, (sensor, expected)) in world.model.sensors().iter().zip(sensors).enumerate() {
            assert_eq!(
                world.model.sensor_id(expected[0].as_str().unwrap()),
                Some(id)
            );
            assert_eq!(sensor.address, expected[1].as_u64().unwrap() as usize);
            assert_eq!(sensor.dimension, expected[2].as_u64().unwrap() as usize);
        }
        for (component, key) in [
            (mujoco_core::State::Position, "qpos"),
            (mujoco_core::State::Velocity, "qvel"),
            (mujoco_core::State::Control, "ctrl"),
        ] {
            let values = expected["state"][key]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap())
                .collect::<Vec<_>>();
            world.data.set_state(component, &values).unwrap();
        }
        world.data.forward().unwrap();
        let check_samples = |data: &mujoco_core::Data, expected: &Value| {
            for (id, sensor) in world.model.sensors().iter().enumerate() {
                let coordinates = &expected.as_array().unwrap()
                    [sensor.address..sensor.address + sensor.dimension];
                println!("sensor {}", sensor.name);
                check(
                    data.sensor(id).unwrap(),
                    &Value::Array(coordinates.to_vec()),
                    1e-7,
                );
            }
            check(data.sensordata(), expected, 1e-7);
        };
        check_samples(&world.data, &expected["forward"]);
        for expected in expected["steps"].as_array().unwrap() {
            world.data.step().unwrap();
            check_samples(&world.data, expected);
        }
        world.data.reset();
        assert!(world.data.sensordata().iter().all(|&value| value == 0.));
    }
}

#[test]
fn ellipsoid_and_urdf_planar_joint_match_upstream() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("geometry");
    for (name, extension) in [("ellipsoid", "xml"), ("planar", "urdf")] {
        let entry = format!("{name}.{extension}");
        let xml = fs::read(root.join(&entry)).unwrap();
        let binary = fs::read(root.join(format!("{name}.mjb"))).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        let source = World::load_bytes(&entry, &xml, &Assets::new(), "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        for mut world in [
            source,
            World::load_bytes("upstream.mjb", &binary, &Assets::new(), "", 0).unwrap(),
            World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
        ] {
            if name == "ellipsoid" {
                assert_eq!(world.model.geoms()[2].shape, mujoco_core::Shape::Ellipsoid);
                assert_eq!(world.model.sites()[0].shape, mujoco_core::Shape::Ellipsoid);
            }
            for (sizes, key) in [
                (
                    world
                        .model
                        .geoms()
                        .iter()
                        .flat_map(|geom| [geom.size.x, geom.size.y, geom.size.z])
                        .collect::<Vec<_>>(),
                    "geom_size",
                ),
                (
                    world
                        .model
                        .sites()
                        .iter()
                        .flat_map(|site| [site.size.x, site.size.y, site.size.z])
                        .collect::<Vec<_>>(),
                    "site_size",
                ),
            ] {
                check(&sizes, &expected[key], 1e-12);
            }
            for (velocity, expected) in world
                .data
                .qvel_mut()
                .iter_mut()
                .zip(expected["velocity"].as_array().unwrap())
            {
                *velocity = expected.as_f64().unwrap();
            }
            let mut tick = 0;
            for expected in expected["checkpoints"].as_array().unwrap() {
                println!("{name}, tick {}", expected["tick"]);
                while tick < expected["tick"].as_u64().unwrap() {
                    world.data.step().unwrap();
                    tick += 1;
                }
                world.data.forward().unwrap();
                check(world.data.qpos(), &expected["qpos"], 1e-8);
                check(world.data.qvel(), &expected["qvel"], 1e-8);
                check(world.data.qacc(), &expected["qacc"], 1e-6);
                for (poses, pos, mat) in [
                    (world.data.geom_poses(), "geom_pos", "geom_mat"),
                    (world.data.site_poses(), "site_pos", "site_mat"),
                ] {
                    let positions: Vec<_> = poses
                        .iter()
                        .flat_map(|pose| {
                            [pose.translation.x, pose.translation.y, pose.translation.z]
                        })
                        .collect();
                    let matrices: Vec<_> = poses
                        .iter()
                        .flat_map(|pose| {
                            let rotation = pose.rotation.to_rotation_matrix();
                            std::array::from_fn::<_, 9, _>(|i| rotation[(i / 3, i % 3)])
                        })
                        .collect();
                    check(&positions, &expected[pos], 1e-8);
                    check(&matrices, &expected[mat], 1e-8);
                }
            }
        }
    }
}

#[test]
fn contact_configuration_matches_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("contacts");
    for (name, extension) in [
        ("configured", "xml"),
        ("disabled", "xml"),
        ("urdf-parent", "urdf"),
    ] {
        let entry = format!("{name}.{extension}");
        let xml = fs::read(root.join(&entry)).unwrap();
        let binary = fs::read(root.join(format!("{name}.mjb"))).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        let source = World::load_bytes(&entry, &xml, &Assets::new(), "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        for (mut world, input) in [
            (source, entry.as_str()),
            (
                World::load_bytes("upstream.mjb", &binary, &Assets::new(), "", 0).unwrap(),
                "upstream.mjb",
            ),
            (
                World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
                "encoded.mjb",
            ),
        ] {
            for (velocity, expected) in world
                .data
                .qvel_mut()
                .iter_mut()
                .zip(expected["velocity"].as_array().unwrap())
            {
                *velocity = expected.as_f64().unwrap();
            }
            let mut tick = 0;
            for expected in expected["checkpoints"].as_array().unwrap() {
                println!("{name}/{input}, tick {}", expected["tick"]);
                while tick < expected["tick"].as_u64().unwrap() {
                    world.data.step().unwrap();
                    tick += 1;
                }
                world.data.forward().unwrap();
                check(world.data.qacc(), &expected["qacc"], 1e-6);
                check(world.data.qpos(), &expected["qpos"], 1e-8);
                check(world.data.qvel(), &expected["qvel"], 1e-8);
            }
        }
    }
}

#[test]
fn fixed_tendons_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("tendons");
    for name in ["implicitfast", "euler", "rk4"] {
        let xml = fs::read_to_string(root.join(format!("{name}.xml"))).unwrap();
        let binary = fs::read(root.join(format!("{name}.mjb"))).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        let source = World::load(&xml, &Assets::new(), "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        for (mut world, format) in [
            (source, "MJCF"),
            (
                World::load_bytes("upstream.mjb", &binary, &Assets::new(), "", 0).unwrap(),
                "upstream MJB",
            ),
            (
                World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
                "encoded MJB",
            ),
        ] {
            for (kind, key) in [
                (mujoco_core::State::Position, "qpos"),
                (mujoco_core::State::Velocity, "qvel"),
                (mujoco_core::State::Control, "ctrl"),
            ] {
                let values = expected["initial"][key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_f64().unwrap())
                    .collect::<Vec<_>>();
                world.data.set_state(kind, &values).unwrap();
            }
            let released: Vec<_> = expected["released"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap())
                .collect();
            let mut tick = 0;
            for expected in expected["checkpoints"].as_array().unwrap() {
                println!("{name}/{format}, tick {}", expected["tick"]);
                while tick < expected["tick"].as_u64().unwrap() {
                    if tick == 10 {
                        world
                            .data
                            .set_state(mujoco_core::State::Control, &released)
                            .unwrap();
                    }
                    world.data.step().unwrap();
                    tick += 1;
                }
                world.data.forward().unwrap();
                check(world.data.qpos(), &expected["qpos"], 1e-8);
                check(world.data.qvel(), &expected["qvel"], 1e-8);
                check(world.data.actuator_force(), &expected["forces"], 1e-8);
                check(world.data.qacc(), &expected["qacc"], 1e-6);
                check(world.data.sensordata(), &expected["sensors"], 1e-6);
            }
        }
    }
}

#[test]
fn spatial_tendons_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("spatial-tendons");
    let xml = fs::read_to_string(root.join("model.xml")).unwrap();
    let binary = fs::read(root.join("upstream.mjb")).unwrap();
    let expected: Value =
        serde_json::from_slice(&fs::read(root.join("reference.json")).unwrap()).unwrap();
    let source = World::load(&xml, &Assets::new(), "", 0).unwrap();
    let encoded = source.model.to_hermetic_mjb().unwrap();
    for (mut world, format) in [
        (source, "MJCF"),
        (
            World::load_bytes("upstream.mjb", &binary, &Assets::new(), "", 0).unwrap(),
            "upstream MJB",
        ),
        (
            World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
            "encoded MJB",
        ),
    ] {
        for (kind, key) in [
            (mujoco_core::State::Position, "qpos"),
            (mujoco_core::State::Velocity, "qvel"),
            (mujoco_core::State::Control, "ctrl"),
        ] {
            let values = expected["initial"][key]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap())
                .collect::<Vec<_>>();
            world.data.set_state(kind, &values).unwrap();
        }
        let mut tick = 0;
        for expected in expected["checkpoints"].as_array().unwrap() {
            println!("{format}, tick {}", expected["tick"]);
            while tick < expected["tick"].as_u64().unwrap() {
                world.data.step().unwrap();
                tick += 1;
            }
            world.data.forward().unwrap();
            check(world.data.sensordata(), &expected["sensors"], 1e-6);
            for (id, expected_path) in expected["paths"].as_array().unwrap().iter().enumerate() {
                let expected_path = expected_path.as_array().unwrap();
                let path = world.data.tendon_path(id).unwrap();
                assert_eq!(path.len(), expected_path.len());
                for (actual, expected) in path.iter().zip(expected_path) {
                    use mujoco_core::TendonPoint::*;
                    let (code, position) = match actual {
                        Site(position) => (-1, Some(position)),
                        Pulley => (-2, None),
                        Wrap { position, geom } => (*geom as i64, Some(position)),
                    };
                    assert_eq!(code, expected[0].as_i64().unwrap());
                    if let Some(position) = position {
                        let coordinates = Value::Array(expected.as_array().unwrap()[1..].to_vec());
                        check(position.as_slice(), &coordinates, 1e-8);
                    }
                }
            }
            check(world.data.qpos(), &expected["qpos"], 1e-8);
            check(world.data.qvel(), &expected["qvel"], 1e-8);
            check(world.data.actuator_force(), &expected["forces"], 1e-8);
            check(world.data.qacc(), &expected["qacc"], 1e-6);
        }
    }
}

#[test]
fn heightfields_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("terrain");
    let xml = fs::read_to_string(root.join("model.xml")).unwrap();
    let binary = fs::read(root.join("upstream.mjb")).unwrap();
    let expected: Value =
        serde_json::from_slice(&fs::read(root.join("reference.json")).unwrap()).unwrap();
    let mut files = Assets::new();
    assets(&root, &root.join("assets"), &mut files);
    let source = World::load(&xml, &files, "", 0).unwrap();
    let encoded = source.model.to_hermetic_mjb().unwrap();
    for (mut world, format) in [
        (source, "MJCF"),
        (
            World::load_bytes("upstream.mjb", &binary, &Assets::new(), "", 0).unwrap(),
            "upstream MJB",
        ),
        (
            World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
            "encoded MJB",
        ),
    ] {
        assert_eq!(world.model.heightfields().len(), 4);
        let sizes: Vec<_> = world
            .model
            .geoms()
            .iter()
            .flat_map(|geom| [geom.size.x, geom.size.y, geom.size.z])
            .collect();
        check(&sizes, &expected["geomsizes"], 1e-12);
        for ((id, field), heights) in world
            .model
            .heightfields()
            .iter()
            .enumerate()
            .zip(expected["heights"].as_array().unwrap())
        {
            assert_eq!(field.name, ["inline", "png", "binary", "blank"][id]);
            let actual: Vec<_> = field.elevations().iter().copied().map(f64::from).collect();
            check(&actual, heights, 1e-8);
        }
        for (velocity, expected) in world
            .data
            .qvel_mut()
            .iter_mut()
            .zip(expected["velocity"].as_array().unwrap())
        {
            *velocity = expected.as_f64().unwrap();
        }
        let applied: Vec<_> = expected["applied"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        world
            .data
            .set_state(mujoco_core::State::AppliedForce, &applied)
            .unwrap();
        let mut tick = 0;
        for expected in expected["checkpoints"].as_array().unwrap() {
            println!("{format}, tick {}", expected["tick"]);
            while tick < expected["tick"].as_u64().unwrap() {
                world.data.step().unwrap();
                tick += 1;
            }
            world.data.forward().unwrap();
            check(world.data.qacc(), &expected["qacc"], 1e-5);
            check(world.data.qpos(), &expected["qpos"], 1e-7);
            check(world.data.qvel(), &expected["qvel"], 1e-7);
        }
    }
}
