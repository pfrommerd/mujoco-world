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
                    let actual = task.record_tick(&world.data, run).unwrap();
                    let expected = &expected["outputs"][step];
                    let observed = serde_json::to_value(&actual.observation).unwrap();
                    let observed = observed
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
    use mujoco_core::State;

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
        assert_eq!(world.data.state(State::UserData), [0.; 3]);
        world
            .data
            .set_state(State::UserData, &[1., 0.25, -2.])
            .unwrap();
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
        assert_eq!(world.data.state(State::UserData), [1., 0.25, -2.]);
    }
}

#[test]
fn urdf_inertia_compiler_options_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("urdf-inertia");
    let assets = Assets::new();
    for name in ["bounded", "welded", "balanced"] {
        let source_name = format!("{name}.urdf");
        let source = fs::read(root.join(&source_name)).unwrap();
        let binary = fs::read(root.join(format!("{name}.mjb"))).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        let source = World::load_bytes(&source_name, &source, &assets, "", 0)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let encoded = source.model.to_hermetic_mjb().unwrap();
        for mut world in [
            source,
            World::load_bytes("upstream.mjb", &binary, &assets, "", 0).unwrap(),
            World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
        ] {
            let names = expected["names"].as_array().unwrap();
            assert_eq!(world.data.body_poses().len(), names.len(), "{name}");
            for (id, name) in names.iter().enumerate() {
                assert_eq!(world.model.body_id(name.as_str().unwrap()), Some(id));
            }
            for (key, state) in [
                ("qpos", mujoco_core::State::Position),
                ("qvel", mujoco_core::State::Velocity),
                ("applied", mujoco_core::State::AppliedForce),
            ] {
                let value: Vec<f64> =
                    serde_json::from_value(expected["initial"][key].clone()).unwrap();
                world.data.set_state(state, &value).unwrap();
            }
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
            }
        }
    }
}

#[test]
fn site_and_slider_crank_actuators_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("site-actuators");
    let assets = Assets::new();
    for integrator in ["Euler", "RK4", "implicitfast"] {
        let entry = format!("{integrator}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for (kind, mut world) in [
            ("source", source),
            (
                "upstream MJB",
                World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            ),
            (
                "encoded MJB",
                World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
            ),
        ] {
            world.data.reset_keyframe(0).unwrap();
            let mut tick = 0;
            for expected in expected.as_array().unwrap() {
                let target = expected["tick"].as_u64().unwrap();
                while tick < target {
                    world.data.step().unwrap();
                    tick += 1;
                }
                if target == 14 {
                    world
                        .data
                        .ctrl_mut()
                        .copy_from_slice(&[-0.27, -0.18, 0.3, 2.97, -0.15, 0.34, -0.22]);
                }
                world.data.forward().unwrap();
                for (key, actual, tolerance) in [
                    (
                        "act",
                        world.data.state(mujoco_core::State::Activation).as_slice(),
                        1e-9,
                    ),
                    ("qpos", world.data.qpos(), 1e-8),
                    ("qvel", world.data.qvel(), 1e-8),
                    ("qacc", world.data.qacc(), 1e-7),
                    ("sensors", world.data.sensordata(), 1e-8),
                ] {
                    let reference: Vec<f64> =
                        serde_json::from_value(expected[key].clone()).unwrap();
                    assert_eq!(actual.len(), reference.len());
                    for (index, (a, b)) in actual.iter().zip(reference).enumerate() {
                        assert!(
                            (a - b).abs() < tolerance,
                            "{integrator} {kind} tick {tick} {key}[{index}]: {a:.12} vs {b:.12}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn ball_and_free_joint_actuators_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("joint-actuators");
    let assets = Assets::new();
    for integrator in ["Euler", "RK4", "implicitfast"] {
        let entry = format!("{integrator}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for (kind, mut world) in [
            ("source", source),
            (
                "upstream MJB",
                World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            ),
            (
                "encoded MJB",
                World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
            ),
        ] {
            world.data.reset_keyframe(0).unwrap();
            let mut tick = 0;
            for expected in expected.as_array().unwrap() {
                let target = expected["tick"].as_u64().unwrap();
                while tick < target {
                    world.data.step().unwrap();
                    tick += 1;
                }
                if target == 16 {
                    world
                        .data
                        .ctrl_mut()
                        .copy_from_slice(&[-0.15, 0.21, 3.31, 4.52, -0.18, 0.28, -0.77]);
                }
                world.data.forward().unwrap();
                for (key, actual, tolerance) in [
                    (
                        "act",
                        world.data.state(mujoco_core::State::Activation).as_slice(),
                        1e-9,
                    ),
                    ("qpos", world.data.qpos(), 1e-8),
                    ("qvel", world.data.qvel(), 1e-8),
                    ("qacc", world.data.qacc(), 1e-7),
                    ("sensors", world.data.sensordata(), 1e-8),
                ] {
                    let reference: Vec<f64> =
                        serde_json::from_value(expected[key].clone()).unwrap();
                    assert_eq!(actual.len(), reference.len());
                    for (index, (a, b)) in actual.iter().zip(reference).enumerate() {
                        assert!(
                            (a - b).abs() < tolerance,
                            "{integrator} {kind} tick {tick} {key}[{index}]: {a:.12} vs {b:.12}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dc_motor_force_and_state_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("dcmotor");
    let assets = Assets::new();
    let unsupported = fs::read_to_string(root.join("Euler-scaled.xml"))
        .unwrap()
        .replace("scaling=\"geometry\"", "scaling=\"similar\"");
    let rejected = World::load_bytes("invalid.xml", unsupported.as_bytes(), &assets, "", 0);
    assert!(rejected.err().unwrap().contains("geometry"));
    for integrator in [
        "Euler",
        "RK4",
        "implicitfast",
        "Euler-scaled",
        "RK4-scaled",
        "implicitfast-scaled",
        "anisotropic",
    ] {
        let entry = format!("{integrator}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for (kind, mut world) in [
            ("source", source),
            (
                "native MJB",
                World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            ),
            (
                "encoded MJB",
                World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
            ),
        ] {
            assert_eq!(world.model.actuator_controls(0), Some(0..4));
            assert_eq!(world.model.actuator_controls(1), Some(4..4));
            assert_eq!(world.model.actuator_controls(4), Some(6..7));
            world.data.reset_keyframe(0).unwrap();
            let mut tick = 0;
            for expected in expected.as_array().unwrap() {
                let target = expected["tick"].as_u64().unwrap();
                while tick < target {
                    world.data.step().unwrap();
                    tick += 1;
                }
                if target == 17 {
                    world
                        .data
                        .ctrl_mut()
                        .copy_from_slice(&[-0.45, 0.2, -0.23, -0.2, -1.8, 0.5, -0.1]);
                }
                world.data.forward().unwrap();
                let ctx = |key| {
                    let expected_values: Vec<f64> =
                        serde_json::from_value(expected[key].clone()).unwrap();
                    expected_values
                };
                for (key, actual, tolerance) in [
                    ("ctrl", world.data.ctrl(), 1e-10),
                    (
                        "act",
                        world.data.state(mujoco_core::State::Activation).as_slice(),
                        1e-9,
                    ),
                    ("qpos", world.data.qpos(), 1e-9),
                    ("qvel", world.data.qvel(), 1e-9),
                    ("qacc", world.data.qacc(), 1e-8),
                    ("sensors", world.data.sensordata(), 1e-8),
                ] {
                    let reference = ctx(key);
                    assert_eq!(actual.len(), reference.len());
                    for (a, b) in actual.iter().zip(reference) {
                        assert!(
                            (a - b).abs() < tolerance,
                            "{integrator} {kind} tick {tick} {key}: {a:.12} vs {b:.12}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn pid_actuator_inputs_and_states_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("pid");
    let assets = Assets::new();
    for integrator in [
        "Euler",
        "RK4",
        "implicitfast",
        "Euler-scaled",
        "RK4-scaled",
        "implicitfast-scaled",
        "anisotropic",
    ] {
        let entry = format!("{integrator}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for mut world in [
            source,
            World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
        ] {
            assert_eq!(
                world.model.actuator_names().collect::<Vec<_>>(),
                ["servo", "velocity", "early", "inherit", "motor"]
            );
            assert_eq!(world.model.actuator_controls(0), Some(0..3));
            assert_eq!(world.model.actuator_controls(4), Some(8..9));
            assert_eq!(
                world.model.control_names().collect::<Vec<_>>(),
                [
                    "servo position",
                    "servo velocity",
                    "servo feedforward",
                    "velocity velocity",
                    "velocity feedforward",
                    "early position",
                    "early feedforward",
                    "inherit",
                    "motor",
                ]
            );
            world.data.reset_keyframe(0).unwrap();
            let mut tick = 0;
            for expected in expected.as_array().unwrap() {
                let target = expected["tick"].as_u64().unwrap();
                while tick < target {
                    world.data.step().unwrap();
                    tick += 1;
                }
                if target == 20 {
                    world.data.ctrl_mut().copy_from_slice(&[
                        -0.48, 0.5, -0.4, -0.45, 0.24, -0.35, 0.03, -0.8, -0.45,
                    ]);
                }
                world.data.forward().unwrap();
                check(world.data.ctrl(), &expected["ctrl"], 1e-10);
                check(
                    &world.data.state(mujoco_core::State::Activation),
                    &expected["act"],
                    1e-10,
                );
                check(world.data.qpos(), &expected["qpos"], 1e-9);
                check(world.data.qvel(), &expected["qvel"], 1e-9);
                check(world.data.qacc(), &expected["qacc"], 1e-8);
                check(world.data.sensordata(), &expected["sensors"], 1e-8);
            }
        }
    }
}

#[test]
fn muscle_curves_and_length_ranges_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("muscles");
    let assets = Assets::new();
    for name in ["explicit", "limited", "automatic"] {
        let entry = format!("{name}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for mut world in [
            source,
            World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
        ] {
            world.data.reset_keyframe(0).unwrap();
            let mut tick = 0;
            for expected in expected["checkpoints"].as_array().unwrap() {
                let target = expected["tick"].as_u64().unwrap();
                while tick < target {
                    world.data.step().unwrap();
                    tick += 1;
                }
                if target == 15 {
                    world.data.ctrl_mut().copy_from_slice(&[0.05, -0.15]);
                }
                world.data.forward().unwrap();
                check(
                    &world.data.state(mujoco_core::State::Activation),
                    &expected["act"],
                    1e-10,
                );
                check(world.data.qpos(), &expected["qpos"], 1e-9);
                check(world.data.qvel(), &expected["qvel"], 1e-9);
                check(world.data.qacc(), &expected["qacc"], 1e-8);
                check(world.data.sensordata(), &expected["sensors"], 1e-8);
            }
        }
    }
}

#[test]
fn scalar_actuator_activation_matches_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("activation");
    let assets = Assets::new();
    for integrator in ["Euler", "RK4", "implicitfast"] {
        let entry = format!("{integrator}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for mut world in [
            source,
            World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
        ] {
            world.data.reset_keyframe(0).unwrap();
            let mut tick = 0;
            for expected in expected.as_array().unwrap() {
                let target = expected["tick"].as_u64().unwrap();
                while tick < target {
                    world.data.step().unwrap();
                    tick += 1;
                }
                if target == 21 {
                    world
                        .data
                        .set_state(mujoco_core::State::Activation, &[-0.105, 0.275, -0.152])
                        .unwrap();
                    world
                        .data
                        .ctrl_mut()
                        .copy_from_slice(&[0.15, -0.7, -1., 0.6, -0.21]);
                }
                world.data.forward().unwrap();
                check(
                    &world.data.state(mujoco_core::State::Activation),
                    &expected["act"],
                    1e-10,
                );
                check(world.data.qpos(), &expected["qpos"], 1e-9);
                check(world.data.qvel(), &expected["qvel"], 1e-9);
                check(world.data.qacc(), &expected["qacc"], 1e-8);
                check(world.data.sensordata(), &expected["sensors"], 1e-8);
            }
            world.data.reset();
            assert_eq!(world.data.state(mujoco_core::State::Activation), [0.; 3]);
        }
    }
}

#[test]
fn gravity_compensation_and_disable_flag_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("gravity");
    let assets = Assets::new();
    for entry in [
        "compensation.xml",
        "unpowered.xml",
        "negative.xml",
        "disabled.urdf",
    ] {
        let path = root.join(entry);
        let source = World::load_bytes(entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for mut world in [
            source,
            World::load_bytes("upstream.mjb", &upstream, &assets, "", 0).unwrap(),
            World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
        ] {
            let names = expected["bodies"].as_array().unwrap();
            assert_eq!(world.data.body_poses().len(), names.len(), "{entry}");
            for (id, name) in names.iter().enumerate() {
                let name = name.as_str().unwrap();
                if !name.is_empty() {
                    assert_eq!(world.model.body_id(name), Some(id));
                }
            }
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
                check(world.data.sensordata(), &expected["sensors"], 1e-8);
            }
        }
    }
}

#[test]
fn upstream_mjb_uses_the_compiled_mesh_collision_hull() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("mesh-hulls");
    for (name, vertices, contact) in [
        ("limited", 10, false),
        ("full", 10, true),
        ("small", 6, true),
    ] {
        let entry = format!("{name}.mjb");
        let binary = fs::read(root.join(&entry)).unwrap();
        let mut world = World::load_bytes(&entry, &binary, &Assets::new(), "", 0).unwrap();
        assert_eq!(world.model.meshes()[0].vertices.len(), vertices, "{name}");
        assert_eq!(world.model.meshes()[0].faces.len(), 8, "{name}");
        world.data.step().unwrap();
        let velocity = world.data.qvel()[0];
        if contact {
            assert!(velocity > 0.1, "{name}: {velocity}");
        } else {
            assert_eq!(velocity, 0., "{name}");
        }
    }
}

#[test]
fn mesh_inertia_and_compiled_frames_match_upstream() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("mesh-inertia");
    let mut files = Assets::new();
    assets(&root, &root.join("assets"), &mut files);
    for (name, entry) in [
        ("model", "model.xml"),
        ("fits", "fits.xml"),
        ("concave", "concave.urdf"),
    ] {
        let xml = fs::read(root.join(entry)).unwrap();
        let binary = fs::read(root.join(format!("{name}.mjb"))).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        let source = World::load_bytes(entry, &xml, &files, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        for mut world in [
            source,
            World::load_bytes("upstream.mjb", &binary, &Assets::new(), "", 0).unwrap(),
            World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
        ] {
            world.data.forward().unwrap();
            check_meshes(&world, &expected["meshes"]);
            let geometry = &expected["geometry"];
            let site_meshes: Vec<_> = world
                .model
                .sites()
                .iter()
                .map(|site| match site.shape {
                    mujoco_core::Shape::Mesh(id) => id as i32,
                    _ => -1,
                })
                .collect();
            assert_eq!(serde_json::json!(site_meshes), geometry["site_dataid"]);
            for (key, values) in [
                (
                    "size",
                    world
                        .model
                        .geoms()
                        .iter()
                        .flat_map(|g| [g.size.x, g.size.y, g.size.z])
                        .collect::<Vec<_>>(),
                ),
                (
                    "local_pos",
                    world
                        .model
                        .geoms()
                        .iter()
                        .flat_map(|g| {
                            let v = g.pose.translation.vector;
                            [v.x, v.y, v.z]
                        })
                        .collect(),
                ),
                (
                    "positions",
                    world
                        .data
                        .geom_poses()
                        .iter()
                        .flat_map(|pose| {
                            let v = pose.translation.vector;
                            [v.x, v.y, v.z]
                        })
                        .collect(),
                ),
                (
                    "matrices",
                    world
                        .data
                        .geom_poses()
                        .iter()
                        .flat_map(|pose| {
                            let mat = pose.rotation.to_rotation_matrix();
                            std::array::from_fn::<_, 9, _>(|i| mat[(i / 3, i % 3)])
                        })
                        .collect(),
                ),
                (
                    "site_size",
                    world
                        .model
                        .sites()
                        .iter()
                        .flat_map(|site| [site.size.x, site.size.y, site.size.z])
                        .collect(),
                ),
                (
                    "site_pos",
                    world
                        .data
                        .site_poses()
                        .iter()
                        .flat_map(|pose| {
                            let v = pose.translation.vector;
                            [v.x, v.y, v.z]
                        })
                        .collect(),
                ),
                (
                    "site_mat",
                    world
                        .data
                        .site_poses()
                        .iter()
                        .flat_map(|pose| {
                            let mat = pose.rotation.to_rotation_matrix();
                            std::array::from_fn::<_, 9, _>(|i| mat[(i / 3, i % 3)])
                        })
                        .collect(),
                ),
            ] {
                check(&values, &geometry[key], 1e-8);
            }
            let velocity: Vec<_> = serde_json::from_value(expected["initial"].clone()).unwrap();
            world
                .data
                .set_state(mujoco_core::State::Velocity, &velocity)
                .unwrap();
            let mut tick = 0;
            for checkpoint in expected["checkpoints"].as_array().unwrap() {
                while tick < checkpoint["tick"].as_u64().unwrap() {
                    world.data.step().unwrap();
                    tick += 1;
                }
                world.data.forward().unwrap();
                check(world.data.qpos(), &checkpoint["qpos"], 1e-8);
                check(world.data.qvel(), &checkpoint["qvel"], 1e-8);
                check(world.data.qacc(), &checkpoint["qacc"], 1e-7);
            }
        }
    }
}

#[test]
fn free_joint_alignment_matches_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("free-alignment");
    let assets = Assets::new();
    for (name, entry) in [
        ("aligned", "aligned.xml"),
        ("override", "override.xml"),
        ("floating", "floating.urdf"),
    ] {
        let xml = fs::read(root.join(entry)).unwrap();
        let binary = fs::read(root.join(format!("{name}.mjb"))).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        let source = World::load_bytes(entry, &xml, &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        for mut world in [
            source,
            World::load_bytes("upstream.mjb", &binary, &assets, "", 0).unwrap(),
            World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
        ] {
            world.data.forward().unwrap();
            check(world.data.qpos(), &expected["default"], 1e-9);
            let names = expected["body_names"].as_array().unwrap();
            assert_eq!(world.data.body_poses().len(), names.len());
            for (id, name) in names.iter().enumerate() {
                assert_eq!(world.model.body_id(name.as_str().unwrap()), Some(id));
            }
            let cameras: Vec<_> = (0..world.model.cameras().len())
                .map(|id| world.data.camera_pose(id))
                .collect();
            for (name, poses) in [
                ("geom", world.data.geom_poses()),
                ("site", world.data.site_poses()),
                ("camera", &cameras),
            ] {
                let positions: Vec<_> = poses
                    .iter()
                    .flat_map(|pose| [pose.translation.x, pose.translation.y, pose.translation.z])
                    .collect();
                let rotations: Vec<_> = poses
                    .iter()
                    .flat_map(|pose| {
                        let matrix = pose.rotation.to_rotation_matrix();
                        [0, 1, 2].map(|row| [matrix[(row, 0)], matrix[(row, 1)], matrix[(row, 2)]])
                    })
                    .flatten()
                    .collect();
                check(&positions, &expected["frames"][name][0], 1e-8);
                check(&rotations, &expected["frames"][name][1], 1e-8);
            }
            let keys = expected["keys"].as_array().unwrap();
            assert_eq!(world.model.keyframe_id(""), None);
            for (id, key) in keys.iter().enumerate() {
                let name = key["name"].as_str().unwrap();
                assert_eq!(
                    world.model.keyframe_id(name),
                    (!name.is_empty()).then_some(id)
                );
                world.data.reset_keyframe(id).unwrap();
                check(world.data.qpos(), &key["qpos"], 1e-9);
                check(world.data.qvel(), &key["qvel"], 1e-9);
                check(world.data.ctrl(), &key["ctrl"], 1e-9);
                check(
                    &[world.data.time()],
                    &Value::Array(vec![key["time"].clone()]),
                    1e-9,
                );
            }
            assert!(world.data.reset_keyframe(keys.len()).is_err());
            world.data.reset();
            if let Some(id) = world.model.keyframe_id("spin") {
                world.data.reset_keyframe(id).unwrap();
            } else {
                let velocity: Vec<_> =
                    serde_json::from_value(expected["initial"]["qvel"].clone()).unwrap();
                world
                    .data
                    .set_state(mujoco_core::State::Velocity, &velocity)
                    .unwrap();
            }
            let mut tick = 0;
            for checkpoint in expected["checkpoints"].as_array().unwrap() {
                while tick < checkpoint["tick"].as_u64().unwrap() {
                    world.data.step().unwrap();
                    tick += 1;
                }
                world.data.forward().unwrap();
                check(world.data.qpos(), &checkpoint["qpos"], 1e-8);
                check(world.data.qvel(), &checkpoint["qvel"], 1e-8);
                check(world.data.qacc(), &checkpoint["qacc"], 1e-7);
            }
        }
    }
}

#[test]
fn textures_and_materials_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("textures");
    let mut files = Assets::new();
    assets(&root, &root.join("assets"), &mut files);
    let xml = fs::read_to_string(root.join("model.xml")).unwrap();
    let binary = fs::read(root.join("upstream.mjb")).unwrap();
    let expected: Value =
        serde_json::from_slice(&fs::read(root.join("reference.json")).unwrap()).unwrap();
    let source = World::load(&xml, &files, "", 0).unwrap();
    let encoded = source.model.to_hermetic_mjb().unwrap();
    let id = |index: Option<usize>| index.map_or(-1, |index| index as i32);
    for world in [
        source,
        World::load_bytes("upstream.mjb", &binary, &Assets::new(), "", 0).unwrap(),
        World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
    ] {
        let textures = world.model.textures();
        let reference = expected["textures"].as_array().unwrap();
        assert_eq!(textures.len(), reference.len());
        for (texture, reference) in textures.iter().zip(reference) {
            assert_eq!(&texture.name, reference["name"].as_str().unwrap());
            assert_eq!(texture.width as u64, reference["width"].as_u64().unwrap());
            assert_eq!(texture.height as u64, reference["height"].as_u64().unwrap());
            assert_eq!(
                texture.channels as u64,
                reference["channels"].as_u64().unwrap()
            );
            assert_eq!(texture.kind as i64, reference["kind"].as_i64().unwrap());
            assert_eq!(
                texture.color_space as i64,
                reference["color_space"].as_i64().unwrap()
            );
            let pixels: Vec<u8> = serde_json::from_value(reference["pixels"].clone()).unwrap();
            assert_eq!(texture.pixels(), pixels, "texture {}", texture.name);
        }
        let roles: Vec<[i32; 10]> =
            serde_json::from_value(expected["material_textures"].clone()).unwrap();
        let repeats: Vec<[f32; 2]> = serde_json::from_value(expected["repeats"].clone()).unwrap();
        let uniform: Vec<bool> = serde_json::from_value(expected["uniform"].clone()).unwrap();
        assert_eq!(world.model.materials().len(), roles.len());
        for (i, material) in world.model.materials().iter().enumerate() {
            assert_eq!(material.textures.map(id), roles[i]);
            assert_eq!(material.repeat, repeats[i]);
            assert_eq!(material.uniform, uniform[i]);
        }
        for (actual, expected) in [
            (
                world
                    .model
                    .geoms()
                    .iter()
                    .map(|geom| id(geom.material))
                    .collect::<Vec<_>>(),
                &expected["geom_material"],
            ),
            (
                world
                    .model
                    .sites()
                    .iter()
                    .map(|site| id(site.material))
                    .collect::<Vec<_>>(),
                &expected["site_material"],
            ),
        ] {
            let expected: Vec<i32> = serde_json::from_value(expected.clone()).unwrap();
            assert_eq!(actual, expected);
        }
        assert_eq!(world.model.geoms()[0].rgba, [1.; 4]);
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

#[test]
fn orientation_actuators_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("orientation-actuators");
    let assets = Assets::new();
    for integrator in ["Euler", "RK4", "implicitfast"] {
        let entry = format!("{integrator}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for (kind, mut world) in [
            ("source", source),
            (
                "upstream MJB",
                World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            ),
            (
                "encoded MJB",
                World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
            ),
        ] {
            assert_eq!(world.model.actuator_controls(1), Some(3..7));
            assert_eq!(world.model.actuator_controls(3), Some(10..11));
            assert_eq!(world.model.actuator_outputs(0), Some(0..3));
            assert_eq!(world.model.actuator_outputs(1), Some(3..6));
            assert_eq!(world.model.actuator_outputs(3), Some(9..10));
            assert_eq!(world.model.actuator_outputs(4), None);
            assert_eq!(
                world.model.control_names().collect::<Vec<_>>(),
                [
                    "ball setpoint x",
                    "ball setpoint y",
                    "ball setpoint z",
                    "site setpoint w",
                    "site setpoint x",
                    "site setpoint y",
                    "site setpoint z",
                    "integrator x",
                    "integrator y",
                    "integrator z",
                    "scalar",
                ]
            );
            world.data.reset_keyframe(0).unwrap();
            let mut tick = 0;
            for expected in expected.as_array().unwrap() {
                let target = expected["tick"].as_u64().unwrap();
                while tick < target {
                    world.data.step().unwrap();
                    tick += 1;
                }
                let controls: Vec<f64> = serde_json::from_value(expected["ctrl"].clone()).unwrap();
                world.data.ctrl_mut().copy_from_slice(&controls);
                world.data.forward().unwrap();
                for (key, actual, tolerance) in [
                    (
                        "act",
                        world.data.state(mujoco_core::State::Activation).as_slice(),
                        1e-9,
                    ),
                    ("qpos", world.data.qpos(), 1e-8),
                    ("qvel", world.data.qvel(), 1e-8),
                    ("qacc", world.data.qacc(), 1e-7),
                    ("forces", world.data.actuator_force(), 1e-8),
                    ("sensors", world.data.sensordata(), 1e-8),
                ] {
                    let reference: Vec<f64> =
                        serde_json::from_value(expected[key].clone()).unwrap();
                    assert_eq!(actual.len(), reference.len());
                    for (index, (a, b)) in actual.iter().zip(reference).enumerate() {
                        assert!(
                            (a - b).abs() < tolerance,
                            "{integrator} {kind} tick {tick} {key}[{index}]: {a:.12} vs {b:.12}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn urdf_mesh_identity_matches_upstream_after_path_stripping_and_mjb_export() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("urdf-meshes");
    for strip_path in ["true", "false"] {
        let entry = format!("strip-{strip_path}.urdf");
        let path = root.join(&entry);
        let mut assets = Assets::new();
        for name in ["part1.obj", "part.obj", "left/part.obj", "right/part.obj"] {
            if strip_path == "true" && name.contains('/')
                || strip_path == "false" && name == "part.obj"
            {
                continue;
            }
            assets.insert(name.into(), fs::read(root.join(name)).unwrap());
        }
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for world in [
            source,
            World::load_bytes("native.mjb", &upstream, &Assets::new(), "", 0).unwrap(),
            World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
        ] {
            assert_eq!(
                world.model.meshes().len(),
                expected["count"].as_u64().unwrap() as usize
            );
            for geom in world.model.geoms() {
                assert_eq!(
                    geom.shape,
                    mujoco_core::Shape::Mesh(
                        expected["geom_meshes"][&geom.name].as_u64().unwrap() as usize
                    ),
                    "{}",
                    geom.name,
                );
            }
        }
    }
}

#[test]
fn rigid_equalities_match_upstream_through_hermetic_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("spatial-equalities");
    let assets = Assets::new();
    for case in [
        "body-connect",
        "world-connect",
        "site-connect",
        "body-weld",
        "world-weld",
        "relative-weld",
        "site-weld",
        "disabled",
        "inactive",
    ] {
        let entry = format!("{case}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for (kind, mut world) in [
            ("source", source),
            (
                "upstream MJB",
                World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            ),
            (
                "encoded MJB",
                World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
            ),
        ] {
            assert_eq!(world.model.equality_id("coupling"), Some(0));
            assert_eq!(world.model.equality_id("scalar"), Some(1));
            assert_eq!(world.model.equality_id(""), None);
            world.data.reset_keyframe(0).unwrap();
            let state = mujoco_core::State::EqualityActive;
            assert!(world.data.set_state(state, &[0.5, 0.]).is_err());
            let default = vec![f64::from(case != "inactive"), 0.];
            assert_eq!(world.data.state(state), default);
            let mut tick = 0;
            for expected in expected.as_array().unwrap() {
                let target = expected["tick"].as_u64().unwrap();
                while tick < target {
                    world.data.step().unwrap();
                    tick += 1;
                }
                let active: Vec<f64> =
                    serde_json::from_value(expected["equalities"].clone()).unwrap();
                if target == 17 {
                    world.data.set_state(state, &active).unwrap();
                }
                assert_eq!(world.data.state(state), active);
                world.data.forward().unwrap();
                for (key, actual, tolerance) in [
                    ("qpos", world.data.qpos(), 1e-8),
                    ("qvel", world.data.qvel(), 1e-8),
                    ("qacc", world.data.qacc(), 1e-7),
                    ("sensors", world.data.sensordata(), 1e-8),
                ] {
                    let reference: Vec<f64> =
                        serde_json::from_value(expected[key].clone()).unwrap();
                    assert_eq!(actual.len(), reference.len());
                    for (index, (a, b)) in actual.iter().zip(reference).enumerate() {
                        assert!(
                            (a - b).abs() < tolerance,
                            "{case} {kind} tick {tick} {key}[{index}]: {a:.12} vs {b:.12}"
                        );
                    }
                }
            }
            world.data.reset();
            assert_eq!(world.data.state(state), default);
        }
    }
}

#[test]
fn mocap_welds_contacts_and_keyframes_match_upstream_through_mjb() {
    use mujoco_core::State::{MocapPosition, MocapQuaternion};

    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("mocap");
    let assets = Assets::new();
    for integrator in ["Euler", "RK4", "implicitfast"] {
        let entry = format!("{integrator}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for (kind, mut world) in [
            ("source", source),
            (
                "upstream MJB",
                World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            ),
            (
                "encoded MJB",
                World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
            ),
        ] {
            let model = &world.model;
            let target = model.body_id("target").unwrap();
            let marker = model.body_id("marker").unwrap_or(target);
            let payload = model.body_id("payload").unwrap();
            assert_eq!(model.body_mocap_id(target), Some(0));
            assert_eq!(model.body_mocap_id(marker), Some(0));
            assert_eq!(model.body_mocap_id(model.body_id("pad").unwrap()), Some(1));
            assert_eq!(model.body_mocap_id(payload), None);
            assert!(model.body_can_move(marker));
            assert!(world.data.set_state(MocapPosition, &[0.; 3]).is_err());
            assert!(
                world
                    .data
                    .set_state(MocapQuaternion, &[f64::INFINITY; 8])
                    .is_err()
            );
            check(
                &world.data.state(MocapPosition),
                &expected["keys"][0]["mpos"],
                1e-12,
            );
            check(
                &world.data.state(MocapQuaternion),
                &expected["keys"][0]["mquat"],
                1e-12,
            );
            for (id, key) in expected["keys"].as_array().unwrap().iter().enumerate() {
                world.data.reset_keyframe(id).unwrap();
                world.data.forward().unwrap();
                check(world.data.mocap_pos(), &key["mpos"], 1e-12);
                check(world.data.mocap_quat(), &key["mquat"], 1e-12);
                check(world.data.sensordata(), &key["sensors"], 1e-9);
            }

            world.data.reset_keyframe(1).unwrap();
            let mut tick = 0;
            for expected in expected["samples"].as_array().unwrap() {
                let target = expected["tick"].as_u64().unwrap();
                while tick < target {
                    world.data.step().unwrap();
                    tick += 1;
                }
                if tick == 10 {
                    let pos: Vec<f64> = serde_json::from_value(expected["mpos"].clone()).unwrap();
                    let quat: Vec<f64> = serde_json::from_value(expected["mquat"].clone()).unwrap();
                    world.data.set_state(MocapPosition, &pos).unwrap();
                    world.data.mocap_quat_mut().copy_from_slice(&quat);
                }
                world.data.forward().unwrap();
                for (key, actual, tolerance) in [
                    ("mpos", world.data.state(MocapPosition).as_slice(), 1e-12),
                    ("mquat", world.data.state(MocapQuaternion).as_slice(), 1e-12),
                    ("qpos", world.data.qpos(), 1e-8),
                    ("qvel", world.data.qvel(), 1e-8),
                    ("qacc", world.data.qacc(), 1e-7),
                    ("sensors", world.data.sensordata(), 1e-8),
                ] {
                    let reference: Vec<f64> =
                        serde_json::from_value(expected[key].clone()).unwrap();
                    assert_eq!(actual.len(), reference.len());
                    for (index, (a, b)) in actual.iter().zip(reference).enumerate() {
                        assert!(
                            (a - b).abs() < tolerance,
                            "{integrator} {kind} tick {tick} {key}[{index}]: {a:.12} vs {b:.12}"
                        );
                    }
                }
            }

            let local_point = nalgebra::Vector3::new(0.06, -0.04, 0.02);
            let delta = nalgebra::Vector3::new(0.11, 0.17, -0.21);
            let old_position = nalgebra::Vector3::from_column_slice(&world.data.mocap_pos()[..3]);
            let old_rotation = world.data.mocap_quat().to_vec();
            let point = world.data.body_poses()[marker].transform_point(&local_point.into());
            world.data.drag = Some(mujoco_core::Drag {
                body: marker,
                local_point,
                target: point.coords + delta,
            });
            world.data.forward().unwrap();
            let new_position = nalgebra::Vector3::from_column_slice(&world.data.mocap_pos()[..3]);
            assert!((new_position - old_position - delta).norm() < 1e-12);
            assert_eq!(world.data.mocap_quat(), old_rotation);
            assert!(
                world
                    .data
                    .state(mujoco_core::State::AppliedForce)
                    .iter()
                    .all(|&force| force == 0.)
            );
            world.data.reset();
            check(
                &world.data.state(MocapPosition),
                &expected["keys"][0]["mpos"],
                1e-12,
            );
        }
    }
}

#[test]
fn tracking_camera_and_light_poses_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("view-tracking");
    let assets = Assets::new();
    for fuse in ["false", "true"] {
        let entry = format!("fuse-{fuse}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for (kind, mut world) in [
            ("source", source),
            (
                "upstream MJB",
                World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            ),
            (
                "encoded MJB",
                World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
            ),
        ] {
            assert!(world.model.body_id("beacon").is_some());
            assert_eq!(world.model.lights().len(), 5);
            for (frame, expected) in expected.as_array().unwrap().iter().enumerate() {
                if frame == 1 {
                    world.data.reset_keyframe(0).unwrap();
                } else if frame == 2 {
                    for _ in 0..15 {
                        world.data.step().unwrap();
                    }
                }
                world.data.forward().unwrap();
                println!("fuse {fuse} {kind} frame {frame}");
                for id in 0..world.model.cameras().len() {
                    let pose = world.data.camera_pose(id);
                    let matrix = pose.rotation.to_rotation_matrix();
                    let row_major: [f64; 9] = std::array::from_fn(|i| matrix[(i / 3, i % 3)]);
                    println!("camera {}", world.model.cameras()[id].name);
                    check(
                        pose.translation.vector.as_slice(),
                        &expected["camera_positions"][id],
                        1e-10,
                    );
                    check(&row_major, &expected["camera_rotations"][id], 1e-10);
                }
                for id in 0..world.model.lights().len() {
                    let (position, direction) = world.data.light_pose(id);
                    println!("light index {id}");
                    check(position.as_slice(), &expected["light_positions"][id], 1e-10);
                    check(
                        direction.as_slice(),
                        &expected["light_directions"][id],
                        1e-10,
                    );
                }
                check(world.data.sensordata(), &expected["sensors"], 1e-9);
            }
        }
    }
}

#[test]
fn rigid_mjcf_frames_and_euler_sequences_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("rigid-frames");
    let assets = Assets::new();
    for case in ["degrees", "radians", "scaled"] {
        let entry = format!("{case}.xml");
        let path = root.join(&entry);
        let source = World::load_bytes(&entry, &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
        let encoded = source.model.to_hermetic_mjb().unwrap();
        let upstream = fs::read(path.with_extension("mjb")).unwrap();
        let expected: Value =
            serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
        for (kind, mut world) in [
            ("source", source),
            (
                "upstream MJB",
                World::load_bytes("native.mjb", &upstream, &assets, "", 0).unwrap(),
            ),
            (
                "encoded MJB",
                World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
            ),
        ] {
            println!("{case} {kind}");
            assert_eq!(world.model.body_id("shoulder"), Some(1));
            assert_eq!(world.model.body_id("forearm"), Some(2));
            assert_eq!(world.model.body_id("floating"), Some(3));
            assert_eq!(world.model.body_id("assembly"), None);
            assert_eq!(
                world.model.geoms()[world.model.geom_id("shaft").unwrap()].rgba,
                [0.76, 0.18, 0.43, 1.]
            );
            assert_eq!(
                world.model.geoms()[world.model.geom_id("forearm").unwrap()].rgba,
                [0.19, 0.68, 0.32, 1.]
            );
            assert_eq!(
                world.model.geoms()[world.model.geom_id("tip").unwrap()].rgba,
                [0.36, 0.56, 0.83, 1.]
            );
            check(world.data.qpos(), &expected["initial"], 1e-12);
            world
                .data
                .reset_keyframe(world.model.keyframe_id("warm").unwrap())
                .unwrap();
            let keyframe = &expected["key"];
            check(world.data.qpos(), &keyframe["qpos"], 1e-12);
            check(world.data.qvel(), &keyframe["qvel"], 1e-12);
            check(world.data.ctrl(), &keyframe["ctrl"], 1e-12);
            check(
                &world.data.state(mujoco_core::State::Activation),
                &keyframe["act"],
                1e-12,
            );
            world.data.reset();
            for (component, key) in [
                (mujoco_core::State::Position, "qpos"),
                (mujoco_core::State::Velocity, "qvel"),
                (mujoco_core::State::Control, "ctrl"),
            ] {
                let state: Vec<f64> =
                    serde_json::from_value(expected["state"][key].clone()).unwrap();
                world.data.set_state(component, &state).unwrap();
            }
            let mut tick = 0;
            for sample in expected["samples"].as_array().unwrap() {
                let target = sample["tick"].as_u64().unwrap();
                while tick < target {
                    world.data.step().unwrap();
                    tick += 1;
                }
                world.data.forward().unwrap();
                println!("{case} {kind} tick {tick}");
                check(world.data.qpos(), &sample["qpos"], 1e-8);
                check(world.data.qvel(), &sample["qvel"], 1e-8);
                check(world.data.qacc(), &sample["qacc"], 1e-7);
                check(world.data.sensordata(), &sample["sensors"], 1e-8);
                let camera_poses: Vec<_> = (0..world.model.cameras().len())
                    .map(|id| world.data.camera_pose(id))
                    .collect();
                for (poses, pos_key, mat_key) in [
                    (world.data.body_poses(), "body_pos", "body_mat"),
                    (world.data.geom_poses(), "geom_pos", "geom_mat"),
                    (world.data.site_poses(), "site_pos", "site_mat"),
                    (camera_poses.as_slice(), "cam_pos", "cam_mat"),
                ] {
                    assert_eq!(poses.len(), sample[pos_key].as_array().unwrap().len());
                    for (id, pose) in poses.iter().enumerate() {
                        let matrix = pose.rotation.to_rotation_matrix();
                        let row_major: [f64; 9] = std::array::from_fn(|i| matrix[(i / 3, i % 3)]);
                        check(
                            pose.translation.vector.as_slice(),
                            &sample[pos_key][id],
                            1e-8,
                        );
                        check(&row_major, &sample[mat_key][id], 1e-8);
                    }
                }
                let (position, direction) = world.data.light_pose(0);
                check(position.as_slice(), &sample["light_pos"][0], 1e-8);
                check(direction.as_slice(), &sample["light_dir"][0], 1e-8);
            }
        }
    }
}

#[test]
fn anisotropic_mjcf_frames_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let path = Path::new(&root).join("rigid-frames/anisotropic.xml");
    let assets = Assets::new();
    let source =
        World::load_bytes("anisotropic.xml", &fs::read(&path).unwrap(), &assets, "", 0).unwrap();
    let encoded = source.model.to_hermetic_mjb().unwrap();
    let upstream = fs::read(path.with_extension("mjb")).unwrap();
    let reference: Value =
        serde_json::from_slice(&fs::read(path.with_extension("json")).unwrap()).unwrap();
    for mut world in [
        source,
        World::load_bytes("upstream.mjb", &upstream, &assets, "", 0).unwrap(),
        World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
    ] {
        world
            .data
            .reset_keyframe(world.model.keyframe_id("warm").unwrap())
            .unwrap();
        check(world.data.qpos(), &reference["state"]["qpos"], 1e-12);
        check(world.data.qvel(), &reference["state"]["qvel"], 1e-12);
        check(world.data.ctrl(), &reference["state"]["ctrl"], 1e-12);
        let mut tick = 0;
        for sample in reference["samples"].as_array().unwrap() {
            let target = sample["tick"].as_u64().unwrap();
            while tick < target {
                world.data.step().unwrap();
                tick += 1;
            }
            world.data.forward().unwrap();
            check(world.data.qpos(), &sample["qpos"], 1e-8);
            check(world.data.qvel(), &sample["qvel"], 1e-8);
            check(world.data.qacc(), &sample["qacc"], 1e-7);
            check(world.data.sensordata(), &sample["sensors"], 1e-8);
        }
    }
}

#[test]
fn scaled_mesh_and_heightfield_instances_match_upstream_through_mjb() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("scaled-assets");
    let mut bundle = Assets::new();
    assets(&root, &root.join("assets"), &mut bundle);
    let source = World::load_bytes(
        "model.xml",
        &fs::read(root.join("model.xml")).unwrap(),
        &bundle,
        "",
        0,
    )
    .unwrap();
    let encoded = source.model.to_hermetic_mjb().unwrap();
    let upstream = fs::read(root.join("upstream.mjb")).unwrap();
    let reference: Value =
        serde_json::from_slice(&fs::read(root.join("reference.json")).unwrap()).unwrap();
    let checkpoints = reference["checkpoints"].as_array().unwrap();
    for mut world in [
        source,
        World::load_bytes("upstream.mjb", &upstream, &Assets::new(), "", 0).unwrap(),
        World::load_bytes("encoded.mjb", &encoded, &Assets::new(), "", 0).unwrap(),
    ] {
        world.data.forward().unwrap();
        check_meshes(&world, &reference["meshes"]);
        let shapes = world.model.geoms().iter().map(|geom| geom.shape);
        for (id, shape) in shapes.enumerate() {
            let asset = match shape {
                mujoco_core::Shape::Mesh(id) | mujoco_core::Shape::HeightField(id) => id as i64,
                _ => -1,
            };
            assert_eq!(asset, reference["geom_dataid"][id].as_i64().unwrap());
            check(
                world.model.geoms()[id].size.as_slice(),
                &reference["geom_size"][id],
                1e-7,
            );
        }
        assert_eq!(
            world.model.sites()[0].shape,
            mujoco_core::Shape::Mesh(reference["site_dataid"][0].as_u64().unwrap() as usize),
        );
        assert_eq!(
            world.model.meshes().len(),
            reference["mesh_names"].as_array().unwrap().len()
        );
        let hfields = reference["hfields"].as_array().unwrap();
        assert_eq!(world.model.heightfields().len(), hfields.len());
        for (field, expected) in world.model.heightfields().iter().zip(hfields) {
            assert_eq!(field.name, expected["name"].as_str().unwrap());
            check(&field.size, &expected["size"], 1e-10);
            let samples: Vec<_> = field.elevations().iter().copied().map(f64::from).collect();
            check(&samples, &expected["samples"], 1e-7);
        }

        let velocity: Vec<_> = serde_json::from_value(checkpoints[0]["qvel"].clone()).unwrap();
        world.data.qvel_mut().copy_from_slice(&velocity);
        let mut tick = 0;
        for expected in checkpoints {
            while tick < expected["tick"].as_u64().unwrap() {
                world.data.step().unwrap();
                tick += 1;
            }
            world.data.forward().unwrap();
            check(world.data.qpos(), &expected["qpos"], 1e-7);
            check(world.data.qvel(), &expected["qvel"], 1e-7);
            check(world.data.qacc(), &expected["qacc"], 1e-6);
            check(world.data.sensordata(), &expected["sensors"], 1e-7);
        }
    }
}

#[test]
fn scaled_frame_references_match_upstream_through_mjb() {
    use mujoco_core::State;

    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root).join("frame-references");
    let assets = Assets::new();
    let source = World::load_bytes(
        "model.xml",
        &fs::read(root.join("model.xml")).unwrap(),
        &assets,
        "",
        0,
    )
    .unwrap();
    let encoded = source.model.to_hermetic_mjb().unwrap();
    let upstream = fs::read(root.join("upstream.mjb")).unwrap();
    let reference: Value =
        serde_json::from_slice(&fs::read(root.join("reference.json")).unwrap()).unwrap();
    for (format, mut world) in [
        ("MJCF", source),
        (
            "upstream MJB",
            World::load_bytes("upstream.mjb", &upstream, &assets, "", 0).unwrap(),
        ),
        (
            "Rust MJB",
            World::load_bytes("encoded.mjb", &encoded, &assets, "", 0).unwrap(),
        ),
    ] {
        println!("{format}");
        world
            .data
            .reset_keyframe(world.model.keyframe_id("warm").unwrap())
            .unwrap();
        let mut tick = 0;
        for expected in reference["checkpoints"].as_array().unwrap() {
            let target = expected["tick"].as_u64().unwrap();
            while tick < target {
                world.data.step().unwrap();
                tick += 1;
            }
            world.data.forward().unwrap();
            check(world.data.qpos(), &expected["qpos"], 1e-8);
            check(world.data.qvel(), &expected["qvel"], 1e-8);
            check(world.data.ctrl(), &expected["ctrl"], 1e-10);
            check(world.data.qacc(), &expected["qacc"], 1e-7);
            check(world.data.sensordata(), &expected["sensors"], 1e-8);
            check(&world.data.state(State::Activation), &expected["act"], 1e-9);
        }
        for (name, qacc) in reference["spatial_acceleration"].as_object().unwrap() {
            world
                .data
                .reset_keyframe(world.model.keyframe_id("warm").unwrap())
                .unwrap();
            let mut active = vec![0.; world.data.state(State::EqualityActive).len()];
            active[world.model.equality_id(name).unwrap()] = 1.;
            world
                .data
                .set_state(State::EqualityActive, &active)
                .unwrap();
            world.data.forward().unwrap();
            println!("{format}: {name}");
            check(world.data.qacc(), qacc, 1e-6);
        }
    }
}
