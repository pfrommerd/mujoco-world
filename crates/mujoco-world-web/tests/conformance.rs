#![cfg(not(target_arch = "wasm32"))]

use std::{env, fs, path::Path};

use mujoco_core::{
    Assets,
    native::{Library, State},
};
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

#[test]
fn portable_worlds_match_reference() {
    let Some(root) = env::var_os("MUJOCO_WORLD_WEB_FIXTURES") else {
        return;
    };
    let root = Path::new(&root);
    for name in ["stock", "controllers", "pusht"] {
        let path = root.join(name);
        let xml = fs::read_to_string(path.join("model.xml")).unwrap();
        let task = if name == "pusht" {
            fs::read_to_string(path.join("task.json")).unwrap()
        } else {
            String::new()
        };
        let mut files = Assets::new();
        assets(&path, &path.join("assets"), &mut files);
        let expected: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        for expected in expected.as_array().unwrap() {
            println!("{name}, seed {}", expected["seed"]);
            let seed = expected["seed"].as_str().unwrap().parse().unwrap();
            let mut world = World::load(&xml, &files, &task, seed).unwrap();
            let reset = &expected["reset"];
            check(&world.data.qpos, &reset["qpos"], 1e-12);
            check(&world.data.qvel, &reset["qvel"], 1e-12);
            check(&world.data.ctrl, &reset["ctrl"], 1e-12);
            for (control, value) in world
                .data
                .ctrl
                .iter_mut()
                .zip(expected["controls"].as_array().unwrap())
            {
                *control = value.as_f64().unwrap();
            }
            world.data.forward(&world.model).unwrap();
            check(&world.data.actuator_force, &expected["first_forces"], 1e-8);
            for step in 0..expected["steps"].as_u64().unwrap() as usize {
                world.data.step(&world.model).unwrap();
                if let Some(checkpoint) = expected["checkpoints"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|item| item[0].as_u64() == Some(step as u64))
                {
                    world.data.forward(&world.model).unwrap();
                    check(&world.data.qacc, &checkpoint[2], 1e-7);
                    check(&world.data.actuator_force, &checkpoint[3], 1e-7);
                    check(&world.data.qvel, &checkpoint[1]["qvel"], 1e-7);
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
            assert!((world.data.time - end["time"].as_f64().unwrap()).abs() < 1e-12);
            check(&world.data.qpos, &end["qpos"], 3e-5);
            check(&world.data.qvel, &end["qvel"], 2e-4);
            world.reset().unwrap();
            check(&world.data.qpos, &reset["qpos"], 1e-12);
        }
    }
}

#[test]
fn native_backend_loads_reference_library() {
    let (Some(library), Some(root)) = (
        env::var_os("MUJOCO_WORLD_WEB_LIBRARY"),
        env::var_os("MUJOCO_WORLD_WEB_FIXTURES"),
    ) else {
        return;
    };
    let native = unsafe { Library::open(Path::new(&library)) }.unwrap();
    let root = Path::new(&root);
    let model = native.load_xml(&root.join("stock/model.xml")).unwrap();
    let mut data = model.make_data().unwrap();
    let expected: Value =
        serde_json::from_slice(&fs::read(root.join("stock.json")).unwrap()).unwrap();
    assert!(data.set_state(State::Control, &[1.]).is_err());
    data.set_state(State::Control, &[0.2, -0.13]).unwrap();
    for _ in 0..120 {
        data.step();
    }
    check(
        &data.state(State::Position),
        &expected[0]["final"]["qpos"],
        1e-12,
    );
    data.reset();
    check(
        &data.state(State::Velocity),
        &expected[0]["reset"]["qvel"],
        0.,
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
            world.data.ctrl[0] = 8.;
        }
        for _ in 0..160 {
            world.data.step(&world.model).unwrap();
        }
        check(&world.data.qpos, &expected["qpos"], 1e-6);
        check(&world.data.qvel, &expected["qvel"], 1e-5);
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
        world.data.qpos.copy_from_slice(&poses("qpos"));
        world.data.ctrl.copy_from_slice(&poses("ctrl"));
        for _ in 0..ticks("push_ticks") {
            world.data.step(&world.model).unwrap();
        }
        assert!(world.data.qpos[2] > 0.01);
        world.data.ctrl[0] = push["retract_x"].as_f64().unwrap();
        for _ in 0..ticks("retract_ticks") {
            world.data.step(&world.model).unwrap();
        }
        let linear = world.data.qvel[2].hypot(world.data.qvel[3]);
        let angular = world.data.qvel[4].abs();
        assert!(linear.min(angular) > 1e-3);
        for _ in 0..ticks("coast_ticks") {
            world.data.step(&world.model).unwrap();
        }
        let linear_ratio = world.data.qvel[2].hypot(world.data.qvel[3]) / linear;
        let angular_ratio = world.data.qvel[4].abs() / angular;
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
