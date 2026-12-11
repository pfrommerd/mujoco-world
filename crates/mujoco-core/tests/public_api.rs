use mujoco_core::{Assets, Data, Drag, Mesh, Model, Shape, State};

#[test]
fn mujoco_rs_wrappers_compile_edit_and_step() {
    #[cfg(not(feature = "rust-engine"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use mujoco_core::prelude::*;
    let mut vfs = MjVfs::new();
    vfs.add_from_buffer(
        "models/model.xml",
        br#"<mujoco><include file="body.xml"/>
            <actuator><motor name="drive" joint="slide"/></actuator>
            <sensor><jointpos name="position" joint="slide"/></sensor>
            </mujoco>"#,
    )
    .unwrap();
    vfs.add_from_buffer(
        "models/body.xml",
        br#"<mujocoinclude><worldbody>
        <body><joint name="slide" type="slide"/><geom size=".1"/></body>
        </worldbody></mujocoinclude>"#,
    )
    .unwrap();
    let mut spec = MjSpec::from_xml_vfs("models/model.xml", &vfs).unwrap();
    assert!(spec.set_timestep(f64::NAN).is_err());
    spec.set_timestep(0.01).unwrap();
    spec.set_gravity([0., 0., 0.]).unwrap();
    spec.set_option_attribute("iterations", "3").unwrap();
    assert!(spec.set_option_attribute("bad name", "1").is_err());
    assert!(spec.set_option_attribute("1invalid", "1").is_err());
    let model = spec.compile().unwrap();
    let mut data: MjData<&MjModel> = model.make_data();
    let joint = data.joint("slide").unwrap();
    joint.view_mut(&mut data).qvel[0] = 0.5;
    data.step();
    assert_eq!(data.time(), 0.01);
    assert!((joint.view(&data).qpos[0] - 0.005).abs() < 1e-12);
    let actuator = data.actuator("drive").unwrap();
    actuator.view_mut(&mut data).ctrl[0] = 0.2;
    data.forward();
    assert_eq!(actuator.view(&data).force, [0.2]);
    let sensor = data.sensor("position").unwrap();
    assert_eq!(sensor.view(&data).sensordata, joint.view(&data).qpos);
    let exported = MjModel::from_buffer(&model.to_hermetic_mjb().unwrap()).unwrap();
    assert_eq!(exported.timestep(), model.timestep());

    spec.set_timestep(0.02).unwrap();
    assert_eq!(spec.compile().unwrap().timestep(), 0.02);
    assert_eq!(model.timestep(), 0.01);
    let mut recompiled = model;
    spec.recompile(&mut recompiled).unwrap();
    assert_eq!(recompiled.timestep(), 0.02);
    let mut data = recompiled.make_data();
    assert_eq!(data.time(), 0.);
    data.qvel_mut()[0] = 0.5;
    data.step();
    assert_eq!(data.time(), 0.02);
    assert!((data.qpos()[0] - 0.01).abs() < 1e-12);
    assert!(MjSpec::from_xml_string("<mujoco>").is_err());
    let mut empty = MjSpec::new();
    empty.set_timestep(0.03).unwrap();
    assert_eq!(empty.compile().unwrap().timestep(), 0.03);

    let mut edited = MjSpec::from_xml_string("<mujoco><worldbody/></mujoco>").unwrap();
    edited
        .add_element("worldbody", None, "body", &[("name", "added")])
        .unwrap();
    edited
        .add_element(
            "body",
            Some("added"),
            "joint",
            &[("name", "added_joint"), ("type", "slide")],
        )
        .unwrap();
    edited
        .add_element(
            "body",
            Some("added"),
            "geom",
            &[("name", "added_geom"), ("size", ".1")],
        )
        .unwrap();
    let edited_model = edited.compile().unwrap();
    assert!(edited_model.body_id("added").is_some());
    assert!(edited_model.joint_id("added_joint").is_some());
    assert!(edited_model.geom_id("added_geom").is_some());
    edited.delete_element("joint", "added_joint").unwrap();
    let edited_model = edited.compile().unwrap();
    assert!(edited_model.joint_id("added_joint").is_none());
    assert!(edited_model.geom_id("added_geom").is_some());
    edited.delete_element("geom", "added_geom").unwrap();
    let edited_model = edited.compile().unwrap();
    assert!(edited_model.body_id("added").is_some());
    assert!(edited_model.geom_id("added_geom").is_none());
    edited.delete_element("body", "added").unwrap();
    let edited_model = edited.compile().unwrap();
    assert!(edited_model.body_id("added").is_none());
    assert!(edited.delete_element("mujoco", "model").is_err());

    let mut ambiguous = MjSpec::from_xml_string(
        "<mujoco><worldbody><body name=\"duplicate\"/><body name=\"duplicate\"/></worldbody></mujoco>",
    )
    .unwrap();
    let before = ambiguous.to_xml_string().unwrap();
    assert!(
        ambiguous
            .add_element("body", Some("duplicate"), "site", &[("name", "marker")],)
            .unwrap_err()
            .contains("ambiguous")
    );
    assert_eq!(ambiguous.to_xml_string().unwrap(), before);
    assert!(
        ambiguous
            .delete_element("body", "duplicate")
            .unwrap_err()
            .contains("ambiguous")
    );
    assert_eq!(ambiguous.to_xml_string().unwrap(), before);

    let mut typed = MjSpec::new();
    typed
        .world_body_mut()
        .add_body_with_pos("typed_body", Some([0., 0., 0.2]))
        .unwrap();
    let mut body = typed.body_mut("typed_body");
    body.add_joint("typed_joint", "slide").unwrap();
    body.add_geom("typed_geom", "sphere", ".1").unwrap();
    body.add_site("typed_site", [0., 0., 0.1]).unwrap();
    assert!(body.add_site("invalid_site", [f64::NAN, 0., 0.]).is_err());
    let typed_model = typed.compile().unwrap();
    assert!(typed_model.body_id("typed_body").is_some());
    assert!(typed_model.joint_id("typed_joint").is_some());
    assert!(typed_model.geom_id("typed_geom").is_some());
    assert!(typed_model.site_id("typed_site").is_some());
}

#[test]
fn mujoco_rs_wrappers_load_model_dependencies_from_disk() {
    #[cfg(not(feature = "rust-engine"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use mujoco_core::prelude::*;
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/parity/repros/option_include.xml");
    let model = MjModel::from_xml(&file).unwrap();
    assert!(model.timestep() > 0.);
    let mut spec = MjSpec::from_xml(file).unwrap();
    spec.set_gravity([0., 0., 0.]).unwrap();
    assert_eq!(spec.compile().unwrap().timestep(), model.timestep());
}

#[test]
fn same_model_and_data_api_on_either_backend() {
    #[cfg(not(feature = "rust-engine"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let model = Model::from_xml(
        r#"<mujoco><size nuserdata="2"/><option gravity="0 0 0"/><worldbody>
            <body name="slider"><joint type="slide"/><geom size=".1" mass="2"/></body>
        </worldbody><keyframe><key name="zero"/></keyframe></mujoco>"#,
        &Assets::new(),
    )
    .unwrap();
    let _: &[Mesh] = model.meshes();
    assert!(matches!(model.geoms()[0].shape, Shape::Sphere));
    let mut data: Data = model.make_data().unwrap();
    assert_eq!(data.state(State::UserData), [0.; 2]);
    data.set_state(State::UserData, &[1., -3.]).unwrap();
    assert!(data.set_state(State::UserData, &[0.]).is_err());
    assert!(
        data.set_state(State::UserData, &[0., f64::INFINITY])
            .is_err()
    );
    assert_eq!(data.state(State::Position), [0.]);
    assert!(data.set_state(State::Velocity, &[f64::NAN]).is_err());
    assert!(data.set_state(State::AppliedForce, &[1., 2.]).is_err());
    data.set_state(State::AppliedForce, &[2.]).unwrap();
    data.forward().unwrap();
    assert_eq!(data.state(State::Time), [0.]);
    data.step().unwrap();
    assert_eq!(data.state(State::UserData), [1., -3.]);
    assert_eq!(data.state(State::Time), [0.002]);
    assert!((data.state(State::Velocity)[0] - 0.002).abs() < 1e-12);
    data.reset();
    assert_eq!(data.state(State::UserData), [0.; 2]);
    assert_eq!(data.state(State::Velocity), [0.]);
    assert_eq!(data.state(State::AppliedForce), [0.]);
    data.set_state(State::Velocity, &[0.5]).unwrap();
    data.drag = Some(Drag {
        body: model.body_id("slider").unwrap(),
        local_point: nalgebra::Vector3::zeros(),
        target: nalgebra::Vector3::new(0., 0., 0.1),
    });
    data.forward().unwrap();
    assert!((data.qacc()[0] - 0.5).abs() < 1e-12);
    assert_eq!(data.state(State::AppliedForce), [0.]);
    data.set_state(State::UserData, &[2., 5.]).unwrap();
    data.reset_keyframe(model.keyframe_id("zero").unwrap())
        .unwrap();
    assert_eq!(data.state(State::UserData), [0.; 2]);
}

#[test]
fn split_step_accepts_control_from_sensor_through_owned_wrappers() {
    #[cfg(not(feature = "rust-engine"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use mujoco_core::prelude::*;
    let model=MjModel::from_xml_string(r#"<mujoco>
      <option gravity="0 0 0" timestep=".01"/>
      <worldbody><body><joint name="slide" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
      <actuator><motor name="motor" joint="slide"/></actuator>
      <sensor><jointpos name="sensor" joint="slide"/></sensor>
    </mujoco>"#).unwrap();
    let mut data = model.make_data();
    let joint = data.joint("slide").unwrap();
    let motor = data.actuator("motor").unwrap();
    joint.view_mut(&mut data).qpos[0] = 0.5;
    data.try_step1().unwrap();
    assert_eq!(data.time(), 0.);
    let position = data.sensordata()[0];
    motor.view_mut(&mut data).ctrl[0] = -2. * position;
    data.try_step2().unwrap();
    assert_eq!(data.time(), 0.01);
    assert_eq!(motor.view(&data).force, [-1.]);
    assert!((joint.view(&data).qvel[0] + 0.01).abs() < 1e-12);
    assert!(data.try_step2().is_err());
}
