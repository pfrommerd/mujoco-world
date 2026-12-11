use mujoco_core::{Assets, Data, Drag, Mesh, Model, Shape, State};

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
