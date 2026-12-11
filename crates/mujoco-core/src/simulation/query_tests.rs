use crate::{Assets, Model, RayOptions};

const XML: &str = r#"<mujoco>
<asset><mesh name="tetra" vertex="-.2 -.2 -.2  .8 -.2 -.2  -.2 .8 -.2  -.2 -.2 .8"/></asset>
<worldbody>
<geom size=".25" contype="0" conaffinity="0"/>
<geom type="plane" size="4 4 .1" pos="0 0 -1"/>
<site type="mesh" mesh="tetra" pos="0 1 0"/>
<site type="box" size=".5 .2 .3" euler="0 0 90"/>
<body pos="1 0 0"><joint type="slide" axis="1 0 0"/><geom size=".25" group="1"/></body>
</worldbody></mujoco>"#;

#[test]
fn geometry_queries_without_sensors() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut d = Model::from_xml(XML, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    d.kinematics();
    let x = d.geom_distance(0, 2, 0.5).unwrap();
    assert_eq!(x.distance, 0.5);
    assert_eq!(x.points, [[0.25, 0., 0.], [0.75, 0., 0.]]);
    let miss = d.geom_distance(0, 2, 0.4).unwrap();
    assert_eq!(miss.distance, 0.4);
    assert_eq!(miss.points, [[0.; 3]; 2]);
    assert!(d.inside_site(0, [0., 1., 0.]).unwrap());
    assert!(!d.inside_site(0, [0.3, 1.3, 0.3]).unwrap());
    assert!(d.inside_site(1, [0., 0.4, 0.]).unwrap());
    assert!(!d.inside_site(1, [0.4, 0., 0.]).unwrap());
    let rays = [[0., 0., -1.], [1., 0., 0.], [0.; 3]];
    let origin = [1., 0., 1.];
    let hits = d
        .multi_ray(origin, &rays, RayOptions::default(), 1.)
        .unwrap();
    assert_eq!(hits[0].unwrap().geom, 2);
    assert!(hits[1..].iter().all(Option::is_none));
    let far = d
        .multi_ray(origin, &rays, RayOptions::default(), 0.5)
        .unwrap();
    assert_eq!(far[0].unwrap().geom, 1);
    d.qpos_mut()[0] = -0.75;
    d.kinematics();
    assert_eq!(d.geom_distance(2, 0, 0.).unwrap().distance, -0.25);
    assert!(d.geom_distance(3, 0, 0.).is_err());
    assert!(d.inside_site(2, [0.; 3]).is_err());
    assert!(
        d.multi_ray(origin, &[[f64::NAN; 3]], RayOptions::default(), 1.)
            .is_err()
    );
}

#[cfg(all(feature = "native-bindings", feature = "rust-engine"))]
#[test]
fn mixed_geometry_batch_matches_native_scene_rays() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <asset><mesh name="tetra" vertex="0 0 0 .5 0 0 0 .5 0 0 0 .5"/></asset>
        <worldbody><body pos="0 0 2">
            <freejoint/>
            <geom type="sphere" size=".2" pos="-3 -2 0"/>
            <geom type="capsule" size=".15 .25" pos="-3 -1 0" euler="20 30 40"/>
            <geom type="ellipsoid" size=".2 .3 .4" pos="-3 0 0" euler="40 20 30"/>
            <geom type="cylinder" size=".2 .3" pos="-3 1 0" euler="30 40 20"/>
            <geom type="box" size=".2 .3 .4" pos="-3 2 0" euler="25 35 45"/>
            <geom type="mesh" mesh="tetra" pos="-3 3 0"/>
        </body></worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let mut rust = Model::from_xml(xml, &assets).unwrap().make_data().unwrap();
    let mut native = crate::backends::native::Model::from_xml(xml, &assets)
        .unwrap()
        .make_data()
        .unwrap();
    rust.kinematics();
    native.kinematics();
    let origin = [0., 0., 2.];
    let directions = [
        [-6., -4., 0.],
        [-3., -1., 0.],
        [-0.3, 0., 0.],
        [-3., 1., 0.],
        [-6., 4., 0.],
        [-2.9, 3.1, 0.1],
        [1., 0., 0.],
        [0.; 3],
    ];
    let options = RayOptions::default();
    let actual = rust.multi_ray(origin, &directions, options, 10.).unwrap();
    let expected = native.multi_ray(origin, &directions, options, 10.).unwrap();
    for (id, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        let expected_id = (id < 6).then_some(id);
        assert_eq!(expected.map(|hit| hit.geom), expected_id);
        assert_eq!(actual.map(|hit| hit.geom), expected_id);
        if let (Some(actual), Some(expected)) = (actual, expected) {
            let single = native.ray(origin, directions[id], options).unwrap().unwrap();
            assert_eq!(single, expected);
            assert!((actual.distance - expected.distance).abs() < 1e-9);
            for (a, b) in actual.normal.into_iter().zip(expected.normal) {
                assert!((a - b).abs() < 1e-9);
            }
        }
    }
}

#[cfg(all(
    feature = "native-bindings",
    feature = "rust-engine",
    not(target_arch = "wasm32")
))]
#[test]
fn moving_queries_match_native() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let mut a = Model::from_xml(XML, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    let mut b = crate::backends::native::Model::from_xml(XML, &Assets::new())
        .unwrap()
        .make_data()
        .unwrap();
    for pos in [0., -0.75, 0.5] {
        a.qpos_mut()[0] = pos;
        b.qpos_mut()[0] = pos;
        a.forward().unwrap();
        b.forward().unwrap();
        for (i, j) in [(0, 2), (2, 0), (1, 2), (2, 1)] {
            for cutoff in [0., 0.5, 1.5] {
                assert_eq!(
                    a.geom_distance(i, j, cutoff).unwrap(),
                    b.geom_distance(i, j, cutoff).unwrap()
                );
            }
        }
        let origin = [1., 0., 1.];
        let directions = [[0., 0., -1.], [0.; 3], [-1., 0., -1.], [0., 1., 0.]];
        for options in [
            RayOptions::default(),
            RayOptions {
                exclude_body: Some(1),
                ..Default::default()
            },
            RayOptions {
                include_static: false,
                ..Default::default()
            },
            RayOptions {
                geom_group: Some([false, true, false, false, false, false]),
                ..Default::default()
            },
        ] {
            for cutoff in [0.1, 2.] {
                let rust = a.multi_ray(origin, &directions, options, cutoff).unwrap();
                let native = b.multi_ray(origin, &directions, options, cutoff).unwrap();
                for (x, y) in rust.iter().zip(native) {
                    assert_eq!(x.map(|h| h.geom), y.map(|h| h.geom));
                    if let (Some(x), Some(y)) = (x, y) {
                        assert!((x.distance - y.distance).abs() < 1e-9);
                        for (u, v) in x.normal.into_iter().zip(y.normal) {
                            assert!((u - v).abs() < 1e-9);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn short_ray_directions_follow_primitive_bounding_sphere_cutoff() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
        <geom type="box" size="1 1 1"/>
        <geom type="cylinder" size="1 1" pos="3 0 0"/>
        <geom type="plane" size=".25 .25 .1" pos="1.5 0 0"/>
        </worldbody></mujoco>"#;
    macro_rules! check {
        ($model:expr) => {{
            let mut data = $model.make_data().unwrap();
            data.forward().unwrap();
            for (geom, x) in [(0, 0.), (1, 3.), (2, 1.5)] {
                let origin = [x, 0., 2.];
                for (length, expected) in [(1e-8, geom == 2), (1e-7, true)] {
                    let ray = [0., 0., -length];
                    assert_eq!(
                        data.ray_geom(geom, origin, ray).unwrap().is_some(),
                        expected
                    );
                    assert_eq!(
                        data.ray(origin, ray, RayOptions::default())
                            .unwrap()
                            .map(|hit| hit.geom),
                        expected.then_some(geom)
                    );
                    assert_eq!(
                        data.multi_ray(origin, &[ray], RayOptions::default(), 10.)
                            .unwrap()[0]
                            .map(|hit| hit.geom),
                        (length == 1e-7).then_some(geom)
                    );
                }
            }
        }};
    }
    check!(Model::from_xml(xml, &Assets::new()).unwrap());
    #[cfg(all(
        feature = "rust-engine",
        feature = "native-bindings",
        not(target_arch = "wasm32")
    ))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        check!(crate::backends::native::Model::from_xml(xml, &Assets::new()).unwrap());
    }
}

#[test]
fn ray_filters_distinguish_body_ownership_from_weld_groups() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <body name="moving">
          <joint type="slide" axis="0 0 1"/>
          <site name="origin" size=".01"/>
          <geom pos="0 0 1" size=".1" group="1"/>
          <body name="fixed_child"><geom pos="0 0 2" size=".1" group="1"/></body>
        </body>
        <body name="target" mocap="true" pos="0 0 3"><geom size=".1" group="2"/></body>
        <body name="static"><geom pos="0 0 4" size=".1" group="3"/></body>
      </worldbody>
      <sensor><rangefinder site="origin"/></sensor>
    </mujoco>"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let origin = [0.; 3];
    let direction = [0., 0., 1.];
    let targets = [false, false, true, true, false, false];
    let cases = [
        (RayOptions::default(), Some(0)),
        (
            RayOptions {
                exclude_body: model.body_id("moving"),
                ..Default::default()
            },
            Some(1),
        ),
        (
            RayOptions {
                exclude_body: model.body_id("fixed_child"),
                ..Default::default()
            },
            Some(0),
        ),
        (
            RayOptions {
                geom_group: Some(targets),
                include_static: false,
                ..Default::default()
            },
            Some(2),
        ),
        (
            RayOptions {
                geom_group: Some(targets),
                exclude_body: model.body_id("target"),
                ..Default::default()
            },
            Some(3),
        ),
        (
            RayOptions {
                geom_group: Some(targets),
                exclude_body: model.body_id("target"),
                include_static: false,
            },
            None,
        ),
    ];

    macro_rules! check {
        ($model:expr) => {{
            let mut data = $model.make_data().unwrap();
            data.forward().unwrap();
            assert!((data.sensordata()[0] - 1.9).abs() < 1e-10);
            for (options, expected) in cases {
                let single = data.ray(origin, direction, options).unwrap();
                let batch = data.multi_ray(origin, &[direction], options, 10.).unwrap()[0];
                assert_eq!(single.map(|hit| hit.geom), expected);
                assert_eq!(batch.map(|hit| hit.geom), expected);
            }
        }};
    }
    check!(model);

    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        use crate::backends::native::Model as NativeModel;
        let native = NativeModel::from_xml(xml, &assets).unwrap();
        check!(native);
        check!(
            Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap()
        );
        check!(
            NativeModel::from_bytes("rust.mjb", &model.to_hermetic_mjb().unwrap(), &assets)
                .unwrap()
        );
    }
}

#[test]
fn material_alpha_controls_scene_ray_and_rangefinder_visibility() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
      <compiler discardvisual="DISCARD"/>
      <asset>
        <material name="hidden" rgba="1 1 1 0"/>
        <material name="visible" rgba="1 1 1 1"/>
      </asset>
      <worldbody>
        <site name="left" size=".01"/>
        <site name="right" pos="2 0 0" size=".01"/>
        <body>
          <geom name="hidden" pos="0 0 1" size=".1" rgba="1 1 1 1" material="hidden"/>
          <geom name="behind" pos="0 0 2" size=".2"/>
          <geom name="visible" pos="2 0 1" size=".1" rgba="1 1 1 0" material="visible"/>
        </body>
      </worldbody>
      <sensor><rangefinder site="left"/><rangefinder site="right"/></sensor>
    </mujoco>"#;
    let assets = Assets::new();
    let options = RayOptions::default();
    let direction = [0., 0., 1.];

    macro_rules! check {
        ($model:expr, $first:expr, $second:expr) => {{
            let mut data = $model.make_data().unwrap();
            data.forward().unwrap();
            assert_eq!(
                data.ray_geom(0, [0.; 3], direction).unwrap().unwrap().geom,
                0
            );
            for (sensor, (origin, expected)) in [([0.; 3], $first), ([2., 0., 0.], $second)]
                .into_iter()
                .enumerate()
            {
                let single = data.ray(origin, direction, options).unwrap();
                let batch = data.multi_ray(origin, &[direction], options, 10.).unwrap()[0];
                if let Some((geom, distance)) = expected {
                    for hit in [single, batch] {
                        let hit = hit.unwrap();
                        assert_eq!(hit.geom, geom);
                        assert!((hit.distance - distance).abs() < 1e-10);
                    }
                    assert!((data.sensordata()[sensor] - distance).abs() < 1e-10);
                } else {
                    assert!(single.is_none() && batch.is_none());
                    assert_eq!(data.sensordata()[sensor], -1.);
                }
            }
        }};
    }
    for (discard, first, second) in [
        ("false", Some((1, 1.8)), Some((2, 0.9))),
        ("true", Some((0, 0.9)), None),
    ] {
        let xml = xml.replace("DISCARD", discard);
        let model = Model::from_xml(&xml, &assets).unwrap();
        check!(model, first, second);

        #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            use crate::backends::native::Model as NativeModel;
            let native = NativeModel::from_xml(&xml, &assets).unwrap();
            check!(native, first, second);
            let imported =
                Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
            check!(imported, first, second);
            let exported =
                NativeModel::from_bytes("rust.mjb", &model.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            check!(exported, first, second);
        }
    }
}

#[test]
fn batched_rays_use_imported_body_bvh_root() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><compiler discardvisual="false"/><worldbody>
        <body pos="4 0 4">
            <geom size=".2" contype="0" conaffinity="0"/>
            <geom size=".2" pos="2 0 0"/>
        </body>
    </worldbody></mujoco>"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let cast = |model: &Model| {
        let mut data = model.make_data().unwrap();
        data.forward().unwrap();
        data.multi_ray([0.; 3], &[[4., 0., 4.]], RayOptions::default(), 10.)
            .unwrap()[0]
            .map(|hit| hit.geom)
    };
    assert_eq!(cast(&model), None);

    // A conservative BVH root can extend beyond the collision geom. The
    // imported model must use that root when culling visual geoms.
    let mut bytes = model.to_hermetic_mjb().unwrap();
    let image = crate::mjb_bundle::File::read(&bytes).unwrap();
    let root = image.int("body_bvhadr", 1).unwrap() as usize;
    let offset = image.arrays["bvh_aabb"].as_ptr() as usize - bytes.as_ptr() as usize;
    let half_x = offset + 8 * (root * 6 + 3);
    bytes[half_x..half_x + 8].copy_from_slice(&3.0_f64.to_le_bytes());
    let imported = Model::from_bytes("expanded.mjb", &bytes, &assets).unwrap();
    assert_eq!(cast(&imported), Some(0));
}

#[test]
fn batched_ray_cutoff_uses_imported_geom_radius() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let model = Model::from_xml(
        r#"<mujoco><worldbody><body pos="0 0 4"><geom size=".2"/></body></worldbody></mujoco>"#,
        &assets,
    )
    .unwrap();
    macro_rules! cast {
        ($model:expr, $cutoff:expr) => {{
            let mut data = $model.make_data().unwrap();
            data.forward().unwrap();
            let hits = data
                .multi_ray(
                    [0.; 3],
                    &[[0., 0., 1.], [0.; 3], [0., 0., 2.]],
                    RayOptions::default(),
                    $cutoff,
                )
                .unwrap();
            assert!(hits[1].is_none());
            [hits[0].map(|hit| hit.distance), hits[2].map(|hit| hit.distance)]
        }};
    }
    assert_eq!(cast!(model, 1.), [None, None]);

    let mut bytes = model.to_hermetic_mjb().unwrap();
    let image = crate::mjb_bundle::File::read(&bytes).unwrap();
    let radius = image.arrays["geom_rbound"].as_ptr() as usize - bytes.as_ptr() as usize;
    bytes[radius..radius + 8].copy_from_slice(&4.0_f64.to_le_bytes());
    let imported = Model::from_bytes("expanded.mjb", &bytes, &assets).unwrap();
    let at_boundary = cast!(imported, 0.);
    assert!((at_boundary[0].unwrap() - 3.8).abs() < 1e-12);
    assert!((at_boundary[1].unwrap() - 1.9).abs() < 1e-12);
    assert_eq!(cast!(imported, -0.001), [None, None]);

    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        let native = crate::backends::native::Model::from_bytes("expanded.mjb", &bytes, &assets)
            .unwrap();
        let reference = cast!(native, 0.);
        for (actual, expected) in at_boundary.into_iter().zip(reference) {
            assert!((actual.unwrap() - expected.unwrap()).abs() < 1e-12);
        }
        assert_eq!(cast!(native, -0.001), [None, None]);
    }
}

#[test]
fn batched_ray_cutoff_requires_a_body_collision_bvh() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><compiler discardvisual="false"/><worldbody>
      <body pos="0 0 4"><geom size=".2" contype="0" conaffinity="0"/></body>
      <body pos="2 0 4"><geom size=".2"/></body>
      <body pos="4 0 4">
        <geom size=".2" contype="0" conaffinity="0"/>
        <geom size=".2" pos="2 0 0"/>
      </body>
    </worldbody></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let options = RayOptions::default();
    let directions = [[0., 0., 1.], [2., 0., 4.], [4., 0., 4.]];
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    let near = data.multi_ray([0.; 3], &directions, options, 1.).unwrap();
    let far = data.multi_ray([0.; 3], &directions, options, 10.).unwrap();
    assert_eq!(near[0].unwrap().geom, 0);
    assert_eq!(near[1], None);
    assert_eq!(far[1].unwrap().geom, 1);

    assert_eq!(
        data.ray([0.; 3], directions[2], options)
            .unwrap()
            .unwrap()
            .geom,
        2
    );
    assert_eq!(far[2], None);
    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        let native = crate::backends::native::Model::from_xml(xml, &Assets::new()).unwrap();
        let mut native = native.make_data().unwrap();
        native.forward().unwrap();
        for (cutoff, actual) in [(1., near), (10., far)] {
            let expected = native
                .multi_ray([0.; 3], &directions, options, cutoff)
                .unwrap();
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert_eq!(actual.map(|hit| hit.geom), expected.map(|hit| hit.geom));
                if let (Some(actual), Some(expected)) = (actual, expected) {
                    assert!((actual.distance - expected.distance).abs() < 1e-10);
                }
            }
        }
    }
}

#[test]
fn batched_rays_hit_across_azimuth_wraparound_and_from_inside_a_geom() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
        <geom type="box" pos="-3 0 0" size=".2 .4 .3" euler="0 10 15"/>
        <geom type="sphere" pos="0 0 3" size=".25"/>
    </worldbody></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    let options = RayOptions::default();
    let directions = [
        [-1., -0.02, 0.],
        [-1., 0.02, 0.],
        [0., 0., 1.],
        [1., 0., 0.],
    ];

    for origin in [[0.; 3], [-3., 0., 0.]] {
        let hits = data.multi_ray(origin, &directions, options, 10.).unwrap();
        for (direction, hit) in directions.into_iter().zip(hits) {
            let scene = data.ray(origin, direction, options).unwrap();
            assert_eq!(hit.map(|value| value.geom), scene.map(|value| value.geom));
            if let (Some(hit), Some(scene)) = (hit, scene) {
                assert!((hit.distance - scene.distance).abs() < 1e-10);
            }
        }
    }
    let hits = data.multi_ray([0.; 3], &directions, options, 10.).unwrap();
    assert_eq!(
        hits.into_iter()
            .map(|hit| hit.map(|value| value.geom))
            .collect::<Vec<_>>(),
        [Some(0), Some(0), Some(1), None]
    );
}

#[test]
fn sdf_rays_trace_the_analytic_ring() {
    let xml = r#"<mujoco>
<extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
<asset><mesh name="ring"><plugin instance="ring"/></mesh></asset>
<worldbody><geom type="sdf" mesh="ring" pos="1 0 0"><plugin instance="ring"/></geom></worldbody>
</mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let samples = crate::view::ModelView::geom_mesh_vertices(&model, 0);
    assert_eq!(samples.len(), 49896);
    for (value, expected) in samples[0]
        .into_iter()
        .zip([-0.06342938, -0.3923077, -0.1423077])
    {
        assert!((value - expected).abs() < 1e-5, "{:?}", samples[0]);
    }
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    let options = RayOptions::default();
    let down = [0., 0., -2.];
    assert!(data.ray([1., 0., 1.], down, options).unwrap().is_none());
    let origin = [1.44, 0., 1.];
    let hit = data.ray(origin, down, options).unwrap().unwrap();
    assert!((hit.distance - 0.44).abs() < 1e-6, "{hit:?}");
    assert!(
        (hit.normal[0] - 0.6).abs() < 1e-4 && (hit.normal[2] - 0.8).abs() < 1e-4,
        "{hit:?}"
    );
    let hits = data
        .multi_ray(origin, &[down, [0., 0., 1.]], options, 10.)
        .unwrap();
    assert!((hits[0].unwrap().distance - hit.distance).abs() < 1e-6);
    assert!(hits[1].is_none());
    let exit = data.ray([1.35, 0., 0.], down, options).unwrap().unwrap();
    assert!((exit.distance - 0.075).abs() < 1e-6, "{exit:?}");
    #[cfg(feature = "rust-engine")]
    {
        assert_eq!(data.ray_geom(0, origin, down).unwrap(), Some(hit));
        assert!(data.ray_geom(0, [1., 0., 1.], down).unwrap().is_none());
    }

    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        let native = crate::backends::native::Model::from_xml(xml, &Assets::new()).unwrap();
        let native_mjb = native.to_hermetic_mjb().unwrap();
        let rust_mjb = model.to_hermetic_mjb().unwrap();
        let imported = Model::from_bytes("native.mjb", &native_mjb, &Assets::new()).unwrap();
        let exported =
            crate::backends::native::Model::from_bytes("rust.mjb", &rust_mjb, &Assets::new())
                .unwrap();
        let mut native = native.make_data().unwrap();
        let mut imported = imported.make_data().unwrap();
        let mut exported = exported.make_data().unwrap();
        native.forward().unwrap();
        imported.forward().unwrap();
        exported.forward().unwrap();

        for (origin, direction) in [
            ([1., 0., 1.], down),
            ([1.44, 0., 1.], down),
            ([1.35, 0., 0.], down),
            ([1.44, 0., 1.], [0., 0., 1.]),
        ] {
            let expected = native.ray(origin, direction, options).unwrap();
            for actual in [
                data.ray(origin, direction, options).unwrap(),
                imported.ray(origin, direction, options).unwrap(),
                exported.ray(origin, direction, options).unwrap(),
            ] {
                match (actual, expected) {
                    (Some(actual), Some(expected)) => {
                        assert_eq!(actual.geom, expected.geom);
                        assert!((actual.distance - expected.distance).abs() < 1e-6);
                        for (actual, expected) in actual.normal.into_iter().zip(expected.normal) {
                            assert!((actual - expected).abs() < 1e-4);
                        }
                    }
                    (None, None) => {}
                    _ => panic!("ray {origin:?} + t * {direction:?}: {actual:?} vs {expected:?}"),
                }
            }
        }
    }
}

#[test]
fn individual_geom_rays_ignore_occlusion_and_visibility() {
    let xml = r#"<mujoco><asset>
    <mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
    <hfield name="ground" nrow="2" ncol="2" size="1 1 1 .2" elevation="0 0 0 0"/>
    </asset><worldbody>
    <geom type="box" size="1 1 .25" pos="0 0 2"/>
    <geom type="mesh" mesh="tetra" rgba="1 1 1 0"/>
    <geom type="hfield" hfield="ground" pos="0 0 -1"/>
    </worldbody></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    let origin = [0.2, 0.3, 3.];
    let direction = [0., 0., -2.];
    for (id, expected) in [0.375, 1.25, 2.].into_iter().enumerate() {
        let hit = data.ray_geom(id, origin, direction).unwrap().unwrap();
        assert_eq!(hit.geom, id);
        assert!((hit.distance - expected).abs() < 1e-6, "{hit:?}");
        assert!(data.ray_geom(id, origin, [0., 0., 1.]).unwrap().is_none());
    }
    assert!(data.ray_geom(3, origin, direction).is_err());
    assert!(data.ray_geom(0, origin, [0.; 3]).is_err());
}

#[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
#[test]
fn rigid_contact_midphase_uses_imported_body_bvh_bounds() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
        <geom size=".2"/>
        <geom size=".2" pos="0 0 -1"/>
        <body pos="0 0 .3"><freejoint/><geom size=".2"/></body>
        </worldbody></mujoco>"#;
    let assets = Assets::new();
    let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
    let mut bytes = native.to_hermetic_mjb().unwrap();
    let image = crate::mjb_bundle::File::read(&bytes).unwrap();
    let root = image.int("body_bvhadr", 0).unwrap() as usize;
    let offset = image.arrays["bvh_aabb"].as_ptr() as usize - bytes.as_ptr() as usize + 48 * root;
    let radius = image.arrays["geom_rbound"].as_ptr() as usize - bytes.as_ptr() as usize;
    let original_root = <[u8; 8]>::try_from(&bytes[offset..offset + 8]).unwrap();
    for (case, expected) in [("original", 1), ("branch bounds", 0), ("leaf radius", 0)] {
        if case == "branch bounds" {
            bytes[offset..offset + 8].copy_from_slice(&100_f64.to_le_bytes());
        } else if case == "leaf radius" {
            bytes[offset..offset + 8].copy_from_slice(&original_root);
            bytes[radius..radius + 8].copy_from_slice(&0.01_f64.to_le_bytes());
        }
        let native = crate::backends::native::Model::from_bytes("bvh.mjb", &bytes, &assets).unwrap();
        let rust = Model::from_bytes("bvh.mjb", &bytes, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.forward().unwrap();
        rust.forward().unwrap();
        assert_eq!(native.ncon(), expected, "{case}");
        assert_eq!(rust.ncon(), expected, "{case}");
    }
}

#[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
#[test]
fn heightfield_elevation_normalization_matches_native_at_scale_extremes() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for elevations in ["0 5e-15 0 0", "0 2e-14 0 0", "2e10 2e10 2e10 2e10"] {
        let xml = format!(
            r#"<mujoco>
                <asset><hfield name="ground" nrow="2" ncol="2" size="1 1 1 .25"
                    elevation="{elevations}"/></asset>
                <worldbody><geom type="hfield" hfield="ground"/></worldbody>
            </mujoco>"#
        );
        let native = crate::backends::native::Model::from_xml(&xml, &assets).unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        assert_eq!(
            rust.heightfields()[0].elevations(),
            native.heightfields()[0].elevations(),
            "{elevations}"
        );
    }
}

#[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
#[test]
fn rigid_heightfield_contacts_and_distance_honor_ccd_iterations() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for geom in [r#"size=".2""#, r#"type="box" size=".2 .2 .2""#] {
        for iterations in [0, 50] {
            let xml = format!(
                r#"<mujoco>
                <option ccd_iterations="{iterations}"/>
                <asset><hfield name="terrain" nrow="2" ncol="2" size="1 1 1 .25"
                    elevation="0 1 1 1"/></asset>
                <worldbody>
                    <geom type="hfield" hfield="terrain"/>
                    <body pos=".5 .5 1.05"><freejoint/><geom {geom}/></body>
                </worldbody>
                </mujoco>"#
            );
            let assets = Assets::new();
            let native = crate::backends::native::Model::from_xml(&xml, &assets).unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.forward().unwrap();
            rust.forward().unwrap();
            assert_eq!(native.ncon() > 0, iterations > 0);
            assert_eq!(rust.ncon(), native.ncon(), "{geom}, iterations={iterations}");
            let expected = native.geom_distance(1, 0, 0.1).unwrap();
            let actual = rust.geom_distance(1, 0, 0.1).unwrap();
            if iterations == 0 {
                assert_eq!(expected.distance, 0.1);
                assert_eq!(actual, expected);
            } else {
                assert!(expected.distance < 0.);
                assert!((actual.distance - expected.distance).abs() < 1e-5);
            }
        }
    }
}

#[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
#[test]
fn heightfield_collision_uses_the_imported_geom_radius() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
      <asset><hfield name="terrain" nrow="2" ncol="2" size="1 1 1 .25"
        elevation="0 1 1 1"/></asset>
      <worldbody>
        <geom type="hfield" hfield="terrain"/>
        <body pos=".5 .5 1.05"><freejoint/><geom size=".2"/></body>
      </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
    let mut bytes = native.to_hermetic_mjb().unwrap();
    let mut reference = native.make_data().unwrap();
    reference.forward().unwrap();
    assert!(reference.ncon() > 0);
    let image = crate::mjb_bundle::File::read(&bytes).unwrap();
    let offset = image.arrays["geom_rbound"].as_ptr() as usize - bytes.as_ptr() as usize + 8;
    bytes[offset..offset + 8].copy_from_slice(&0.01_f64.to_le_bytes());

    let native = crate::backends::native::Model::from_bytes("terrain.mjb", &bytes, &assets).unwrap();
    let rust = Model::from_bytes("terrain.mjb", &bytes, &assets).unwrap();
    let mut native = native.make_data().unwrap();
    let mut rust = rust.make_data().unwrap();
    native.forward().unwrap();
    rust.forward().unwrap();
    assert_eq!(native.ncon(), 0);
    assert_eq!(rust.ncon(), native.ncon());
}

#[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
#[test]
fn imported_single_row_or_column_heightfield_has_ray_base_without_collision_cells() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
      <asset><hfield name="terrain" nrow="2" ncol="2" size="1 .7 .8 .25"
        elevation="0 .1 .4 1"/></asset>
      <worldbody>
        <geom type="hfield" hfield="terrain"/>
        <body pos=".5 .4 .1"><freejoint/><geom size=".15"/></body>
      </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let source = Model::from_xml(xml, &assets).unwrap().to_hermetic_mjb().unwrap();
    let reference = crate::backends::native::Model::from_bytes("terrain.mjb", &source, &assets)
        .unwrap();
    let mut reference = reference.make_data().unwrap();
    reference.forward().unwrap();
    assert!(reference.ncon() > 0);
    for field in ["hfield_nrow", "hfield_ncol"] {
        let mut bytes = source.clone();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let offset = image.arrays[field].as_ptr() as usize - bytes.as_ptr() as usize;
        bytes[offset..offset + 4].copy_from_slice(&1_i32.to_le_bytes());
        let native = crate::backends::native::Model::from_bytes("strip.mjb", &bytes, &assets).unwrap();
        let model = Model::from_bytes("strip.mjb", &bytes, &assets).unwrap();
        assert_eq!(model.to_hermetic_mjb().unwrap(), bytes);
        let facets: Vec<_> = model.heightfields()[0].triangles().collect();
        assert_eq!(facets.len(), 12);
        assert!(facets.iter().flatten().all(|point| {
            point.iter().all(|coordinate| coordinate.is_finite()) && (point.z == 0. || point.z == -0.25)
        }));
        let mut native = native.make_data().unwrap();
        let mut rust = model.make_data().unwrap();
        native.forward().unwrap();
        rust.forward().unwrap();
        assert_eq!(native.ncon(), 0);
        assert_eq!(rust.ncon(), 0);
        for _ in 0..3 {
            native.step().unwrap();
            rust.step().unwrap();
            assert_eq!(native.ncon(), 0);
            assert_eq!(rust.ncon(), 0);
            for (&actual, &expected) in rust.qpos().iter().zip(native.qpos()) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
        for (origin, direction, distance) in [
            ([0., 0., 2.], [0., 0., -1.], Some(2.)),
            ([0., 0., -1.], [0., 0., 1.], Some(0.75)),
            ([2., 0., -0.1], [-1., 0., 0.], Some(1.)),
            ([2., 0., 0.1], [-1., 0., 0.], None),
        ] {
            let expected = native.ray_geom(0, origin, direction).unwrap();
            assert_eq!(expected.map(|hit| hit.distance), distance);
            assert_eq!(rust.ray_geom(0, origin, direction).unwrap(), expected);
        }
    }
}

#[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
#[test]
fn rotated_heightfield_rays_match_native_at_the_surface_and_base() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
      <asset><hfield name="terrain" nrow="3" ncol="4" size="1 .7 .8 .25"
        elevation="0 .1 .4 .9  .2 .35 .7 1  .5 .6 .8 .9"/></asset>
      <worldbody><geom type="hfield" hfield="terrain" pos=".1 .2 .3" euler="12 21 35"/></worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
    let mut data = model.make_data().unwrap();
    let mut native = native.make_data().unwrap();
    data.forward().unwrap();
    native.forward().unwrap();
    let pose = data.geom_poses()[0];
    let options = RayOptions::default();
    for (origin, direction, hits) in [
        ([0.13, -0.25, 2.], [0.06, 0.03, -1.7], true),
        ([2., 0.3, 0.15], [-1., 0., 0.], true),
        ([2., 0.3, 0.97], [-1., 0., 0.], false),
        ([2., 0.3, -0.12], [-1., 0., 0.], true),
        ([0.13, -0.25, -1.], [0.02, 0.03, 1.], true),
        ([0.13, -0.25, 0.03], [0.02, 0.03, 1.], true),
        ([2., 1.3, 0.03], [0., 0., -1.], false),
    ] {
        let world_origin = pose
            .transform_point(&nalgebra::Point3::from(origin))
            .coords
            .into();
        let world_direction = (pose.rotation * nalgebra::Vector3::from(direction)).into();
        let expected = native.ray_geom(0, world_origin, world_direction).unwrap();
        assert_eq!(expected.is_some(), hits, "{origin:?}");
        for actual in [
            data.ray_geom(0, world_origin, world_direction).unwrap(),
            data.ray(world_origin, world_direction, options).unwrap(),
            data.multi_ray(world_origin, &[world_direction], options, 10.)
                .unwrap()[0],
        ] {
            assert_eq!(
                actual.map(|value| value.geom),
                expected.map(|value| value.geom),
                "{origin:?}"
            );
            if let (Some(actual), Some(expected)) = (actual, expected) {
                assert!(
                    (actual.distance - expected.distance).abs() < 1e-10,
                    "{origin:?}"
                );
                for (actual, expected) in actual.normal.into_iter().zip(expected.normal) {
                    assert!((actual - expected).abs() < 1e-10, "{origin:?}");
                }
            }
        }
    }
}

#[test]
fn negative_geom_group_selects_inertia_and_first_ray_group() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><compiler inertiagrouprange="-3 -1"/>
        <worldbody><body><joint type="slide"/><geom size="0.25" group="-2" mass="1"/></body></worldbody>
        </mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let model = Model::from_bytes(
        "signed.mjb",
        &model.to_hermetic_mjb().unwrap(),
        &Assets::new(),
    )
    .unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    let mut options = RayOptions {
        geom_group: Some([true, false, false, false, false, false]),
        ..Default::default()
    };
    assert!(
        data.ray([0., 0., 1.], [0., 0., -1.], options)
            .unwrap()
            .is_some()
    );
    options.geom_group = Some([false, true, true, true, true, true]);
    assert!(
        data.ray([0., 0., 1.], [0., 0., -1.], options)
            .unwrap()
            .is_none()
    );
}

#[test]
fn signed_site_tendon_and_flex_groups_survive_mjb() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
        <site name="a" group="-2"/><site name="b" pos="1 0 0"/>
        <flexcomp name="f" type="grid" count="2 2 1" dim="2" group="-4"/>
        </worldbody><tendon><spatial group="-3">
        <site site="a"/><site site="b"/>
        </spatial></tendon></mujoco>"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let mjb = model.to_hermetic_mjb().unwrap();
    let reloaded = Model::from_bytes("groups.mjb", &mjb, &assets).unwrap();
    for model in [&model, &reloaded] {
        assert_eq!(model.sites()[0].group as i32, -2);
        assert_eq!(model.tendons()[0].group as i32, -3);
        assert_eq!(model.flexes()[0].group as i32, -4);
    }
}

#[test]
fn joint_limits_follow_mujoco_activation_and_units() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
        <body><joint range="90 90" actuatorfrcrange="0 0"/><geom size="1"/></body>
        <body><joint type="free" limited="true" range="0 90"/><geom size="1"/></body>
        <body><joint type="ball" limited="true"/><geom size="1"/></body>
        <body><joint range="0 90"/><geom size="1"/></body>
        </worldbody></mujoco>"#;
    let bytes = Model::from_xml(xml, &Assets::new())
        .unwrap()
        .to_hermetic_mjb()
        .unwrap();
    let image = crate::mjb_bundle::File::read(&bytes).unwrap();
    assert_eq!(image.arrays["jnt_limited"], &[0, 0, 1, 1]);
    assert_eq!(image.arrays["jnt_actfrclimited"], &[0; 4]);
    let ranges: Vec<_> = image.arrays["jnt_range"]
        .chunks_exact(8)
        .map(|x| f64::from_le_bytes(x.try_into().unwrap()))
        .collect();
    assert_eq!(
        ranges,
        [90., 90., 0., 90., 0., 0., 0., std::f64::consts::FRAC_PI_2]
    );
}

#[test]
fn tendon_force_limits_validate_and_survive_mjb() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody><body>
        <joint name="j" type="slide"/><geom size="1"/>
        </body></worldbody><tendon>
        <fixed name="limited" actuatorfrcrange="-2 2"><joint joint="j" coef="1"/></fixed>
        <fixed name="unlimited" actuatorfrclimited="false" actuatorfrcrange="1 2">
            <joint joint="j" coef="1"/>
        </fixed>
        </tendon><actuator>
        <motor tendon="limited"/><motor tendon="limited"/>
        </actuator></mujoco>"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let bytes = model.to_hermetic_mjb().unwrap();
    let reloaded = Model::from_bytes("tendons.mjb", &bytes, &assets).unwrap();
    for model in [&model, &reloaded] {
        let bytes = model.to_hermetic_mjb().unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        assert_eq!(
            &image.arrays["tendon_actfrcrange"][16..],
            &[1_f64.to_le_bytes(), 2_f64.to_le_bytes()].concat()
        );
        let mut data = model.make_data().unwrap();
        data.ctrl_mut().copy_from_slice(&[3., 1.]);
        data.forward().unwrap();
        assert_eq!(data.actuator_force(), &[1.5, 0.5]);
    }
    assert!(Model::from_xml(&xml.replace("actuatorfrclimited=\"false\"", ""), &assets).is_err());
    assert!(
        Model::from_xml(
            &xml.replace(
                "<motor tendon=\"limited\"/>",
                "<motor tendon=\"limited\" forcelimited=\"true\" forcerange=\"1 1\"/>"
            ),
            &assets
        )
        .is_err()
    );
}

#[test]
fn disabled_actuator_ranges_survive_mjb_without_clamping() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
        <actuator><general joint="j" dyntype="integrator"
            ctrllimited="false" ctrlrange="-1 1" actlimited="false" actrange="-2 2"
            forcelimited="false" forcerange="-3 3"/>
        </actuator></mujoco>"#;
    let assets = Assets::new();
    let mut model = Model::from_xml(xml, &assets).unwrap();
    for _ in 0..2 {
        let bytes = model.to_hermetic_mjb().unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        for (limit, range, bound) in [
            ("actuator_ctrllimited", "actuator_ctrlrange", 1_f64),
            ("actuator_actlimited", "actuator_actrange", 2.),
            ("actuator_forcelimited", "actuator_forcerange", 3.),
        ] {
            assert_eq!(image.arrays[limit], &[0]);
            assert_eq!(
                image.arrays[range],
                &[(-bound).to_le_bytes(), bound.to_le_bytes()].concat()
            );
        }
        model = Model::from_bytes("ranges.mjb", &bytes, &assets).unwrap();
    }
}

#[test]
fn so3_integrator_zero_activation_range_disables_clamping() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody><body><joint name="j" type="ball"/><geom size=".1"/></body></worldbody>
        <actuator><general joint="j" gaintype="so3" biastype="so3" gainprm="1" biasprm="0 -1"
            dyntype="integrator" actlimited="true" actrange="0 0"/></actuator></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let bytes = model.to_hermetic_mjb().unwrap();
    let image = crate::mjb_bundle::File::read(&bytes).unwrap();
    assert_eq!(image.arrays["actuator_actlimited"], &[0]);
    assert_eq!(image.count("na"), 3);
}

#[test]
fn signed_collision_masks_and_explicit_self_pairs_survive_mjb() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
        <body><freejoint/><geom name="ball" size=".1" contype="-1" conaffinity="-2147483648"/></body>
        <flexcomp name="line" type="grid" dim="1" count="2 1 1" pos="1 0 0">
            <contact contype="-2147483648" conaffinity="-1"/>
        </flexcomp>
        </worldbody><contact><pair geom1="ball" geom2="ball"/></contact></mujoco>"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let bytes = model.to_hermetic_mjb().unwrap();
    let reloaded = Model::from_bytes("signed.mjb", &bytes, &assets).unwrap();
    let bytes = reloaded.to_hermetic_mjb().unwrap();
    let image = crate::mjb_bundle::File::read(&bytes).unwrap();
    for (field, value) in [
        ("geom_contype", -1_i32),
        ("geom_conaffinity", i32::MIN),
        ("flex_contype", i32::MIN),
        ("flex_conaffinity", -1),
    ] {
        assert_eq!(image.arrays[field], &value.to_le_bytes());
    }
    let mut data = reloaded.make_data().unwrap();
    data.forward().unwrap();
    assert_eq!(crate::view::DataView::contacts(&data)[0].geoms, [0, 0]);
}

#[test]
fn fixed_child_geoms_collide_using_welded_ancestor_dofs() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
        <body><freejoint/><body><geom size=".1"/></body></body>
        <body><geom size=".1" pos=".15 0 0"/></body>
        </worldbody></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    let contacts = crate::view::DataView::contacts(&data);
    assert_eq!(contacts.len(), 1);
    assert_eq!(contacts[0].geoms, [0, 1]);
    assert!((contacts[0].dist + 0.05).abs() < 1e-12);
}

#[test]
fn static_flex_only_collides_when_other_side_has_dofs() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for (joint, expected_contact) in [("", false), ("<freejoint/>", true)] {
        let xml = format!(
            r#"<mujoco><worldbody><body>{joint}<geom size=".1" pos="0 0 .08"/></body>
            </worldbody><deformable><flex name="f" dim="1" body="world"
                vertex="0 0 .02  .1 0 .02" element="0 1" radius=".04"/>
            </deformable></mujoco>"#
        );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.forward().unwrap();
        assert_eq!(data.contact(0).is_some(), expected_contact);
    }
}

#[test]
fn sleeping_option_filters_explicit_pairs_without_an_awake_body() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for (sleep, body_attribute, joint, expected) in [
        ("disable", "", "", 1),
        ("enable", "", "", 0),
        ("enable", "", "<freejoint/>", 1),
        ("enable", r#"mocap="true""#, "", 1),
    ] {
        let xml = format!(
            r#"<mujoco><option><flag sleep="{sleep}"/></option><worldbody>
              <geom name="a" size=".1"/>
              <body pos=".1 0 0" {body_attribute}>{joint}<geom name="b" size=".1"/></body>
              <body pos="10 0 0"><freejoint/><geom size=".1"/></body>
            </worldbody><contact><pair geom1="a" geom2="b"/></contact></mujoco>"#
        );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.forward().unwrap();
        assert_eq!(crate::view::DataView::contacts(&data).len(), expected);
    }
}

#[test]
fn sphere_rays_use_unscaled_direction_for_quadratic_threshold() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody><geom size="1000"/></worldbody></mujoco>"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    let origin = [0., 0., 2000.];
    let direction = [0., 0., -1e-6];
    let options = RayOptions::default();
    for hit in [
        data.ray_geom(0, origin, direction).unwrap(),
        data.ray(origin, direction, options).unwrap(),
        data.multi_ray(origin, &[direction], options, 3000.)
            .unwrap()[0],
    ] {
        let hit = hit.unwrap();
        assert_eq!(hit.geom, 0);
        assert!((hit.distance * 1e-6 - 1000.).abs() < 1e-8);
        assert_eq!(hit.normal, [0., 0., 1.]);
    }
}

#[test]
fn distance_query_respects_legacy_ccd_for_cylinders() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><option><flag nativeccd="disable"/></option><worldbody>
        <geom type="cylinder" size="1 1"/>
        <geom type="cylinder" size="1 1" pos="3 0 0"/>
        </worldbody></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    for ids in [[0, 1], [1, 0]] {
        let hit = data.geom_distance(ids[0], ids[1], 2.).unwrap();
        assert!((hit.distance - 1.).abs() < 1e-6);
        let points = [[1., 0., 0.], [2., 0., 0.]];
        for (point, expected) in hit.points.into_iter().zip(ids.map(|id| points[id])) {
            assert!(
                (nalgebra::Vector3::from(point) - nalgebra::Vector3::from(expected)).norm() < 1e-6
            );
        }
    }
}

#[test]
fn plane_cylinder_distance_returns_the_narrowphase_witness_at_cutoff() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
        <geom type="plane" size="1 1 .1"/>
        <geom type="cylinder" size=".5 1" pos="0 0 2"/>
        </worldbody></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    let hit = data.geom_distance(0, 1, 1.).unwrap();
    assert_eq!(hit.distance, 1.);
    assert_eq!(hit.points, [[0.5, 0., 0.], [0.5, 0., 1.]]);
    assert_eq!(
        data.geom_distance(1, 0, 1.).unwrap().points,
        [hit.points[1], hit.points[0]]
    );
    assert_eq!(data.geom_distance(0, 1, 0.99).unwrap().points, [[0.; 3]; 2]);
}

#[test]
fn native_ccd_distance_uses_uninflated_convex_witnesses() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
        <geom type="cylinder" size="1 1"/>
        <geom type="cylinder" size="1 1" pos="3 0 0"/>
        <geom type="sphere" size=".5" pos="7 0 0"/>
        <geom type="ellipsoid" size="1 .5 .5" pos="9 0 0"/>
        </worldbody></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    for (ids, expected_distance, expected_points) in [
        ([0, 1], 1., [[1., 0., 1.], [2., 0., 1.]]),
        ([2, 3], 0.5, [[7.5, 0., 0.], [8., 0., 0.]]),
    ] {
        let hit = data
            .geom_distance(ids[0], ids[1], expected_distance + 0.01)
            .unwrap();
        assert!((hit.distance - expected_distance).abs() < 1e-12);
        assert_eq!(hit.points, expected_points);
        let miss = data
            .geom_distance(ids[0], ids[1], expected_distance)
            .unwrap();
        assert_eq!(miss.points, [[0.; 3]; 2]);
    }
}

#[test]
fn enclosure_sensors_reject_sdf_geometry_but_point_queries_accept_it() {
    if cfg!(not(feature = "rust-engine")) {
        return;
    }
    let xml = r#"<mujoco>
        <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
        <asset><mesh name="ring" vertex="0 0 0  .2 0 0  0 .2 0  0 0 .2"/></asset>
        <worldbody><site name="volume" type="box" size="1 1 1"/>
        <body name="holder"><geom name="ring" type="sdf" mesh="ring"><plugin instance="ring"/></geom></body>
        </worldbody><sensor>SENSOR</sensor></mujoco>"#;
    let assets = Assets::new();
    for (object_type, name) in [("geom", "ring"), ("body", "holder"), ("xbody", "holder")] {
        let sensor = format!(
            r#"<insidesite objtype="{object_type}" objname="{name}" site="volume" enclosed="true"/>"#
        );
        let result = Model::from_xml(&xml.replace("SENSOR", &sensor), &assets);
        assert!(matches!(result, Err(error) if error.contains("compact convex")));
    }
    let sensor = r#"<insidesite objtype="geom" objname="ring" site="volume"/>"#;
    let model = Model::from_xml(&xml.replace("SENSOR", sensor), &assets).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    assert_eq!(data.sensordata(), &[1.]);
}

#[test]
fn default_and_zero_geometry_sensor_cutoffs_only_report_penetrations() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for (x, expected) in [(1.5, -0.5), (2., 0.), (2.5, 0.)] {
        let xml = format!(
            r#"<mujoco><worldbody>
            <geom name="a" size="1"/><geom name="b" size="1" pos="{x} 0 0"/>
            </worldbody><sensor><distance geom1="a" geom2="b"/>
            <distance geom1="a" geom2="b" cutoff="0"/>
            <normal geom1="a" geom2="b" cutoff="0"/></sensor></mujoco>"#
        );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.forward().unwrap();
        let normal_x = if expected < 0. { -1. } else { 0. };
        assert_eq!(data.sensordata(), &[expected, expected, normal_x, 0., 0.]);
    }
}

#[test]
fn inside_mesh_site_uses_compiled_hull_vertex_limit() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for (limit, expected) in [("", 8), (r#"maxhullvert="4""#, 1)] {
        let xml = format!(
            r#"<mujoco><asset><mesh name="cube" {limit}
            vertex="-1 -1 -1  -1 -1 1  -1 1 -1  -1 1 1  1 -1 -1  1 -1 1  1 1 -1  1 1 1"/>
            </asset><worldbody><site type="mesh" mesh="cube"/></worldbody></mujoco>"#
        );
        let original = Model::from_xml(&xml, &assets).unwrap();
        let bytes = original.to_hermetic_mjb().unwrap();
        let imported = Model::from_bytes("site.mjb", &bytes, &assets).unwrap();
        for model in [&original, &imported] {
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            let found = (0..8)
                .filter(|&corner| {
                    let point =
                        std::array::from_fn(
                            |axis| {
                                if corner & (1 << axis) == 0 { -0.9 } else { 0.9 }
                            },
                        );
                    data.inside_site(0, point).unwrap()
                })
                .count();
            assert_eq!(found, expected);
        }
    }
}

#[test]
fn geometry_defaults_preserve_missing_size_coordinates_and_empty_vectors() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><default>
        <site type="box" size=".2 .3 .4" pos="1 2 3" rgba=".1 .2 .3 .4" quat="0 1 0 0"/>
        <geom type="box" size=".2 .3 .4"/>
        <default class="child"><site size=".6"/><geom size=".7"/></default>
        </default><worldbody>
        <site class="child" size="" pos=" " quat="" rgba="" fromto=""/>
        <geom class="child" size=".8 .9" fromto=""/>
        </worldbody></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let bytes = model.to_hermetic_mjb().unwrap();
    let image = crate::mjb_bundle::File::read(&bytes).unwrap();
    for (field, expected) in [
        ("site_size", [0.6, 0.3, 0.4]),
        ("site_pos", [1., 2., 3.]),
        ("geom_size", [0.8, 0.9, 0.4]),
    ] {
        let actual: Vec<_> = image.arrays[field]
            .chunks_exact(8)
            .map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(actual, expected);
    }
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    assert!(data.inside_site(0, [1.5, 2.2, 3.3]).unwrap());
    assert!(!data.inside_site(0, [1.5, 2.4, 3.3]).unwrap());
}

#[test]
fn plane_geoms_are_limited_to_static_and_mocap_welds() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for (flags, joint, accepted) in [
        ("", "", true),
        (r#"mocap="true""#, "", true),
        ("", "<freejoint/>", false),
    ] {
        let xml = format!(
            r#"<mujoco><compiler fusestatic="true"/><worldbody>
            <body {flags}>{joint}<geom size=".1"/>
            <body><geom type="plane" size="1 1 .1"/></body></body>
            </worldbody></mujoco>"#
        );
        assert_eq!(Model::from_xml(&xml, &assets).is_ok(), accepted);
    }
    let invalid_capsule =
        r#"<mujoco><worldbody><geom type="capsule" size=".1 0"/></worldbody></mujoco>"#;
    assert!(Model::from_xml(invalid_capsule, &assets).is_err());
}

#[test]
fn planes_on_fixed_and_mocap_children_participate_in_broadphase() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    for mocap in ["", r#"mocap="true""#] {
        let xml = format!(
            r#"<mujoco><worldbody>
            <body {mocap}><body><geom type="plane" size="1 1 .1"/></body></body>
            <body pos="5 0 .05"><freejoint/><geom size=".1"/></body>
            </worldbody></mujoco>"#
        );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.forward().unwrap();
        let contacts = crate::view::DataView::contacts(&data);
        assert_eq!(contacts.len(), 1);
        assert_eq!(contacts[0].geoms, [0, 1]);
        assert!((contacts[0].dist + 0.05).abs() < 1e-12);
        if !mocap.is_empty() {
            data.mocap_pos_mut()[2] = -1.;
            data.forward().unwrap();
            assert!(crate::view::DataView::contacts(&data).is_empty());
        }
    }
}

#[test]
fn sleeping_filter_handles_actuators_with_static_or_mocap_site_targets() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let sleeper = r#"<body sleep="init"><joint/><geom size=".1"/></body>"#;
    let awake = r#"<body sleep="never"><joint/><geom size=".1"/></body>"#;
    for (sleep, mocap, moving_body, expected) in [
        ("enable", "", sleeper, 0.),
        ("enable", "", awake, 0.),
        ("enable", "", "", 0.),
        ("disable", "", sleeper, 2.),
        ("enable", r#"mocap="true""#, sleeper, 2.),
    ] {
        let xml = format!(
            r#"<mujoco><option gravity="0 0 0"><flag sleep="{sleep}"/></option>
            <worldbody><site name="a"/><body {mocap}><site name="b" pos="0 0 .1"/></body>
            {moving_body}</worldbody>
            <actuator><motor cranksite="a" slidersite="b" cranklength=".2"/>
            <motor site="a" refsite="b"/>
            <orientation site="a" refsite="b" kp="1"/></actuator></mujoco>"#
        );
        let model = Model::from_xml(&xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.ctrl_mut().copy_from_slice(&[2., 3., 0.2, 0., 0.]);
        data.forward().unwrap();
        let force = data.actuator_force();
        assert_eq!(&force[..2], &[expected, 3.]);
        assert!((force[2] - expected * 0.1).abs() < 1e-12);
        assert_eq!(&force[3..], &[0., 0.]);
    }
}

#[test]
fn disabled_actuator_groups_evaluate_activation_rates_without_integrating_them() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><option actuatorgroupdisable="1" gravity="0 0 0"/>
        <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
        <actuator><general joint="j" group="1" dyntype="integrator" actearly="true"/>
        <general joint="j" group="2" dyntype="integrator" actearly="true"/></actuator></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.ctrl_mut().copy_from_slice(&[2., 3.]);
    data.forward().unwrap();
    assert_eq!(data.act_dot(), &[2., 3.]);
    assert_eq!(data.actuator_force(), &[0., 0.006]);
    data.step().unwrap();
    assert_eq!(data.act(), &[0., 0.006]);
}

#[test]
fn sleeping_actuators_retain_their_last_activation_derivative() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><option gravity="0 0 0"><flag sleep="enable"/></option>
        <worldbody><body sleep="allowed"><joint name="j"/><geom size=".1"/></body></worldbody>
        <actuator><general joint="j" gear="0" dyntype="integrator"/></actuator></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.ctrl_mut()[0] = 2.;
    for _ in 0..15 {
        data.step().unwrap();
    }
    assert!((data.act()[0] - 0.06).abs() < 1e-12);
    data.ctrl_mut()[0] = 5.;
    data.forward().unwrap();
    assert_eq!(data.act_dot(), &[2.]);
    assert_eq!(data.actuator_force(), &[0.]);
    data.step().unwrap();
    assert!((data.act()[0] - 0.064).abs() < 1e-12);
}

#[test]
fn keyframe_reset_retains_fresh_histories_until_the_first_step() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><option timestep=".01" gravity="0 0 0"/>
        <worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>
        <actuator><motor joint="j" nsample="2" delay=".01"/></actuator>
        <sensor><clock nsample="2"/></sensor>
        <keyframe><key time="1" ctrl="3"/></keyframe>
        </mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    let initial_history = data.state(crate::State::History);
    data.ctrl_mut()[0] = 8.;
    data.step().unwrap();
    assert_ne!(data.state(crate::State::History), initial_history);
    data.reset_keyframe(0).unwrap();
    assert_eq!(data.time(), 1.);
    assert_eq!(data.ctrl(), &[3.]);
    assert_eq!(data.state(crate::State::History), initial_history);
    data.forward().unwrap();
    assert_eq!(data.actuator_force(), &[0.]);
    data.step().unwrap();
    assert_eq!(data.read_ctrl(0, 1.01, None).unwrap(), [3.]);
    assert_eq!(data.read_sensor(0, 1., None).unwrap(), [1.]);
}
