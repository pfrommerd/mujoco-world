/// Visible features to pick, following MuJoCo's mj_rayFlex flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlexRayOptions {
    /// Visible tetrahedron layer when picking faces without skin.
    pub layer: i32,
    /// Pick vertex spheres when edges are hidden.
    pub vertices: bool,
    /// Pick capsules around edges.
    pub edges: bool,
    pub faces: bool,
    /// Include edges and outer-layer faces on sheets and volumes.
    pub skin: bool,
}

impl Default for FlexRayOptions {
    fn default() -> Self {
        Self {
            layer: 0,
            vertices: true,
            edges: true,
            faces: true,
            skin: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexRayHit {
    /// Index relative to the start of this flex's vertex range.
    pub vertex: usize,
    /// Parameter t in origin + t * direction.
    pub distance: f64,
    pub normal: [f64; 3],
}

#[test]
fn pick_flex_features() {
    let xml = r#"<mujoco><worldbody>
      <flexcomp name="line" type="grid" dim="1" count="2 1 1" spacing="2 2 2" radius=".1" rigid="true"/>
      <flexcomp name="sheet" type="grid" dim="2" count="2 2 1" spacing="2 2 2" radius=".1" rigid="true"/>
      <flexcomp name="volume" type="grid" dim="3" count="2 2 2" spacing="2 2 2" radius=".1" rigid="true"/>
    </worldbody></mujoco>"#;
    let model = crate::Model::from_xml(xml, &crate::Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    let down = [0., 0., -2.];
    let mut opt = FlexRayOptions {
        skin: false,
        edges: false,
        faces: false,
        ..Default::default()
    };
    let pick = |id, x, y, options| data.ray_flex(id, [x, y, 3.], down, options).unwrap();
    assert!(pick(0, 0.5, 0., opt).is_none());
    let hit = pick(0, -1., 0., opt).unwrap();
    assert_eq!(hit.vertex, 0);
    assert!((hit.distance - 1.45).abs() < 1e-8);
    opt.edges = true;
    let hit = pick(0, 0.5, 0., opt).unwrap();
    assert_eq!(hit.vertex, 1);
    assert!((hit.normal[2] - 1.).abs() < 1e-8);
    opt.edges = false;
    opt.faces = true;
    let hit = pick(1, 0.6, 0.3, opt).unwrap();
    assert!((hit.distance - 1.5).abs() < 1e-8);
    assert!(hit.vertex < 4);
    assert!((pick(2, 0.6, 0.3, opt).unwrap().distance - 1.).abs() < 1e-8);
    opt.layer = 1;
    assert!(pick(2, 0.6, 0.3, opt).is_none());
    opt.skin = true;
    assert!(pick(2, 0.6, 0.3, opt).is_some());
    assert!(data.ray_flex(3, [0.; 3], down, opt).is_err());
    assert!(data.ray_flex(0, [0.; 3], [0.; 3], opt).is_err());
    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        let native = crate::backends::native::Model::from_xml(xml, &crate::Assets::new()).unwrap();
        let mut native = native.make_data().unwrap();
        native.forward().unwrap();
        for id in 0..3 {
            for bits in 0..16 {
                let options = FlexRayOptions {
                    layer: 1,
                    vertices: bits & 1 != 0,
                    edges: bits & 2 != 0,
                    faces: bits & 4 != 0,
                    skin: bits & 8 != 0,
                };
                for (origin, direction) in [
                    ([-1., 0., 3.], down),
                    ([0.5, 0., 3.], down),
                    ([0.6, 0.3, 3.], down),
                    ([0.6, 0.3, 0.], [0., 0., 1.]),
                    ([3., 3., 3.], down),
                    ([0.5, 0., 3.], [0., 0., 1.]),
                ] {
                    let actual = data.ray_flex(id, origin, direction, options).unwrap();
                    let expected = native.ray_flex(id, origin, direction, options).unwrap();
                    match (actual, expected) {
                        (Some(actual), Some(expected)) => {
                            assert_eq!(actual.vertex, expected.vertex);
                            assert!((actual.distance - expected.distance).abs() < 1e-10);
                            for (actual, expected) in actual.normal.into_iter().zip(expected.normal)
                            {
                                assert!((actual - expected).abs() < 1e-9);
                            }
                        }
                        (None, None) => {}
                        _ => panic!(
                            "flex {id}, {options:?}, origin {origin:?}: {actual:?} vs {expected:?}"
                        ),
                    }
                }
            }
        }
    }
}

#[test]
#[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
fn deformed_flex_rays_match_native_after_binary_transfer() {
    use crate::{Assets, Model, State, backends::native::Model as Native};

    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for (dimension, count, dof) in [
        (1, "3 1 1", "full"),
        (2, "3 3 1", "full"),
        (3, "3 3 3", "full"),
        (3, "3 3 3", "trilinear"),
        (3, "3 3 3", "quadratic"),
    ] {
        let xml = format!(
            r#"<mujoco><worldbody>
                <flexcomp name="flex" type="grid" dim="{dimension}" count="{count}"
                          spacing=".4 .4 .4" radius=".03" mass="1" dof="{dof}">
                    <elasticity young="30" poisson=".2"/>
                </flexcomp>
            </worldbody></mujoco>"#
        );
        let native = Native::from_xml(&xml, &assets).unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let imported = Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
            .unwrap();
        let exported = Native::from_bytes("rust.mjb", &rust.to_hermetic_mjb().unwrap(), &assets)
            .unwrap();
        let mut native = native.make_data().unwrap();
        let mut exported = exported.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        let mut imported = imported.make_data().unwrap();
        native.fwd_kinematics().unwrap();
        let reference_vertices = native.flex_positions().to_vec();
        let directions = [[0., 0., -2.], [0.02, -0.04, -1.]];
        let origins = [[0.11, 0.13, 1.5], [-0.2, 0.25, 1.3], [0.38, 0.37, 1.], [0.1, 0., 1.5]];
        let mut position = native.state(State::Position);
        assert!(!position.is_empty(), "{dof}");
        for (node, slot) in position.chunks_exact_mut(3).enumerate() {
            slot[2] += [0.04, -0.03, 0.08][node % 3];
        }
        macro_rules! deform {
            ($data:ident) => {{
                $data.set_state(State::Position, &position).unwrap();
                $data.fwd_kinematics().unwrap();
            }};
        }
        deform!(native);
        deform!(exported);
        deform!(rust);
        deform!(imported);
        assert_ne!(native.flex_positions(), reference_vertices, "{dof}");
        let mut hit_count = 0;
        for options in [
            FlexRayOptions::default(),
            FlexRayOptions { skin: false, edges: false, vertices: false, ..Default::default() },
        ] {
            for origin in origins {
                for direction in directions {
                    let expected = native.ray_flex(0, origin, direction, options).unwrap();
                    hit_count += usize::from(expected.is_some());
                    for actual in [
                        exported.ray_flex(0, origin, direction, options).unwrap(),
                        rust.ray_flex(0, origin, direction, options).unwrap(),
                        imported.ray_flex(0, origin, direction, options).unwrap(),
                    ] {
                        let context = format!("{dimension}D {dof}, {origin:?}, {direction:?}, {options:?}");
                        assert_eq!(actual.map(|hit| hit.vertex), expected.map(|hit| hit.vertex), "{context}");
                        if let (Some(actual), Some(expected)) = (actual, expected) {
                            assert!((actual.distance - expected.distance).abs() < 1e-9, "{context}");
                            for (actual, expected) in actual.normal.into_iter().zip(expected.normal) {
                                assert!((actual - expected).abs() < 1e-8, "{context}");
                            }
                        }
                    }
                }
            }
        }
        assert!(hit_count > 0, "{dof}");
    }
}

#[test]
fn flex_face_rays_reject_tiny_projected_triangles() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><deformable>
        <flex name="tiny" dim="2" body="world" vertex="0 0 0  1e-8 0 0  0 1e-8 0" element="0 1 2"/>
        <flex name="larger" dim="2" body="world" vertex="0 0 0  1e-6 0 0  0 1e-6 0" element="0 1 2"/>
        </deformable></mujoco>"#;
    let model = crate::Model::from_xml(xml, &crate::Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    let options = FlexRayOptions {
        layer: 0,
        vertices: false,
        edges: false,
        faces: true,
        skin: false,
    };
    let direction = [0., 0., -1000.];
    assert!(
        data.ray_flex(0, [2.5e-9, 2.5e-9, 1.], direction, options)
            .unwrap()
            .is_none()
    );
    let hit = data
        .ray_flex(1, [2.5e-7, 2.5e-7, 1.], direction, options)
        .unwrap()
        .unwrap();
    assert_eq!(hit.vertex, 0);
    assert!((hit.distance - 0.001).abs() < 1e-12);
}
