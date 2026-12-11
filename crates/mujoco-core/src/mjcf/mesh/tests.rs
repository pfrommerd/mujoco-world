use std::fmt::Write;

use crate::{Assets, Model, mjb, native::Library};

use super::Vec3;

#[test]
fn empty_mesh_file_attribute_keeps_inline_collision_geometry() {
    use crate::backends::native::Model as NativeModel;

    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let xml = r#"<mujoco><asset>
        <mesh name="tetra" file="" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
        </asset><worldbody><geom type="mesh" mesh="tetra"/></worldbody></mujoco>"#;
    let native = NativeModel::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let imported =
        Model::from_bytes("inline.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let native = native.make_data().unwrap();
    let expected = native
        .ray_geom(0, [0.2, 0.2, 2.], [0., 0., -1.])
        .unwrap()
        .unwrap();
    for model in [&rust, &imported] {
        let data = model.make_data().unwrap();
        let actual = data
            .ray_geom(0, [0.2, 0.2, 2.], [0., 0., -1.])
            .unwrap()
            .unwrap();
        assert!((actual.distance - expected.distance).abs() < 1e-7);
    }
}

#[test]
fn mesh_hulls_are_compiled_for_the_same_uses_as_upstream() {
    let Ok(library) = Library::open_installed() else {
        return;
    };
    let faces = r#"face="0 2 1 0 1 3 0 3 2 1 2 3""#;
    for (name, attrs, body, contact, expect_hull) in [
        ("unused", faces, "", "", false),
        (
            "visual",
            faces,
            r#"<geom type="mesh" mesh="asset" contype="0" conaffinity="0"/>"#,
            "",
            false,
        ),
        (
            "fit",
            faces,
            r#"<geom type="box" mesh="asset"/>"#,
            "",
            false,
        ),
        ("points", "", "", "", true),
        (
            "convex inertia",
            r#"face="0 2 1 0 1 3 0 3 2 1 2 3" inertia="convex""#,
            "",
            "",
            true,
        ),
        (
            "site",
            faces,
            r#"<site type="mesh" mesh="asset"/>"#,
            "",
            true,
        ),
        (
            "automatic",
            faces,
            r#"<geom type="mesh" mesh="asset"/>"#,
            "",
            true,
        ),
        (
            "shared",
            faces,
            r#"<geom type="mesh" mesh="asset" contype="0" conaffinity="0"/>
              <geom type="mesh" mesh="asset"/>"#,
            "",
            true,
        ),
        (
            "explicit",
            faces,
            r#"<body pos="0 0 .04"><freejoint/>
                <geom name="target" type="mesh" mesh="asset" contype="0" conaffinity="0"/>
              </body>"#,
            r#"<contact><pair geom1="ground" geom2="target"/></contact>"#,
            true,
        ),
    ] {
        let xml = format!(
            r#"<mujoco>
              <asset><mesh name="asset" vertex="0 0 0 .2 0 0 0 .17 0 0 0 .13" {attrs}/></asset>
              <worldbody><geom name="ground" type="plane" size="1 1 .1"/>{body}</worldbody>
              {contact}
            </mujoco>"#
        );
        let assets = Assets::new();
        let native = library
            .load_bundle("mesh.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        for bytes in [
            native.to_hermetic_mjb().unwrap(),
            rust.to_hermetic_mjb().unwrap(),
        ] {
            let model = mjb::read(&bytes).unwrap();
            assert_eq!(model.mesh_frames.len(), 1, "{name}");
            let frame = &model.mesh_frames[0];
            assert_eq!(frame.support.is_some(), expect_hull, "{name}");
            assert_eq!(
                frame.polygons.len(),
                if expect_hull { 4 } else { 0 },
                "{name}"
            );
        }
        let mut native_data = native.make_data().unwrap();
        let mut rust_data = rust.make_data().unwrap();
        native_data.forward();
        rust_data.forward().unwrap();
        for (&a, &b) in native_data.qacc().iter().zip(rust_data.qacc()) {
            assert!((a - b).abs() < 1e-7, "{name}: {a} vs {b}");
        }
    }
}

#[cfg(feature = "native-bindings")]
#[test]
fn mesh_reference_frame_composition_matches_upstream_precision() {
    use crate::backends::native::Model as NativeModel;

    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
      <asset>
        <mesh name="asset" vertex="0 0 0 .2 0 0 0 .17 0 0 0 .13"
          face="0 2 1 0 1 3 0 3 2 1 2 3"
          refpos=".07 -.11 .05" refquat=".9238795325112867 .10227644939320316 .20455289878640632 .3068293481796095"/>
      </asset>
      <worldbody>
        <geom name="mesh" type="mesh" mesh="asset" pos="-.03 .07 .02"
          quat=".8660254037844386 .2886751345948129 .2886751345948129 .2886751345948129"/>
      </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let native = NativeModel::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    assert_eq!(native.geoms().len(), 1);
    assert_eq!(rust.geoms().len(), 1);
    let native_pose = native.geoms()[0].pose;
    let rust_pose = rust.geoms()[0].pose;
    for (actual, expected) in native_pose
        .translation
        .vector
        .iter()
        .chain(native_pose.rotation.quaternion().as_vector().iter())
        .zip(
            rust_pose
                .translation
                .vector
                .iter()
                .chain(rust_pose.rotation.quaternion().as_vector().iter()),
        )
    {
        assert!((actual - expected).abs() <= 1e-14, "{actual} vs {expected}");
    }
}

#[test]
fn urdf_meshes_use_requested_resource_names_and_survive_mjb_transfer() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = Library::open_installed().unwrap();
    let tetrahedron =
        b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
    let legacy_encoded = [
        b"# pi\xe8ce".as_slice(),
        b"\no pi\xe8ce\n",
        tetrahedron.as_slice(),
    ]
    .concat();
    let forward_triangles = b"v 0 0 0\nf -1/1/1 3/3/1 2/2/1\n\
        f 1/1/2 2/2/2 4/4/2\nf 2/2/3 3/3/3 4/4/3\nf 3/3/4 1/1/4 4/4/4\n\
        v .21 0 0\nv 0 .17 0\nv 0 0 .13\n\
        vt 0 0\nvt 1 0\nvt .25 1\nvt .75 .25\n\
        vn 0 0 -1\nvn 0 -1 0\nvn .4 .5 .7\nvn -1 0 0\n";
    let forward_quad = b"f 1 4 3 2\nf 1 2 5\nf 2 3 5\nf 3 4 5\nf 4 1 5\n\
        v 0 0 0\nv .22 0 0\nv .19 .17 0\nv 0 .18 0\nv .08 .07 .25\n";
    let grouped_quad = b"f 1 4 3 2\ng complete\n\
        v 0 0 0\nv .22 0 0\nv .19 .17 0\nv 0 .18 0\nv .08 .07 .25\n\
        f 1 4 3 2\nf 1 2 5\nf 2 3 5\nf 3 4 5\nf 4 1 5\n";
    let invalid_forward = b"f 1 3 2\nf 1 2 9\nf 2 3 4\nf 3 1 4\n\
        v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\n";
    let points = [
        [0_f32, 0., 0.],
        [0.21, 0., 0.],
        [0., 0.17, 0.],
        [0., 0., 0.13],
    ];
    let mut stl = vec![0; 80];
    stl.extend(4_u32.to_le_bytes());
    for (face_id, face) in [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
        .into_iter()
        .enumerate()
    {
        stl.extend([0; 12]);
        for index in face {
            let mut point = points[index];
            if face_id == 1 && index == 0 {
                point[0] = -0.;
            }
            stl.extend(point.into_iter().flat_map(f32::to_le_bytes));
        }
        stl.extend([0; 2]);
    }
    let mut out_of_bounds = stl.clone();
    out_of_bounds[96..100].copy_from_slice(&(2_f32.powi(31)).to_le_bytes());
    for (requested, supplied, bytes, valid) in [
        ("part.OBJ", "part.ObJ", tetrahedron.as_slice(), true),
        ("part.ObJ", "part.OBJ", tetrahedron.as_slice(), false),
        ("part.obj", "part.obj", legacy_encoded.as_slice(), true),
        (
            "triangle.obj",
            "triangle.obj",
            forward_triangles.as_slice(),
            true,
        ),
        ("quad.obj", "quad.obj", forward_quad.as_slice(), true),
        ("grouped.obj", "grouped.obj", grouped_quad.as_slice(), true),
        (
            "missing.obj",
            "missing.obj",
            invalid_forward.as_slice(),
            false,
        ),
        ("part.STL", "part.StL", stl.as_slice(), true),
        ("part.StL", "part.STL", stl.as_slice(), false),
        ("part.stl", "part.stl", out_of_bounds.as_slice(), false),
    ] {
        let urdf = format!(
            r#"<robot name="arm">
                <mujoco><compiler strippath="false"/></mujoco>
                <link name="world"/>
                <link name="arm">
                    <collision><geometry><mesh filename="meshes/{requested}"/></geometry></collision>
                </link>
                <joint name="rotate" type="continuous">
                    <parent link="world"/><child link="arm"/><axis xyz="0 1 0"/>
                </joint>
            </robot>"#,
        );
        let assets = Assets::from([(format!("bundle/{supplied}"), bytes.to_vec())]);
        let native = library.load_bundle("units/arm.urdf", urdf.as_bytes(), &assets);
        let rust = Model::from_bytes("units/arm.urdf", urdf.as_bytes(), &assets);
        assert_eq!(
            native.is_ok(),
            valid,
            "native result for {requested} in {supplied}"
        );
        assert_eq!(
            rust.is_ok(),
            valid,
            "Rust result for {requested} in {supplied}"
        );
        if let (Ok(native), Ok(rust)) = (native, rust) {
            let native_bytes = native.to_hermetic_mjb().unwrap();
            let rust_bytes = rust.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("native.mjb", &native_bytes, &Assets::new()).unwrap();
            let exported = library.load_mjb(&rust_bytes).unwrap();
            let expected = &native.scene().meshes[0];
            let expected_attributes = &native.scene().mesh_attributes[0];
            for attributes in [
                &rust.mesh_attributes()[0],
                &imported.mesh_attributes()[0],
                &exported.scene().mesh_attributes[0],
            ] {
                assert_eq!(
                    attributes.face_normals, expected_attributes.face_normals,
                    "{requested}"
                );
                assert_eq!(
                    attributes.face_texcoords, expected_attributes.face_texcoords,
                    "{requested}"
                );
                assert_eq!(
                    attributes.texcoords, expected_attributes.texcoords,
                    "{requested}"
                );
            }
            for mesh in [
                &rust.meshes()[0],
                &imported.meshes()[0],
                &exported.scene().meshes[0],
            ] {
                assert_eq!(mesh.faces, expected.faces, "{requested}");
                assert_eq!(mesh.vertices.len(), expected.vertices.len());
                for (point, expected) in mesh.vertices.iter().zip(&expected.vertices) {
                    assert!((point - expected).norm() < 1e-7);
                }
            }
            let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
            let mut rust = [rust.make_data().unwrap(), imported.make_data().unwrap()];
            for _ in 0..6 {
                native.iter_mut().for_each(|data| data.step());
                rust.iter_mut().for_each(|data| data.step().unwrap());
                for actual in [native[1].qvel(), rust[0].qvel(), rust[1].qvel()] {
                    assert!((actual[0] - native[0].qvel()[0]).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn flex_mesh_assets_keep_coincident_vertices_and_file_inputs_weld_them() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = Library::open_installed().unwrap();
    let obj = b"v 0 0 0\nv 0 .2 0\nv .21 0 .05\nv 0 0 0\nv 0 .2 0\nv -.18 0 -.01\n\
        vt 0 .125\nvt 0 .75\nvt .5 .125\nvt .5 .125\nvt .5 .75\nvt .875 .125\n\
        f 1/1 3/3 2/2\nf 4/4 5/5 6/6\n";
    let assets = Assets::from([("seam.obj".into(), obj.to_vec())]);
    for (declaration, source, points) in [
        (
            r#"<asset><mesh name="seam" file="seam.obj" inertia="shell"/></asset>"#,
            r#"mesh="seam" file="""#,
            6,
        ),
        ("", r#"file="seam.obj" mesh="""#, 4),
    ] {
        let xml = format!(
            r#"<mujoco>
            <option gravity=".1 -.2 -.4" timestep=".001"/>
            {declaration}
            <worldbody><flexcomp name="fabric" type="mesh" {source} dim="2" mass=".6">
                <pin id="0"/><contact contype="0" conaffinity="0"/>
                <elasticity young="100" elastic2d="stretch" thickness=".011" poisson=".23"/>
            </flexcomp></worldbody>
        </mujoco>"#
        );
        let native = library
            .load_bundle("seams.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let imported = Model::from_bytes(
            "fabric.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &Assets::new(),
        )
        .unwrap();
        let reference = native.scene();
        let exported_scene = exported.scene();
        assert_eq!(reference.flexes[0].vertices.len(), points, "{source}");
        for flex in [
            &rust.flexes()[0],
            &imported.flexes()[0],
            &exported_scene.flexes[0],
        ] {
            assert_eq!(flex.vertices.len(), points, "{source}");
            assert_eq!(flex.triangles, reference.flexes[0].triangles, "{source}");
            assert_eq!(
                flex.triangle_texcoords, reference.flexes[0].triangle_texcoords,
                "{source}"
            );
        }
        let mut native = native.make_data().unwrap();
        let mut exported = exported.make_data().unwrap();
        let mut rust = [rust.make_data().unwrap(), imported.make_data().unwrap()];
        native.qpos_mut()[0] = 0.008;
        exported.qpos_mut()[0] = 0.008;
        for data in &mut rust {
            data.qpos_mut()[0] = 0.008;
        }
        for _ in 0..8 {
            native.step();
            exported.step();
            for data in &mut rust {
                data.step().unwrap();
            }
            for actual in [
                exported.flex_positions.as_slice(),
                rust[0].flex_positions(),
                rust[1].flex_positions(),
            ] {
                for (a, b) in actual.iter().zip(&native.flex_positions) {
                    assert!((a - b).norm() < 1e-7, "{source}: {a:?} vs {b:?}");
                }
            }
        }
    }

    for source in [
        r#"type="grid" mesh="seam""#,
        r#"type="mesh" file="seam.obj" mesh="seam""#,
        r#"type="mesh" file="seam""#,
    ] {
        let xml = format!(
            r#"<mujoco>
            <asset><mesh name="seam" file="seam.obj" inertia="shell"/></asset>
            <worldbody><flexcomp name="fabric" {source}/></worldbody>
        </mujoco>"#
        );
        assert!(
            library
                .load_bundle("seam.xml", xml.as_bytes(), &assets)
                .is_err(),
            "{source}"
        );
        assert!(Model::from_xml(&xml, &assets).is_err(), "{source}");
    }
}

#[test]
fn named_gmsh_assets_supply_rigid_surfaces_and_flex_elements() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = Library::open_installed().unwrap();
    let volume = b"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n5\n\
        1 0 0 0\n2 .21 .01 0\n3 .02 .24 .01\n4 .01 .03 .32\n5 .05 .07 .08\n\
        $EndNodes\n$Elements\n4\n1 4 0 1 2 3 5\n2 4 0 1 2 5 4\n\
        3 4 0 1 3 4 5\n4 4 0 2 3 5 4\n$EndElements\n";
    let surface = b"$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 4 1 4\n2 1 0 4\n\
        1\n2\n3\n4\n0 0 0\n.21 .01 0\n.02 .24 .01\n.01 .03 .32\n\
        $EndNodes\n$Elements\n1 4 1 4\n2 1 2 4\n1 1 3 2\n2 1 2 4\n\
        3 2 3 4\n4 3 1 4\n$EndElements\n";
    for (file, contents, content_type, dimension, points) in [
        ("volume.msh", volume.as_slice(), "model/vnd.gmsh", 3, 5),
        ("surface.gmsh", surface.as_slice(), "", 2, 4),
    ] {
        let elastic = if dimension == 3 {
            ""
        } else {
            r#"elastic2d="stretch" thickness=".012""#
        };
        let xml = format!(
            r#"<mujoco>
            <compiler meshdir="meshes"/>
            <option timestep=".001" gravity=".1 -.2 -.6"><flag contact="disable"/></option>
            <default><default class="scaled"><mesh scale="1.1 .85 .9"/></default></default>
            <asset><mesh name="part" class="scaled" file="{file}" content_type="{content_type}" inertia="exact"
                refpos=".01 .02 -.015" refquat=".965925826 0 0 .258819045"/></asset>
            <worldbody>
                <body name="rigid" pos="2 0 0"><freejoint/><geom type="mesh" mesh="part"/></body>
                <flexcomp name="flex" mesh="part" pos=".1 -.03 .2" mass=".4">
                    <pin id="0"/><elasticity young="100" poisson=".26" {elastic}/>
                </flexcomp>
            </worldbody>
        </mujoco>"#
        );
        let assets = Assets::from([(format!("robot/meshes/{file}"), contents.to_vec())]);
        let entry = "robot/model.xml";
        let native = library
            .load_bundle(entry, xml.as_bytes(), &assets)
            .unwrap_or_else(|error| panic!("{file}: {error}"));
        let rust = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let imported = Model::from_bytes(
            "part.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &Assets::new(),
        )
        .unwrap();
        let reference = native.scene();
        let exported_scene = exported.scene();
        for (meshes, flexes) in [
            (rust.meshes(), rust.flexes()),
            (imported.meshes(), imported.flexes()),
            (
                exported_scene.meshes.as_slice(),
                exported_scene.flexes.as_slice(),
            ),
        ] {
            assert_eq!(
                meshes[0].vertices.len(),
                4,
                "interior nodes must not enter the rigid mesh"
            );
            assert_eq!(meshes[0].faces, reference.meshes[0].faces, "{file}");
            for (actual, expected) in meshes[0].vertices.iter().zip(&reference.meshes[0].vertices) {
                assert!((actual - expected).norm() < 1e-7, "{file}");
            }
            assert_eq!(flexes[0].dimension, dimension);
            assert_eq!(flexes[0].vertices.len(), points);
            assert_eq!(flexes[0].edges, reference.flexes[0].edges, "{file}");
            assert_eq!(flexes[0].triangles, reference.flexes[0].triangles, "{file}");
        }
        let mut reference = native.make_data().unwrap();
        let mut exported = exported.make_data().unwrap();
        let mut rust = [rust.make_data().unwrap(), imported.make_data().unwrap()];
        for qpos in [
            reference.qpos_mut(),
            exported.qpos_mut(),
            rust[0].qpos_mut(),
        ] {
            qpos[7] = 0.011;
        }
        rust[1].qpos_mut()[7] = 0.011;
        for _ in 0..8 {
            reference.step();
            exported.step();
            for data in &mut rust {
                data.step().unwrap();
            }
            for positions in [
                exported.flex_positions.as_slice(),
                rust[0].flex_positions(),
                rust[1].flex_positions(),
            ] {
                assert_eq!(positions.len(), points, "{file}");
                for (actual, expected) in positions.iter().zip(&reference.flex_positions) {
                    assert!(
                        (actual - expected).norm() < 1e-7,
                        "{file}: {actual:?} vs {expected:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn file_meshes_use_inline_faces_and_attributes_like_native() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = Library::open_installed().unwrap();
    const POSITIONS: &str = "v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nv .093 .086 .195\n";
    const FACES: &str = "2 0 3 1 2 3 0 1 3 0 2 1";
    const NORMALS: &str = "0 0 -1 1 0 0 0 1 0 0 0 1 0 0 1";
    const TEXCOORDS: &str = ".125 .25 .5 .125 .25 .875 .75 .5 .125 .125";
    let msh: Vec<u8> = [5_i32, 0, 0, 0]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .chain(
            [
                0_f32, 0., 0., 0.21, 0., 0., 0., 0.17, 0., 0., 0., 0.13, 0.093, 0.086, 0.195,
            ]
            .into_iter()
            .flat_map(f32::to_le_bytes),
        )
        .collect();
    for (file, bytes) in [
        ("piece.obj", POSITIONS.as_bytes()),
        ("piece.msh", msh.as_slice()),
    ] {
        let xml = format!(
            r#"<mujoco>
            <asset><mesh name="piece" file="{file}" inertia="exact"
                         face="{FACES}" normal="{NORMALS}" texcoord="{TEXCOORDS}"/></asset>
            <worldbody><body name="part"><freejoint/>
                <geom type="mesh" mesh="piece"/>
            </body></worldbody>
        </mujoco>"#
        );
        let assets = Assets::from([(file.into(), bytes.to_vec())]);
        let native = library
            .load_bundle("model.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let from_native = native.to_hermetic_mjb().unwrap();
        let from_rust = rust.to_hermetic_mjb().unwrap();
        let imported = Model::from_bytes("native.mjb", &from_native, &Assets::new()).unwrap();
        let exported = library.load_mjb(&from_rust).unwrap();
        let scene = native.scene();
        for (meshes, attributes) in [
            (rust.meshes(), rust.mesh_attributes()),
            (imported.meshes(), imported.mesh_attributes()),
            (
                exported.scene().meshes.as_slice(),
                exported.scene().mesh_attributes.as_slice(),
            ),
        ] {
            assert_eq!(
                meshes[0].faces,
                [[2, 0, 3], [1, 2, 3], [0, 1, 3], [0, 2, 1]],
                "{file}"
            );
            assert_eq!(meshes[0].faces, scene.meshes[0].faces, "{file}");
            assert_eq!(
                attributes[0].face_normals, scene.mesh_attributes[0].face_normals,
                "{file}"
            );
            assert_eq!(
                attributes[0].face_texcoords, scene.mesh_attributes[0].face_texcoords,
                "{file}"
            );
            assert_eq!(
                attributes[0].texcoords, scene.mesh_attributes[0].texcoords,
                "{file}"
            );
            for (actual, expected) in attributes[0]
                .normals
                .iter()
                .zip(&scene.mesh_attributes[0].normals)
            {
                assert!(
                    (Vec3::from(actual.map(f64::from)) - Vec3::from(expected.map(f64::from)))
                        .norm()
                        < 1e-6,
                    "{file}"
                );
            }
        }
        let compiled = mjb::read(&from_rust).unwrap();
        let reference = mjb::read(&from_native).unwrap();
        let inertia = &compiled.bodies[1].inertia;
        let expected = &reference.bodies[1].inertia;
        assert!((inertia.mass - expected.mass).abs() < 1e-10, "{file}");
        assert!((inertia.tensor - expected.tensor).norm() < 1e-10, "{file}");

        // A distinct scale forces native MuJoCo to compile the invalid mesh
        // instead of reusing its cached file geometry.
        let duplicate = xml.replace(
            "inertia=\"exact\"",
            "inertia=\"exact\" scale=\"1.1 1 1\" vertex=\"0 0 0\"",
        );
        let rejected = library
            .load_bundle("model.xml", duplicate.as_bytes(), &assets)
            .err()
            .unwrap();
        assert!(rejected.contains("repeated vertex"), "{rejected}");
        let rejected = Model::from_xml(&duplicate, &assets).err().unwrap();
        assert!(rejected.contains("vertex specification"), "{rejected}");
    }

    let full_obj = format!("{POSITIONS}f 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n");
    let assets = Assets::from([("piece.obj".into(), full_obj.into_bytes())]);
    let xml = format!(
        r#"<mujoco><asset><mesh name="piece" file="piece.obj" face="{FACES}"/></asset></mujoco>"#
    );
    let rejected = library
        .load_bundle("model.xml", xml.as_bytes(), &assets)
        .err()
        .unwrap();
    assert!(rejected.contains("repeated face"), "{rejected}");
    let rejected = Model::from_xml(&xml, &assets).err().unwrap();
    assert!(rejected.contains("face specification"), "{rejected}");
}

#[test]
fn flex_components_use_inline_faces_from_a_file_mesh_asset() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = Library::open_installed().unwrap();
    let file = b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\n";
    let xml = r#"<mujoco>
        <option gravity=".1 -.2 -.5"/>
        <asset><mesh name="panel" file="panel.obj" inertia="shell"
                     face="2 0 3 1 2 3 0 1 3 0 2 1" texcoord="0 0 .5 .125 .25 .875 .75 .5"/></asset>
        <worldbody><flexcomp name="panel" type="mesh" mesh="panel" dim="2" mass=".4">
            <edge damping=".05"/><contact contype="0" conaffinity="0"/><pin id="0"/>
        </flexcomp></worldbody>
    </mujoco>"#;
    let assets = Assets::from([("panel.obj".into(), file.to_vec())]);
    let native = library
        .load_bundle("panel.xml", xml.as_bytes(), &assets)
        .unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let binary = rust.to_hermetic_mjb().unwrap();
    let export = library.load_mjb(&binary).unwrap();
    let imported = Model::from_bytes(
        "panel.mjb",
        &native.to_hermetic_mjb().unwrap(),
        &Assets::new(),
    )
    .unwrap();
    let scene = native.scene();
    let exported_scene = export.scene();
    for flex in [
        &rust.flexes()[0],
        &imported.flexes()[0],
        &exported_scene.flexes[0],
    ] {
        assert_eq!(flex.triangles, scene.flexes[0].triangles);
        assert_eq!(flex.triangle_texcoords, scene.flexes[0].triangle_texcoords);
    }
    let mut expected = native.make_data().unwrap();
    let mut exported = export.make_data().unwrap();
    let mut actual = [rust.make_data().unwrap(), imported.make_data().unwrap()];
    for _ in 0..8 {
        expected.step();
        exported.step();
        for data in &mut actual {
            data.step().unwrap();
        }
        for qpos in [exported.qpos(), actual[0].qpos(), actual[1].qpos()] {
            assert_eq!(qpos.len(), expected.qpos().len());
            for (&a, &b) in qpos.iter().zip(expected.qpos()) {
                assert!((a - b).abs() < 1e-10, "{a} vs {b}");
            }
        }
    }
}

#[test]
fn urdf_obj_meshes_discard_incomplete_texture_coordinates_like_native() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = Library::open_installed().unwrap();
    let urdf = br#"<robot name="textured">
        <link name="world"/>
        <link name="arm"><collision><geometry><mesh filename="arm.obj"/></geometry></collision></link>
        <joint name="slide" type="prismatic">
            <parent link="world"/><child link="arm"/><axis xyz="0 0 1"/>
        </joint>
    </robot>"#;
    let obj = "v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nvt .1 .1\nvt .7 .2\nvt .4 .8\nvt .1 .5\no arm\nf 1/1 3/3 2/2\nf 1/1 UV 4/4\nf 2/2 3/3 4/4\nf 3/3 1/1 4/4\ng ignored\nf 1 2 3\n";
    for (corner, complete) in [("2", false), ("2/99", false), ("2/2", true)] {
        let assets = Assets::from([("arm.obj".into(), obj.replace("UV", corner).into_bytes())]);
        let native = library.load_bundle("arm.urdf", urdf, &assets).unwrap();
        let scene = native.scene();
        let expected = &scene.mesh_attributes[0];
        assert_eq!(expected.texcoords.len(), if complete { 4 } else { 0 });
        let model = Model::from_bytes("arm.urdf", urdf, &assets).unwrap();
        let import = Model::from_bytes(
            "arm.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &Assets::new(),
        )
        .unwrap();
        let export = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
        for attrs in [
            &model.mesh_attributes()[0],
            &import.mesh_attributes()[0],
            &export.scene().mesh_attributes[0],
        ] {
            assert_eq!(attrs.texcoords, expected.texcoords, "{corner}");
            assert_eq!(attrs.face_texcoords, expected.face_texcoords, "{corner}");
        }
    }
}

#[test]
fn obj_quads_and_concave_polygons_triangulate_like_native() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = Library::open_installed().unwrap();
    let mut obj = String::new();
    for height in [0., 0.25] {
        for [x, y] in [[0., 0.], [0.36, 0.], [0.42, 0.2], [0.22, 0.10], [0., 0.26]] {
            writeln!(obj, "v {x} {y} {height}").unwrap();
        }
    }
    obj.push_str("f 5 4 3 2 1\nf 6 7 8 9 10\n");
    for i in 1..=5 {
        let next = i % 5 + 1;
        writeln!(obj, "f {i} {next} {} {}", next + 5, i + 5).unwrap();
    }
    let assets = Assets::from([("prism.obj".into(), obj.into_bytes())]);
    let xml = r#"<mujoco>
        <asset><mesh name="prism" file="prism.obj"/></asset>
        <worldbody><geom type="mesh" mesh="prism"/></worldbody>
    </mujoco>"#;
    let native = library
        .load_bundle("prism.xml", xml.as_bytes(), &assets)
        .unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
    let imported = Model::from_bytes(
        "prism.mjb",
        &native.to_hermetic_mjb().unwrap(),
        &Assets::new(),
    )
    .unwrap();
    let scene = native.scene();
    let expected = &scene.meshes[0].faces;
    assert_eq!(expected.len(), 14);
    for actual in [
        &rust.meshes()[0].faces,
        &imported.meshes()[0].faces,
        &exported.scene().meshes[0].faces,
    ] {
        assert_eq!(actual, expected);
    }
}

#[test]
fn limited_hulls_with_coplanar_and_nearly_coplanar_vertices_match_native() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = Library::open_installed().unwrap();
    let mut differences = Vec::new();
    for thickness in [0.04, 5e-8, 1e-10] {
        let mut vertices = String::new();
        for z in [-thickness, thickness] {
            for [x, y] in [
                [-1., -1.],
                [1., -1.],
                [1., 1.],
                [-1., 1.],
                [0., -1.],
                [0.5, 0.],
                [0., 1.],
                [-1., 0.],
            ] {
                write!(vertices, "{x} {y} {z} ").unwrap();
            }
        }
        for limit in [-1, 4, 5, 6, 7, 8, 9] {
            let xml = format!(
                r#"<mujoco>
                    <asset><mesh name="thin" vertex="{vertices}" maxhullvert="{limit}"/></asset>
                    <worldbody>
                        <geom name="thin" type="mesh" mesh="thin"/>
                        <geom name="probe" type="sphere" size=".02" pos=".24 .14 .15"/>
                    </worldbody>
                    <sensor><distance geom1="probe" geom2="thin" cutoff="2"/></sensor>
                </mujoco>"#,
            );
            let assets = Assets::new();
            let native = library
                .load_bundle("thin.xml", xml.as_bytes(), &assets)
                .unwrap();
            let hull_ids = |bytes: &[u8]| {
                let model = mjb::read(bytes).unwrap();
                let mut ids = model.mesh_frames[0]
                    .support
                    .as_ref()
                    .unwrap()
                    .vertex_ids()
                    .to_vec();
                ids.sort_unstable();
                ids
            };
            let expected = hull_ids(&native.to_hermetic_mjb().unwrap());
            match Model::from_xml(&xml, &assets).and_then(|model| model.to_hermetic_mjb()) {
                Ok(bytes) => {
                    let actual = hull_ids(&bytes);
                    if actual != expected {
                        differences.push(format!(
                            "thickness {thickness}, limit {limit}: {actual:?} vs {expected:?}"
                        ));
                    }
                    let imported = Model::from_bytes("thin.mjb", &bytes, &assets).unwrap();
                    let mut rust = imported.make_data().unwrap();
                    rust.forward().unwrap();
                    let exported = library.load_mjb(&bytes).unwrap();
                    let mut exported = exported.make_data().unwrap();
                    exported.forward();
                    let mut native = native.make_data().unwrap();
                    native.forward();
                    for actual in [rust.sensordata()[0], exported.sensordata()[0]] {
                        assert!(
                            (actual - native.sensordata()[0]).abs() < 1e-6,
                            "thickness {thickness}, limit {limit}, distance {actual} vs {}",
                            native.sensordata()[0]
                        );
                    }
                }
                Err(error) => {
                    differences.push(format!("thickness {thickness}, limit {limit}: {error}"))
                }
            }
        }
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

#[test]
fn limited_mesh_hulls_match_native_and_transfer_through_mjb() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = Library::open_installed().unwrap();
    let assets = Assets::new();
    let mut vertices = String::new();
    for i in 0..24 {
        let z = 1. - (f64::from(i) + 0.5) / 12.;
        let latitude = (1. - z * z).sqrt();
        let longitude = f64::from(i) * 2.399963229728653;
        let x = 0.2 * latitude * longitude.cos();
        let y = 0.14 * latitude * longitude.sin();
        write!(vertices, "{x} {y} {} ", 0.11 * z).unwrap();
    }
    for limit in 4..=25 {
        let xml = format!(
            r#"<mujoco>
                <default><default class="reduced"><mesh maxhullvert="{limit}"/></default></default>
                <asset><mesh name="reduced" class="reduced" vertex="{vertices}" inertia="convex"/></asset>
                <worldbody>
                    <geom type="plane" size="1 1 .01"/>
                    <geom name="probe" type="sphere" pos=".22 -.045 .13" size=".03"/>
                    <body pos="0 0 .085" quat=".961 .042 -.175 .21">
                        <freejoint/><geom name="reduced" type="mesh" mesh="reduced"/>
                    </body>
                </worldbody>
                <sensor><distance geom1="probe" geom2="reduced" cutoff="1"/></sensor>
            </mujoco>"#
        );
        let authored = Model::from_xml(&xml, &assets).unwrap();
        let native = library
            .load_bundle("limited.xml", xml.as_bytes(), &assets)
            .unwrap();
        let native_bytes = native.to_hermetic_mjb().unwrap();
        let rust_bytes = authored.to_hermetic_mjb().unwrap();
        let imported = Model::from_bytes("limited.mjb", &native_bytes, &assets).unwrap();
        let exported = library.load_mjb(&rust_bytes).unwrap();
        let hull_ids = |bytes: &[u8]| {
            let model = mjb::read(bytes).unwrap();
            assert_eq!(model.meshes[0].vertices.len(), 24);
            let mut ids = model.mesh_frames[0]
                .support
                .as_ref()
                .unwrap()
                .vertex_ids()
                .to_vec();
            ids.sort_unstable();
            assert!(
                model.meshes[0]
                    .faces
                    .iter()
                    .flatten()
                    .all(|&id| ids.contains(&(id as i32)))
            );
            ids
        };
        let expected = hull_ids(&native_bytes);
        assert!(expected.len() <= limit);
        assert_eq!(hull_ids(&rust_bytes), expected, "limit {limit}");
        assert_eq!(
            hull_ids(&exported.to_hermetic_mjb().unwrap()),
            expected,
            "limit {limit}"
        );
        let mut native_data = native.make_data().unwrap();
        let mut exported_data = exported.make_data().unwrap();
        native_data.forward();
        exported_data.forward();
        for model in [&authored, &imported] {
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            assert!(
                (data.sensordata()[0] - native_data.sensordata()[0]).abs() < 2e-6,
                "limit {limit}: distance {} vs {}",
                data.sensordata()[0],
                native_data.sensordata()[0],
            );
            for (actual, expected) in data.qacc().iter().zip(native_data.qacc()) {
                assert!(
                    (actual - expected).abs() < 5e-5,
                    "limit {limit}: {actual} vs {expected}"
                );
            }
        }
        for (actual, expected) in exported_data.qacc().iter().zip(native_data.qacc()) {
            assert!(
                (actual - expected).abs() < 5e-5,
                "native reload, limit {limit}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn authored_and_imported_hull_graphs_survive_mjb_for_mjcf_and_urdf() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = Library::open_installed().unwrap();
    for (sides, half_height) in [(4, 0.069), (7, 0.069), (4, 1e-8)] {
        let mut obj = String::new();
        let mut inline = String::new();
        for z in [-half_height, half_height] {
            for i in 0..sides {
                let angle = f64::from(i) * std::f64::consts::TAU / f64::from(sides);
                let x = 0.138 * angle.cos() + 0.2 * z;
                let y = 0.091 * angle.sin();
                writeln!(obj, "v {x} {y} {z}").unwrap();
                write!(inline, "{x} {y} {z} ").unwrap();
            }
        }
        obj.push_str("v 0 0 0\n");
        inline.push_str("0 0 0");
        for i in 0..sides {
            let a = i + 1;
            let b = (i + 1) % sides + 1;
            writeln!(obj, "f {a} {b} {} {}", b + sides, a + sides).unwrap();
        }
        for i in 2..sides {
            writeln!(obj, "f 1 {} {i}", i + 1).unwrap();
            writeln!(obj, "f {} {} {}", sides + 1, sides + i, sides + i + 1).unwrap();
        }
        let assets = Assets::from([("prism.obj".into(), obj.into_bytes())]);
        let mjcf = format!(
            r#"<mujoco>
                <asset><mesh name="prism" vertex="{inline}"/></asset>
                <worldbody><body><freejoint/><geom type="mesh" mesh="prism"/></body></worldbody>
            </mujoco>"#,
        );
        let urdf = r#"<robot name="prism">
            <link name="world"/>
            <link name="prism"><collision><geometry><mesh filename="prism.obj"/></geometry></collision></link>
            <joint name="pose" type="floating"><parent link="world"/><child link="prism"/></joint>
        </robot>"#;
        for (entry, source) in [
            ("prism.xml", mjcf.as_bytes()),
            ("prism.urdf", urdf.as_bytes()),
        ] {
            let authored = Model::from_bytes(entry, source, &assets).unwrap();
            let native = library.load_bundle(entry, source, &assets).unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            let authored_bytes = authored.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("prism.mjb", &native_bytes, &Assets::new()).unwrap();
            let imported_roundtrip = mjb::read(&imported.to_hermetic_mjb().unwrap()).unwrap();
            let rust_compiled = mjb::read(&authored_bytes).unwrap();
            let mut native_compiled = mjb::read(&native_bytes).unwrap();
            let exported = library.load_mjb(&authored_bytes).unwrap();
            let exported_compiled = mjb::read(&exported.to_hermetic_mjb().unwrap()).unwrap();
            let scene = native_compiled.take_scene();
            let reencoded = mjb::read(&mjb::write(&native_compiled, &scene).unwrap()).unwrap();
            for model in [
                &rust_compiled,
                &native_compiled,
                &exported_compiled,
                &reencoded,
            ] {
                let graph = model.mesh_frames[0].support.as_ref().unwrap();
                let vertices = &model.meshes[0].vertices;
                assert_eq!(graph.graph[..2], [2 * sides, 4 * sides - 4], "{entry}");
                for (i, &seed) in graph.extrema.iter().enumerate() {
                    let direction = Vec3::new(
                        (i / 9) as f64 - 1.,
                        (i / 3 % 3) as f64 - 1.,
                        (i % 3) as f64 - 1.,
                    );
                    let best = direction.dot(&vertices[graph.vertex_ids()[seed as usize] as usize]);
                    assert!(
                        vertices
                            .iter()
                            .all(|vertex| direction.dot(vertex) <= best + 5e-8),
                        "{entry}, seed {i}"
                    );
                }
                for i in 0..39 {
                    let angle = f64::from(i) * std::f64::consts::TAU / 39.;
                    let normal =
                        Vec3::new(angle.cos(), angle.sin(), (2. * angle).cos()).normalize();
                    let deepest = normal.dot(&vertices[graph.deepest(vertices, normal)]);
                    assert!(
                        vertices
                            .iter()
                            .all(|vertex| normal.dot(vertex) >= deepest - 1e-12),
                        "{entry}, direction {normal:?}"
                    );
                }
            }
            let expected = native_compiled.mesh_frames[0].support.as_ref().unwrap();
            let actual = reencoded.mesh_frames[0].support.as_ref().unwrap();
            assert_eq!(actual.graph, expected.graph, "{entry}");
            assert_eq!(actual.extrema, expected.extrema, "{entry}");
            let expected_polygons = &native_compiled.mesh_frames[0].polygons;
            let actual_polygons = &imported_roundtrip.mesh_frames[0].polygons;
            assert_eq!(actual_polygons.len(), expected_polygons.len(), "{entry}");
            for (actual, expected) in actual_polygons.iter().zip(expected_polygons) {
                assert_eq!(actual.vertices, expected.vertices, "{entry}");
                assert_eq!(actual.normal, expected.normal, "{entry}");
            }
            let imported_support = imported_roundtrip.mesh_frames[0].support.as_ref().unwrap();
            assert_eq!(imported_support.graph, expected.graph, "{entry}");
            assert_eq!(imported_support.extrema, expected.extrema, "{entry}");
        }
    }
}

#[test]
fn convex_mesh_merges_hull_triangles_by_authored_normal() {
    let Ok(library) = Library::open_installed() else {
        return;
    };
    let assets = Assets::new();
    // The upper slopes differ by several milliradians and land inside the same
    // angular bucket of MuJoCo's mesh compiler.
    let xml = br#"<mujoco>
        <asset><mesh name="slightly_twisted" vertex="
          -1 -1 -1   1 -1 -1   1 1 -1   -1 1 -1
          -1 -1  1   0 -1 1.303   1 -1 1.603
          -1  1  1   0  1 1.303   1  1 1.603"/></asset>
        <worldbody><geom type="mesh" mesh="slightly_twisted"/></worldbody>
    </mujoco>"#;
    let source = Model::from_bytes("twist.xml", xml, &assets).unwrap();
    let native = library.load_bundle("twist.xml", xml, &assets).unwrap();
    let native = mjb::read(&native.to_hermetic_mjb().unwrap()).unwrap();
    let transferred = mjb::read(&source.to_hermetic_mjb().unwrap()).unwrap();
    let topology = |model: &crate::mjcf::Model| {
        let mut faces = model.mesh_frames[0]
            .polygons
            .iter()
            .map(|polygon| {
                let mut vertices = polygon.vertices.clone();
                vertices.sort_unstable();
                vertices
            })
            .collect::<Vec<_>>();
        faces.sort();
        faces
    };
    assert!(
        topology(&native)
            .iter()
            .any(|face| face == &[4, 5, 6, 7, 8, 9])
    );
    assert_eq!(topology(&transferred), topology(&native));
}
