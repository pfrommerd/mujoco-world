use mujoco_core::{Pose, Skin};
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
pub(crate) trait Deform {
    fn deform(&self, poses: &[Pose], vertices: &mut Vec<SkinVertex>) -> Result<(), String>;
}
/// One world-space vertex of a deformed skin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkinVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

impl Deform for Skin {
    /// Update the skin from the current body poses, reusing the output buffer.
    fn deform(&self, poses: &[Pose], vertices: &mut Vec<SkinVertex>) -> Result<(), String> {
        vertices.clear();
        vertices.resize(self.vertices.len(), SkinVertex::default());
        for bone in &self.bones {
            let body = poses
                .get(bone.body)
                .ok_or("Skin references a missing body pose")?;
            let [w, x, y, z] = bone.bind_quaternion.map(f64::from);
            let bind = UnitQuaternion::new_unchecked(Quaternion::new(w, x, y, z));
            let rotation = (body.rotation * bind.conjugate()).to_rotation_matrix();
            let translation = body.translation.vector
                - rotation * Vector3::from(bone.bind_position.map(f64::from));
            for &(id, weight) in &bone.weights {
                let rest = self
                    .vertices
                    .get(id)
                    .ok_or("Invalid skin bone vertex index")?;
                let point = rotation * Vector3::from(rest.map(f64::from)) + translation;
                for (current, transformed) in vertices[id].position.iter_mut().zip(point.iter()) {
                    *current += weight * *transformed as f32;
                }
            }
        }
        for &[a, b, c] in &self.triangles {
            let point = |id| {
                vertices
                    .get(id)
                    .map(|vertex: &SkinVertex| Vector3::from(vertex.position))
                    .ok_or("Invalid skin triangle index")
            };
            let origin = point(a)?;
            let normal = (point(b)? - origin)
                .cast::<f64>()
                .cross(&(point(c)? - origin).cast::<f64>());
            for id in [a, b, c] {
                for (sum, term) in vertices[id].normal.iter_mut().zip(normal.iter()) {
                    *sum = (f64::from(*sum) + *term) as f32;
                }
            }
        }
        for vertex in vertices {
            let normal = Vector3::from(vertex.normal);
            let normal = normal / normal.norm().max(1e-15);
            vertex.normal = normal.into();
            vertex.position = (Vector3::from(vertex.position) + self.inflate * normal).into();
        }
        Ok(())
    }
}

#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
mod tests {
    use super::*;
    use mujoco_core::{
        Assets, Model,
        backends::native,
        ffi::{mjData, mjModel},
    };
    use std::{
        ffi::{c_int, c_void},
        ptr::null_mut,
    };
    fn reference_skin_vertices(
        library: &libloading::Library,
        model: &native::Model,
        data: &native::Data,
    ) -> Vec<SkinVertex> {
        // Only the prefixes of mjvScene and mjvOption through the skin fields
        // are used by mjv_updateActiveSkin in the checked 4.0.1 ABI.
        #[repr(C)]
        struct SkinScene {
            maxgeom: c_int,
            ngeom: c_int,
            geoms: *mut c_void,
            geomorder: *mut c_int,
            nflex: c_int,
            flex_arrays: [*mut c_void; 12],
            flex_flags: [u8; 4],
            nskin: c_int,
            skin_indices: [*mut c_int; 3],
            positions: *mut f32,
            normals: *mut f32,
        }
        #[repr(C)]
        struct SkinOptions {
            label: c_int,
            frame: c_int,
            groups_before_skin: [[u8; 6]; 6],
            skingroup: [u8; 6],
        }
        type Update =
            unsafe extern "C" fn(*const mjModel, *const mjData, *mut SkinScene, *const SkinOptions);
        let m = model.ffi();
        let mut positions = vec![[0_f32; 3]; m.nskinvert as usize];
        let mut normals = positions.clone();
        let mut scene = SkinScene {
            maxgeom: 0,
            ngeom: 0,
            geoms: null_mut(),
            geomorder: null_mut(),
            nflex: 0,
            flex_arrays: [null_mut(); 12],
            flex_flags: [0; 4],
            nskin: m.nskin as c_int,
            skin_indices: [null_mut(); 3],
            positions: positions.as_mut_ptr().cast(),
            normals: normals.as_mut_ptr().cast(),
        };
        let options = SkinOptions {
            label: 0,
            frame: 0,
            groups_before_skin: [[0; 6]; 6],
            skingroup: [1; 6],
        };
        unsafe {
            let update = library.get::<Update>(b"mjv_updateActiveSkin").unwrap();
            update(m, data.ffi(), &mut scene, &options);
        }
        positions
            .into_iter()
            .zip(normals)
            .map(|(position, normal)| SkinVertex { position, normal })
            .collect()
    }

    const INLINE: &str = r#"<skin name="inline" group="2" inflate=".003" material="fabric"
                              vertex="0 0 0 .2 0 0 0 .25 0 .2 .25 .08"
                              texcoord="0 0 1 0 0 1 1 1" face="0 1 2 1 3 2">
              <bone body="carrier" bindpos=".03 .01 .04" bindquat="1 0 0 .15" vertid="0 1 2" vertweight="2 3 4"/>
              <bone body="leaf" bindpos=".11 .07 .02" bindquat="1 .08 0 0" vertid="1 2 3" vertweight="1 2 3"/>
            </skin>"#;

    fn binary_skin() -> Vec<u8> {
        let mut bytes = Vec::new();
        for size in [4_i32, 4, 2, 2] {
            bytes.extend(size.to_le_bytes());
        }
        for value in [0., 0., 0., 0.2_f32, 0., 0., 0., 0.25, 0., 0.2, 0.25, 0.08] {
            bytes.extend(value.to_le_bytes());
        }
        for value in [0., 0., 1., 0., 0., 1., 1., 1_f32] {
            bytes.extend(value.to_le_bytes());
        }
        for index in [0_i32, 1, 2, 1, 3, 2] {
            bytes.extend(index.to_le_bytes());
        }
        for (body, bind, ids, weights) in [
            (
                "carrier",
                [0.03, 0.01, 0.04, 1., 0., 0., 0.15_f32],
                [0_i32, 1, 2],
                [2., 3., 4_f32],
            ),
            (
                "leaf",
                [0.11, 0.07, 0.02, 1., 0.08, 0., 0.],
                [1, 2, 3],
                [1., 2., 3.],
            ),
        ] {
            let mut name = [0; 40];
            name[..body.len()].copy_from_slice(body.as_bytes());
            bytes.extend(name);
            for value in bind {
                bytes.extend(value.to_le_bytes());
            }
            bytes.extend(3_i32.to_le_bytes());
            for id in ids {
                bytes.extend(id.to_le_bytes());
            }
            for weight in weights {
                bytes.extend(weight.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn skinned_surfaces_match_native_after_hermetic_mjb_transfer() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library =
            unsafe { libloading::Library::new(std::env::var_os("MUJOCO_CORE_LIBRARY").unwrap()) }
                .unwrap();
        for (scaled, attached) in [(false, false), (true, false), (false, true)] {
            let frame = if scaled { "scale=\"1.4\"" } else { "" };
            let module = format!(
                r#"<mujoco model="module">
              <compiler fusestatic="true"/>
              <asset>
                <material name="fabric" rgba=".2 .4 .7 .8"/>
                {INLINE}
                <skin file="parts/cloth.skn" inflate=".006"/>
              </asset>
              <deformable>{}</deformable>
              <worldbody><frame {frame}>
                <body name="carrier" pos=".08 -.11 .3" euler="7 14 -9">
                  <geom size=".04"/>
                  <body name="leaf" pos=".14 .03 .02" euler="-10 4 17">
                    <joint name="hinge" axis="0 1 0"/>
                    <geom size=".06"/>
                  </body>
                </body>
              </frame></worldbody>
            </mujoco>"#,
                INLINE
                    .replace("name=\"inline\"", "name=\"deformable\"")
                    .replace("material=\"fabric\"", "")
            );
            let entry = "robot/model.xml";
            let mut assets = Assets::from([("robot/parts/cloth.skn".into(), binary_skin())]);
            let xml = if attached {
                assets.insert("robot/module.xml".into(), module.into_bytes());
                r#"<mujoco><asset><model file="module.xml"/></asset>
                    <worldbody><attach model="module" body="carrier" prefix="copy/"/></worldbody>
                </mujoco>"#
                    .to_owned()
            } else {
                module
            };
            let native = native::Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
            let rust = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
            let bytes = rust.to_hermetic_mjb().unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            drop(assets);
            let native_export =
                native::Model::from_bytes("export.mjb", &bytes, &Assets::new()).unwrap();
            let restored = Model::from_bytes("rust.mjb", &bytes, &Assets::new()).unwrap();
            let imported = Model::from_bytes("native.mjb", &native_bytes, &Assets::new()).unwrap();

            assert_eq!(native.skins().len(), 3);
            for skins in [
                rust.skins(),
                restored.skins(),
                imported.skins(),
                native_export.skins(),
            ] {
                assert_eq!(
                    skins,
                    native.skins(),
                    "scaled={scaled}, attached={attached}"
                );
            }
            let mut reference = native.make_data().unwrap();
            let mut exported_data = native_export.make_data().unwrap();
            let mut data = rust.make_data().unwrap();
            let mut restored_data = restored.make_data().unwrap();
            let mut imported_data = imported.make_data().unwrap();
            for angle in [0., 0.57, -0.83] {
                for data in [&mut reference, &mut exported_data] {
                    data.qpos_mut()[0] = angle;
                    data.kinematics();
                }
                let expected = reference_skin_vertices(&library, &native, &reference);
                for (data, model) in [
                    (&mut data, &rust),
                    (&mut restored_data, &restored),
                    (&mut imported_data, &imported),
                ] {
                    data.qpos_mut()[0] = angle;
                    data.kinematics();
                    let mut actual = Vec::new();
                    let mut buffer = Vec::new();
                    for skin in model.skins() {
                        skin.deform(data.body_poses(), &mut buffer).unwrap();
                        actual.extend_from_slice(&buffer);
                    }
                    compare(&actual, &expected);
                }
                compare(
                    &reference_skin_vertices(&library, &native_export, &exported_data),
                    &expected,
                );
            }
        }
    }

    fn compare(actual: &[SkinVertex], expected: &[SkinVertex]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            for (a, b) in actual
                .position
                .into_iter()
                .chain(actual.normal)
                .zip(expected.position.into_iter().chain(expected.normal))
            {
                assert!((a - b).abs() < 2e-6, "{actual:?} vs {expected:?}");
            }
        }
    }
}
