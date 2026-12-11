//! Extract the signed-distance zero surface on MuJoCo's uniform sample grid.
//! Each lattice edge owns one shared vertex. Two adjacent z planes suffice
//! for both distance samples and the indices of previously visited edges.

use super::{Field, Mesh, Vec3};

impl Field {
    pub(in crate::mjcf) fn mesh(self) -> Mesh {
        let half = self.bounds();
        let density = 300. / half.sum();
        // Keep both endpoints even for a very thin dimension.
        let [nx, ny, nz] = half
            .map(|r| (density * r).floor().clamp(1., 300.) as usize + 1)
            .into();
        let cells = [(nx - 1) as f64, (ny - 1) as f64, (nz - 1) as f64];
        let point =
            |xyz: [f64; 3]| Vec3::from_fn(|i, _| 2. * half[i] * xyz[i] / cells[i] - half[i]);
        let plane = nx * ny;
        let mut samples = vec![0f32; 2 * plane];
        let mut edges = vec![[u32::MAX; 3]; 2 * plane];
        let mut mesh = Mesh {
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        for z in 0..nz {
            let top = (z % 2) * plane;
            for y in 0..ny {
                for x in 0..nx {
                    let index = top + y * nx + x;
                    samples[index] = self.distance(point([x as f64, y as f64, z as f64])) as f32;
                    edges[index] = [u32::MAX; 3];
                }
            }
            if z == 0 {
                continue;
            }
            for y in 0..ny - 1 {
                for x in 0..nx - 1 {
                    let low = plane - top + y * nx + x;
                    let high = top + y * nx + x;
                    // Corner numbers encode x, y, z in bits 0, 1, 2.
                    let corners = [
                        low,
                        low + 1,
                        low + nx,
                        low + nx + 1,
                        high,
                        high + 1,
                        high + nx,
                        high + nx + 1,
                    ];
                    let mut mask = 0;
                    for (bit, &index) in corners.iter().enumerate() {
                        if samples[index] < 0. {
                            mask |= 1 << bit;
                        }
                    }
                    let mut pattern = TRIANGLES[mask];
                    if pattern == 0 {
                        continue;
                    }
                    let mut indices = [u32::MAX; 12];
                    for (edge, &start) in STARTS.iter().enumerate() {
                        let axis = edge / 4;
                        let end = start | (1 << axis);
                        let a = samples[corners[start]];
                        let b = samples[corners[end]];
                        if (a < 0.) == (b < 0.) {
                            continue;
                        }
                        let id = &mut edges[corners[start]][axis];
                        if *id == u32::MAX {
                            let mut xyz = [
                                (x + (start & 1)) as f32,
                                (y + ((start >> 1) & 1)) as f32,
                                (z - 1 + (start >> 2)) as f32,
                            ];
                            xyz[axis] += a / (a - b);
                            *id = mesh.vertices.len() as u32;
                            mesh.vertices
                                .push(point(xyz.map(f64::from)).cast::<f32>().cast());
                        }
                        indices[edge] = *id;
                    }
                    // The first nibble is the face count, then three edge IDs per face.
                    for _ in 0..(pattern & 15) {
                        mesh.faces.push(std::array::from_fn(|_| {
                            pattern >>= 4;
                            indices[(pattern & 15) as usize]
                        }));
                    }
                }
            }
        }
        mesh
    }
}

const STARTS: [usize; 12] = [0, 2, 4, 6, 0, 1, 4, 5, 0, 1, 2, 3];

// Public-domain triangle configurations from aparis69/MarchingCubeCpp, MC.h,
// revision f03a1b3ec29b1d7d865691ca8aea4f1eb2c2873d, as pinned by MuJoCo 4.0.1.
#[rustfmt::skip]
const TRIANGLES: [u64; 256] = [
    0x0000000000000000, 0x0000000000008401, 0x0000000000009051, 0x0000000009845942,
    0x0000000000004a11, 0x0000000008a10812, 0x0000000000594a12, 0x0000008a99a5a153,
    0x00000000000051b1, 0x0000000004081b52, 0x000000000b901b02, 0x00000098bb818413,
    0x00000000054ab5a2, 0x000000ab88b0b503, 0x000000b9aa949043, 0x000000000b98ab82,
    0x0000000000006821, 0x0000000006402602, 0x0000000008260592, 0x0000004566525923,
    0x000000000682a142, 0x00000002112a26a3, 0x0000004a12685903, 0x000592152126a164,
    0x000000000b516822, 0x00000051b0264063, 0x00000082601b90b3, 0x000b919619261644,
    0x000000682ab54a53, 0x000250ab5a526a24, 0x00090494ab9a6824, 0x000000ab9a926a23,
    0x0000000000007291, 0x0000000002978402, 0x0000000005720522, 0x0000005744787283,
    0x0000000009724a12, 0x0000002978a10813, 0x00000014a5720523, 0x00018a5711787284,
    0x00000000097251b2, 0x0000009721b58403, 0x0000000122171b73, 0x000b717211242844,
    0x00000097254ab5a3, 0x000b50b08ab82974, 0x0002070a704a7ab4, 0x0000008ab8b72873,
    0x0000000007689782, 0x0000006477494093, 0x0000007655606803, 0x0000000005747642,
    0x0000004a18976873, 0x000109619a166974, 0x00068060576514a4, 0x00000057656a15a3,
    0x000000b517689783, 0x000409497647b514, 0x000b0176bb606804, 0x000000764741b713,
    0x000976896b54ab44, 0x0970b506a0ab0765, 0x04a0680b70760ab5, 0x000000000ab6b762,
    0x000000000000a631, 0x00000000084063a2, 0x000000000590a632, 0x000000a634598493,
    0x0000000004631432, 0x0000001033060863, 0x0000000594631433, 0x0003158356388594,
    0x0000000001b5a632, 0x000000a63084b513, 0x0000003a6b901b03, 0x00084181b98b3a64,
    0x00000046556b63b3, 0x000b503b03086384, 0x000604b90b063b64, 0x000000b98b863b63,
    0x000000000a823a22, 0x0000002300343a43, 0x00000090523a82a3, 0x000392459493a434,
    0x0000003122181483, 0x0000000002303102, 0x0001481823129054, 0x0000002312159253,
    0x0000001b5a823a23, 0x0003a434023051b4, 0x000901b91823a834, 0x41b43a4924234b95,
    0x00023b42b8244b54, 0x00000002303b50b3, 0x48249043b4b94235, 0x000000000b939232,
    0x00000000063a2972, 0x0000008403a69723, 0x00000063a2057253, 0x000728784574a634,
    0x0000007293146343, 0x0000860631037294, 0x0007205706314614, 0x8638728158578315,
    0x000000b51297a633, 0x000b512973a68404, 0x0001b717201263a4, 0x28424172171ba635,
    0x00063b6b54659724, 0x3b53506306089725, 0xb72b63b04b46b205, 0x000728b783b83864,
    0x00000089aa939733, 0x00097309303a40a4, 0x0005707a073a0a84, 0x000000457473a433,
    0x0001738978714814, 0x0000003103097393, 0x8058148738318575, 0x0000000005717312,
    0x00097393a89a1b54, 0x09707340343ab515, 0x73a71b7807017a85, 0x0001b7417a47a734,
    0x3b53973483893545, 0x000b503b07307094, 0x000000000b734802, 0x0000000000003b71,
    0x000000000000b371, 0x0000000007b38402, 0x0000000007b39052, 0x0000007b39845943,
    0x000000000a1437b2, 0x000000b37108a183, 0x00000059037b4a13, 0x000a15a598a97b34,
    0x0000000007513712, 0x0000004081375173, 0x0000001300393793, 0x0007139877818414,
    0x0000005477434a33, 0x000750a7037aa084, 0x00079390330a04a4, 0x00000098a9a37933,
    0x00000000037b6822, 0x00000037b6402603, 0x0000007b30596823, 0x00059252645637b4,
    0x00000068214a7b33, 0x00026a2a1021b374, 0x0007b30592684a14, 0x159192a12a267b35,
    0x0000002687513713, 0x0005137534026424, 0x0003793901308264, 0x9269379419139645,
    0x0004a34375472684, 0xa37a26a50a02a755, 0x04a0a39039376825, 0x000379a396a96924,
    0x0000000009b32932, 0x0000000849b32933, 0x00000020330b05b3, 0x00032b24b284b454,
    0x000000a14329b393, 0x000b329b2a108a04, 0x00005b0b3203a144, 0x5b35a152858a5325,
    0x0000003211252953, 0x0002952513214084, 0x0000000003201302, 0x0000001321284183,
    0x0009325499434a34, 0x5085295a353258a5, 0x000000320304a343, 0x0000000008a2a322,
    0x0000009b88b6b363, 0x0000649b00b6b364, 0x0005b0b300383684, 0x00000064565b36b3,
    0x000b36b689b84a14, 0x6a16b360969b6105, 0x368380b30b054a15, 0x000b365b615616a4,
    0x0001353853685894, 0x9519409369649135, 0x0000000130368063, 0x0000000006434132,
    0x36834a3953543895, 0x0000000009506a32, 0x0004a30438038364, 0x0000000000006a31,
    0x000000000ba67b62, 0x00000084067ba6b3, 0x000000590ba67b63, 0x0007ba67a5984584,
    0x0000006744717b13, 0x0000b167b6b08604, 0x0007b17146740594, 0x15917b1861671985,
    0x00000075665a51a3, 0x00051a5a67568404, 0x0000191691a69674, 0x1a61841791981675,
    0x0000000007546742, 0x0000006756508603, 0x0000004674790493, 0x0000000006787982,
    0x000000a8bb878273, 0x000027a0740aa7b4, 0x00082787ba8b5904, 0x27b2592a42452ba5,
    0x0007b12712148244, 0x000000102127b173, 0x27b2b18218145905, 0x0007b12719219154,
    0x00081a7517182784, 0xa40a51a27a75a025, 0x79078271a7a87015, 0x000000000792a412,
    0x0000007547482783, 0x0000000007525022, 0x0009047942742484, 0x0000000000002791,
    0x000000ba99a2a623, 0x000a62a29ba90844, 0x000520ba55a2a624, 0x2842a625b2ba2455,
    0x0009b16912966144, 0x6296086b161069b5, 0xb14b05b62b20b465, 0x0000000005b18622,
    0x0009525122161a64, 0x1a61625125298405, 0x00000020121a62a3, 0x00084128162161a4,
    0x0000005465629523, 0x0002956258658504, 0x0000000004606202, 0x0000000000008621,
    0x0000000009b8ba82, 0x0000009ba9a40943, 0x000000ba8b805b03, 0x00000000045a5ba2,
    0x00000089b8b14813, 0x0000000009b0b102, 0x00005b80b48b4b14, 0x00000000000015b1,
    0x000000a89a951a53, 0x00051a95a09a0a44, 0x000000000a818012, 0x000000000000a411,
    0x0000000008949542, 0x0000000000000951, 0x0000000000004801, 0x0000000000000000,
];

#[test]
fn plugin_surface_samples_match_mujoco_401() {
    use crate::controllers::PluginDefinition;
    for (name, vertices, faces) in [
        ("torus", 49896, 99792),
        ("nut", 23258, 46516),
        ("bolt", 25764, 51524),
        ("gear", 22004, 44008),
        ("bowl", 63634, 127264),
    ] {
        let kind = format!("mujoco.sdf.{name}");
        let field = Field::parse(&PluginDefinition {
            kind: kind.clone(),
            config: Default::default(),
        })
        .unwrap();
        let mesh = field.mesh();
        assert_eq!(
            (mesh.vertices.len(), mesh.faces.len()),
            (vertices, faces),
            "{name}"
        );
        assert_eq!(mesh.faces[0], [1, 0, 2]);
        assert!(
            mesh.faces
                .iter()
                .flatten()
                .all(|&i| (i as usize) < vertices)
        );
        #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let xml = format!(
                r#"<mujoco>
              <extension><plugin plugin="{kind}"><instance name="f"/></plugin></extension>
              <asset><mesh name="f"><plugin instance="f"/></mesh></asset>
              <worldbody><geom type="sdf" mesh="f"><plugin instance="f"/></geom></worldbody>
            </mujoco>"#
            );
            let native =
                crate::backends::native::Model::from_xml(&xml, &crate::Assets::new()).unwrap();
            let expected = &native.meshes()[0];
            assert_eq!(mesh.vertices.len(), expected.vertices.len(), "{name}");
            for (id, (a, b)) in mesh.vertices.iter().zip(&expected.vertices).enumerate() {
                assert!((a - b).norm() < 1e-5, "{name} vertex {id}: {a:?} vs {b:?}");
            }
            for (id, (a, b)) in mesh.faces.iter().zip(&expected.faces).enumerate() {
                assert_eq!(a, b, "{name} face {id}");
            }
        }
    }
}
