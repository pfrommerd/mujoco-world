use nalgebra::Matrix3;

use super::{Contact, Pose, Vec3};
use crate::mjcf::MeshFrame;

pub(crate) fn plane_mesh(
    plane: &Pose,
    mesh: &Pose,
    vertices: &[Vec3],
    frame: &MeshFrame,
    margin: f64,
    mut emit: impl FnMut(Contact),
) {
    // Model mesh coordinates are already rounded through MuJoCo's f32 storage.
    let normal = contact_rotation(plane).column(2).into_owned();
    let origin = plane.translation.vector;
    let center = mesh.translation.vector;
    let rotation = contact_rotation(mesh);
    let local_normal = Vec3::new(
        rotation[(0, 0)] * normal.x + rotation[(1, 0)] * normal.y + rotation[(2, 0)] * normal.z,
        rotation[(0, 1)] * normal.x + rotation[(1, 1)] * normal.y + rotation[(2, 1)] * normal.z,
        rotation[(0, 2)] * normal.x + rotation[(1, 2)] * normal.y + rotation[(2, 2)] * normal.z,
    );
    let Some(first) = vertices.first() else {
        return;
    };
    let deepest = if let Some(support) = frame.support_graph(vertices.len()) {
        support.deepest(vertices, local_normal)
    } else {
        let mut deepest = 0;
        let mut depth =
            local_normal.x * first.x + local_normal.y * first.y + local_normal.z * first.z;
        for (id, vertex) in vertices.iter().enumerate().skip(1) {
            let projection =
                local_normal.x * vertex.x + local_normal.y * vertex.y + local_normal.z * vertex.z;
            if projection < depth {
                depth = projection;
                deepest = id;
            }
        }
        deepest
    };
    let mut add = |id: usize, supporting: bool| {
        let offset = rotation * vertices[id];
        let point = center + offset;
        let distance = normal.dot(&(point - origin));
        let included = distance <= margin && (!supporting || normal.dot(&offset) <= 0.);
        if included {
            emit(Contact {
                point: point - 0.5 * distance * normal,
                normal,
                distance,
            });
        }
        included
    };
    if !add(deepest, false) {
        return;
    }
    let mut best_dot = 1.;
    let mut face = None;
    for polygon in &frame.polygons {
        let alignment = polygon.normal.x * local_normal.x
            + polygon.normal.y * local_normal.y
            + polygon.normal.z * local_normal.z;
        if alignment < best_dot
            && let Some(anchor) = polygon.vertices.iter().position(|&id| id == deepest)
        {
            best_dot = alignment;
            face = Some((&polygon.vertices, anchor));
        }
    }
    if let Some((vertices_on_face, anchor)) = face {
        let (corners, count) = supporting_corners(vertices, vertices_on_face, anchor);
        for &corner in &corners[1..count] {
            add(vertices_on_face[corner], true);
        }
    }
}

fn contact_rotation(pose: &Pose) -> Matrix3<f64> {
    let q = pose.rotation.quaternion();
    let (w, x, y, z) = (q.w, q.i, q.j, q.k);
    let (ww, xx, yy, zz) = (w * w, x * x, y * y, z * z);
    // Use MuJoCo's diagonal differences so symmetric compiled mesh frames
    // preserve their supporting-vertex ties.
    Matrix3::new(
        (ww - yy) + (xx - zz),
        2. * (x * y - w * z),
        2. * (x * z + w * y),
        2. * (x * y + w * z),
        (ww + yy) - (xx + zz),
        2. * (y * z - w * x),
        2. * (x * z - w * y),
        2. * (y * z + w * x),
        (ww - yy) - (xx - zz),
    )
}

fn supporting_corners(vertices: &[Vec3], face: &[usize], anchor: usize) -> ([usize; 4], usize) {
    let n = face.len();
    let mut corners = std::array::from_fn(|i| (anchor + i) % n);
    if n <= 4 {
        return (corners, n);
    }
    let area = |[a, b, c, d]: [usize; 4]| {
        let diagonal = vertices[face[a]] - vertices[face[c]];
        let other = vertices[face[b]] - vertices[face[d]];
        diagonal.cross(&other).norm()
    };
    let mut best_area = area(corners);
    let mut advance = |corners: &mut [usize; 4], corner| {
        let mut candidate = *corners;
        candidate[corner] = (candidate[corner] + 1) % n;
        let next_area = area(candidate);
        if next_area > best_area {
            best_area = next_area;
            *corners = candidate;
            true
        } else {
            false
        }
    };
    // Keep the deepest contact fixed while increasing the quadrilateral area.
    while advance(&mut corners, 3) {
        while advance(&mut corners, 2) {}
        while advance(&mut corners, 1) {}
    }
    (corners, 4)
}

#[cfg(all(test, feature = "native-bindings"))]
mod tests {
    use crate::{Assets, Model, native::Library};

    #[test]
    fn plane_mesh_manifold_matches_native_and_bidirectional_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let rectangle = [[-0.14, -0.09], [0.14, -0.09], [0.14, 0.09], [-0.14, 0.09]];
        let hexagon = [
            [-0.13, -0.054],
            [-0.047, -0.12],
            [0.063, -0.103],
            [0.14, -0.012],
            [0.071, 0.087],
            [-0.077, 0.098],
        ];
        for (section, pitch, height, count) in [
            (rectangle.as_slice(), 0., 0.045, 4),
            (rectangle.as_slice(), 0.11, 0.052, 2),
            (rectangle.as_slice(), 0., 0.073, 0),
            (hexagon.as_slice(), 0.025, 0.044, 4),
            (hexagon.as_slice(), 0., 0.045, 4),
        ] {
            let mut vertices = String::new();
            for z in [-0.05, 0.05] {
                for [x, y] in section {
                    use std::fmt::Write;
                    write!(vertices, "{x} {y} {z} ").unwrap();
                }
            }
            let xml = format!(
                r#"<mujoco>
                    <compiler angle="radian"/>
                    <option timestep=".001" gravity=".1 -.2 -3" tolerance="1e-13"/>
                    <asset><mesh name="prism" vertex="{vertices}"/></asset>
                    <worldbody>
                        <geom name="ground" type="plane" size="1 1 .02" friction=".7 .02 .005"/>
                        <body pos=".13 -.18 {height}" euler="0 {pitch} 0">
                            <freejoint/>
                            <geom name="prism" type="mesh" mesh="prism" mass="1.4"/>
                        </body>
                    </worldbody>
                    <sensor>
                        <contact geom1="ground" geom2="prism" num="4" data="found dist pos normal"/>
                        <contact geom1="prism" geom2="ground" num="4" data="found force pos"/>
                    </sensor>
                </mujoco>"#
            );
            let upstream = library
                .load_bundle("prism.xml", xml.as_bytes(), &assets)
                .unwrap();
            let source = Model::from_xml(&xml, &assets).unwrap();
            let native_bytes = upstream.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("prism.mjb", &native_bytes, &assets).unwrap();
            let exported = library
                .load_mjb(&source.to_hermetic_mjb().unwrap())
                .unwrap();
            let mut decoded = crate::mjb::read(&native_bytes).unwrap();
            let scene = decoded.take_scene();
            let reencoded = library
                .load_mjb(&crate::mjb::write(&decoded, &scene).unwrap())
                .unwrap();
            let mut native = [
                upstream.make_data().unwrap(),
                exported.make_data().unwrap(),
                reencoded.make_data().unwrap(),
            ];
            let mut rust = [source.make_data().unwrap(), imported.make_data().unwrap()];
            let velocity = [0.04, -0.03, -0.03, 0.07, -0.05, 0.06];
            for data in &mut native {
                data.qvel_mut().copy_from_slice(&velocity);
            }
            for data in &mut rust {
                data.qvel_mut().copy_from_slice(&velocity);
            }
            let case = format!("{} sides, pitch {pitch}, height {height}", section.len());
            for step in 0..5 {
                native.iter_mut().for_each(|data| data.step());
                rust.iter_mut().for_each(|data| data.step().unwrap());
                if step == 0 {
                    assert_eq!(native[0].sensordata()[0], f64::from(count), "{case}");
                    assert_eq!(native[1].sensordata()[0], f64::from(count), "{case}");
                }
                // On a flat face with tied support vertices, compare each compiled
                // model on both engines. Native hull seed order can differ from the
                // exhaustive vertex order used by the Rust compiler.
                let authored_reference = if pitch == 0. && section.len() > 4 {
                    &native[1]
                } else {
                    &native[0]
                };
                for (actual, expected, kind) in [
                    (
                        rust[0].sensordata(),
                        authored_reference.sensordata(),
                        "Rust MJCF sensors",
                    ),
                    (
                        rust[1].sensordata(),
                        native[0].sensordata(),
                        "Rust MJB sensors",
                    ),
                    (
                        native[1].sensordata(),
                        authored_reference.sensordata(),
                        "native MJB sensors",
                    ),
                    (
                        native[2].sensordata(),
                        native[0].sensordata(),
                        "native sensors after Rust MJB re-encoding",
                    ),
                    (
                        rust[0].qacc(),
                        authored_reference.qacc(),
                        "Rust MJCF acceleration",
                    ),
                    (rust[1].qacc(), native[0].qacc(), "Rust MJB acceleration"),
                    (
                        native[1].qacc(),
                        authored_reference.qacc(),
                        "native MJB acceleration",
                    ),
                ] {
                    assert_eq!(actual.len(), expected.len());
                    for (channel, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (actual - expected).abs() < 5e-6,
                            "{case}, {kind}, step {step}, channel {channel}: {actual} vs {expected}",
                        );
                    }
                }
            }
        }
    }
}
