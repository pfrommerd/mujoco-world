use std::{
    collections::BTreeMap,
    f64::consts::{FRAC_PI_2, PI, TAU},
};

use super::{Mesh, MeshAttributes, Vec3};
use crate::mjcf::flex::component::{BoxShape, grid};

pub(in crate::mjcf) fn create(
    kind: &str,
    params: &[f64],
) -> Result<(Mesh, MeshAttributes, bool), String> {
    let mesh = match (kind, params) {
        ("plate", [width, height]) | ("wedge", [width, height, _, _, _]) => {
            let (mesh, attributes) = surface(kind, [*width, *height], params)?;
            return Ok((mesh, attributes, kind == "plate"));
        }
        ("sphere", [level]) if (0. ..=4.).contains(&level.trunc()) => sphere(*level as usize),
        ("hemisphere", [level]) if (0. ..=10.).contains(&level.trunc()) => {
            hemisphere(*level as u32 + 1)
        }
        ("supersphere", [res, azimuth, elevation]) if *azimuth >= 0. && *elevation >= 0. => {
            supersphere(ring_resolution(*res)?, *azimuth, *elevation)?
        }
        ("supertorus", [res, radius, section, sweep])
            if *radius > 0. && *radius <= 1. && *section > 0. && *sweep > 0. =>
        {
            supertorus(ring_resolution(*res)?, *radius, *section, *sweep)?
        }
        ("cone", [edges, radius])
            if (0. ..=1.).contains(radius)
                && (3. ..=f64::from(i32::MAX / 6)).contains(&edges.trunc()) =>
        {
            cone(*edges as u32, *radius)?
        }
        ("grid" | "box" | "cylinder" | "ellipsoid" | "square" | "disc", _) => {
            let lattice = lattice(kind, params)?;
            let shell = lattice.dimension == 2;
            return Ok((lattice.into_mesh(), MeshAttributes::default(), shell));
        }
        (
            "plate" | "wedge" | "sphere" | "hemisphere" | "supersphere" | "supertorus" | "cone",
            _,
        ) => {
            return Err(format!("Invalid parameters for {kind} mesh"));
        }
        _ => return Err(format!("Unsupported built-in mesh {kind:?}")),
    };
    Ok((mesh, MeshAttributes::default(), false))
}

pub(in crate::mjcf) struct Lattice {
    pub dimension: usize,
    pub points: Vec<Vec3>,
    pub cells: Vec<usize>,
}

impl Lattice {
    pub(in crate::mjcf) fn into_mesh(self) -> Mesh {
        let faces = if self.dimension == 2 {
            self.cells
                .chunks_exact(3)
                .map(|face| [face[0] as u32, face[1] as u32, face[2] as u32])
                .collect()
        } else {
            // Native derives the rigid mesh's render and collision faces from the convex hull.
            Vec::new()
        };
        Mesh {
            vertices: self.points.into_iter().map(f32_vertex).collect(),
            faces,
        }
    }
}
pub(in crate::mjcf) fn lattice(kind: &str, params: &[f64]) -> Result<Lattice, String> {
    let [x, y, z, dx, dy, dz, extras @ ..] = params else {
        return Err(format!("Invalid parameters for {kind} mesh"));
    };
    let sheet = matches!(kind, "square" | "disc");
    let dimension = match extras {
        [] => {
            if sheet {
                2
            } else {
                3
            }
        }
        [value] if !sheet && matches!(value.trunc(), 2. | 3.) => *value as usize,
        _ => return Err(format!("Invalid dimension for {kind} mesh")),
    };
    let count = [*x, *y, *z].map(|value| value as usize);
    let spacing = [*dx, *dy, *dz];
    let (points, cells) = if let Some(shape) = BoxShape::parse(kind) {
        let (points, cells, _) = shape.geometry(dimension, count, spacing, false)?;
        (points, cells)
    } else {
        if count[..dimension].iter().any(|&value| value < 2)
            || count[dimension..].iter().any(|&value| value != 1)
        {
            return Err("Invalid built-in mesh grid count".into());
        }
        grid(kind, dimension, count, spacing)?
    };
    Ok(Lattice {
        dimension,
        points,
        cells,
    })
}

fn surface(
    kind: &str,
    dimensions: [f64; 2],
    params: &[f64],
) -> Result<(Mesh, MeshAttributes), String> {
    let [width, height] = dimensions.map(|value| value as usize);
    let count = width
        .checked_mul(height)
        .filter(|&count| count <= i32::MAX as usize / 9 && width > 0 && height > 0)
        .ok_or_else(|| format!("Invalid resolution for {kind} mesh"))?;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    vertices
        .try_reserve_exact(count)
        .map_err(|e| e.to_string())?;
    normals
        .try_reserve_exact(3 * count)
        .map_err(|e| e.to_string())?;
    let mut faces = Vec::new();
    if kind == "plate" {
        faces
            .try_reserve_exact(2 * (width - 1) * (height - 1))
            .map_err(|e| e.to_string())?;
        for i in 0..width {
            for j in 0..height {
                let x = -1. + 2. * (i as f64 + 0.5) / width as f64;
                let y = -1. + 2. * (j as f64 + 0.5) / height as f64;
                vertices.push(Vec3::new(x, y, -1.).cast::<f32>().cast());
                normals.extend([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
                if i > 0 && j > 0 {
                    let top_right = (i * height + j) as u32;
                    let bottom_right = top_right - 1;
                    let top_left = top_right - height as u32;
                    faces.extend([
                        [top_left - 1, bottom_right, top_left],
                        [top_right, top_left, bottom_right],
                    ]);
                }
            }
        }
    } else {
        let (azimuth, elevation, gamma) = (params[2], params[3], params[4]);
        if !(azimuth > 0. && azimuth <= 180. && elevation > 0. && elevation <= 90.)
            || !(0. ..=1.).contains(&gamma)
        {
            return Err("Invalid field of view or foveal deformation for wedge mesh".into());
        }
        let angle = |bin, count, fov: f64| {
            let edge = |bin: usize| {
                let x = -1. + 2. * bin as f64 / count as f64;
                (gamma * x.powi(5) + (1. - gamma) * x) * fov.to_radians()
            };
            0.5 * (edge(bin) + edge(bin + 1))
        };
        for i in 0..width {
            let (sin_a, cos_a) = angle(i, width, azimuth).sin_cos();
            for j in 0..height {
                let (sin_e, cos_e) = angle(j, height, elevation).sin_cos();
                let vertex = Vec3::new(cos_e * sin_a, sin_e, -cos_e * cos_a);
                let tangent_a = Vec3::new(cos_a, 0., sin_a);
                let tangent_e = Vec3::new(-sin_e * sin_a, cos_e, sin_e * cos_a);
                vertices.push(vertex.cast::<f32>().cast());
                normals.extend(
                    [tangent_e.cross(&tangent_a), tangent_a, tangent_e]
                        .map(|direction| <[f32; 3]>::from(direction.cast::<f32>())),
                );
            }
        }
    }
    Ok((
        Mesh { vertices, faces },
        MeshAttributes {
            normals,
            ..MeshAttributes::default()
        },
    ))
}

fn sphere(level: usize) -> Mesh {
    let phi = ((1. + 5_f64.sqrt()) / 2.) as f32;
    let norm = (1. + f64::from(phi * phi)).sqrt();
    let a = (1. / norm) as f32;
    let b = (f64::from(phi) / norm) as f32;
    let mut vertices = [
        [-a, b, 0.],
        [a, b, 0.],
        [-a, -b, 0.],
        [a, -b, 0.],
        [0., -a, b],
        [0., a, b],
        [0., -a, -b],
        [0., a, -b],
        [b, 0., -a],
        [b, 0., a],
        [-b, 0., -a],
        [-b, 0., a],
    ]
    .map(nalgebra::Vector3::from)
    .to_vec();
    let mut faces = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..level {
        let mut midpoints = BTreeMap::new();
        let mut midpoint = |first: u32, second: u32| {
            *midpoints
                .entry((first.min(second), first.max(second)))
                .or_insert_with(|| {
                    let position = (vertices[first as usize] + vertices[second as usize]) * 0.5;
                    let index = vertices.len() as u32;
                    vertices.push(position.normalize());
                    index
                })
        };
        faces = faces
            .iter()
            .flat_map(|&[a, b, c]| {
                let (ab, bc, ca) = (midpoint(a, b), midpoint(b, c), midpoint(c, a));
                [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
            })
            .collect();
    }
    Mesh {
        vertices: vertices
            .into_iter()
            .map(|position| position.cast())
            .collect(),
        faces,
    }
}

fn hemisphere(rings: u32) -> Mesh {
    let equator = [Vec3::x(), Vec3::y(), -Vec3::x(), -Vec3::y()];
    let mut vertices = vec![Vec3::z()];
    let row_start = |length| 1 + 2 * (length - 1) * length;
    let vertex = |length, offset| row_start(length) + offset % (4 * length);
    let mut faces = (0..4)
        .map(|side| [0, vertex(1, side), vertex(1, side + 1)])
        .collect::<Vec<_>>();
    for length in 1..=rings {
        let fraction = f64::from(length) / f64::from(rings);
        for side in 0..4 {
            let start = Vec3::z().lerp(&equator[side as usize], fraction);
            let end = Vec3::z().lerp(&equator[(side as usize + 1) % 4], fraction);
            let step = (end - start) / f64::from(length);
            for i in 0..length {
                vertices.push(f32_vertex((start + f64::from(i) * step).normalize()));
            }
        }
        if length < rings {
            for side in 0..4 {
                for i in 0..=length {
                    let inner = side * length + i;
                    let outer = side * (length + 1) + i;
                    let a = vertex(length, inner);
                    let b = vertex(length + 1, outer);
                    let c = vertex(length + 1, outer + 1);
                    faces.push([a, b, c]);
                    if i < length {
                        faces.push([a, c, vertex(length, inner + 1)]);
                    }
                }
            }
        }
    }
    let base_center = vertices.len() as u32;
    vertices.push(Vec3::zeros());
    faces.extend((0..4 * rings).map(|i| [vertex(rings, i), base_center, vertex(rings, i + 1)]));
    Mesh { vertices, faces }
}

fn supersphere(res: u32, azimuth: f64, elevation: f64) -> Result<Mesh, String> {
    let mut mesh = reserved_mesh(res * (res - 1) + 2, 2 * res * (res - 1))?;
    let vertex = |row, col| 1 + row * res + col % res;
    mesh.vertices.push(-Vec3::z());
    for row in 1..res {
        let latitude = -FRAC_PI_2 + f64::from(row) * PI / f64::from(res);
        let (height, radius) = signed_angles(latitude, elevation);
        for col in 0..res {
            let longitude = -PI + f64::from(col) * TAU / f64::from(res);
            let (y, x) = signed_angles(longitude, azimuth);
            mesh.vertices
                .push(f32_vertex(Vec3::new(radius * x, radius * y, height)));
        }
    }
    let north = mesh.vertices.len() as u32;
    mesh.vertices.push(Vec3::z());
    mesh.faces
        .extend((0..res).map(|col| [0, vertex(0, col + 1), vertex(0, col)]));
    for row in 0..res - 2 {
        for col in 0..res {
            let [a, b, c, d] = [
                vertex(row, col),
                vertex(row, col + 1),
                vertex(row + 1, col + 1),
                vertex(row + 1, col),
            ];
            mesh.faces.extend([[a, b, d], [b, c, d]]);
        }
    }
    mesh.faces
        .extend((0..res).map(|col| [vertex(res - 2, col), vertex(res - 2, col + 1), north]));
    Ok(mesh)
}

fn supertorus(res: u32, radius: f64, section: f64, sweep: f64) -> Result<Mesh, String> {
    let mut mesh = reserved_mesh(res * res, 2 * res * res)?;
    let vertex = |row, col| (row % res) * res + col % res;
    for row in 0..res {
        let (y, x) = signed_angles(TAU * f64::from(row) / f64::from(res), sweep);
        for col in 0..res {
            let (height, offset) = signed_angles(TAU * f64::from(col) / f64::from(res), section);
            let radial = 1. + radius * offset;
            mesh.vertices.push(f32_vertex(Vec3::new(
                radial * x,
                radial * y,
                radius * height,
            )));
            let [a, b, c, d] = [
                vertex(row, col),
                vertex(row + 1, col),
                vertex(row + 1, col + 1),
                vertex(row, col + 1),
            ];
            mesh.faces.extend([[a, b, d], [b, c, d]]);
        }
    }
    Ok(mesh)
}

fn cone(edges: u32, radius: f64) -> Result<Mesh, String> {
    let capacity = if radius > 0. { 2 * edges } else { edges + 1 };
    let mut mesh = reserved_mesh(capacity, 0)?;
    let ring_vertex = |i, scale, z| {
        let (y, x) = (TAU * f64::from(i) / f64::from(edges)).sin_cos();
        f32_vertex(Vec3::new(scale * x, scale * y, z))
    };
    mesh.vertices
        .extend((0..edges).map(|i| ring_vertex(i, 1., -1.)));
    if radius > 0. {
        mesh.vertices
            .extend((edges..2 * edges).map(|i| ring_vertex(i, radius, 1.)));
    } else {
        mesh.vertices.push(Vec3::z());
    }
    Ok(mesh)
}

fn f32_vertex(position: Vec3) -> Vec3 {
    position.cast::<f32>().cast()
}

fn signed_angles(angle: f64, exponent: f64) -> (f64, f64) {
    let power = |value: f64| value.abs().powf(exponent).copysign(value);
    let (sin, cos) = angle.sin_cos();
    (power(sin), power(cos))
}

fn ring_resolution(value: f64) -> Result<u32, String> {
    let res = value as u32;
    if res < 3 || u64::from(res).pow(2) > i32::MAX as u64 / 6 {
        return Err("Built-in mesh resolution is out of range".into());
    }
    Ok(res)
}

fn reserved_mesh(vertices: u32, faces: u32) -> Result<Mesh, String> {
    let mut mesh = Mesh {
        vertices: Vec::new(),
        faces: Vec::new(),
    };
    mesh.vertices
        .try_reserve_exact(vertices as usize)
        .map_err(|error| error.to_string())?;
    mesh.faces
        .try_reserve_exact(faces as usize)
        .map_err(|error| error.to_string())?;
    Ok(mesh)
}

#[cfg(all(test, feature = "native-bindings"))]
mod tests {
    use crate::{Assets, Model, native::Library};

    #[test]
    fn lattice_builtin_meshes_match_native_rigid_and_flex_models() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for (kind, dim) in ["grid", "box", "cylinder", "ellipsoid"]
            .into_iter()
            .flat_map(|kind| [(kind, 2), (kind, 3)])
            .chain([("square", 2), ("disc", 2)])
        {
            let depth = if matches!(kind, "grid" | "square" | "disc") && dim == 2 {
                1
            } else {
                3
            };
            let dim_parameter = if matches!(kind, "square" | "disc") {
                String::new()
            } else {
                format!(" {dim}")
            };
            let elasticity = if dim == 2 {
                r#"<elasticity elastic2d="stretch" young="120" thickness=".012"/>"#
            } else {
                r#"<elasticity young="120" poisson=".19" damping=".004"/>"#
            };
            let xml = format!(
                r#"<mujoco>
                    <option timestep=".0008" gravity=".2 -.3 -.9"><flag contact="disable"/></option>
                    <asset>
                        <mesh name="generated" builtin="{kind}" params="3 4 {depth} .13 .15 .1{dim_parameter}"
                              refpos=".08 .03 -.11" refquat="1 .2 -.15 .1" scale=".8 1.2 1.1"/>
                    </asset>
                    <worldbody>
                        <body pos=".6 .4 .5">
                            <freejoint/>
                            <inertial mass=".8" pos="0 0 0" diaginertia=".18 .2 .25"/>
                            <geom type="mesh" mesh="generated" contype="0" conaffinity="0"/>
                        </body>
                        <flexcomp name="sheet" mesh="generated" dim="{dim}" radius=".004" pos="-.1 0 .5">
                            <pin id="0"/>
                            {elasticity}
                        </flexcomp>
                    </worldbody>
                </mujoco>"#,
            );
            let case = format!("{kind}, dimension {dim}");
            let native = library
                .load_bundle("lattice.xml", xml.as_bytes(), &assets)
                .unwrap_or_else(|error| panic!("{case}: {error}"));
            let rust =
                Model::from_xml(&xml, &assets).unwrap_or_else(|error| panic!("{case}: {error}"));
            let from_native =
                Model::from_bytes("lattice.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
            let from_rust = library
                .load_mjb(&rust.to_hermetic_mjb().unwrap())
                .unwrap_or_else(|error| panic!("{case}: {error}"));
            let native_scene = native.scene();
            let exported_scene = from_rust.scene();
            for (mesh, pose, flex) in [
                (&rust.meshes()[0], rust.geoms()[0].pose, &rust.flexes()[0]),
                (
                    &from_native.meshes()[0],
                    from_native.geoms()[0].pose,
                    &from_native.flexes()[0],
                ),
                (
                    &exported_scene.meshes[0],
                    exported_scene.geoms[0].pose,
                    &exported_scene.flexes[0],
                ),
            ] {
                let expected = &native_scene.meshes[0];
                assert_eq!(mesh.vertices.len(), expected.vertices.len(), "{case}");
                if dim == 2 {
                    assert_eq!(mesh.faces, expected.faces, "{case}");
                }
                for (actual, expected) in mesh.vertices.iter().zip(&expected.vertices) {
                    let actual = pose.transform_point(&(*actual).into());
                    let expected = native_scene.geoms[0]
                        .pose
                        .transform_point(&(*expected).into());
                    assert!(
                        (actual - expected).norm() < 2e-7,
                        "{case}: {actual} vs {expected}"
                    );
                }
                let expected = &native_scene.flexes[0];
                assert_eq!(flex.vertices, expected.vertices, "{case}");
                assert_eq!(flex.edges, expected.edges, "{case}");
                assert_eq!(flex.triangles, expected.triangles, "{case}");
            }
            let mut reference = native.make_data().unwrap();
            let mut exported = from_rust.make_data().unwrap();
            let mut source = rust.make_data().unwrap();
            let mut imported = from_native.make_data().unwrap();
            for _ in 0..5 {
                reference.step();
                exported.step();
                source.step().unwrap();
                imported.step().unwrap();
                for positions in [
                    source.flex_positions(),
                    imported.flex_positions(),
                    &exported.flex_positions,
                ] {
                    for (actual, expected) in positions.iter().zip(&reference.flex_positions) {
                        assert!(
                            (actual - expected).norm() < 2e-7,
                            "{case}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn curved_builtin_meshes_match_native_and_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for (kind, params, vertices, faces) in [
            ("sphere", "0", 12, 20),
            ("sphere", "2.6", 162, 320),
            ("hemisphere", "0", 6, 8),
            ("hemisphere", "3", 42, 80),
            ("supersphere", "9 .6 1.4", 74, 144),
            ("supertorus", "12 .35 .72 1.1", 144, 288),
            ("cone", "8 0", 9, 14),
            ("cone", "9 .37", 18, 32),
        ] {
            let xml = format!(
                r#"<mujoco>
                    <compiler angle="radian"/>
                    <option timestep=".003" gravity=".2 -.3 -4.1"><flag contact="disable"/></option>
                    <asset>
                        <mesh name="generated" builtin="{kind}" params="{params}" scale=".15 .24 .29" inertia="exact"/>
                    </asset>
                    <worldbody>
                        <body pos=".2 -.5 .7" euler=".13 -.24 .17">
                            <freejoint/>
                            <geom type="mesh" mesh="generated" pos=".14 -.12 .19" euler="-.1 .27 -.23"/>
                        </body>
                    </worldbody>
                </mujoco>"#,
            );
            let native = library
                .load_bundle("shape.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let from_native =
                Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            let from_rust = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
            let native_scene = native.scene();
            let exported_scene = from_rust.scene();
            for (mesh, pose) in [
                (&rust.meshes()[0], rust.geoms()[0].pose),
                (&from_native.meshes()[0], from_native.geoms()[0].pose),
                (&exported_scene.meshes[0], exported_scene.geoms[0].pose),
            ] {
                let expected = &native_scene.meshes[0];
                assert_eq!(mesh.vertices.len(), vertices, "{kind} {params}");
                assert_eq!(mesh.faces.len(), faces, "{kind} {params}");
                if kind != "cone" {
                    assert_eq!(mesh.faces, expected.faces, "{kind} {params}");
                }
                for (actual, expected) in mesh.vertices.iter().zip(&expected.vertices) {
                    let actual = pose.transform_point(&(*actual).into());
                    let expected = native_scene.geoms[0]
                        .pose
                        .transform_point(&(*expected).into());
                    assert!(
                        (actual - expected).norm() < 2e-7,
                        "{kind} {params}: {actual} vs {expected}"
                    );
                }
            }
            let mut reference = native.make_data().unwrap();
            let mut exported = from_rust.make_data().unwrap();
            let mut source = rust.make_data().unwrap();
            let mut imported = from_native.make_data().unwrap();
            for velocity in [
                reference.qvel_mut(),
                exported.qvel_mut(),
                source.qvel_mut(),
                imported.qvel_mut(),
            ] {
                velocity.copy_from_slice(&[0.07, -0.12, 0.04, 0.17, -0.32, 0.22]);
            }
            for _ in 0..6 {
                reference.step();
                exported.step();
                source.step().unwrap();
                imported.step().unwrap();
                for accelerations in [source.qacc(), imported.qacc(), exported.qacc()] {
                    for (actual, expected) in accelerations.iter().zip(reference.qacc()) {
                        assert!(
                            (actual - expected).abs() < 7e-7,
                            "{kind} {params}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}
