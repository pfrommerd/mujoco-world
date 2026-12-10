use std::collections::BTreeMap;

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use parry3d_f64::transformation::try_convex_hull;

use super::{Compiler, Element, Vec3, values};
use crate::{Mesh, MeshAttributes};

impl Compiler<'_> {
    pub(super) fn mesh(&mut self, node: &Element) -> Result<(), String> {
        node.leaf(
            "name file content_type vertex face normal texcoord scale refpos refquat smoothnormal",
        )?;
        let file = node.attr("file");
        let name = node
            .attr("name")
            .or_else(|| {
                let basename = file?.rsplit(['/', '\\']).next()?;
                Some(basename.rsplit_once('.').map_or(basename, |(stem, _)| stem))
            })
            .filter(|name| !name.is_empty())
            .ok_or("Mesh requires a name")?;
        if self.meshes.contains_key(name) {
            return Err(format!("Duplicate mesh {name:?}"));
        }
        let (mut mesh, mut attributes) = if let Some(file) = file {
            let path = self.asset_path(node, file)?;
            Mesh::from_file(&self.assets[&path], &path, node.attr("content_type"))
                .map_err(|error| format!("{path}: {error}"))?
        } else {
            (Mesh::from_inline(node)?, MeshAttributes::default())
        };
        attributes.read_inline(node)?;
        if mesh.faces.is_empty() {
            let points: Vec<_> = mesh.vertices.iter().copied().map(Into::into).collect();
            let (vertices, faces) = try_convex_hull(&points)
                .map_err(|error| format!("Cannot construct hull for mesh {name:?}: {error:?}"))?;
            // Map hull corners back to the original vertices, including their attributes.
            let lookup: BTreeMap<[u64; 3], u32> = mesh
                .vertices
                .iter()
                .enumerate()
                .map(|(i, v)| (v.map(f64::to_bits).into(), i as u32))
                .collect();
            let indices = vertices
                .iter()
                .map(|v| {
                    let key: [u64; 3] = v.coords.map(f64::to_bits).into();
                    lookup
                        .get(&key)
                        .copied()
                        .ok_or_else(|| format!("Invalid hull vertex for mesh {name:?}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            mesh.faces = faces
                .into_iter()
                .map(|face| face.map(|i| indices[i as usize]))
                .collect();
        }
        attributes.fill_corners(&mesh, node.boolean("smoothnormal", false)?)?;
        let scale = Vec3::from(node.array("scale", [1.; 3])?);
        if scale.iter().any(|scale| *scale == 0.) {
            return Err(format!("Zero mesh scale for {name:?}"));
        }
        let offset = Vec3::from(node.array("refpos", [0.; 3])?);
        let [w, x, y, z] = node.array("refquat", [1., 0., 0., 0.])?;
        let rotation = Quaternion::new(w, x, y, z);
        if rotation.norm_squared() < 1e-30 {
            return Err(format!("Zero reference quaternion in mesh {name:?}"));
        }
        let rotation = UnitQuaternion::new_normalize(rotation);
        for vertex in &mut mesh.vertices {
            *vertex = rotation
                .inverse_transform_vector(&(*vertex - offset))
                .component_mul(&scale);
            if !vertex.iter().all(|coordinate| coordinate.is_finite()) {
                return Err(format!("Nonfinite vertex in mesh {name:?}"));
            }
        }
        for normal in &mut attributes.normals {
            *normal = rotation
                .inverse_transform_vector(&Vec3::from(normal.map(f64::from)))
                .component_div(&scale)
                .try_normalize(1e-14)
                .unwrap_or_else(Vec3::z)
                .cast::<f32>()
                .into();
        }
        if scale.iter().filter(|scale| **scale < 0.).count() % 2 != 0 {
            for face in &mut mesh.faces {
                face.swap(1, 2);
            }
            for face in attributes
                .face_normals
                .iter_mut()
                .chain(&mut attributes.face_texcoords)
            {
                face.swap(1, 2);
            }
        }
        self.meshes.insert(name.into(), self.model.meshes.len());
        self.model.meshes.push(mesh);
        self.model.mesh_attributes.push(attributes);
        Ok(())
    }
}

impl Mesh {
    fn obj(bytes: &[u8]) -> Result<(Self, MeshAttributes), String> {
        let mut mesh = Self {
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        let mut attributes = MeshAttributes::default();
        for line in std::str::from_utf8(bytes)
            .map_err(|error| error.to_string())?
            .lines()
        {
            let mut words = line.split('#').next().unwrap().split_ascii_whitespace();
            match words.next() {
                Some("v") => mesh.vertices.push(Vec3::from(
                    parse_obj_coordinates::<3>(words)?.map(f64::from),
                )),
                Some("vn") => attributes.normals.push(parse_obj_coordinates(words)?),
                Some("vt") => {
                    let [u, v] = parse_obj_coordinates(words)?;
                    attributes.texcoords.push([u, 1. - v]);
                }
                Some("f") => {
                    let corners = words
                        .map(|word| {
                            let mut parts = word.split('/');
                            let vertex = obj_index(parts.next(), mesh.vertices.len())?;
                            let texcoord = obj_index(parts.next(), attributes.texcoords.len())?;
                            let normal = obj_index(parts.next(), attributes.normals.len())?;
                            if vertex < 0 || parts.next().is_some() {
                                return Err("Invalid OBJ face corner");
                            }
                            Ok((vertex as u32, normal, texcoord))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    if corners.len() < 3 {
                        return Err("OBJ face needs at least three vertices".into());
                    }
                    for pair in corners[1..].windows(2) {
                        let face = [corners[0], pair[0], pair[1]];
                        mesh.faces.push(face.map(|corner| corner.0));
                        attributes.face_normals.push(face.map(|corner| corner.1));
                        attributes.face_texcoords.push(face.map(|corner| corner.2));
                    }
                }
                _ => {}
            }
        }
        Ok((mesh, attributes))
    }

    fn from_file(
        bytes: &[u8],
        path: &str,
        content_type: Option<&str>,
    ) -> Result<(Self, MeshAttributes), String> {
        let guess = || match path
            .rsplit_once('.')
            .map(|(_, ext)| ext.to_ascii_lowercase())
            .as_deref()
        {
            Some("obj") => "model/obj",
            Some("stl") => "model/stl",
            Some("msh") => "model/vnd.mujoco.msh",
            _ => "",
        };
        match content_type.unwrap_or_else(guess) {
            "model/obj" => Self::obj(bytes),
            "model/stl" => Ok((Self::stl(bytes)?, MeshAttributes::default())),
            "model/vnd.mujoco.msh" => Self::msh(bytes),
            _ => Err("Expected an OBJ, binary STL, or MSH mesh".into()),
        }
    }

    fn from_inline(node: &Element) -> Result<Self, String> {
        let positions = values(node.required("vertex")?)?;
        if positions.len() % 3 != 0 || positions.len() < 12 {
            return Err("Inline mesh requires at least four three-component vertices".into());
        }
        let vertices: Vec<_> = positions
            .chunks_exact(3)
            .map(|position| Vec3::from_column_slice(position).cast::<f32>().cast())
            .collect();
        let indices = node
            .attr("face")
            .unwrap_or_default()
            .split_ascii_whitespace()
            .map(|word| {
                word.parse::<u32>()
                    .map_err(|_| "Invalid inline mesh face index")
            })
            .collect::<Result<Vec<_>, _>>()?;
        if indices.len() % 3 != 0
            || indices
                .iter()
                .any(|&index| index as usize >= vertices.len())
        {
            return Err("Invalid inline mesh faces".into());
        }
        let faces = indices
            .chunks_exact(3)
            .map(|face| [face[0], face[1], face[2]])
            .collect();
        Ok(Self { vertices, faces })
    }

    fn msh(bytes: &[u8]) -> Result<(Self, MeshAttributes), String> {
        let (header, data) = bytes.split_at_checked(16).ok_or("Truncated MSH header")?;
        let number =
            |index: usize| i32::from_le_bytes(header[index * 4..index * 4 + 4].try_into().unwrap());
        let [vertices, normals, texcoords, faces] = [0, 1, 2, 3].map(number);
        if vertices < 4
            || faces < 0
            || normals != 0 && normals != vertices
            || texcoords != 0 && texcoords != vertices
        {
            return Err("Invalid MSH element counts".into());
        }
        let length = 12 * (i64::from(vertices) + i64::from(normals) + i64::from(faces))
            + 8 * i64::from(texcoords);
        if usize::try_from(length).ok() != Some(data.len()) {
            return Err("Invalid MSH file length".into());
        }
        let (positions, trailing) = data.split_at(vertices as usize * 12);
        let (normal_data, trailing) = trailing.split_at(normals as usize * 12);
        let (texcoord_data, indices) = trailing.split_at(texcoords as usize * 8);
        let vertices = positions
            .chunks_exact(12)
            .map(|position| {
                Vec3::from_fn(|axis, _| {
                    f64::from(f32::from_le_bytes(
                        position[4 * axis..4 * axis + 4].try_into().unwrap(),
                    ))
                })
            })
            .collect::<Vec<_>>();
        let faces = indices
            .chunks_exact(12)
            .map(|face| {
                let indices = [0, 4, 8]
                    .map(|start| u32::from_le_bytes(face[start..start + 4].try_into().unwrap()));
                if indices
                    .iter()
                    .all(|&index| (index as usize) < vertices.len())
                {
                    Ok(indices)
                } else {
                    Err("MSH face index is out of range")
                }
            })
            .collect::<Result<_, _>>()?;
        Ok((
            Self { vertices, faces },
            MeshAttributes {
                normals: read_msh_floats(normal_data),
                texcoords: read_msh_floats(texcoord_data),
                ..Default::default()
            },
        ))
    }
}

impl MeshAttributes {
    fn read_inline(&mut self, node: &Element) -> Result<(), String> {
        for (key, present) in [
            ("normal", !self.normals.is_empty()),
            ("texcoord", !self.texcoords.is_empty()),
        ] {
            if present && node.attr(key).is_some() {
                return Err(format!("Repeated mesh {key} specification"));
            }
        }
        if let Some(text) = node.attr("normal") {
            self.normals = inline_attributes(text)?;
            self.face_normals.clear();
        }
        if let Some(text) = node.attr("texcoord") {
            self.texcoords = inline_attributes(text)?;
            self.face_texcoords.clear();
        }
        if self
            .normals
            .iter()
            .flatten()
            .chain(self.texcoords.iter().flatten())
            .any(|value| !value.is_finite())
        {
            return Err("Nonfinite mesh normal or texture coordinate".into());
        }
        Ok(())
    }

    fn fill_corners(&mut self, mesh: &Mesh, smooth: bool) -> Result<(), String> {
        if self.normals.is_empty() {
            self.normals = generate_normals(mesh, smooth);
            self.face_normals.clear();
        }
        if self.face_normals.is_empty() {
            let normals_per_vertex = self.normals.len() / mesh.vertices.len();
            self.face_normals = mesh
                .faces
                .iter()
                .map(|face| face.map(|vertex| (vertex as usize * normals_per_vertex) as i32))
                .collect();
        }
        if self.texcoords.is_empty() {
            self.face_texcoords = vec![[-1; 3]; mesh.faces.len()];
        } else if self.face_texcoords.is_empty() {
            self.face_texcoords = mesh
                .faces
                .iter()
                .map(|face| face.map(|vertex| vertex as i32))
                .collect();
        }
        if self
            .face_normals
            .iter()
            .flatten()
            .any(|&i| i >= self.normals.len() as i32)
            || self
                .face_texcoords
                .iter()
                .flatten()
                .any(|&i| i >= self.texcoords.len() as i32)
        {
            return Err(
                "Mesh corner references an out-of-range normal or texture coordinate".into(),
            );
        }
        Ok(())
    }
}

fn parse_obj_coordinates<const N: usize>(
    words: std::str::SplitAsciiWhitespace<'_>,
) -> Result<[f32; N], String> {
    let mut result = [0_f32; N];
    let mut words = words;
    for value in &mut result {
        *value = words
            .next()
            .and_then(|word| word.parse().ok())
            .ok_or("Invalid OBJ coordinate")?;
        if !value.is_finite() {
            return Err("Nonfinite OBJ coordinate".into());
        }
    }
    Ok(result)
}

fn obj_index(word: Option<&str>, count: usize) -> Result<i32, &'static str> {
    let Some(word) = word.filter(|word| !word.is_empty()) else {
        return Ok(-1);
    };
    let index: i64 = word.parse().map_err(|_| "Invalid OBJ face index")?;
    let index = if index < 0 {
        count as i64 + index
    } else {
        index - 1
    };
    if index < 0 || index as usize >= count {
        return Err("OBJ face index is out of range");
    }
    Ok(index as i32)
}

fn inline_attributes<const N: usize>(text: &str) -> Result<Vec<[f32; N]>, String> {
    let coordinates = values(text)?;
    if coordinates.len() % N != 0 {
        return Err(format!("Expected groups of {N} mesh attribute coordinates"));
    }
    Ok(coordinates
        .chunks_exact(N)
        .map(|entry| std::array::from_fn(|i| entry[i] as f32))
        .collect())
}

fn generate_normals(mesh: &Mesh, smooth: bool) -> Vec<[f32; 3]> {
    let area_vector = |face: &[u32; 3]| {
        let [a, b, c] = face.map(|vertex| mesh.vertices[vertex as usize]);
        (b - a).cross(&(c - a))
    };
    let mut normals = vec![Vector3::<f32>::zeros(); mesh.vertices.len()];
    for face in &mesh.faces {
        let weighted = area_vector(face);
        for &corner in face {
            normals[corner as usize] = (normals[corner as usize].cast::<f64>() + weighted).cast();
        }
    }
    if !smooth {
        let mut removed = vec![Vector3::<f32>::zeros(); mesh.vertices.len()];
        for face in &mesh.faces {
            let weighted = area_vector(face);
            if let Some(direction) = weighted.try_normalize(1e-14) {
                for &corner in face {
                    let corner = corner as usize;
                    let direction_at_vertex = normals[corner]
                        .cast::<f64>()
                        .try_normalize(1e-14)
                        .unwrap_or_else(Vec3::x);
                    if direction.dot(&direction_at_vertex) < 0.8 {
                        removed[corner] = (removed[corner].cast::<f64>() + weighted).cast();
                    }
                }
            }
        }
        for (normal, removed) in normals.iter_mut().zip(removed) {
            *normal -= removed;
        }
    }
    normals
        .into_iter()
        .map(|normal| {
            normal
                .try_normalize(1e-14)
                .unwrap_or_else(Vector3::z)
                .into()
        })
        .collect()
}

fn read_msh_floats<const N: usize>(bytes: &[u8]) -> Vec<[f32; N]> {
    bytes
        .chunks_exact(N * 4)
        .map(|entry| {
            std::array::from_fn(|i| f32::from_le_bytes(entry[i * 4..i * 4 + 4].try_into().unwrap()))
        })
        .collect()
}
