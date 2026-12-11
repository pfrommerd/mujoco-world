//! Convert mesh triangles into the simplices used by flex components.

use nalgebra::{Quaternion, UnitQuaternion};

use super::{Element, Geometry, Texture, Vec3};
use crate::{Mesh, MeshAttributes};

pub(super) fn geometry(
    mesh: Mesh,
    attributes: MeshAttributes,
    dimension: usize,
    origin: Option<Vec3>,
) -> Result<Geometry, String> {
    let mut points = mesh.vertices;
    let mut texture = Texture {
        coordinates: attributes.texcoords,
        corners: Vec::new(),
    };
    let corner_uvs = |face| {
        if texture.coordinates.is_empty() {
            None
        } else {
            attributes.face_texcoords.get(face).copied()
        }
    };
    let elements = match dimension {
        1 | 2 => {
            let mut elements = Vec::with_capacity((dimension + 1) * mesh.faces.len());
            for (i, face) in mesh.faces.iter().enumerate() {
                elements.extend(face[..dimension + 1].iter().map(|&index| index as usize));
                if let Some(uvs) = corner_uvs(i) {
                    texture.corners.extend_from_slice(&uvs[..dimension + 1]);
                }
            }
            elements
        }
        3 => {
            let origin = origin.ok_or("A volumetric mesh flex component requires an origin")?;
            let mut tetrahedra = Vec::with_capacity(4 * mesh.faces.len());
            for (i, face) in mesh.faces.into_iter().enumerate() {
                let [a, b, c] = face.map(|index| points[index as usize] - origin);
                if a.cross(&b).dot(&c) >= 1e-15 {
                    tetrahedra.push(0);
                    tetrahedra.extend(face.map(|index| index as usize + 1));
                    if let Some(uvs) = corner_uvs(i) {
                        texture.corners.push(0);
                        texture
                            .corners
                            .extend(uvs.map(|index| if index < 0 { index } else { index + 1 }));
                    }
                }
            }
            points.insert(0, origin);
            if !texture.coordinates.is_empty() {
                texture.coordinates.insert(0, [0.; 2]);
            }
            tetrahedra
        }
        _ => return Err("Flex component dimension must be between 1 and 3".into()),
    };
    Ok(Geometry {
        dimension,
        points,
        elements,
        texture,
    })
}

pub(super) fn orient_asset(
    mesh: &mut Mesh,
    attributes: &mut MeshAttributes,
    asset: &Element,
) -> Result<(), String> {
    let scale = Vec3::from(asset.array("scale", [1.; 3])?);
    if scale.iter().any(|&scale| scale == 0.) {
        return Err("Zero mesh asset scale".into());
    }
    let offset = Vec3::from(asset.array("refpos", [0.; 3])?);
    let [w, x, y, z] = asset.array("refquat", [1., 0., 0., 0.])?;
    let rotation = UnitQuaternion::try_new(Quaternion::new(w, x, y, z), 1e-15)
        .ok_or("Zero mesh asset reference quaternion")?;
    for vertex in &mut mesh.vertices {
        *vertex = rotation
            .inverse_transform_vector(&(*vertex - offset))
            .component_mul(&scale);
    }
    if scale.iter().filter(|&&value| value < 0.).count() % 2 != 0 {
        for face in &mut mesh.faces {
            face.swap(1, 2);
        }
        for corners in &mut attributes.face_texcoords {
            corners.swap(1, 2);
        }
    }
    Ok(())
}

pub(super) fn set_vertex_texcoords(mesh: &Mesh, attributes: &mut MeshAttributes) {
    if !attributes.texcoords.is_empty()
        && attributes.face_texcoords.is_empty()
        && attributes.texcoords.len() == mesh.vertices.len()
    {
        attributes.face_texcoords = mesh
            .faces
            .iter()
            .map(|face| face.map(|index| index as i32))
            .collect();
    }
}

pub(super) fn weld(mesh: &mut Mesh, attributes: &mut MeshAttributes) {
    set_vertex_texcoords(mesh, attributes);
    let mut unique = Vec::new();
    let mut ids = std::collections::BTreeMap::new();
    let remap: Vec<_> = mesh
        .vertices
        .iter()
        .map(|&point| {
            let key = [point.x, point.y, point.z].map(|coordinate| {
                if coordinate == 0. {
                    0
                } else {
                    coordinate.to_bits()
                }
            });
            *ids.entry(key).or_insert_with(|| {
                let id = unique.len() as u32;
                unique.push(point);
                id
            })
        })
        .collect();
    for face in &mut mesh.faces {
        *face = face.map(|index| remap[index as usize]);
    }
    mesh.vertices = unique;
}
