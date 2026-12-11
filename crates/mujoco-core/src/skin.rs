use nalgebra::{Quaternion, UnitQuaternion, Vector3};

use crate::Pose;

/// A body and its weighted contribution to a skin.
#[derive(Clone, Debug, PartialEq)]
pub struct SkinBone {
    pub body: usize,
    pub bind_position: [f32; 3],
    /// Bind orientation in MuJoCo's WXYZ order.
    pub bind_quaternion: [f32; 4],
    /// Vertex indices local to this skin, paired with their weights.
    pub weights: Vec<(usize, f32)>,
}

/// Compiled render geometry deformed by simulated body poses.
#[derive(Clone, Debug, PartialEq)]
pub struct Skin {
    pub name: String,
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[usize; 3]>,
    /// One UV pair per vertex when present.
    pub texcoords: Vec<[f32; 2]>,
    pub bones: Vec<SkinBone>,
    pub group: u32,
    pub rgba: [f32; 4],
    pub material: Option<usize>,
    pub inflate: f32,
}

/// One world-space vertex of a deformed skin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkinVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

impl Skin {
    /// Update the skin from the current body poses, reusing the output buffer.
    pub fn deform(&self, poses: &[Pose], vertices: &mut Vec<SkinVertex>) -> Result<(), String> {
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
