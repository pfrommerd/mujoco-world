use std::f32::consts::{FRAC_PI_2, TAU};

/// A surface vertex on a capsule with unit radius and unit shaft half-length.
#[derive(Clone, Copy, Debug)]
pub struct CapsuleVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// Generates outward-facing triangles for an axial capsule centered on the Z axis.
///
/// For a capsule of radius `r` and shaft half-length `h`, recover each
/// position as `r * normal + sign(position.z) * h * Z`.
pub fn capsule_vertices(slices: u8, cap_stacks: u8) -> Vec<CapsuleVertex> {
    let slices = usize::from(slices.max(3));
    let cap_stacks = usize::from(cap_stacks.max(1));
    let rings = 2 * (cap_stacks + 1);
    let mut vertices = Vec::with_capacity(12 * cap_stacks * slices);
    let mut previous: Vec<CapsuleVertex> = Vec::new();
    for ring in 0..rings {
        let top = ring > cap_stacks;
        let stack = if top {
            ring - cap_stacks - 1
        } else {
            cap_stacks - ring
        };
        let (axial, radial) = match stack {
            0 => (0., 1.),
            s if s == cap_stacks => (1., 0.),
            s => (FRAC_PI_2 * s as f32 / cap_stacks as f32).sin_cos(),
        };
        let side = if top { 1. } else { -1. };
        let elevation = stack as f32 / cap_stacks as f32;
        let v = if top { 1. - elevation } else { elevation };
        let current: Vec<_> = (0..=slices)
            .map(|slice| {
                let azimuth = slice as f32 / slices as f32;
                let (sin, cos) = (TAU * (slice % slices) as f32 / slices as f32).sin_cos();
                let normal = [radial * cos, radial * sin, side * axial];
                CapsuleVertex {
                    position: [normal[0], normal[1], side + normal[2]],
                    normal,
                    uv: [azimuth, v],
                }
            })
            .collect();
        if ring > 0 {
            for slice in 0..slices {
                let (mut a, mut b) = (previous[slice], previous[slice + 1]);
                let (mut c, mut d) = (current[slice + 1], current[slice]);
                if ring == cap_stacks + 1 {
                    // The classic renderer maps the shaft and each cap independently.
                    a.uv[1] = 1.;
                    b.uv[1] = 1.;
                    c.uv[1] = 0.;
                    d.uv[1] = 0.;
                }
                let midpoint = (a.uv[0] + b.uv[0]) * 0.5;
                if ring == 1 {
                    a.uv[0] = midpoint;
                }
                if ring + 1 == rings {
                    c.uv[0] = midpoint;
                }
                if ring > 1 {
                    vertices.extend([a, b, c]);
                }
                if ring + 1 < rings {
                    vertices.extend([a, c, d]);
                }
            }
        }
        previous = current;
    }
    vertices
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;

    #[test]
    fn capsule_triangles_keep_round_caps_on_a_long_shaft() {
        let (radius, half_length) = (0.2, 3.0);
        let vertices = capsule_vertices(16, 8);
        let position = |vertex: CapsuleVertex| {
            Vector3::from(vertex.normal) * radius
                + Vector3::z() * (vertex.position[2].signum() * half_length)
        };
        assert_eq!(vertices.len(), 12 * 8 * 16);
        for vertex in &vertices {
            let p = position(*vertex);
            let axis = Vector3::new(0., 0., p.z.clamp(-half_length, half_length));
            assert!(((p - axis).norm() - radius).abs() < 1e-6);
        }
        for triangle in vertices.chunks_exact(3) {
            let (a, b, c) = (
                position(triangle[0]),
                position(triangle[1]),
                position(triangle[2]),
            );
            assert!(
                (b - a)
                    .cross(&(c - a))
                    .dot(&Vector3::from(triangle[0].normal))
                    > 0.
            );
        }
        for z in [-half_length - radius, half_length + radius] {
            assert!(
                vertices
                    .iter()
                    .any(|v| position(*v) == Vector3::new(0., 0., z))
            );
        }
        let shaft_faces: Vec<_> = vertices
            .chunks_exact(3)
            .filter(|face| face.iter().all(|v| v.normal[2] == 0.))
            .collect();
        assert_eq!(shaft_faces.len(), 2 * 16);
        for vertex in shaft_faces.into_iter().flatten() {
            assert_eq!(vertex.uv[1], if vertex.position[2] < 0. { 1. } else { 0. });
        }
        for vertex in vertices.iter().filter(|v| v.normal[2].abs() == 1.) {
            assert_eq!((vertex.uv[0] * 16.).fract(), 0.5);
            assert_eq!(vertex.uv[1], if vertex.position[2] < 0. { 1. } else { 0. });
        }
    }
}
