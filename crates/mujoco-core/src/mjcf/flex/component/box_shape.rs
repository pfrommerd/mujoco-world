use super::Vec3;

#[derive(Clone, Copy)]
pub(in crate::mjcf) enum BoxShape {
    Box,
    Cylinder,
    Ellipsoid,
}

impl BoxShape {
    pub(in crate::mjcf) fn parse(kind: &str) -> Option<Self> {
        match kind {
            "box" => Some(Self::Box),
            "cylinder" => Some(Self::Cylinder),
            "ellipsoid" => Some(Self::Ellipsoid),
            _ => None,
        }
    }

    pub(in crate::mjcf) fn geometry(
        self,
        dimension: usize,
        count: [usize; 3],
        spacing: [f64; 3],
        generate_uv: bool,
    ) -> Result<(Vec<Vec3>, Vec<usize>, Vec<[f32; 2]>), String> {
        if count.iter().any(|&n| n < 2) {
            return Err(
                "A box-shaped flex component needs at least two points along each axis".into(),
            );
        }
        let grid_size = count
            .into_iter()
            .try_fold(1_usize, usize::checked_mul)
            .filter(|&size| size <= i32::MAX as usize / 24)
            .ok_or("Flex grid is too large")?;
        let last = count.map(|n| n - 1);
        let half_size = Vec3::from_fn(|axis, _| 0.5 * spacing[axis] * last[axis] as f64);
        let index = |[x, y, z]: [usize; 3]| (x * count[1] + y) * count[2] + z;
        let mut vertex_ids = Vec::new();
        vertex_ids
            .try_reserve_exact(grid_size)
            .map_err(|error| error.to_string())?;
        vertex_ids.resize(grid_size, usize::MAX);
        let mut points = Vec::new();
        let mut coordinates = Vec::new();
        let solid = dimension == 3;
        if solid {
            points.push(Vec3::zeros());
            if generate_uv {
                coordinates.push([0.; 2]);
            }
        }
        // Edges and corners belong to the first face that visits them. Face
        // order also determines the UV projection at shared boundary vertices.
        let axes = [[2, 0, 1], [1, 0, 2], [0, 1, 2]];
        // The 2D flex is an open shell with no upper cap.
        let omit_face = |normal, side| dimension == 2 && normal == 2 && side != 0;
        for [normal, u, v] in axes {
            for side in [0, last[normal]] {
                if omit_face(normal, side) {
                    continue;
                }
                for i in 0..count[u] {
                    for j in 0..count[v] {
                        let location = face_point(normal, side, u, i, v, j);
                        let id = &mut vertex_ids[index(location)];
                        if *id != usize::MAX {
                            continue;
                        }
                        *id = points.len();
                        let unit = Vec3::from_fn(|axis, _| {
                            2. * location[axis] as f64 / last[axis] as f64 - 1.
                        });
                        points.push(self.project(unit, half_size));
                        if generate_uv {
                            coordinates
                                .push([i as f32 / last[u] as f32, j as f32 / last[v] as f32]);
                        }
                    }
                }
            }
        }
        let mut elements = Vec::new();
        if dimension == 1 {
            for i in 1..points.len() {
                elements.extend([i - 1, i]);
            }
            return Ok((points, elements, coordinates));
        }
        for [normal, u, v] in axes {
            for side in [0, last[normal]] {
                if omit_face(normal, side) {
                    continue;
                }
                for i in 0..last[u] {
                    for j in 0..last[v] {
                        let id = |i, j| vertex_ids[index(face_point(normal, side, u, i, v, j))];
                        let [a, b, c, d] = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
                        if solid {
                            elements.extend([0, a, b, c, 0, a, d, c]);
                        } else {
                            let triangles = match (normal, side == 0) {
                                (2, _) => [a, c, b, a, d, c],
                                (1, false) | (0, true) => [b, a, d, b, d, c],
                                _ => [a, b, c, a, c, d],
                            };
                            elements.extend(triangles);
                        }
                    }
                }
            }
        }
        Ok((points, elements, coordinates))
    }

    fn project(self, mut unit: Vec3, half_size: Vec3) -> Vec3 {
        match self {
            Self::Box => {}
            Self::Cylinder => {
                let radius = unit.x.hypot(unit.y);
                if radius > 0. {
                    let scale = unit.x.abs().max(unit.y.abs()) / radius;
                    unit.x *= scale;
                    unit.y *= scale;
                }
            }
            Self::Ellipsoid => {
                unit.normalize_mut();
            }
        }
        unit.component_mul(&half_size)
    }
}

fn face_point(normal: usize, side: usize, u: usize, i: usize, v: usize, j: usize) -> [usize; 3] {
    let mut point = [0; 3];
    point[normal] = side;
    point[u] = i;
    point[v] = j;
    point
}
