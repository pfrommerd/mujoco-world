//! Heightfield contacts against the finite triangular prisms used by MuJoCo 4.0.1.
//! See engine_collision_convex.c in the Apache-2.0 upstream source.

use crate::{
    HeightField,
    collision::Contact,
    mjcf::{Pose, Vec3},
};

pub(crate) fn overlaps_geom_bound(field: &HeightField, center: Vec3, radius: f64) -> bool {
    let [x, y, top, base] = field.size;
    let lower = [-x, -y, -base];
    let upper = [x, y, top];
    (0..3).all(|i| center[i] - radius <= upper[i] && center[i] + radius >= lower[i])
}

pub(crate) fn collide_prisms(
    field: &HeightField,
    terrain_pose: &Pose,
    min: Vec3,
    max: Vec3,
    mut test: impl FnMut(&Prism) -> Option<Contact>,
    mut emit: impl FnMut(Contact),
) {
    let [x, y, top, base] = field.size;
    if min.x > x || max.x < -x || min.y > y || max.y < -y || min.z > top || max.z < -base {
        return;
    }
    let index_range = |a: f64, b: f64, extent: f64, count: usize| {
        let grid = |position| (position + extent) / (2. * extent) * (count - 1) as f64;
        let first = grid(a).floor().max(0.) as usize;
        let end = (grid(b).ceil() as usize).min(count - 1);
        first..end
    };
    let rows = index_range(min.y, max.y, y, field.rows);
    let columns = index_range(min.x, max.x, x, field.cols);
    let mut count = 0;
    for row in rows {
        for col in columns.clone() {
            for (triangle, surface) in field.cell_triangles(row, col).into_iter().enumerate() {
                if surface.iter().all(|point| point.z < min.z) {
                    continue;
                }
                let prism = Prism {
                    surface,
                    base,
                    triangle,
                };
                if let Some(mut contact) = test(&prism) {
                    contact.point = terrain_pose.transform_point(&contact.point.into()).coords;
                    contact.normal = terrain_pose.rotation * contact.normal;
                    emit(contact);
                    count += 1;
                    if count == 50 {
                        return;
                    }
                }
            }
        }
    }
}

pub(crate) struct Prism {
    surface: [Vec3; 3],
    base: f64,
    triangle: usize,
}

impl Prism {
    pub(crate) fn ccd_vertices(&self) -> [Vec3; 6] {
        let ids = if self.triangle == 0 {
            [2, 0, 1]
        } else {
            [0, 2, 1]
        };
        let points = self.vertices();
        std::array::from_fn(|i| points[ids[i % 3] + if i < 3 { 3 } else { 0 }])
    }

    fn vertices(&self) -> [Vec3; 6] {
        let [a, b, c] = self.surface;
        let lower = |p: Vec3| Vec3::new(p.x, p.y, -self.base);
        [a, b, c, lower(a), lower(b), lower(c)]
    }
}
