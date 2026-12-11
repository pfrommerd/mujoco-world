use std::{collections::BTreeMap, collections::btree_map::Entry, f64::consts::PI};

use super::{MeshPolygon, Vec3};

const ANGLE_STEP: f64 = 0.01;

/// Group hull triangles by MuJoCo's rounded normal and trace each bucket's
/// boundary in triangle insertion order.
pub(super) fn compile(vertices: &[Vec3], faces: &[[u32; 3]]) -> Vec<MeshPolygon> {
    let mut indices = BTreeMap::<(i32, i32), usize>::new();
    let mut buckets = Vec::<((i32, i32), Polygon)>::new();
    for face in faces {
        let [a, b, c] = face.map(|id| vertices[id as usize]);
        let ab = [b.x - a.x, b.y - a.y, b.z - a.z];
        let ac = [c.x - a.x, c.y - a.y, c.z - a.z];
        // Keep MuJoCo's scalar cross, dot and normalization order. Faces near
        // a rounded-angle boundary can otherwise end up in different polygon
        // buckets even when both engines have the same Qhull graph.
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let length = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        if length < 1e-15 {
            continue;
        }
        let normal = Vec3::new(
            cross[0] / length + 0.,
            cross[1] / length + 0.,
            cross[2] / length + 0.,
        );
        let key = normal_key(normal);
        let face = face.map(|id| id as usize);
        match indices.entry(key) {
            Entry::Vacant(entry) => {
                entry.insert(buckets.len());
                buckets.push((key, Polygon::new(face, key)));
            }
            Entry::Occupied(entry) => buckets[*entry.get()].1.insert(face),
        }
    }
    let keys: Vec<_> = buckets.iter().map(|(key, _)| *key).collect();
    let mut order = super::qhull::polygon_order(&keys);
    if std::env::var_os("MUJOCO_PARITY_TRACE_HULL").is_some() {
        println!(
            "PARITY_HULL_INPUT\tvertices={} faces={} keys={keys:?} order={order:?}",
            vertices.len(),
            faces.len(),
        );
    }
    if order.len() != buckets.len() {
        order = (0..buckets.len()).collect();
    }
    let mut polygons: Vec<_> = buckets
        .into_iter()
        .map(|(_, polygon)| Some(polygon))
        .collect();
    order
        .into_iter()
        .filter_map(|index| polygons[index].take())
        .flat_map(Polygon::paths)
        .collect()
}

pub(super) fn with_normals(mut polygons: Vec<MeshPolygon>, vertices: &[Vec3]) -> Vec<MeshPolygon> {
    for polygon in &mut polygons {
        let mut normal = Vec3::zeros();
        for (&first, &second) in polygon
            .vertices
            .iter()
            .zip(polygon.vertices.iter().cycle().skip(1))
        {
            let a = vertices[first];
            let b = vertices[second];
            normal.x += (a.y - b.y) * (a.z + b.z);
            normal.y += (a.z - b.z) * (a.x + b.x);
            normal.z += (a.x - b.x) * (a.y + b.y);
        }
        let length = (normal.x * normal.x + normal.y * normal.y + normal.z * normal.z).sqrt();
        polygon.normal = if length < 1e-14 {
            Vec3::x()
        } else {
            Vec3::new(normal.x / length, normal.y / length, normal.z / length)
        };
    }
    polygons
}

fn normal_key(normal: Vec3) -> (i32, i32) {
    let x = normal.x + 0.;
    let y = normal.y + 0.;
    let z = normal.z + 0.;
    if z.abs() > 1. - 1e-7 {
        (
            0,
            if z < 0. {
                (PI / ANGLE_STEP).round() as i32
            } else {
                0
            },
        )
    } else {
        (
            (y.atan2(x) / ANGLE_STEP).round() as i32,
            (z.clamp(-1., 1.).acos() / ANGLE_STEP).round() as i32,
        )
    }
}

struct Polygon {
    edges: Vec<(usize, usize)>,
    islands: Vec<usize>,
    island_count: usize,
    normal: Vec3,
}

impl Polygon {
    fn new([a, b, c]: [usize; 3], (theta, phi): (i32, i32)) -> Self {
        let theta = f64::from(theta) * ANGLE_STEP;
        let phi = f64::from(phi) * ANGLE_STEP;
        Self {
            edges: vec![(a, b), (b, c), (c, a)],
            islands: vec![0; 3],
            island_count: 1,
            normal: Vec3::new(theta.cos() * phi.sin(), theta.sin() * phi.sin(), phi.cos()),
        }
    }

    fn insert(&mut self, [a, b, c]: [usize; 3]) {
        let mut add = [true; 3];
        let mut island = None;
        if let Some(found) = self.remove_edge(b, a) {
            add[0] = false;
            island = Some(found);
        }
        if let Some(found) = self.remove_edge(c, b) {
            add[1] = false;
            island = Some(match island {
                Some(current) if current != found => {
                    self.island_count -= 1;
                    self.combine(current, found)
                }
                Some(current) => current,
                None => found,
            });
        }
        if let Some(found) = self.remove_edge(a, c) {
            add[2] = false;
            island = Some(match island {
                Some(current) if current != found => {
                    self.island_count -= 1;
                    self.combine(current, found)
                }
                Some(current) => current,
                None => found,
            });
        }
        let island = island.unwrap_or_else(|| {
            let island = self.island_count;
            self.island_count += 1;
            island
        });
        for ((from, to), add) in [(a, b), (b, c), (c, a)].into_iter().zip(add) {
            if add {
                self.edges.push((from, to));
                self.islands.push(island);
            }
        }
    }

    fn remove_edge(&mut self, from: usize, to: usize) -> Option<usize> {
        let index = self.edges.iter().position(|&(a, b)| a == from && b == to)?;
        self.edges.remove(index);
        Some(self.islands.remove(index))
    }

    fn combine(&mut self, first: usize, second: usize) -> usize {
        let (first, second) = if second < first {
            (second, first)
        } else {
            (first, second)
        };
        for island in &mut self.islands {
            if *island == second {
                *island = first;
            } else if *island > second {
                *island -= 1;
            }
        }
        first
    }

    fn paths(self) -> impl Iterator<Item = MeshPolygon> {
        (0..self.island_count).filter_map(move |island| {
            let first = self
                .islands
                .iter()
                .position(|&candidate| candidate == island)?;
            let mut path = vec![self.edges[first].0, self.edges[first].1];
            let mut next = *path.last()?;
            let mut closed = false;
            for _ in 0..self.edges.len() {
                for index in 1..self.edges.len() {
                    if self.islands[index] == island && self.edges[index].0 == next {
                        next = self.edges[index].1;
                        if next == path[0] {
                            closed = true;
                            break;
                        }
                        path.push(next);
                        break;
                    }
                }
                if closed {
                    break;
                }
            }
            (closed && path.len() >= 3).then(|| MeshPolygon {
                normal: self.normal,
                vertices: path,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Vec3, compile, with_normals};

    #[test]
    fn coplanar_hull_triangles_keep_upstream_edge_insertion_winding() {
        let vertices = [
            Vec3::new(0., 0., 0.),
            Vec3::new(1., 0., 0.),
            Vec3::new(1., 1., 0.),
            Vec3::new(0., 1., 0.),
        ];
        let faces = [[0, 1, 2], [0, 2, 3]];
        let polygons = with_normals(compile(&vertices, &faces), &vertices);
        assert_eq!(polygons.len(), 1);
        assert_eq!(polygons[0].vertices, [0, 1, 2, 3]);
        assert_eq!(polygons[0].normal, Vec3::z());
    }
}
