use std::{collections::BTreeMap, f64::consts::PI};

use super::{MeshPolygon, Vec3};

/// Group hull triangles in the author's mesh frame, before principal-axis
/// rotation. Matching angular buckets can span several connected triangles.
pub(super) fn boundaries(vertices: &[Vec3], faces: &[[u32; 3]]) -> Vec<Vec<usize>> {
    const ANGLE_STEP: f64 = 0.01;
    let bin_index = |angle: f64| (angle / ANGLE_STEP).round() as i32;
    let mut buckets = BTreeMap::<_, Vec<_>>::new();
    for face in faces {
        let ids = face.map(|id| id as usize);
        let [a, b, c] = ids.map(|id| vertices[id]);
        let Some(normal) = (b - a).cross(&(c - a)).try_normalize(1e-15) else {
            continue;
        };
        let z = normal.z.clamp(-1., 1.);
        let bin = if z.abs() > 1. - 1e-7 {
            (0, if z < 0. { bin_index(PI) } else { 0 })
        } else {
            (
                bin_index((normal.y + 0.).atan2(normal.x + 0.)),
                bin_index(z.acos()),
            )
        };
        buckets.entry(bin).or_default().push(ids);
    }
    buckets.into_values().flat_map(boundary_paths).collect()
}

fn component(parents: &mut [usize], mut index: usize) -> usize {
    while parents[index] != index {
        let parent = parents[index];
        parents[index] = parents[parent];
        index = parent;
    }
    index
}

fn boundary_paths(faces: Vec<[usize; 3]>) -> Vec<Vec<usize>> {
    let mut parents: Vec<_> = (0..faces.len()).collect();
    let mut edges = BTreeMap::new();
    for (index, [a, b, c]) in faces.into_iter().enumerate() {
        for (side, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            if let Some((adjacent, _)) = edges.remove(&(to, from)) {
                let left = component(&mut parents, index);
                let right = component(&mut parents, adjacent);
                parents[left.max(right)] = left.min(right);
            } else {
                edges.insert((from, to), (index, side));
            }
        }
    }
    let mut islands = BTreeMap::<_, Vec<_>>::new();
    for ((from, to), (face, side)) in edges {
        islands
            .entry(component(&mut parents, face))
            .or_default()
            .push((face, side, from, to));
    }

    let mut paths = Vec::new();
    for mut boundary in islands.into_values() {
        boundary.sort_unstable();
        let Some(&(_, _, start, _)) = boundary.first() else {
            continue;
        };
        let mut path = Vec::with_capacity(boundary.len());
        let mut from = start;
        for _ in 0..boundary.len() {
            let Some(index) = boundary.iter().position(|edge| edge.2 == from) else {
                break;
            };
            let (_, _, _, to) = boundary.remove(index);
            path.push(from);
            if to == start {
                if path.len() >= 3 {
                    paths.push(path);
                }
                break;
            }
            from = to;
        }
    }
    paths
}

/// Compute the final normal after moving each boundary into the inertia frame.
pub(super) fn with_normals(paths: Vec<Vec<usize>>, vertices: &[Vec3]) -> Vec<MeshPolygon> {
    paths
        .into_iter()
        .map(|path| {
            let mut normal = Vec3::zeros();
            for (&first, &second) in path.iter().zip(path.iter().cycle().skip(1)) {
                let a = vertices[first];
                let b = vertices[second];
                normal.x += (a.y - b.y) * (a.z + b.z);
                normal.y += (a.z - b.z) * (a.x + b.x);
                normal.z += (a.x - b.x) * (a.y + b.y);
            }
            MeshPolygon {
                normal: normal.try_normalize(1e-14).unwrap_or_else(Vec3::x),
                vertices: path,
            }
        })
        .collect()
}
