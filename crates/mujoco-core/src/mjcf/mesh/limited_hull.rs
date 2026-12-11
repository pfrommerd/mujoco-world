use std::collections::BTreeMap;

use super::Vec3;

struct Facet {
    vertices: [usize; 3],
    normal: Vec3,
    offset: f64,
    outside: Vec<(usize, f64)>,
}

impl Facet {
    fn new(ids: [usize; 3], points: &[Vec3], inside: Vec3) -> Option<Self> {
        let [a, b, c] = ids.map(|id| points[id]);
        let mut normal = (b - a).cross(&(c - a)).try_normalize(0.)?;
        if normal.dot(&(inside - a)) > 0. {
            normal = -normal;
        }
        Some(Self {
            vertices: ids,
            normal,
            offset: -(a.x * normal.x + a.y * normal.y + a.z * normal.z),
            outside: Vec::new(),
        })
    }

    fn distance(&self, point: Vec3) -> f64 {
        self.offset + point.x * self.normal.x + point.y * self.normal.y + point.z * self.normal.z
    }

    fn edge(&self, opposite: usize) -> (usize, usize) {
        match opposite {
            0 => (self.vertices[1], self.vertices[2]),
            1 => (self.vertices[0], self.vertices[2]),
            _ => (self.vertices[0], self.vertices[1]),
        }
    }
}

pub(super) fn is_narrow(points: &[Vec3]) -> bool {
    let origin = points[0];
    let axis = points
        .iter()
        .map(|&point| point - origin)
        .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
        .unwrap();
    let width_squared = axis.norm_squared();
    let cross = points
        .iter()
        .map(|&point| axis.cross(&(point - origin)))
        .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
        .unwrap();
    // Parry determines dimensionality from the covariance of the normalized
    // vertices. Use the explicit facets for inputs near its rank cutoff.
    if cross.norm_squared() <= 1e-6 * width_squared * width_squared {
        return true;
    }
    let normal = cross.normalize();
    points
        .iter()
        .all(|&point| normal.dot(&(point - origin)).abs() <= 1e-3 * width_squared.sqrt())
}

pub(super) fn faces(points: &[Vec3], limit: usize) -> Result<Vec<[u32; 3]>, String> {
    let extrema = [0, 1, 2]
        .map(|axis| {
            let (mut min, mut max) = (0, 0);
            for i in 1..points.len() {
                if points[i][axis] < points[min][axis] {
                    min = i;
                }
                if points[i][axis] > points[max][axis] {
                    max = i;
                }
            }
            [min, max]
        })
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    let width = (0..3)
        .map(|axis| points[extrema[2 * axis + 1]][axis] - points[extrema[2 * axis]][axis])
        .fold(0., f64::max);
    let tolerance = 64. * f64::EPSILON * width;
    let mut simplex = vec![extrema[0], extrema[1]];
    let mut determinant = points[extrema[1]].x - points[extrema[0]].x;
    for dimension in [2, 3] {
        let score = |id: usize| {
            let a: Vec3 = points[simplex[0]] - points[id];
            let b = points[simplex[1]] - points[id];
            if dimension == 2 {
                (a.x * b.y - a.y * b.x).abs()
            } else {
                a.cross(&b).dot(&(points[simplex[2]] - points[id])).abs()
            }
        };
        let mut best = None;
        let mut best_score = 0.;
        for &id in &extrema {
            if !simplex.contains(&id) && score(id) > best_score {
                best = Some(id);
                best_score = score(id);
            }
        }
        let target = determinant * width;
        if best.is_none() || best_score < 0.001 * target {
            for id in 0..points.len() {
                if !simplex.contains(&id) && score(id) > best_score {
                    best = Some(id);
                    best_score = score(id);
                    if best_score > 0.01 * target {
                        break;
                    }
                }
            }
        }
        let id = best.ok_or("Cannot form an initial tetrahedron for the limited mesh hull")?;
        simplex.push(id);
        determinant = best_score;
    }
    // Qhull visits the initial vertices in descending insertion order when
    // assigning points to the simplex's opposite facets.
    simplex.reverse();
    let inside = simplex.iter().map(|&id| points[id]).sum::<Vec3>() / 4.;
    let mut facets: Vec<_> = (0..4)
        .filter_map(|i| {
            let mut ids = simplex.iter().copied().filter(|&id| id != simplex[i]);
            Facet::new(std::array::from_fn(|_| ids.next().unwrap()), points, inside)
        })
        .collect();
    if facets.len() != 4 {
        return Err("Degenerate initial tetrahedron for the limited mesh hull".into());
    }
    for id in 0..points.len() {
        if !simplex.contains(&id) {
            assign(id, points, &mut facets, tolerance);
        }
    }

    // Expand through the furthest point in the facet outside sets, as Q9 does.
    for _ in 4..limit {
        let Some((seed, apex, _)) = facets
            .iter()
            .enumerate()
            .flat_map(|(i, facet)| facet.outside.iter().map(move |&(id, depth)| (i, id, depth)))
            .reduce(|a, b| {
                if b.2 <= a.2 {
                    return a;
                }
                let same_plane = b.2 - a.2 <= tolerance
                    && a.0 != b.0
                    && (facets[a.0].offset - facets[b.0].offset).abs() <= tolerance
                    && (facets[a.0].normal - facets[b.0].normal).norm() <= 64. * f64::EPSILON;
                // Triangles on a shared plane represent one Qhull facet.
                // Keep its earlier outside point when only roundoff separates
                // their distances.
                if same_plane { a } else { b }
            })
        else {
            break;
        };
        let neighbors = adjacency(&facets);
        let mut visible = vec![false; facets.len()];
        let mut horizon_order = vec![seed];
        visible[seed] = true;
        let mut next = 0;
        while next < horizon_order.len() {
            let facet = horizon_order[next];
            for neighbor in neighbors[facet].into_iter().flatten() {
                if !visible[neighbor] && facets[neighbor].distance(points[apex]) > tolerance {
                    visible[neighbor] = true;
                    horizon_order.push(neighbor);
                }
            }
            next += 1;
        }
        let mut retained = Vec::new();
        let mut removed = Vec::new();
        for (facet, visible) in facets.into_iter().zip(&visible) {
            if *visible {
                removed.push(Some(facet));
            } else {
                removed.push(None);
                retained.push(facet);
            }
        }
        let first_new = retained.len();
        let mut reassign = Vec::new();
        for i in horizon_order {
            let facet = removed[i].take().unwrap();
            let mut replacement = first_new;
            for (slot, neighbor) in neighbors[i].into_iter().enumerate() {
                if neighbor.is_some_and(|index| !visible[index]) {
                    let (a, b) = facet.edge(slot);
                    if let Some(created) = Facet::new([apex, a, b], points, inside) {
                        replacement = retained.len();
                        retained.push(created);
                    }
                }
            }
            reassign.extend(
                facet
                    .outside
                    .into_iter()
                    .filter_map(|(id, _)| (id != apex).then_some((id, replacement))),
            );
        }
        let adjacency = adjacency(&retained);
        for (id, start) in reassign {
            assign_from(
                id,
                points,
                &mut retained,
                &adjacency,
                start,
                first_new,
                tolerance,
            );
        }
        facets = retained;
    }
    Ok(facets
        .into_iter()
        .map(|facet| {
            let mut face = facet.vertices;
            let [a, b, c] = face.map(|id| points[id]);
            if (b - a).cross(&(c - a)).dot(&facet.normal) < 0. {
                face.swap(1, 2);
            }
            face.map(|id| id as u32)
        })
        .collect())
}

fn adjacency(facets: &[Facet]) -> Vec<[Option<usize>; 3]> {
    let mut edges = BTreeMap::<_, (usize, usize)>::new();
    let mut neighbors = vec![[None; 3]; facets.len()];
    for (i, facet) in facets.iter().enumerate() {
        for slot in 0..3 {
            let (a, b) = facet.edge(slot);
            let key = (a.min(b), a.max(b));
            if let Some((other, other_slot)) = edges.remove(&key) {
                neighbors[i][slot] = Some(other);
                neighbors[other][other_slot] = Some(i);
            } else {
                edges.insert(key, (i, slot));
            }
        }
    }
    neighbors
}

fn assign_from(
    id: usize,
    points: &[Vec3],
    facets: &mut [Facet],
    adjacency: &[[Option<usize>; 3]],
    mut facet: usize,
    first_new: usize,
    tolerance: f64,
) {
    while let Some(current) = facets.get(facet) {
        let depth = current.distance(points[id]);
        if depth > tolerance {
            facets[facet].outside.push((id, depth));
            return;
        }
        if let Some(next) = adjacency[facet]
            .into_iter()
            .flatten()
            .find(|&next| next >= first_new && facets[next].distance(points[id]) > depth)
        {
            facet = next;
        } else {
            break;
        }
    }
    assign(id, points, &mut facets[first_new..], tolerance);
}

fn assign(id: usize, points: &[Vec3], facets: &mut [Facet], tolerance: f64) {
    for facet in facets {
        let distance = facet.distance(points[id]);
        if distance > tolerance {
            facet.outside.push((id, distance));
            return;
        }
    }
}
