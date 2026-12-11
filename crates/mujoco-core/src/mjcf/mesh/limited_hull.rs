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

    // Face ids remain stable. Queue only the deepest outside point per
    // face and discard stale entries lazily when a face is retired.
    let mut neighbors = adjacency(&facets);
    let mut retired = vec![false; 4];
    let mut queue = std::collections::BinaryHeap::new();
    let candidate = |(i, facet): (usize, &Facet)| {
        facet
            .outside
            .iter()
            .copied()
            .reduce(|a, b| if b.1 > a.1 { b } else { a })
            .map(|(id, distance)| (distance.to_bits(), std::cmp::Reverse(i), id))
    };
    queue.extend(facets.iter().enumerate().filter_map(candidate));
    let mut inserted = 4;
    while inserted < limit {
        let Some((bits, std::cmp::Reverse(seed), apex)) = queue.pop() else {
            break;
        };
        if retired[seed] {
            continue;
        }
        // Qhull treats coplanar triangles as one facet during expansion.
        // At a vertex cap, even a one-ulp difference can otherwise change
        // which part of the object is kept. Prefer the older outside set.
        let mut seed = seed;
        let mut apex = apex;
        if limit < points.len() {
            let plane = &facets[seed];
            let depth = f64::from_bits(bits);
            let mut pending = vec![(bits, std::cmp::Reverse(seed), apex)];
            while let Some(&(other_bits, std::cmp::Reverse(other), id)) = queue.peek() {
                if depth - f64::from_bits(other_bits) > tolerance {
                    break;
                }
                let item = queue.pop().unwrap();
                if retired[other] {
                    continue;
                }
                pending.push(item);
                if other < seed
                    && (facets[other].offset - plane.offset).abs() <= tolerance
                    && (facets[other].normal - plane.normal).norm() <= 64. * f64::EPSILON
                {
                    seed = other;
                    apex = id;
                }
            }
            queue.extend(pending.into_iter().filter(|item| item.1.0 != seed));
        }
        inserted += 1;
        let mut visible = vec![seed];
        retired[seed] = true;
        let mut next = 0;
        while next < visible.len() {
            let i = visible[next];
            for j in neighbors[i].into_iter().flatten() {
                if !retired[j] && facets[j].distance(points[apex]) > tolerance {
                    retired[j] = true;
                    visible.push(j);
                }
            }
            next += 1;
        }
        // Stitch the new cone to the horizon and pair the two new
        // edges incident to the apex by their opposite endpoint.
        let first_new = facets.len();
        let mut edges = BTreeMap::<usize, (usize, usize)>::new();
        let mut reassign = Vec::new();
        for i in visible {
            let mut replacement = first_new;
            for (slot, other) in neighbors[i].into_iter().enumerate() {
                let j = other.ok_or("Open mesh hull")?;
                if retired[j] {
                    continue;
                }
                let (a, b) = facets[i].edge(slot);
                let created =
                    Facet::new([apex, a, b], points, inside).ok_or("Degenerate mesh hull edge")?;
                let new = facets.len();
                let reverse = neighbors[j]
                    .iter()
                    .position(|n| *n == Some(i))
                    .ok_or("Invalid mesh hull adjacency")?;
                neighbors[j][reverse] = Some(new);
                neighbors.push([Some(j), None, None]);
                facets.push(created);
                retired.push(false);
                replacement = new;
                for (vertex, slot) in [(b, 1), (a, 2)] {
                    if let Some((k, t)) = edges.remove(&vertex) {
                        neighbors[k][t] = Some(new);
                        neighbors[new][slot] = Some(k);
                    } else {
                        edges.insert(vertex, (new, slot));
                    }
                }
            }
            reassign.extend(
                std::mem::take(&mut facets[i].outside)
                    .into_iter()
                    .filter_map(|(id, _)| (id != apex).then_some((id, replacement))),
            );
        }
        if !edges.is_empty() || facets.len() == first_new {
            return Err("Invalid mesh hull horizon".into());
        }
        for (id, start) in reassign {
            assign_from(
                id,
                points,
                &mut facets,
                &neighbors,
                start,
                first_new,
                tolerance,
            );
        }
        queue.extend(
            facets
                .iter()
                .enumerate()
                .skip(first_new)
                .filter_map(candidate),
        );
    }
    Ok(facets
        .into_iter()
        .zip(retired)
        .filter_map(|(facet, removed)| (!removed).then_some(facet))
        .map(|facet| {
            let mut face = facet.vertices;
            let [a, b, c] = face.map(|id| points[id]);
            if (b - a).cross(&(c - a)).dot(&facet.normal) < 0. {
                // Use the same index swap as the Qhull export. The starting
                // vertex affects the order of clipped contacts.
                face.swap(0, 1);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_hull_is_closed_and_contains_every_input() {
        let mut points = Vec::new();
        for i in 0..400 {
            let z = 2. * (i as f64 + 0.5) / 400. - 1.;
            let angle = 2.399963229728653 * i as f64;
            let radius = (1. - z * z).sqrt();
            let vertex = Vec3::new(radius * angle.cos(), radius * angle.sin(), z);
            points.extend([vertex, vertex * 0.4, vertex]);
        }
        for limit in [4, 17, points.len()] {
            let triangles = faces(&points, limit).unwrap();
            assert_eq!(triangles.len(), 2 * limit.min(400) - 4);
            let mut edges = BTreeMap::new();
            for face in triangles {
                let [a, b, c] = face.map(|id| points[id as usize]);
                let normal = (b - a).cross(&(c - a)).normalize();
                if limit == points.len() {
                    assert!(points.iter().all(|p| normal.dot(&(p - a)) <= 1e-12));
                }
                for i in 0..3 {
                    let edge = (face[i], face[(i + 1) % 3]);
                    assert!(edges.insert(edge, ()).is_none());
                }
            }
            assert!(edges.keys().all(|&(i, j)| edges.contains_key(&(j, i))));
        }
    }
}
