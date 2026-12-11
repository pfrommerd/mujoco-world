use super::{Contact, Vec3, capsule::segment_parameters, project_triangle};

const EDGES: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];

pub(super) fn capsule_tetrahedron(
    endpoints: [Vec3; 2],
    vertices: [Vec3; 4],
    radii: [f64; 2],
    margin: f64,
    fallback: impl FnOnce() -> Option<Contact>,
) -> Option<Contact> {
    // Work in an element-relative frame so world offsets don't affect feature selection.
    let origin = vertices[0];
    let vertices = vertices.map(|vertex| vertex - origin);
    let [a, b] = endpoints.map(|endpoint| endpoint - origin);
    let [_, u, v, w] = vertices;
    if u.cross(&v).dot(&w).abs() <= 1e-6 * u.norm() * v.norm() * w.norm() {
        return fallback();
    }

    let faces: [[Vec3; 3]; 4] = std::array::from_fn(|i| {
        [
            vertices[(i + 1) % 4],
            vertices[(i + 2) % 4],
            vertices[(i + 3) % 4],
        ]
    });
    let normals: [Vec3; 4] = std::array::from_fn(|i| {
        let [p, q, r] = faces[i];
        let normal = (q - p).cross(&(r - p)).normalize();
        if normal.dot(&(vertices[i] - p)) > 0. {
            -normal
        } else {
            normal
        }
    });
    let offsets: [f64; 4] = std::array::from_fn(|i| normals[i].dot(&faces[i][0]));
    let signed =
        |point: Vec3| std::array::from_fn::<_, 4, _>(|i| normals[i].dot(&point) - offsets[i]);
    let sa = signed(a);
    let sb = signed(b);
    let (mut enter, mut exit) = (0_f64, 1_f64);
    for (&from, &to) in sa.iter().zip(&sb) {
        if from > 0. && to > 0. {
            (enter, exit) = (1., 0.);
        } else if from > 0. {
            enter = enter.max(from / (from - to));
        } else if to > 0. {
            exit = exit.min(from / (from - to));
        }
    }

    let direction = b - a;
    let separating_axis = || separation_axis([a, b], vertices, normals, sa, sb);
    let (p, normal, length) = if enter > exit {
        let mut best = Nearest::default();
        let mut face = 0;
        for (i, triangle) in faces.into_iter().enumerate() {
            if sa[i] <= 0. && sb[i] <= 0. {
                continue;
            }
            let candidate = nearest_to_triangle([a, b], triangle);
            if candidate.distance_squared < best.distance_squared {
                best = candidate;
                face = i;
            }
        }

        let distance = best.distance_squared.sqrt();
        let normal = match best.feature {
            TriangleFeature::Face => -normals[face],
            TriangleFeature::Edge(index) => {
                let triangle = faces[face];
                let edge = triangle[(index + 1) % 3] - triangle[index];
                let normal = direction.cross(&edge).normalize();
                let centroid = (u + v + w) * 0.25;
                if normal.dot(&(centroid - best.triangle)) < 0. {
                    -normal
                } else {
                    normal
                }
            }
            TriangleFeature::Other => {
                let scale_squared = [u, v, w, a, b]
                    .map(|point| point.norm_squared())
                    .into_iter()
                    .fold(0., f64::max);
                if best.distance_squared > 1e-24 * scale_squared {
                    (best.triangle - best.segment) / distance
                } else {
                    separating_axis().normal
                }
            }
        };
        (best.segment, normal, distance)
    } else {
        let axis = separating_axis();
        let point = if let Some([i, j]) = axis.edge {
            let [first, second] =
                segment_parameters(a - vertices[i], direction, vertices[j] - vertices[i]);
            let [s, _] = first.expect("segments always have closest points");
            let t = second.map_or(s, |[second, _]| 0.5 * (s + second));
            a + t * direction
        } else {
            let (da, db) = (axis.normal.dot(&a), axis.normal.dot(&b));
            if da > db {
                a
            } else if db > da {
                b
            } else {
                a + 0.5 * (enter + exit) * direction
            }
        };
        (point, axis.normal, -axis.depth)
    };

    let distance = length - radii[0] - radii[1];
    (distance < margin).then_some(Contact {
        point: origin + p + (radii[0] + 0.5 * distance) * normal,
        normal,
        distance,
    })
}

struct Axis {
    normal: Vec3,
    depth: f64,
    edge: Option<[usize; 2]>,
}

fn separation_axis(
    [a, b]: [Vec3; 2],
    vertices: [Vec3; 4],
    normals: [Vec3; 4],
    sa: [f64; 4],
    sb: [f64; 4],
) -> Axis {
    let mut best = Axis {
        normal: -normals[0],
        depth: -sa[0].min(sb[0]),
        edge: None,
    };
    for i in 1..4 {
        let depth = -sa[i].min(sb[i]);
        if depth < best.depth {
            best = Axis {
                normal: -normals[i],
                depth,
                edge: None,
            };
        }
    }
    let direction = b - a;
    for edge @ [i, j] in EDGES {
        let side = vertices[j] - vertices[i];
        let normal = direction.cross(&side);
        let length_squared = normal.norm_squared();
        if length_squared <= 1e-15 * direction.norm_squared() * side.norm_squared() {
            continue;
        }
        let normal = normal / length_squared.sqrt();
        let (a_projection, b_projection) = (normal.dot(&a), normal.dot(&b));
        let (min, max) = vertices
            .iter()
            .map(|vertex| normal.dot(vertex))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), value| {
                (min.min(value), max.max(value))
            });
        let exits = [
            (max - a_projection.min(b_projection), -normal),
            (a_projection.max(b_projection) - min, normal),
        ];
        for (depth, normal) in exits {
            if depth < best.depth {
                best = Axis {
                    normal,
                    depth,
                    edge: Some(edge),
                };
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
enum TriangleFeature {
    Other,
    Face,
    Edge(usize),
}

struct Nearest {
    segment: Vec3,
    triangle: Vec3,
    distance_squared: f64,
    feature: TriangleFeature,
}

impl Default for Nearest {
    fn default() -> Self {
        Self {
            segment: Vec3::zeros(),
            triangle: Vec3::zeros(),
            distance_squared: f64::INFINITY,
            feature: TriangleFeature::Other,
        }
    }
}

fn nearest_to_triangle([a, b]: [Vec3; 2], triangle: [Vec3; 3]) -> Nearest {
    let mut best = Nearest::default();
    let mut consider = |segment: Vec3, triangle: Vec3, feature| {
        let distance_squared = (segment - triangle).norm_squared();
        if distance_squared < best.distance_squared {
            best = Nearest {
                segment,
                triangle,
                distance_squared,
                feature,
            };
        }
    };
    for point in [a, b] {
        let (projection, weights) = project_triangle(point, triangle);
        let feature = if weights.iter().all(|&weight| weight > 0.) {
            TriangleFeature::Face
        } else {
            TriangleFeature::Other
        };
        consider(point, projection, feature);
    }

    let direction = b - a;
    if a != b {
        for index in 0..3 {
            let start = triangle[index];
            let edge = triangle[(index + 1) % 3] - start;
            let parameters = segment_parameters(a - start, direction, edge);
            for [s, t] in parameters.into_iter().flatten() {
                let feature = if parameters[1].is_none() && s > 0. && s < 1. && t > 0. && t < 1. {
                    TriangleFeature::Edge(index)
                } else {
                    TriangleFeature::Other
                };
                consider(a + s * direction, start + t * edge, feature);
            }
        }
    }
    best
}
