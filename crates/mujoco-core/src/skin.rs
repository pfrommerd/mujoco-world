use nalgebra::Vector3;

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

/// Compiled skin topology and bind poses.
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

/// The first skin triangle along a ray and its nearest vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinHit {
    /// Parameter t in origin + t * direction.
    pub distance: f64,
    pub triangle: usize,
    pub vertex: usize,
    pub normal: [f64; 3],
}

impl Skin {
    /// Cast a two-sided ray against world-space vertex positions.
    /// Equal distances retain the first triangle or vertex in face order.
    pub fn ray(
        &self,
        vertices: &[[f32; 3]],
        origin: [f64; 3],
        direction: [f64; 3],
    ) -> Result<Option<SkinHit>, String> {
        if vertices.len() != self.vertices.len() {
            return Err("Skin vertex count does not match the deformed buffer".into());
        }
        let origin = Point::from(origin);
        let direction = Point::from(direction);
        let norm = direction.norm();
        if !origin.iter().all(|v| v.is_finite()) || !norm.is_finite() || norm < 1e-15 {
            return Err("Skin ray requires finite inputs and a nonzero direction".into());
        }
        let mut best: Option<SkinHit> = None;
        // The upstream skin bounding-box test uses a ray-sphere quadratic.
        let passes_direction_cutoff = direction.norm_squared() >= 1e-15;
        let basis = triangle_ray_basis(direction);
        for (triangle, &face) in self.triangles.iter().enumerate() {
            if face.iter().any(|&id| id >= vertices.len()) {
                return Err("Skin triangle references a missing vertex".into());
            }
            if !passes_direction_cutoff {
                continue;
            }
            let points = face.map(|id| Point::from(vertices[id].map(f64::from)));
            let Some((distance, normal)) = triangle_hit_with_basis(origin, direction, basis, points)
            else {
                continue;
            };
            if best.is_some_and(|hit| hit.distance <= distance) {
                continue;
            }
            let intersection = origin + direction * distance;
            let distances = points.map(|p| (p - intersection).norm_squared());
            let nearest = (0..3)
                .min_by(|&a, &b| distances[a].total_cmp(&distances[b]))
                .unwrap();
            best = Some(SkinHit {
                distance,
                triangle,
                vertex: face[nearest],
                normal: normal.into(),
            });
        }
        Ok(best)
    }
}

#[test]
fn skin_ray_uses_deformed_positions_and_face_order() {
    let mut skin = Skin {
        name: String::new(),
        vertices: vec![[0.; 3]; 6],
        triangles: vec![[0, 1, 2], [4, 3, 5], [3, 4, 5]],
        texcoords: vec![],
        bones: vec![],
        group: 0,
        rgba: [1.; 4],
        material: None,
        inflate: 0.,
    };
    let vertices = [
        [0., 0., 0.],
        [2., 0., 0.],
        [0., 2., 0.],
        [0., 0., 1.],
        [2., 0., 1.],
        [0., 2., 1.],
    ];
    let down = [0., 0., -2.];
    let hit = skin.ray(&vertices, [1., 0., 3.], down).unwrap().unwrap();
    assert_eq!((hit.distance, hit.triangle, hit.vertex), (1., 1, 4));
    assert_eq!(
        skin.ray(&vertices, [0., 1.9, -1.], [0., 0., 1.])
            .unwrap()
            .unwrap()
            .vertex,
        2
    );
    assert_eq!(skin.ray(&vertices, [2., 2., 3.], down).unwrap(), None);
    assert_eq!(
        skin.ray(&vertices, [0.2, 0.3, 3.], [0., 0., -1e-8])
            .unwrap(),
        None
    );
    assert!(skin.ray(&vertices, [0.; 3], [0.; 3]).is_err());
    assert!(skin.ray(&vertices, [0.; 3], [f64::MAX; 3]).is_err());

    #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
    if let Some(path) = std::env::var_os("MUJOCO_CORE_LIBRARY") {
        type RaySkin = unsafe extern "C" fn(
            i32,
            i32,
            *const i32,
            *const f32,
            *const f64,
            *const f64,
            *mut i32,
        ) -> f64;
        let library = unsafe { libloading::Library::new(path) }.unwrap();
        let native = unsafe { library.get::<RaySkin>(b"mju_raySkin") }.unwrap();
        let faces: Vec<i32> = skin
            .triangles
            .iter()
            .flatten()
            .map(|&index| index as i32)
            .collect();
        for (origin, direction) in [
            ([1., 0., 3.], down),
            ([0.2, 0.3, 3.], [0.03, 0.04, -2.]),
            ([0.2, 0.3, -1.], [0., 0., 1.]),
            ([0.1, 0.5, 0.5], [0., 0., 1.]),
            ([2., 2., 3.], down),
            ([0.2, 0.3, 3.], [0., 0., -1e-8]),
        ] {
            let mut vertex = -1;
            let expected = unsafe {
                native(
                    skin.triangles.len() as i32,
                    vertices.len() as i32,
                    faces.as_ptr(),
                    vertices.as_ptr().cast(),
                    origin.as_ptr(),
                    direction.as_ptr(),
                    &mut vertex,
                )
            };
            let actual = skin.ray(&vertices, origin, direction).unwrap();
            if expected >= 0. {
                let actual = actual.unwrap();
                assert_eq!(actual.vertex, vertex as usize);
                assert!((actual.distance - expected).abs() < 1e-12);
            } else {
                assert_eq!(actual, None);
            }
        }
    }
    assert!(skin.ray(&vertices[..5], [0.; 3], down).is_err());
    skin.triangles.push([0, 1, 6]);
    assert!(skin.ray(&vertices, [0.; 3], down).is_err());
}

type Point = Vector3<f64>;

pub(crate) fn triangle_ray_basis(direction: Point) -> [Point; 2] {
    let axis = direction.abs().imax();
    let mut basis = Point::repeat(1.);
    basis[axis] = 0.;
    let unit = direction.normalize();
    let second = (basis - unit * unit.dot(&basis)).normalize();
    let first = second.cross(&unit).normalize();
    [first, second]
}

pub(crate) fn triangle_hit_with_basis(
    origin: Point,
    direction: Point,
    [first, second]: [Point; 2],
    [a, b, c]: [Point; 3],
) -> Option<(f64, Point)> {
    const MIN_VALUE: f64 = 1e-15;
    let normal = (a - c).cross(&(b - c));
    let denominator = normal.dot(&direction);
    // MuJoCo rejects triangles whose area projected perpendicular to the ray
    // is too small, independently of the ray direction's magnitude.
    if denominator.abs() < MIN_VALUE {
        return None;
    }
    let project = |p: Point| {
        let offset = p - origin;
        nalgebra::Vector2::new(first.dot(&offset), second.dot(&offset))
    };
    let [pa, pb, pc] = [a, b, c].map(project);
    let left = pa - pc;
    let right = pb - pc;
    let determinant = left.perp(&right);
    if determinant.abs() < MIN_VALUE {
        return None;
    }
    let weight_a = (-pc).perp(&right) / determinant;
    let weight_b = left.perp(&(-pc)) / determinant;
    if weight_a < 0. || weight_b < 0. || weight_a + weight_b > 1. {
        return None;
    }
    let distance = normal.dot(&(c - origin)) / denominator;
    (distance >= 0.).then(|| (distance, normal.normalize()))
}
