//! Position-stage rangefinders and intersections with the compiled geom surfaces.

use super::{Data, Model, ObjectType, Pose, Sensor, Vec3};
use crate::{
    HeightField, Mesh, Shape, Site,
    mjcf::{MeshRayNode, MeshRayNodeKind},
    sensor::RangeField,
};

const MIN_VALUE: f64 = 1e-15;

pub(in crate::dynamics) fn segment_hits_geom(
    model: &Model,
    id: usize,
    pose: &Pose,
    a: Vec3,
    b: Vec3,
) -> bool {
    let geom = &model.geoms[id];
    let ray = Ray {
        origin: a + 1e-5 * (b - a),
        direction: (1. - 2e-5) * (b - a),
    }
    .in_frame(pose);
    let hit = match geom.shape {
        Shape::Plane => {
            let p = pose.inverse_transform_point(&a.into()).z;
            let q = pose.inverse_transform_point(&b.into()).z;
            return p * q <= 0. && p.abs().max(q.abs()) > 1e-5;
        }
        Shape::Mesh(mesh) => ray.geom_mesh(model, mesh, geom.size),
        Shape::HeightField(_) => None,
        shape => ray.primitive(shape, geom.size),
    };
    hit.is_some_and(|hit| hit.distance <= 1.)
}

#[derive(Clone, Copy)]
struct Ray {
    origin: Vec3,
    direction: Vec3,
}

#[derive(Clone, Copy)]
struct Hit {
    distance: f64,
    normal: Vec3,
}

fn keep_nearer(closest: &mut Option<Hit>, distance: f64, normal: Vec3) {
    if distance >= 0. && closest.is_none_or(|hit| distance < hit.distance) {
        *closest = Some(Hit { distance, normal });
    }
}

impl Data {
    pub(super) fn sample_rangefinder(&self, model: &Model, sensor: &Sensor, output: &mut [f64]) {
        let fields = sensor.int_parameters[0];
        let pixel_width = RangeField::selected(fields).map(RangeField::width).sum();
        let id = sensor.object.id;
        if sensor.object.kind == ObjectType::Site {
            let pose = self.site_poses[id];
            let ray = Ray {
                origin: pose.translation.vector,
                direction: pose.rotation * Vec3::z(),
            };
            let hit = self.cast_range_ray(model, ray, model.sites[id].body);
            write_pixel(output, fields, ray, hit, None);
            return;
        }

        let camera = &model.cameras[id];
        let pose = model.camera_pose(&self.body_poses, &self.view_centers, id);
        let position = pose.translation.vector;
        let axis = pose.rotation * Vec3::z();
        let [width, height] = camera.resolution.map(f64::from);
        let [sx, sy] = camera.intrinsics.sensor_size;
        let [fx, fy, cx, cy] = if camera.orthographic {
            [width / 2., height / 2., width / 2., height / 2.]
        } else if sx != 0. && sy != 0. {
            let [fx, fy] = camera.intrinsics.focal_length;
            let [cx, cy] = camera.intrinsics.principal_point;
            [
                f64::from(fx / sx * width as f32),
                f64::from(fy / sy * height as f32),
                f64::from(cx / sx * width as f32),
                f64::from(cy / sy * height as f32),
            ]
        } else {
            let focal = 0.5 * height / (camera.fovy * std::f64::consts::PI / 360.).tan();
            [focal, focal, width / 2., height / 2.]
        };
        let columns = camera.resolution[0] as usize;
        let pixel = |i| {
            let x = ((i % columns) as f64 + 0.5 - cx) / fx;
            let y = -((i / columns) as f64 + 0.5 - cy) / fy;
            (x, y)
        };
        let camera_frame = Some((position, axis));
        if camera.orthographic {
            for (i, output) in output.chunks_exact_mut(pixel_width).enumerate() {
                let (x, y) = pixel(i);
                let ray = Ray {
                    origin: position + pose.rotation * (Vec3::new(x, y, 0.) * (camera.fovy / 2.)),
                    direction: -axis,
                };
                let hit = self.cast_range_ray(model, ray, camera.body);
                write_pixel(output, fields, ray, hit, camera_frame);
            }
        } else {
            let directions: Vec<_> = (0..output.len() / pixel_width)
                .map(|i| {
                    let (x, y) = pixel(i);
                    (pose.rotation * Vec3::new(x, y, -1.)).normalize().into()
                })
                .collect();
            let hits = self.multi_ray(
                model,
                position.into(),
                &directions,
                crate::RayOptions {
                    exclude_body: Some(camera.body),
                    ..Default::default()
                },
                1e10,
            );
            for ((output, direction), hit) in output
                .chunks_exact_mut(pixel_width)
                .zip(directions)
                .zip(hits)
            {
                let ray = Ray {
                    origin: position,
                    direction: direction.into(),
                };
                let hit = hit.map(|hit| Hit {
                    distance: hit.distance,
                    normal: hit.normal.into(),
                });
                write_pixel(output, fields, ray, hit, camera_frame);
            }
        }
    }

    fn cast_range_ray(&self, model: &Model, ray: Ray, exclude_body: usize) -> Option<Hit> {
        self.ray(
            model,
            ray.origin.into(),
            ray.direction.into(),
            crate::RayOptions {
                exclude_body: Some(exclude_body),
                ..Default::default()
            },
        )
        .map(|hit| Hit {
            distance: hit.distance,
            normal: hit.normal.into(),
        })
    }

    pub(crate) fn ray(
        &self,
        model: &Model,
        origin: [f64; 3],
        direction: [f64; 3],
        options: crate::RayOptions,
    ) -> Option<crate::RayHit> {
        let ray = Ray {
            origin: origin.into(),
            direction: direction.into(),
        };
        self.cast_candidates(model, ray, self.ray_candidates(model, options), true)
    }

    pub(crate) fn ray_geom(
        &self,
        model: &Model,
        id: usize,
        origin: [f64; 3],
        direction: [f64; 3],
    ) -> Result<Option<crate::RayHit>, String> {
        if id >= model.geoms.len() {
            return Err("Invalid geom ID".into());
        }
        Ok(self.cast_candidates(
            model,
            Ray {
                origin: origin.into(),
                direction: direction.into(),
            },
            std::iter::once(id),
            false,
        ))
    }

    pub(crate) fn ray_flex(
        &self,
        model: &Model,
        id: usize,
        origin: [f64; 3],
        direction: [f64; 3],
        options: crate::FlexRayOptions,
    ) -> Result<Option<crate::FlexRayHit>, String> {
        let flex = model.flexes.get(id).ok_or("Invalid flex ID")?;
        let vertices = self
            .flex_positions
            .get(flex.info.vertices.clone())
            .ok_or("Flex positions unavailable. Call forward first")?;
        let dim = flex.info.dimension as usize;
        let radius = flex.info.radius;
        let ray = Ray {
            origin: origin.into(),
            direction: direction.into(),
        };
        let Some((&first, rest)) = vertices.split_first() else {
            return Ok(None);
        };
        let (min, max) = rest.iter().fold((first, first), |(min, max), vertex| {
            (min.inf(vertex), max.sup(vertex))
        });
        let pad = Vec3::repeat(radius);
        let (min, max) = (min - pad, max + pad);
        let bounds = Ray {
            origin: ray.origin - (min + max) * 0.5,
            ..ray
        };
        if bounds
            .box_faces((max - min) * 0.5)
            .iter()
            .all(Option::is_none)
        {
            return Ok(None);
        }
        let skin = dim > 1 && options.skin;
        let mut best: Option<crate::FlexRayHit> = None;
        let mut record = |hit: Hit, vertex| {
            if best.is_none_or(|old| hit.distance < old.distance) {
                best = Some(crate::FlexRayHit {
                    vertex,
                    distance: hit.distance,
                    normal: hit.normal.into(),
                });
            }
        };
        if (options.edges || skin) && !flex.info.edges.is_empty() {
            for &[i, j] in &flex.info.edges {
                let (a, b) = (vertices[i], vertices[j]);
                let axis = b - a;
                let rotation = nalgebra::UnitQuaternion::rotation_between(&Vec3::z(), &axis)
                    .unwrap_or_default();
                let local = Ray {
                    origin: rotation.inverse_transform_vector(&(ray.origin - (a + b) * 0.5)),
                    direction: rotation.inverse_transform_vector(&ray.direction),
                };
                if let Some(mut hit) = local.revolution(radius, axis.norm() * 0.5, true) {
                    hit.normal = rotation * hit.normal;
                    let p = ray.at(hit.distance);
                    record(
                        hit,
                        if (p - a).norm_squared() < (p - b).norm_squared() {
                            i
                        } else {
                            j
                        },
                    );
                }
            }
        } else if options.vertices && !skin {
            for (i, &center) in vertices.iter().enumerate() {
                let local = Ray {
                    origin: ray.origin - center,
                    ..ray
                };
                if let Some(hit) = local.sphere(radius) {
                    record(hit, i);
                }
            }
        }
        if dim > 1 && (options.faces || skin) {
            let basis = crate::skin::triangle_ray_basis(ray.direction);
            let faces = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
            for (e, element) in flex.elements.chunks_exact(dim + 1).enumerate() {
                if dim == 3
                    && (if skin {
                        flex.layers[e] > 0
                    } else {
                        flex.layers[e] != options.layer
                    })
                {
                    continue;
                }
                for face in &faces[..if dim == 2 { 1 } else { 4 }] {
                    let ids = face.map(|i| element[i]);
                    let points = ids.map(|i| vertices[i]);
                    if let Some(hit) = ray.triangle(basis, points) {
                        let p = ray.at(hit.distance);
                        let d = points.map(|v| (v - p).norm_squared());
                        let nearest = if d[0] <= d[1] && d[0] <= d[2] {
                            0
                        } else if d[1] <= d[2] {
                            1
                        } else {
                            2
                        };
                        record(hit, ids[nearest]);
                    }
                }
            }
        }
        Ok(best)
    }

    pub(crate) fn multi_ray(
        &self,
        model: &Model,
        origin: [f64; 3],
        directions: &[[f64; 3]],
        options: crate::RayOptions,
        cutoff: f64,
    ) -> Vec<Option<crate::RayHit>> {
        let origin = Vec3::from(origin);
        let spheres: Vec<_> = model
            .body_bvh
            .iter()
            .enumerate()
            .map(|(body, bvh)| {
                bvh.nodes.first().map(|root| {
                    let [x, y, z, hx, hy, hz] = root.bounds;
                    let frame = self.body_poses[body] * model.bodies[body].inertial_pose();
                    let center = frame.transform_point(&Vec3::new(x, y, z).into()).coords;
                    (origin - center, hx * hx + hy * hy + hz * hz)
                })
            })
            .collect();
        let candidates: Vec<_> = self
            .ray_candidates(model, options)
            .filter_map(|id| {
                let geom = &model.geoms[id];
                if spheres[geom.body].is_none() {
                    return Some((id, None));
                }
                let pose = &self.geom_poses[id];
                let (bounds, radius) = model.geom_bounds(id);
                if radius > 0. && (pose.translation.vector - origin).norm() > cutoff + radius {
                    return None;
                }
                Some((id, ray_angle_bounds(origin, pose, bounds)))
            })
            .collect();
        let mut body_hits = vec![true; spheres.len()];
        directions
            .iter()
            .map(|&direction| {
                let direction = Vec3::from(direction);
                if direction.norm() < MIN_VALUE {
                    return None;
                }
                for (hit, sphere) in body_hits.iter_mut().zip(&spheres) {
                    *hit = sphere.is_none_or(|(offset, radius_squared)| {
                        Ray {
                            origin: offset,
                            direction,
                        }
                        .sphere_distance(radius_squared)
                        .is_some()
                    });
                }
                let [azimuth, elevation] = ray_angles(direction);
                let candidates = candidates.iter().filter_map(|&(id, bounds)| {
                    let in_bounds = bounds.is_none_or(|[az_min, el_min, az_max, el_max]| {
                        let center = (az_min + az_max) * 0.5;
                        let delta = azimuth - center;
                        let delta = if delta > std::f64::consts::PI {
                            delta - std::f64::consts::TAU
                        } else if delta < -std::f64::consts::PI {
                            delta + std::f64::consts::TAU
                        } else {
                            delta
                        };
                        (el_min..=el_max).contains(&elevation)
                            && delta.abs() <= (az_max - az_min) * 0.5
                    });
                    (body_hits[model.geoms[id].body] && in_bounds).then_some(id)
                });
                self.cast_candidates(model, Ray { origin, direction }, candidates, false)
            })
            .collect()
    }

    fn ray_candidates<'a>(
        &self,
        model: &'a Model,
        options: crate::RayOptions,
    ) -> impl Iterator<Item = usize> + 'a {
        model
            .geoms
            .iter()
            .enumerate()
            .filter_map(move |(index, geom)| {
                let exclude = Some(geom.body) == options.exclude_body
                    || (!options.include_static && model.bodies[geom.body].weld == 0)
                    || options
                        .geom_group
                        .is_some_and(|groups| !groups[(geom.group as i32).clamp(0, 5) as usize])
                    || geom
                        .material
                        .map_or(geom.rgba[3], |id| model.materials[id].rgba[3])
                        == 0.;
                (!exclude).then_some(index)
            })
    }

    fn cast_candidates(
        &self,
        model: &Model,
        ray: Ray,
        candidates: impl Iterator<Item = usize>,
        cull_by_geom_sphere: bool,
    ) -> Option<crate::RayHit> {
        let normalized = cull_by_geom_sphere.then(|| {
            let length = ray.direction.norm();
            (ray.direction / length, length)
        });
        let mut closest: Option<crate::RayHit> = None;
        for index in candidates {
            let geom = &model.geoms[index];
            let pose = &self.geom_poses[index];
            if let Some((direction, length)) = normalized
                && geom.sdf.is_none()
            {
                let radius = model.geom_bounds(index).1;
                if radius > 0. {
                    let offset = pose.translation.vector - ray.origin;
                    let projection = offset.dot(&direction);
                    let padded = radius + 1e-12 * (projection.abs() + radius);
                    if projection + padded < 0.
                        || closest.is_some_and(|hit| projection - padded > hit.distance * length)
                        || (offset - projection * direction).norm_squared() > padded * padded
                    {
                        continue;
                    }
                }
            }
            let local = ray.in_frame(pose);
            let hit = if let Some(surface) = &geom.sdf {
                local.sdf(surface, geom.size)
            } else {
                match geom.shape {
                    Shape::Mesh(id) => local.geom_mesh(model, id, geom.size),
                    Shape::HeightField(id) => local.heightfield(&model.heightfields[id]),
                    shape => local.primitive(shape, geom.size),
                }
            };
            if let Some(hit) = hit
                && hit.distance >= 0.
                && closest.is_none_or(|current: crate::RayHit| hit.distance < current.distance)
            {
                closest = Some(crate::RayHit {
                    geom: index,
                    distance: hit.distance,
                    normal: (pose.rotation * hit.normal).into(),
                });
            }
        }
        closest
    }
}

fn ray_angles(vector: Vec3) -> [f64; 2] {
    [vector.y.atan2(vector.x), vector.xy().norm().atan2(vector.z)]
}

fn ray_angle_bounds(origin: Vec3, pose: &Pose, aabb: [f64; 6]) -> Option<[f64; 4]> {
    let [x, y, z, hx, hy, hz] = aabb;
    let center = Vec3::new(x, y, z);
    let half = Vec3::new(hx, hy, hz);
    let local = pose.inverse_transform_point(&origin.into()).coords - center;
    if local.abs().iter().zip(half.iter()).all(|(x, h)| x <= h) {
        return None;
    }

    let (mut min, mut max) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for dx in [-hx, hx] {
        for dy in [-hy, hy] {
            for dz in [-hz, hz] {
                let corner = pose.transform_point(&(center + Vec3::new(dx, dy, dz)).into());
                for (axis, angle) in ray_angles(corner.coords - origin).into_iter().enumerate() {
                    min[axis] = min[axis].min(angle);
                    max[axis] = max[axis].max(angle);
                }
            }
        }
    }
    let distance = (pose.transform_point(&center.into()).coords - origin).norm();
    if distance > MIN_VALUE {
        let margin = half.max().atan2(distance);
        for axis in 0..2 {
            min[axis] -= margin;
            max[axis] += margin;
        }
    }
    // A range crossing the azimuth seam cannot safely cull rays.
    if (0..2).any(|axis| max[axis] - min[axis] > std::f64::consts::PI) {
        return None;
    }
    Some([min[0], min[1], max[0], max[1]])
}

fn write_pixel(
    mut output: &mut [f64],
    fields: i32,
    ray: Ray,
    hit: Option<Hit>,
    camera: Option<(Vec3, Vec3)>,
) {
    let distance = hit.map_or(-1., |hit| hit.distance);
    let point = hit.map_or_else(Vec3::zeros, |hit| ray.origin + ray.direction * hit.distance);
    for field in RangeField::selected(fields) {
        let (values, rest) = output.split_at_mut(field.width());
        match field {
            RangeField::Distance => values[0] = distance,
            RangeField::Direction => {
                values.copy_from_slice(hit.map_or_else(Vec3::zeros, |_| ray.direction).as_slice())
            }
            RangeField::Origin => values.copy_from_slice(ray.origin.as_slice()),
            RangeField::Point => values.copy_from_slice(point.as_slice()),
            RangeField::Normal => {
                values.copy_from_slice(hit.map_or_else(Vec3::zeros, |hit| hit.normal).as_slice())
            }
            RangeField::Depth => {
                values[0] = if let (Some(_), Some((position, axis))) = (hit, camera) {
                    -(point - position).dot(&axis)
                } else {
                    distance
                };
            }
        }
        output = rest;
    }
}

fn nearer(a: Hit, b: Hit) -> Hit {
    if b.distance < a.distance { b } else { a }
}

fn roots(a: f64, b: f64, c: f64) -> impl Iterator<Item = f64> {
    let discriminant = b * b - a * c;
    let root = discriminant.sqrt();
    [(-b - root) / a, (-b + root) / a]
        .into_iter()
        .filter(move |&x| a >= MIN_VALUE && x >= 0. && x.is_finite())
}

impl Ray {
    fn in_frame(self, pose: &Pose) -> Self {
        Self {
            origin: pose.inverse_transform_point(&self.origin.into()).coords,
            direction: pose.inverse_transform_vector(&self.direction),
        }
    }

    fn primitive(self, shape: Shape, size: Vec3) -> Option<Hit> {
        match shape {
            Shape::Plane => self.plane(size),
            Shape::Sphere => self.sphere(size.x),
            Shape::Ellipsoid => self.ellipsoid(size),
            Shape::Box => self.box_faces(size).into_iter().flatten().reduce(nearer),
            Shape::Capsule => self.revolution(size.x, size.y, true),
            Shape::Cylinder => self.revolution(size.x, size.y, false),
            Shape::Mesh(_) | Shape::HeightField(_) => {
                unreachable!("ray primitive requires a primitive shape")
            }
        }
    }
    fn at(self, distance: f64) -> Vec3 {
        self.origin + self.direction * distance
    }

    fn plane(self, size: Vec3) -> Option<Hit> {
        if self.direction.z > -MIN_VALUE {
            return None;
        }
        let distance = -self.origin.z / self.direction.z;
        let p = self.at(distance);
        (distance >= 0. && (0..2).all(|i| size[i] <= 0. || p[i].abs() <= size[i])).then_some(Hit {
            distance,
            normal: Vec3::z(),
        })
    }

    fn sphere(self, radius: f64) -> Option<Hit> {
        let distance = self.sphere_distance(radius * radius)?;
        let normal = self.at(distance).normalize();
        Some(Hit { distance, normal })
    }

    fn sphere_distance(self, radius_squared: f64) -> Option<f64> {
        roots(
            self.direction.norm_squared(),
            self.origin.dot(&self.direction),
            self.origin.norm_squared() - radius_squared,
        )
        .next()
    }

    fn ellipsoid(self, radii: Vec3) -> Option<Hit> {
        let origin = self.origin.component_div(&radii);
        let direction = self.direction.component_div(&radii);
        let distance = roots(
            direction.norm_squared(),
            origin.dot(&direction),
            origin.norm_squared() - 1.,
        )
        .next()?;
        let normal = (origin + direction * distance)
            .component_div(&radii)
            .normalize();
        Some(Hit { distance, normal })
    }

    fn box_faces(self, half: Vec3) -> [Option<Hit>; 6] {
        // Upstream first intersects a bounding sphere using the raw direction.
        // Its quadratic rejects a direction whose squared length is too small.
        if self.sphere_distance(half.norm_squared()).is_none() {
            return [None; 6];
        }
        std::array::from_fn(|face| {
            let i = face / 2;
            let sign = if face % 2 == 0 { -1. } else { 1. };
            if self.direction[i].abs() <= MIN_VALUE {
                return None;
            }
            let distance = (sign * half[i] - self.origin[i]) / self.direction[i];
            let p = self.at(distance);
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            (distance >= 0. && p[j].abs() <= half[j] && p[k].abs() <= half[k]).then_some(Hit {
                distance,
                normal: Vec3::ith(i, sign),
            })
        })
    }

    fn revolution(self, radius: f64, half: f64, capsule: bool) -> Option<Hit> {
        let radius_squared = if capsule {
            (radius + half).powi(2)
        } else {
            radius * radius + half * half
        };
        if self.sphere_distance(radius_squared).is_none() {
            return None;
        }
        let mut hit = None;
        if !capsule && self.direction.z.abs() > MIN_VALUE {
            for sign in [-1., 1.] {
                let distance = (sign * half - self.origin.z) / self.direction.z;
                if self.at(distance).xy().norm_squared() <= radius * radius {
                    keep_nearer(&mut hit, distance, Vec3::z() * sign);
                }
            }
        }
        let origin = self.origin.xy();
        let direction = self.direction.xy();
        if let Some(distance) = roots(
            direction.norm_squared(),
            origin.dot(&direction),
            origin.norm_squared() - radius * radius,
        )
        .next()
        {
            let p = self.at(distance);
            if p.z.abs() <= half {
                keep_nearer(&mut hit, distance, Vec3::new(p.x, p.y, 0.).normalize());
            }
        }
        if capsule {
            for sign in [1., -1.] {
                let center = Vec3::z() * (half * sign);
                let offset = self.origin - center;
                for distance in roots(
                    self.direction.norm_squared(),
                    offset.dot(&self.direction),
                    offset.norm_squared() - radius * radius,
                ) {
                    let p = self.at(distance);
                    if p.z * sign >= half {
                        keep_nearer(&mut hit, distance, (p - center).normalize());
                    }
                }
            }
        }

        hit
    }

    fn triangle(self, basis: [Vec3; 2], points: [Vec3; 3]) -> Option<Hit> {
        crate::skin::triangle_hit_with_basis(self.origin, self.direction, basis, points)
            .map(|(distance, normal)| Hit { distance, normal })
    }

    // March in local length units, including when starting inside the solid.
    fn sdf(self, surface: &crate::mjcf::sdf::Surface, half: Vec3) -> Option<Hit> {
        if self.box_faces(half).iter().all(Option::is_none) {
            return None;
        }
        let norm = self.direction.norm();
        let unit = self.direction.try_normalize(MIN_VALUE)?;
        let mut travel = 0.;
        for _ in 0..40 {
            let step = surface.distance(self.origin + unit * travel).abs();
            if !step.is_finite() || step > 1e6 {
                return None;
            }
            travel += step;
            if step < 1e-7 {
                let point = self.origin + unit * travel;
                let normal = surface
                    .gradient(point)
                    .try_normalize(MIN_VALUE)
                    .unwrap_or_else(Vec3::x);
                return Some(Hit {
                    distance: travel / norm,
                    normal,
                });
            }
        }
        None
    }

    fn geom_mesh(self, model: &Model, mesh: usize, half_size: Vec3) -> Option<Hit> {
        if self.box_faces(half_size).iter().all(Option::is_none) {
            return None;
        }
        self.mesh(&model.meshes[mesh], &model.mesh_frames[mesh].ray_bvh)
    }

    fn mesh(self, mesh: &Mesh, nodes: &[MeshRayNode]) -> Option<Hit> {
        if nodes.is_empty() {
            return None;
        }
        let basis = crate::skin::triangle_ray_basis(self.direction);
        let mut closest: Option<Hit> = None;
        let mut stack = vec![0];
        while let Some(index) = stack.pop() {
            let node = &nodes[index];
            let limit = closest.map_or(f64::INFINITY, |hit| hit.distance);
            if !self.intersects_bounds(node.min, node.max, limit) {
                continue;
            }
            match node.kind {
                MeshRayNodeKind::Branch(children) => stack.extend(children.into_iter().flatten()),
                MeshRayNodeKind::Face(id) => {
                    if let Some(hit) =
                        self.triangle(basis, mesh.faces[id].map(|v| mesh.vertices[v as usize]))
                        && closest.is_none_or(|old| hit.distance < old.distance)
                    {
                        closest = Some(hit);
                    }
                }
            }
        }
        closest
    }

    fn intersects_bounds(self, min: Vec3, max: Vec3, mut end: f64) -> bool {
        let mut start: f64 = 0.;
        for i in 0..3 {
            let origin = self.origin[i];
            let direction = self.direction[i];
            // Include shared edges even when the triangle and slab
            // intersections round in opposite directions.
            let padding = 1e-12 * (1. + min[i].abs().max(max[i].abs()));
            let lo = min[i] - padding;
            let hi = max[i] + padding;
            if direction == 0. {
                if origin < lo || origin > hi {
                    return false;
                }
            } else {
                let a = (lo - origin) / direction;
                let b = (hi - origin) / direction;
                start = start.max(a.min(b));
                end = end.min(a.max(b));
                if start > end {
                    return false;
                }
            }
        }
        true
    }

    fn heightfield(self, field: &HeightField) -> Option<Hit> {
        let [x, y, height, base] = field.size;
        let shifted = |z: f64| Self {
            origin: self.origin - Vec3::z() * z,
            ..self
        };
        let mut closest = shifted(-base / 2.)
            .box_faces(Vec3::new(x, y, base / 2.))
            .into_iter()
            .flatten()
            .reduce(nearer);
        if field.rows < 2 || field.cols < 2 {
            return closest;
        }
        let bounds = shifted(height / 2.).box_faces(Vec3::new(x, y, height / 2.));
        let mut crossings = bounds.iter().flatten().map(|hit| hit.distance);
        let Some(first) = crossings.next() else {
            return closest;
        };
        let (start, end) = crossings.fold((first, first), |(start, end), value| {
            (start.min(value), end.max(value))
        });
        let a = self.at(if start == end { 0. } else { start });
        let b = self.at(end);
        let cells = |axis: usize, extent: f64, count: usize| {
            let grid = |value: f64| (value + extent) / (2. * extent) * (count - 1) as f64;
            let begin = (grid(a[axis].min(b[axis])).floor() as usize).saturating_sub(1);
            let end = (grid(a[axis].max(b[axis])).ceil() as usize)
                .saturating_add(1)
                .min(count - 1);
            begin..end
        };
        let basis = crate::skin::triangle_ray_basis(self.direction);
        for r in cells(1, y, field.rows) {
            for c in cells(0, x, field.cols) {
                for triangle in field.cell_triangles(r, c).into_iter().rev() {
                    if let Some(hit) = self.triangle(basis, triangle) {
                        keep_nearer(&mut closest, hit.distance, hit.normal);
                    }
                }
            }
        }
        for hit in bounds[..4].iter().flatten() {
            let p = self.at(hit.distance);
            let altitude =
                |coordinate: f64, extent: f64, count: usize, sample: &dyn Fn(usize) -> f64| {
                    let coordinate = ((coordinate + extent) / (2. * extent) * (count - 1) as f64)
                        .clamp(0., (count - 1) as f64);
                    let index = (coordinate.floor() as usize).min(count - 2);
                    let fraction = coordinate - index as f64;
                    sample(index) * (1. - fraction) + sample(index + 1) * fraction
                };
            let surface = if hit.normal.x != 0. {
                let column = if hit.normal.x < 0. { 0 } else { field.cols - 1 };
                altitude(p.y, y, field.rows, &|row| field.vertex(row, column).z)
            } else {
                let row = if hit.normal.y < 0. { 0 } else { field.rows - 1 };
                altitude(p.x, x, field.cols, &|column| field.vertex(row, column).z)
            };
            if p.z < surface {
                keep_nearer(&mut closest, hit.distance, hit.normal);
            }
        }
        closest
    }
}

pub(super) fn primitive_site_hit(
    site: &Site,
    pose: &Pose,
    origin: Vec3,
    direction: Vec3,
) -> Result<bool, String> {
    if matches!(site.shape, Shape::Mesh(_) | Shape::HeightField(_)) {
        return Err(format!(
            "Touch sensor site {:?} requires a primitive shape",
            site.name
        ));
    }
    Ok(Ray { origin, direction }
        .in_frame(pose)
        .primitive(site.shape, site.size)
        .is_some())
}

#[cfg(test)]
#[test]
fn distant_heightfield_ray_can_touch_a_single_corner() {
    let field = HeightField {
        name: String::new(),
        rows: 2,
        cols: 2,
        size: [1., 1., 1., 0.25],
        elevations: [1.; 4].into(),
    };
    let ray = Ray {
        origin: Vec3::new(1e20, 0., 0.5),
        direction: Vec3::new(-1e20, 1., 0.),
    };
    assert_eq!(ray.heightfield(&field).unwrap().distance, 1.);
}

#[cfg(test)]
#[test]
fn mesh_ray_hierarchy_preserves_nearest_face_and_shared_edges() {
    let mesh = Mesh {
        vertices: vec![
            Vec3::new(0., 0., 0.),
            Vec3::new(1., 0., 0.),
            Vec3::new(1., 1., 0.),
            Vec3::new(0., 1., 1.),
            Vec3::new(0., 0., -1.),
            Vec3::new(1., 0., -1.),
            Vec3::new(1., 1., -1.),
        ],
        faces: vec![[0, 1, 2], [0, 2, 3], [4, 5, 6]],
    };
    let nodes = MeshRayNode::build(&mesh);
    for x in [0., 0.25, 0.5, 1., 1.5] {
        for y in [0., 0.25, 0.5, 1., 1.5] {
            for direction in [-Vec3::z(), Vec3::new(0.25, 0., -2.)] {
                let ray = Ray {
                    origin: Vec3::new(x, y, 2.),
                    direction,
                };
                let basis = crate::skin::triangle_ray_basis(direction);
                let hits: Vec<_> = mesh
                    .faces
                    .iter()
                    .filter_map(|face| ray.triangle(basis, face.map(|v| mesh.vertices[v as usize])))
                    .collect();
                let expected = hits.iter().map(|hit| hit.distance).reduce(f64::min);
                let actual = ray.mesh(&mesh, &nodes);
                assert_eq!(actual.map(|hit| hit.distance), expected);
                if let Some(actual) = actual {
                    assert!(hits.iter().any(|hit| {
                        hit.distance == actual.distance && hit.normal == actual.normal
                    }));
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn mesh_ray_retains_the_first_bvh_hit_when_faces_tie() {
    let mesh = Mesh {
        vertices: vec![Vec3::zeros(), Vec3::x(), Vec3::y(), Vec3::z()],
        faces: vec![[0, 1, 2], [0, 3, 1]],
    };
    let mut nodes = MeshRayNode::build(&mesh);
    let ray = Ray {
        origin: Vec3::new(0.25, 1., 1.),
        direction: Vec3::new(0., -1., -1.),
    };
    let MeshRayNodeKind::Branch(mut children) = nodes[0].kind else {
        panic!("expected two leaves");
    };
    for _ in 0..2 {
        let MeshRayNodeKind::Face(id) = nodes[children[1].unwrap()].kind else {
            panic!("expected a leaf");
        };
        let expected = ray
            .triangle(
                crate::skin::triangle_ray_basis(ray.direction),
                mesh.faces[id].map(|v| mesh.vertices[v as usize]),
            )
            .unwrap();
        let actual = ray.mesh(&mesh, &nodes).unwrap();
        assert_eq!(actual.distance, expected.distance);
        assert_eq!(actual.normal, expected.normal);
        children.swap(0, 1);
        nodes[0].kind = MeshRayNodeKind::Branch(children);
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, native::Library};

    #[test]
    fn mesh_ray_uses_imported_bvh_bounds() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let xml = r#"<mujoco>
            <asset><mesh name="tetra" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/></asset>
            <worldbody><geom type="mesh" mesh="tetra"/></worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let mut bytes = NativeModel::from_xml(xml, &assets)
            .unwrap()
            .to_hermetic_mjb()
            .unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let root = image.int("mesh_bvhadr", 0).unwrap() as usize;
        let offset =
            image.arrays["bvh_aabb"].as_ptr() as usize - bytes.as_ptr() as usize + 48 * root;
        for expected in [true, false] {
            let rust = Model::from_bytes("mesh.mjb", &bytes, &assets).unwrap();
            let native = NativeModel::from_bytes("mesh.mjb", &bytes, &assets).unwrap();
            assert_eq!(rust.to_hermetic_mjb().unwrap(), bytes);
            let mut rust = rust.make_data().unwrap();
            let mut native = native.make_data().unwrap();
            rust.fwd_kinematics().unwrap();
            native.fwd_kinematics().unwrap();
            let origin = [0.1, 0.1, 2.];
            let direction = [0., 0., -1.];
            assert_eq!(
                native.ray_geom(0, origin, direction).unwrap().is_some(),
                expected
            );
            assert_eq!(
                rust.ray_geom(0, origin, direction).unwrap().is_some(),
                expected
            );
            bytes[offset..offset + 8].copy_from_slice(&100_f64.to_le_bytes());
        }
    }

    #[test]
    fn mesh_ray_uses_imported_geom_size() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let xml = r#"<mujoco>
            <asset><mesh name="tetra" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/></asset>
            <worldbody><geom type="mesh" mesh="tetra"/></worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let mut bytes = NativeModel::from_xml(xml, &assets)
            .unwrap()
            .to_hermetic_mjb()
            .unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let offset = image.arrays["geom_size"].as_ptr() as usize - bytes.as_ptr() as usize;
        for expected in [true, false] {
            let rust_model = Model::from_bytes("mesh.mjb", &bytes, &assets).unwrap();
            let native_model = NativeModel::from_bytes("mesh.mjb", &bytes, &assets).unwrap();
            let mut rust = rust_model.make_data().unwrap();
            let mut native = native_model.make_data().unwrap();
            rust.fwd_kinematics().unwrap();
            native.fwd_kinematics().unwrap();
            let origin = [0.1, 0.1, 2.];
            let direction = [0., 0., -1.];
            let rust_hit = rust.ray_geom(0, origin, direction).unwrap();
            let native_hit = native.ray_geom(0, origin, direction).unwrap();
            assert_eq!(native_hit.is_some(), expected);
            assert_eq!(rust_hit.is_some(), expected);
            for value in bytes[offset..offset + 24].chunks_exact_mut(8) {
                value.copy_from_slice(&0.001_f64.to_le_bytes());
            }
        }
    }

    fn compare_rangefinders(xml: &str, frames: usize) {
        let assets = Assets::new();
        let library = Library::open_installed().unwrap();
        let native = library
            .load_bundle("range.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let imported =
            Model::from_bytes("range.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();

        let mut source = rust.make_data().unwrap();
        let mut reloaded = imported.make_data().unwrap();
        let mut compiled = exported.make_data().unwrap();
        let mut baseline = native.make_data().unwrap();
        for step in 0..frames {
            baseline.forward();
            compiled.forward();
            source.forward().unwrap();
            reloaded.forward().unwrap();
            for (backend, actual) in [
                ("Rust XML", source.sensordata()),
                ("Rust MJB", reloaded.sensordata()),
                ("native MJB", compiled.sensordata()),
            ] {
                let expected = baseline.sensordata();
                assert!(!expected.is_empty());
                assert_eq!(actual.len(), expected.len());
                for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 1e-7,
                        "{backend}, step {step}, index {i}: {actual} vs {expected}"
                    );
                }
            }
            baseline.step();
            compiled.step();
            source.step().unwrap();
            reloaded.step().unwrap();
        }
    }

    #[test]
    fn rangefinder_surface_hits_match_native_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let template = r#"<mujoco>
            <asset>
                <hfield name="terrain" nrow="3" ncol="3" size="1 .9 .28 .19"
                    elevation=".1 .9 .7 .4 .3 .6 .2 .5 .8"/>
                <mesh name="triangle_mesh" vertex="-.7 -.4 0 .8 -.5 .04 -.1 .7 0 0 0 .63"
                    face="0 2 1 0 1 3 0 3 2 1 2 3"/>
                <material name="clear" rgba="1 1 1 0"/>
            </asset>
            <worldbody>
                <body pos=".1 .02 -.15" euler="5 -8 13">
                    <geom GEOM/>
                    <geom type="sphere" size=".2" pos="0 0 1.1" rgba="1 1 1 0"/>
                    <geom type="sphere" size=".3" pos="0 0 1.45" material="clear"/>
                </body>
                <body name="probe" pos=".01 .03 2">
                    <site name="down" euler="180 0 0"/>
                    <site name="up"/>
                    <frame scale="2.5">
                        <site name="offset" pos="-.072 .044 0" euler="166 5 9"/>
                    </frame>
                    <site name="miss" pos="3 2 0" euler="180 0 0"/>
                    <site name="side" pos="-3 -.08 -2" euler="0 85 0"/>
                    <geom type="sphere" size=".16" pos="0 0 -.24"/>
                </body>
            </worldbody>
            <sensor>
                <rangefinder site="down"/>
                <rangefinder site="up" data="dist dir origin point normal depth"/>
                <rangefinder site="offset" data="dist dir origin point normal depth" cutoff=".65"/>
                <rangefinder site="miss" data="dist dir origin point normal depth"/>
                <rangefinder site="side" data="dist normal"/>
            </sensor>
        </mujoco>"#;
        for geom in [
            r#"type="plane" size="1 .9 .1""#,
            r#"type="sphere" size=".45""#,
            r#"type="ellipsoid" size=".6 .5 .4""#,
            r#"type="box" size=".51 .4 .28""#,
            r#"type="cylinder" size=".45 .35""#,
            r#"type="capsule" size=".45 .35""#,
            r#"type="mesh" mesh="triangle_mesh""#,
            r#"type="hfield" hfield="terrain""#,
        ] {
            compare_rangefinders(&template.replace("GEOM", geom), 2);
        }
    }

    #[test]
    fn perspective_rangefinder_uses_batched_collision_bounds() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <compiler discardvisual="false"/>
            <worldbody>
                <camera name="perspective" pos="4 0 8" resolution="1 1"/>
                <camera name="orthographic" pos="4 0 8" resolution="1 1" projection="orthographic"/>
                <body pos="4 0 4">
                    <geom size=".2" contype="0" conaffinity="0"/>
                    <geom size=".2" pos="2 0 0"/>
                </body>
            </worldbody>
            <sensor>
                <rangefinder camera="perspective" data="dist"/>
                <rangefinder camera="orthographic" data="dist"/>
            </sensor>
        </mujoco>"#;
        compare_rangefinders(xml, 2);
        let model = Model::from_xml(xml, &Assets::new()).unwrap();
        let mut data = model.make_data().unwrap();
        data.forward().unwrap();
        assert_eq!(data.sensordata()[0], -1.);
        assert!((data.sensordata()[1] - 3.8).abs() < 1e-10);
    }

    #[test]
    fn camera_rangefinder_pixel_layout_and_history_match_native_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option timestep=".006"/>
            <asset>
                <mesh name="distant" vertex="-.4 -.4 0 .4 -.4 0 0 .4 0 0 0 .4"/>
                <mesh name="near" vertex="-.2 -.2 0 .2 -.2 0 0 .2 0 0 0 .3"/>
            </asset>
            <worldbody>
                <geom type="plane" size="0 0 .1"/>
                <geom type="mesh" mesh="distant" pos="10 10 10" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="near" pos=".18 -.4 .25" contype="0" conaffinity="0"/>
                <body pos=".03 -.12 .42">
                    <joint type="slide" axis=".5 .2 1"/>
                    <geom type="ellipsoid" size=".31 .21 .17" mass="1"/>
                </body>
                <body pos=".1 -.2 1.8" euler="5 11 -7">
                    <camera name="fovy" resolution="4 3" fovy="63"/>
                    <camera name="ortho" resolution="4 3" projection="orthographic" fovy=".92"/>
                    <camera name="calibrated" resolution="4 3" sensorsize=".03 .02"
                        focalpixel="3.1 4.2" principalpixel="1.2 1.7"/>
                </body>
            </worldbody>
            <sensor>
                <rangefinder camera="fovy" data="dist dir origin point normal depth"/>
                <rangefinder camera="ortho" data="dir point normal depth"/>
                <rangefinder camera="calibrated" data="dist dir origin point normal depth"
                    nsample="4" interp="linear" delay=".009" interval=".012" cutoff="3"/>
            </sensor>
        </mujoco>"#;
        compare_rangefinders(xml, 12);
    }
}
