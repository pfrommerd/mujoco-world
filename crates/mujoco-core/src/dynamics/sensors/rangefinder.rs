//! Position-stage rangefinders and intersections with the compiled geom surfaces.

use super::{Data, Model, ObjectType, Pose, Sensor, Vec3};
use crate::{HeightField, Mesh, Shape, Site, sensor::RangeField};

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
        Shape::Mesh(mesh) => ray.mesh(&model.meshes[mesh]),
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
        for (i, output) in output.chunks_exact_mut(pixel_width).enumerate() {
            let x = ((i % columns) as f64 + 0.5 - cx) / fx;
            let y = -((i / columns) as f64 + 0.5 - cy) / fy;
            let ray = if camera.orthographic {
                Ray {
                    origin: position + pose.rotation * (Vec3::new(x, y, 0.) * (camera.fovy / 2.)),
                    direction: -axis,
                }
            } else {
                Ray {
                    origin: position,
                    direction: (pose.rotation * Vec3::new(x, y, -1.)).normalize(),
                }
            };
            let hit = self.cast_range_ray(model, ray, camera.body);
            write_pixel(output, fields, ray, hit, Some((position, axis)));
        }
    }

    fn cast_range_ray(&self, model: &Model, ray: Ray, exclude_body: usize) -> Option<Hit> {
        let mut closest = None;
        for (geom, pose) in model.geoms.iter().zip(&self.geom_poses) {
            if geom.body == exclude_body
                || geom
                    .material
                    .map_or(geom.rgba[3], |id| model.materials[id].rgba[3])
                    == 0.
            {
                continue;
            }

            let local = ray.in_frame(pose);
            let hit = match geom.shape {
                Shape::Mesh(id) => {
                    let frame = &model.mesh_frames[id];
                    let padding = frame.extent().map(|value| (1. + value) * 1e-12);
                    let centered = Ray {
                        origin: local.origin - (frame.max + frame.min) / 2.,
                        ..local
                    };
                    centered
                        .box_faces((frame.max - frame.min) / 2. + padding)
                        .iter()
                        .any(Option::is_some)
                        .then(|| local.mesh(&model.meshes[id]))
                        .flatten()
                }
                Shape::HeightField(id) => local.heightfield(&model.heightfields[id]),
                shape => local.primitive(shape, geom.size),
            };
            if let Some(hit) = hit {
                keep_nearer(&mut closest, hit.distance, pose.rotation * hit.normal);
            }
        }
        closest
    }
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
            Shape::Sphere => self.ellipsoid(Vec3::repeat(size.x)),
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

    fn triangle(self, [a, b, c]: [Vec3; 3]) -> Option<Hit> {
        let ab = b - a;
        let ac = c - a;
        let normal = ab.cross(&ac);
        let denominator = normal.dot(&self.direction);
        if denominator.abs() < MIN_VALUE {
            return None;
        }
        let distance = normal.dot(&(a - self.origin)) / denominator;
        if distance < 0. {
            return None;
        }
        let p = self.at(distance);
        let inside = [(a, b), (b, c), (c, a)].into_iter().all(|(a, b)| {
            (b - a).cross(&(p - a)).dot(&normal) >= -MIN_VALUE * normal.norm_squared()
        });
        inside.then(|| Hit {
            distance,
            normal: normal.normalize(),
        })
    }

    fn mesh(self, mesh: &Mesh) -> Option<Hit> {
        mesh.faces
            .iter()
            .filter_map(|face| self.triangle(face.map(|id| mesh.vertices[id as usize])))
            .reduce(nearer)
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
            let end = (grid(a[axis].max(b[axis])).ceil() as usize + 1).min(count - 1);
            begin..end
        };
        for r in cells(1, y, field.rows) {
            for c in cells(0, x, field.cols) {
                for triangle in field.cell_triangles(r, c).into_iter().rev() {
                    if let Some(hit) = self.triangle(triangle) {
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

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, native::Library};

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
