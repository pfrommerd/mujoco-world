//! Browser-only preparation of compiled MuJoCo asset data.
pub(crate) mod capsule;
#[cfg(any(
    target_arch = "wasm32",
    all(test, feature = "native-bindings", feature = "rust-engine")
))]
pub(crate) mod skin;
pub(crate) mod texture;
use mujoco_core::{Camera, Light, LightKind};
type Vec3 = nalgebra::Vector3<f64>;
pub(crate) trait CameraProjection {
    fn projection(&self, aspect: f64, near: f64, far: f64) -> nalgebra::Matrix4<f64>;
}
impl CameraProjection for Camera {
    /// Camera-space projection with an OpenGL depth range of -1 to 1.
    fn projection(&self, aspect: f64, near: f64, far: f64) -> nalgebra::Matrix4<f64> {
        let near = near as f32;
        let far = far as f32;
        let [left, right, bottom, top] = if self.orthographic {
            let height = (self.fovy / 2.) as f32;
            let width = height * aspect as f32;
            [-width, width, -height, height]
        } else if self.intrinsics.sensor_size[1] != 0. {
            let [width, height] = self.intrinsics.sensor_size.map(|size| size / 2.);
            let [fx, fy] = self.intrinsics.focal_length;
            let [cx, cy] = self.intrinsics.principal_point;
            [
                -near / fx * (width - cx),
                near / fx * (width + cx),
                -near / fy * (height + cy),
                near / fy * (height - cy),
            ]
        } else {
            let height = (f64::from(near) * (self.fovy.to_radians() / 2.).tan()) as f32;
            let width = height * aspect as f32;
            [-width, width, -height, height]
        }
        .map(f64::from);
        let (near, far) = (f64::from(near), f64::from(far));
        if left == right || bottom == top || near == far {
            return nalgebra::Matrix4::identity();
        }
        if self.orthographic {
            return nalgebra::Orthographic3::new(left, right, bottom, top, near, far)
                .to_homogeneous();
        }

        let mut projection = nalgebra::Matrix4::zeros();
        projection[(0, 0)] = 2. * near / (right - left);
        projection[(1, 1)] = 2. * near / (top - bottom);
        projection[(0, 2)] = (right + left) / (right - left);
        projection[(1, 2)] = (top + bottom) / (top - bottom);
        projection[(2, 2)] = -(far + near) / (far - near);
        projection[(2, 3)] = -2. * far * near / (far - near);
        projection[(3, 2)] = -1.;
        projection
    }
}
pub(crate) trait ShadowTransform {
    fn shadow_transform(
        &self,
        position: Vec3,
        direction: Vec3,
        statistics: &mujoco_core::SceneStatistics,
        visual: &mujoco_core::VisualSettings,
    ) -> Option<nalgebra::Matrix4<f64>>;
}
impl ShadowTransform for Light {
    /// Projects world coordinates into the classic shadow volume, with clip depth in `[0, 1]`.
    /// Use the world-space pose from `Data::light_pose`.
    fn shadow_transform(
        &self,
        position: Vec3,
        direction: Vec3,
        statistics: &mujoco_core::SceneStatistics,
        visual: &mujoco_core::VisualSettings,
    ) -> Option<nalgebra::Matrix4<f64>> {
        use nalgebra::{Isometry3, Matrix4, Orthographic3, Perspective3, Point3};

        if !self.cast_shadow || visual.quality.shadowsize <= 0 {
            return None;
        }
        let near = f64::from(visual.map.znear) * statistics.extent;
        let far = f64::from(visual.map.zfar) * statistics.extent;
        if !near.is_finite() || !far.is_finite() || near <= 0. || far <= near {
            return None;
        }
        let projection = match self.kind {
            LightKind::Directional => {
                let half_size = f64::from(visual.map.shadowclip) * statistics.extent;
                if !half_size.is_finite() || half_size <= 0. {
                    return None;
                }
                Orthographic3::new(-half_size, half_size, -half_size, half_size, near, far)
                    .to_homogeneous()
            }
            LightKind::Spot => {
                let fovy = 2. * f64::from(self.cutoff) * f64::from(visual.map.shadowscale);
                if !fovy.is_finite() || fovy <= 0. {
                    return None;
                }
                Perspective3::new(1., fovy.min(160.).to_radians(), near, far).to_homogeneous()
            }
            LightKind::Point | LightKind::Image => return None,
        };
        let direction = direction.try_normalize(1e-15)?;
        let mut up = direction.cross(&-Vec3::x());
        if up.norm_squared() <= 0.01 {
            up = direction.cross(&Vec3::y());
        }
        let mut view = Isometry3::look_at_rh(&Point3::origin(), &Point3::from(direction), &up);
        view.translation.vector = -(view.rotation * position);
        let mut depth = Matrix4::identity();
        depth[(2, 2)] = 0.5;
        depth[(2, 3)] = 0.5;
        Some(depth * projection * view.to_homogeneous())
    }
}
#[cfg(test)]
#[test]
fn shadow_transforms_match_classic_light_volumes_after_mjb_transfer() {
    use mujoco_core::{Assets, Model};
    use nalgebra::{Vector3, Vector4};

    #[cfg(not(feature = "rust-engine"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <statistic extent="4"/>
        <visual>
            <quality shadowsize="128"/>
            <map znear=".125" zfar="8" shadowclip="1.25" shadowscale=".5"/>
        </visual>
        <worldbody>
            <light name="sun" type="directional" pos="1 2 3" dir="-1 0 0"/>
            <light name="spot" type="spot" cutoff="60" pos="1 -2 3"/>
            <light name="fill" type="spot" castshadow="false"/>
            <light name="point" type="point"/>
        </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let binary = model.to_hermetic_mjb().unwrap();
    let imported = Model::from_bytes("model.mjb", &binary, &assets).unwrap();

    let check = |lights: &[Light],
                 statistics: &mujoco_core::SceneStatistics,
                 visual: &mujoco_core::VisualSettings,
                 poses: &[(Vector3<f64>, Vector3<f64>)]| {
        assert_eq!(lights.len(), 4);
        assert_eq!(poses.len(), lights.len());
        let mut without_shadows = *visual;
        without_shadows.quality.shadowsize = 0;
        for (i, (light, &(pos, dir))) in lights.iter().zip(poses).enumerate() {
            assert!(
                light
                    .shadow_transform(pos, dir, statistics, &without_shadows)
                    .is_none()
            );
            let shadow = light.shadow_transform(pos, dir, statistics, visual);
            if i > 1 {
                assert!(shadow.is_none());
                continue;
            }
            let transform = shadow.unwrap();
            let project = |point: Vector3<f64>| {
                let clip = transform * Vector4::new(point.x, point.y, point.z, 1.);
                clip.xyz() / clip.w
            };
            assert!(project(pos + dir * 0.5).norm() < 1e-12);
            assert!((project(pos + dir * 32.) - Vector3::z()).norm() < 1e-12);
            let right = if i == 0 { -Vector3::y() } else { Vector3::x() };
            for distance in [2., 7.] {
                let half_width = if i == 0 {
                    5.
                } else {
                    distance * 30_f64.to_radians().tan()
                };
                let projected = project(pos + dir * distance + right * half_width);
                assert!((projected.x - 1.).abs() < 1e-12);
                assert!(projected.y.abs() < 1e-12);
            }
        }
    };
    for model in [&model, &imported] {
        let data = model.make_data().unwrap();
        let poses: Vec<_> = (0..model.lights().len())
            .map(|id| data.light_pose(id))
            .collect();
        check(model.lights(), model.statistics(), model.visual(), &poses);
    }
}

#[cfg(all(
    feature = "native-bindings",
    feature = "rust-engine",
    not(target_arch = "wasm32")
))]
#[test]
fn projection_matches_native_frusta() {
    use mujoco_core::{Assets, Model, backends::native, ffi::mjModel};
    use std::ffi::c_int;
    let Some(path) = std::env::var_os("MUJOCO_CORE_LIBRARY") else {
        return;
    };
    let library = unsafe { libloading::Library::new(path) }.unwrap();
    #[repr(C)]
    struct VisualCamera {
        kind: c_int,
        fixed_id: c_int,
        track_id: c_int,
        look_at: [f64; 3],
        distance: f64,
        azimuth: f64,
        elevation: f64,
        orthographic: c_int,
    }
    type CameraFrustum =
        unsafe extern "C" fn(*mut f32, *mut f32, *mut f32, *const mjModel, *const VisualCamera);

    let xml = r#"<mujoco>
            <visual><map znear=".025" zfar="75"/></visual>
            <statistic extent="7.5"/>
            <default><camera fovy="48" resolution="640 480"/></default>
            <worldbody>
                <frame scale="2.5" pos=".1 .2 .3" euler="3 7 11">
                    <camera name="physical" sensorsize=".036 .024" focal=".03 .025"
                        principal=".004 -.003" ipd=".057" output="rgb depth distance normal segmentation"/>
                </frame>
                <camera name="pixel" sensorsize=".036 .024" resolution="800 600"
                    focal=".05 .023" focalpixel="725 0" principal=".001 .007" principalpixel="0 -100"
                    pos="-.17 .37 .23" euler="7 -5 13" output="distance segmentation"/>
                <camera name="perspective"/>
                <camera name="ortho" projection="orthographic" fovy="4"/>
                <body pos=".3 .2 -1.7">
                    <joint type="slide" axis=".6 .1 .5" damping=".04"/>
                    <geom size=".05" mass="1"/>
                    <site name="point" pos=".1 -.03 .2"/>
                </body>
            </worldbody>
            <sensor>
                <camprojection name="physical_px" site="point" camera="physical"/>
                <camprojection name="pixel_px" site="point" camera="pixel"/>
                <camprojection name="perspective_px" site="point" camera="perspective"/>
                <camprojection name="ortho_px" site="point" camera="ortho"/>
            </sensor>
        </mujoco>"#;
    let frustum = unsafe { library.get::<CameraFrustum>(b"mjv_cameraFrustum") }.unwrap();

    let assets = Assets::new();
    let reference = native::Model::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let imported =
        Model::from_bytes("model.mjb", &reference.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let exported =
        native::Model::from_bytes("model.mjb", &rust.to_hermetic_mjb().unwrap(), &assets).unwrap();
    for cameras in [rust.cameras(), imported.cameras(), exported.cameras()] {
        for (id, actual) in cameras.iter().enumerate() {
            let mut vertical = [0.; 2];
            let mut horizontal = [0.; 2];
            let mut clip = [0.; 2];
            let camera = VisualCamera {
                kind: 2,
                fixed_id: id as c_int,
                track_id: -1,
                look_at: [0.; 3],
                distance: 0.,
                azimuth: 0.,
                elevation: 0.,
                orthographic: 0,
            };
            unsafe {
                frustum(
                    vertical.as_mut_ptr(),
                    horizontal.as_mut_ptr(),
                    clip.as_mut_ptr(),
                    reference.ffi(),
                    &camera,
                );
            }
            let [top, bottom] = vertical.map(f64::from);
            let [near, far] = clip.map(f64::from);
            for aspect in [1., 16. / 9.] {
                let [left, right] = if horizontal == [0.; 2] {
                    [-(top + bottom) * aspect / 2., (top + bottom) * aspect / 2.]
                } else {
                    [-f64::from(horizontal[0]), f64::from(horizontal[1])]
                };
                let projection = actual.projection(
                    aspect,
                    f64::from(rust.visual().map.znear) * rust.statistics().extent,
                    f64::from(rust.visual().map.zfar) * rust.statistics().extent,
                );
                for ([x, y, z], expected) in [
                    ([left, -bottom, -near], [-1., -1., -1.]),
                    ([right, top, -near], [1., 1., -1.]),
                ] {
                    let point = projection * nalgebra::Vector4::new(x, y, z, 1.);
                    for (actual, expected) in (point.xyz() / point.w).iter().zip(expected) {
                        assert!((actual - expected).abs() < 3e-7);
                    }
                }
                let point = projection * nalgebra::Vector4::new(0., 0., -far, 1.);
                assert!((point.z / point.w - 1.).abs() < 1e-12);
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn tendon_curve(data: &mujoco_core::Data, id: usize, points: u16) -> Option<Vec<Vec3>> {
    use mujoco_core::TendonPoint::Site;
    let [Site(start), Site(end)] = data.tendon_path(id)? else {
        return None;
    };
    let (length, gravity) = data.passive_tendon_span(id)?;
    (points >= 3).then(|| catenary(*start, *end, gravity, length, points))
}

fn catenary(start: Vec3, end: Vec3, gravity: Vec3, length: f64, points: u16) -> Vec<Vec3> {
    let displacement = end - start;
    if displacement.norm() >= length {
        return vec![start, end];
    }
    let up = -gravity.normalize();
    let rise = displacement.dot(&up);
    let horizontal = displacement - rise * up;
    let span = horizontal.norm();
    let across = horizontal.try_normalize(1e-15).unwrap_or_default();
    if length > 100. * span {
        let drop = (length * length - span * span).sqrt();
        let y = 0.5 * (rise - drop);
        let x = -span * y / drop;
        return vec![start, start + x * across + y * up, end];
    }

    // With a the catenary scale, x = span/(2a) solves sinh(x)/x = horizontal_length/span.
    let ratio = ((length - rise) * (length + rise)).sqrt() / span;
    if ratio <= 1. {
        return vec![start, end];
    }
    let (mut low, mut high): (f64, f64) = (0., 8.);
    for _ in 0..52 {
        let x = (low + high) * 0.5;
        if x.sinh() / x < ratio {
            low = x;
        } else {
            high = x;
        }
    }
    let a = span / (low + high);
    let center = span * 0.5 - a * (rise / length).atanh();

    let mut curve = Vec::with_capacity(points as usize);
    curve.push(start);
    // Match MuJoCo's horizontal sampling and explicitly retain the endpoints.
    for i in 1..points - 1 {
        let x = span * f64::from(i) / f64::from(points);
        let y = 2. * a * (x / (2. * a)).sinh() * ((0.5 * x - center) / a).sinh();
        curve.push(start + x * across + y * up);
    }
    curve.push(end);
    curve
}

#[test]
fn hanging_span_shapes() {
    let start = Vec3::zeros();
    let gravity = -Vec3::z();
    let curve = catenary(start, Vec3::x(), gravity, 2., 29);
    assert_eq!(curve.len(), 29);
    assert!(curve[14].z < 0.);
    assert_eq!(catenary(start, Vec3::z(), gravity, 2., 29).len(), 3);
    assert_eq!(catenary(start, Vec3::x(), gravity, 1., 29).len(), 2);
}

#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
#[test]
fn hanging_span_matches_native_sampling() {
    let Some(path) = std::env::var_os("MUJOCO_CORE_LIBRARY") else {
        return;
    };
    type Sample =
        unsafe extern "C" fn(*const f64, *const f64, *const f64, f64, *mut f64, i32) -> i32;
    let library = unsafe { libloading::Library::new(path) }.unwrap();
    let sample = unsafe { library.get::<Sample>(b"mjv_catenary") }.unwrap();
    let start = Vec3::zeros();
    let gravity = -9.81 * Vec3::z();
    for end in [Vec3::x(), Vec3::z(), Vec3::new(0.4, -0.6, -0.8)] {
        let mut points = [[0.; 3]; 29];
        // The output buffer holds the requested number of xyz triples.
        let count = unsafe {
            sample(
                start.as_ptr(),
                end.as_ptr(),
                gravity.as_ptr(),
                2.,
                points.as_mut_ptr().cast(),
                29,
            )
        };
        let curve = catenary(start, end, gravity, 2., 29);
        assert_eq!(curve.len(), count as usize);
        for (point, expected) in curve.iter().zip(points) {
            assert!((point - Vec3::from(expected)).norm() < 1e-8);
        }
    }
}
