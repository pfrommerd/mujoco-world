//! Browser WebGPU rendering. Assets are uploaded once per canvas.
use crate::graphics::skin::{Deform, SkinVertex};
use crate::graphics::{CameraProjection, ShadowTransform, capsule::capsule_vertices};
use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use mujoco_core::{
    Data, HeadlightMode, LightKind, Mesh, MeshAttributes, Model, Shape, TendonPoint,
};
use nalgebra::{Isometry3, Matrix4, Perspective3, Translation3, UnitQuaternion, Vector3};
use web_sys::HtmlCanvasElement;
use wgpu::{self as gpu, util::DeviceExt};

mod shadow;
mod texturing;

/// Whether each of MuJoCo's six geometry groups (`mjNGROUP`) is drawn. It applies to
/// geoms, sites, tendons, flexes and skins.
pub type Groups = [bool; 6];
/// MuJoCo's `mjvOption` default: groups 0-2 shown, 3-5 hidden. Content keeps visual
/// geoms in groups 0 and 1, collision-only geoms in group 3 and sites in group 5.
pub const DEFAULT_GROUPS: Groups = [true, true, true, false, false, false];

type V3 = Vector3<f64>;
type M4 = Matrix4<f64>;

const DEPTH: gpu::TextureFormat = gpu::TextureFormat::Depth24Plus;
const FIRST_MODEL_MESH: usize = 5;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    transform: [[f32; 4]; 4],
    // The unused W component of the first column holds the capsule half-length.
    rotation: [[f32; 4]; 3],
    rgba: [f32; 4],
}

const GEOMETRY_LAYOUTS: [gpu::VertexBufferLayout<'static>; 2] = [
    gpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: gpu::VertexStepMode::Vertex,
        attributes: &gpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 10 => Float32x2],
    },
    gpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Instance>() as u64,
        step_mode: gpu::VertexStepMode::Instance,
        attributes: &gpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4, 4 => Float32x4,
            5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4],
    },
];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Light {
    vector: [f32; 4],
    direction_cutoff: [f32; 4],
    attenuation_exponent: [f32; 4],
    ambient: [f32; 4],
    diffuse: [f32; 4],
    specular: [f32; 4],
    shadow_transform: [[f32; 4]; 4],
}

fn vec4([x, y, z]: [f32; 3], w: f32) -> [f32; 4] {
    [x, y, z, w]
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Scene {
    transform: [[f32; 4]; 4],
    lights: [Light; 8],
    unproject: [[f32; 4]; 4],
    eye_ambient: [f32; 4],
}

struct Geometry {
    buffer: gpu::Buffer,
    count: u32,
}

pub struct Renderer {
    device: gpu::Device,
    queue: gpu::Queue,
    surface: gpu::Surface<'static>,
    config: gpu::SurfaceConfiguration,
    pipeline: gpu::RenderPipeline,
    alpha_pipeline: gpu::RenderPipeline,
    depth: gpu::TextureView,
    camera: gpu::Buffer,
    bind_group: gpu::BindGroup,
    shadows: shadow::ShadowMaps,
    instance_buffer: gpu::Buffer,
    instances: Vec<Instance>,
    geometry: Vec<Geometry>,
    flex_geometry: Vec<Option<usize>>,
    skin_geometry: Vec<usize>,
    skin_vertices: Vec<SkinVertex>,
    surface_vertices: Vec<Vertex>,
    appearances: Vec<texturing::Appearance>,
    skybox: Option<(gpu::RenderPipeline, texturing::Appearance)>,
    lost: std::sync::Arc<std::sync::Mutex<Option<String>>>,
}

impl Drop for Renderer {
    fn drop(&mut self) {
        self.device.destroy();
    }
}

#[derive(Clone, Copy)]
pub struct View {
    pub projection: M4,
    pub pose: Isometry3<f64>,
}

impl View {
    pub fn make(
        model: &Model,
        data: &Data,
        camera: Option<usize>,
        orbit: &Orbit,
        aspect: f64,
    ) -> Self {
        let (projection, pose) = if let Some(camera) = camera {
            let authored = &model.cameras()[camera];
            let extent = model.statistics().extent;
            let map = &model.visual().map;
            let projection = authored.projection(
                aspect,
                f64::from(map.znear) * extent,
                f64::from(map.zfar) * extent,
            );
            (projection, data.camera_pose(camera))
        } else {
            let near = (orbit.scale * 0.001).clamp(0.0001, 0.05);
            let far = orbit.scale.max(1.) * 1000.;
            let (yaw_sin, yaw_cos) = orbit.yaw.sin_cos();
            let (pitch_sin, pitch_cos) = orbit.pitch.sin_cos();
            let position = orbit.focus
                + orbit.distance * V3::new(pitch_cos * yaw_cos, pitch_cos * yaw_sin, pitch_sin);
            (
                Perspective3::new(aspect, 45_f64.to_radians(), near, far).to_homogeneous(),
                Isometry3::look_at_rh(&position.into(), &orbit.focus.into(), &V3::z()).inverse(),
            )
        };
        let mut depth = M4::identity();
        depth[(2, 2)] = 0.5;
        depth[(2, 3)] = 0.5;
        Self {
            projection: depth * projection,
            pose,
        }
    }

    fn matrix(&self) -> M4 {
        self.projection * self.pose.inverse().to_homogeneous()
    }

    pub fn ray(&self, x: f64, y: f64) -> Option<(V3, V3)> {
        let inverse = self.matrix().try_inverse()?;
        let point = |z| {
            let p = inverse * nalgebra::Vector4::new(x, y, z, 1.);
            p.xyz() / p.w
        };
        let origin = point(0.);
        let direction = (point(1.) - origin).normalize();
        Some((origin, direction))
    }
}

pub struct Orbit {
    pub focus: V3,
    pub distance: f64,
    pub scale: f64,
    pub pitch: f64,
    pub yaw: f64,
}

impl Orbit {
    pub fn frame(model: &Model, data: &Data) -> Self {
        let mut low = V3::repeat(f64::INFINITY);
        let mut high = V3::repeat(f64::NEG_INFINITY);
        for (geom, pose) in model.geoms().iter().zip(data.geom_poses()) {
            if geom.shape == Shape::Plane {
                continue;
            }
            let center = pose.translation.vector;
            let radius = match geom.shape {
                Shape::Mesh(i) => model.meshes()[i]
                    .vertices
                    .iter()
                    .map(V3::norm)
                    .fold(0., f64::max),
                Shape::HeightField(i) => {
                    let [x, y, elevation, depth] = model.heightfields()[i].size;
                    V3::new(x, y, elevation.max(depth)).norm()
                }
                Shape::Sphere => geom.size.x,
                _ => geom.size.norm(),
            };
            low = low.inf(&(center - V3::repeat(radius)));
            high = high.sup(&(center + V3::repeat(radius)));
        }
        for (id, flex) in model.flexes().iter().enumerate() {
            let radius = data
                .flex_boxes(id)
                .iter()
                .flatten()
                .map(|cuboid| cuboid.half_size.xy().norm())
                .fold(flex.radius, f64::max);
            for &point in &data.flex_positions()[flex.vertices.clone()] {
                low = low.inf(&(point - V3::repeat(radius)));
                high = high.sup(&(point + V3::repeat(radius)));
            }
        }
        let (focus, scale) = if low.x.is_finite() {
            ((low + high) * 0.5, (high - low).amax().max(0.1))
        } else {
            (V3::zeros(), 1.)
        };
        Self {
            focus,
            scale,
            distance: scale * 1.8,
            pitch: 0.55,
            yaw: -0.95,
        }
    }
}

impl Renderer {
    pub async fn new(canvas: HtmlCanvasElement, model: &Model) -> Result<Self, String> {
        let mut descriptor = gpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = gpu::Backends::BROWSER_WEBGPU;
        let instance = gpu::Instance::new(descriptor);
        let surface = instance
            .create_surface(gpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| e.to_string())?;
        let adapter = instance.request_adapter(&gpu::RequestAdapterOptions { compatible_surface: Some(&surface), ..Default::default() })
            .await.map_err(|e| format!("WebGPU adapter unavailable. Open this page in a WebGPU browser on localhost or HTTPS. {e}"))?;
        let (device, queue) = adapter
            .request_device(&gpu::DeviceDescriptor::default())
            .await
            .map_err(|e| e.to_string())?;
        let lost = std::sync::Arc::new(std::sync::Mutex::new(None));
        let report = lost.clone();
        device.set_device_lost_callback(move |_, message| {
            report
                .lock()
                .unwrap()
                .get_or_insert_with(|| format!("WebGPU device lost. Reload this page. {message}"));
        });
        let report = lost.clone();
        device.on_uncaptured_error(std::sync::Arc::new(move |error| {
            report
                .lock()
                .unwrap()
                .get_or_insert_with(|| format!("WebGPU rendering failed: {error}"));
        }));
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);
        let config = surface
            .get_default_config(&adapter, width, height)
            .ok_or("No WebGPU canvas format")?;
        surface.configure(&device, &config);
        let depth = depth_texture(&device, width, height);
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("MuJoCo geometry"),
            source: gpu::ShaderSource::Wgsl(include_str!("viewer.wgsl").into()),
        });
        let shadow_size = model.visual().quality.shadowsize.max(0) as u32;
        let shadow_count = if shadow_size == 0 {
            0
        } else {
            scene_lights(model)
                .filter(|(_, light)| light.cast_shadow)
                .count() as u32
        };
        let shadows = shadow::ShadowMaps::new(&device, &shader, shadow_size, shadow_count);
        let camera = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("Camera uniform"),
            size: std::mem::size_of::<Scene>() as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("Camera layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                shadow::TEXTURE_LAYOUT,
                shadow::SAMPLER_LAYOUT,
            ],
        });
        let material_layout = texturing::layout(&device);
        let (appearances, skybox) = texturing::upload(&device, &queue, &material_layout, model);
        let layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&uniform_layout), Some(&material_layout)],
            immediate_size: 0,
        });
        let bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("Camera binding"),
            layout: &uniform_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&shadows.texture),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::Sampler(&shadows.sampler),
                },
            ],
        });
        let pipeline = make_pipeline(&device, &layout, &shader, config.format, false);
        let alpha_pipeline = make_pipeline(&device, &layout, &shader, config.format, true);
        let skybox = skybox.map(|appearance| {
            (
                skybox_pipeline(&device, &layout, &shader, config.format),
                appearance,
            )
        });
        let quality = &model.visual().quality;
        let capsule = capsule_vertices(
            quality.numslices.clamp(3, 128) as u8,
            (quality.numstacks / 2).clamp(1, 64) as u8,
        )
        .into_iter()
        .map(|vertex| Vertex {
            position: vertex.position,
            normal: vertex.normal,
            uv: vertex.uv,
        })
        .collect();
        let mut geometry: Vec<_> = [plane(), cube(), sphere(), cylinder(), capsule]
            .into_iter()
            .chain(
                model
                    .meshes()
                    .iter()
                    .zip(model.mesh_attributes())
                    .map(|(mesh, attributes)| triangles(mesh, attributes)),
            )
            .chain(
                model
                    .heightfields()
                    .iter()
                    .map(|field| field.triangles().flat_map(face_vertices).collect()),
            )
            .map(|vertices| {
                let buffer = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                    label: Some("Static MuJoCo mesh"),
                    contents: cast_slice(&vertices),
                    usage: gpu::BufferUsages::VERTEX,
                });
                Geometry {
                    buffer,
                    count: vertices.len() as u32,
                }
            })
            .collect();
        let flex_geometry = model
            .flexes()
            .iter()
            .map(|flex| {
                if flex.triangles.is_empty() {
                    return None;
                }
                let count = flex.triangles.len() * if flex.dimension == 2 { 6 } else { 3 };
                let buffer = device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("Deforming MuJoCo surface"),
                    size: (count * std::mem::size_of::<Vertex>()) as u64,
                    usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let index = geometry.len();
                geometry.push(Geometry { buffer, count: 0 });
                Some(index)
            })
            .collect();
        let skin_geometry = model
            .skins()
            .iter()
            .map(|skin| {
                let buffer = device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("Deforming MuJoCo skin"),
                    size: (3 * skin.triangles.len() * std::mem::size_of::<Vertex>()) as u64,
                    usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let index = geometry.len();
                geometry.push(Geometry { buffer, count: 0 });
                index
            })
            .collect();
        let count = model.geoms().len() + model.sites().len();
        let instance_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("World transforms"),
            size: (count.max(1) * std::mem::size_of::<Instance>()) as u64,
            usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            device,
            queue,
            surface,
            config,
            pipeline,
            alpha_pipeline,
            depth,
            camera,
            bind_group,
            shadows,
            instance_buffer,
            instances: vec![Instance::zeroed(); count],
            geometry,
            flex_geometry,
            skin_geometry,
            skin_vertices: Vec::new(),
            surface_vertices: Vec::new(),
            appearances,
            skybox,
            lost,
        })
    }

    pub fn aspect(&self) -> f64 {
        f64::from(self.config.width) / f64::from(self.config.height)
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        if let Some(error) = self.lost.lock().unwrap().as_ref() {
            return Err(error.clone());
        }
        let limit = self.device.limits().max_texture_dimension_2d;
        let width = width.clamp(1, limit);
        let height = height.clamp(1, limit);
        if self.config.width != width || self.config.height != height {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            self.depth = depth_texture(&self.device, width, height);
        }
        Ok(())
    }

    pub fn render(
        &mut self,
        model: &Model,
        data: &Data,
        view: View,
        groups: &Groups,
        scale: f64,
    ) -> Result<(), String> {
        if let Some(error) = self.lost.lock().unwrap().as_ref() {
            return Err(error.clone());
        }
        let frame = match self.surface.get_current_texture() {
            gpu::CurrentSurfaceTexture::Success(frame)
            | gpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            gpu::CurrentSurfaceTexture::Timeout | gpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            gpu::CurrentSurfaceTexture::Outdated | gpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            other => {
                return Err(format!(
                    "Could not acquire the WebGPU canvas frame: {other:?}"
                ));
            }
        };
        let scene = frame
            .texture
            .create_view(&gpu::TextureViewDescriptor::default());
        let view_projection = view.matrix();
        let [x, y, z]: [f32; 3] = view.pose.translation.vector.cast().into();
        let mut uniforms = Scene {
            transform: view_projection.cast::<f32>().into(),
            lights: [Light::zeroed(); 8],
            unproject: if self.skybox.is_some() {
                view_projection
                    .try_inverse()
                    .unwrap_or_else(M4::identity)
                    .cast::<f32>()
                    .into()
            } else {
                [[0.; 4]; 4]
            },
            eye_ambient: [x, y, z, 0.],
        };
        let headlight = model.visual().headlight;
        // Match the classic renderer, which enables the headlight in Auto mode.
        let mut count = 0;
        if headlight.active != HeadlightMode::Off {
            let toward_eye = view.pose.rotation * V3::z();
            uniforms.lights[0] = Light {
                vector: vec4(toward_eye.cast().into(), 0.),
                ambient: vec4(headlight.ambient, 0.),
                diffuse: vec4(headlight.diffuse, 0.),
                specular: vec4(headlight.specular, 0.),
                ..Light::zeroed()
            };
            count = 1;
        }
        let mut shadow_count = 0;
        for (uniform, (id, light)) in uniforms.lights[count..].iter_mut().zip(scene_lights(model)) {
            let (position, direction) = data.light_pose(id);
            let (vector, w) = if light.directional {
                (-direction, 0.)
            } else {
                (position, 1.)
            };
            let (cutoff, exponent) = if light.cutoff == 180. {
                (-1., 0.)
            } else {
                (
                    light.cutoff.clamp(0., 90.).to_radians().cos(),
                    light.exponent.clamp(0., 128.),
                )
            };
            *uniform = Light {
                vector: vec4(vector.cast().into(), w),
                direction_cutoff: vec4(direction.cast().into(), cutoff),
                attenuation_exponent: vec4(light.attenuation, exponent),
                ambient: vec4(light.ambient, 0.),
                diffuse: vec4(light.diffuse, 0.),
                specular: vec4(light.specular, 0.),
                shadow_transform: [[0.; 4]; 4],
            };
            if let Some(transform) =
                light.shadow_transform(position, direction, model.statistics(), model.visual())
            {
                uniform.shadow_transform = transform.cast::<f32>().into();
                self.shadows
                    .write_transform(&self.queue, shadow_count, &uniform.shadow_transform);
                shadow_count += 1;
                // Zero means the light has no map. The shader converts other values to layer indices.
                uniform.ambient[3] = shadow_count as f32;
            }
            count += 1;
        }
        if count == 0 {
            uniforms.eye_ambient[3] = 0.3;
        }
        self.queue
            .write_buffer(&self.camera, 0, bytes_of(&uniforms));
        // MuJoCo clamps groups past the last to it.
        let visible = |group: u32| groups[(group as usize).min(groups.len() - 1)];
        self.instances
            .truncate(model.geoms().len() + model.sites().len());
        for (index, (geom, pose)) in model.geoms().iter().zip(data.geom_poses()).enumerate() {
            let size = dimensions(geom.shape, geom.size, scale);
            self.instances[index] = transform(pose, geom.shape, size, geom.rgba);
        }
        for (index, site) in model.sites().iter().enumerate() {
            let (shape, size) = (site.shape, site.size);
            self.instances[model.geoms().len() + index] = transform(
                &data.site_poses()[index],
                shape,
                dimensions(shape, size, scale),
                site.rgba,
            );
        }
        let camera = view.pose.inverse();
        let mut tendon_draws = Vec::new();
        // MuJoCo 4.0.1 caps both catenaries and wrapping arcs at 64 points.
        let curve_points = model
            .visual()
            .quality
            .numslices
            .saturating_add(1)
            .clamp(3, 64) as u16;
        for (id, tendon) in model.tendons().iter().enumerate() {
            if !visible(tendon.group) || tendon.rgba[3] <= 0. || tendon.width <= 0. {
                continue;
            }
            let curve = crate::graphics::tendon_curve(data, id, curve_points);
            let mut rgba = tendon.rgba;
            if curve.is_none()
                && tendon.material.is_none()
                && rgba == [0.5, 0.5, 0.5, 1.]
                && let Some(impedance) = data.tendon_limit_impedance(id)
            {
                let constraint = model.visual().rgba.constraint;
                for i in 0..3 {
                    rgba[i] =
                        ((1. - impedance) * 0.5 + impedance * f64::from(constraint[i])) as f32;
                }
            }
            let mut add_segment = |a, b| {
                let Some((pose, half_length)) = segment_pose(a, b) else {
                    return;
                };
                let size = V3::new(tendon.width, tendon.width, half_length);
                let index = self.instances.len() as u32;
                let depth = camera.transform_point(&pose.translation.vector.into()).z;
                self.instances
                    .push(transform(&pose, Shape::Capsule, size, rgba));
                tendon_draws.push((index, depth, rgba[3], tendon.material));
            };
            if let Some(curve) = curve {
                for pair in curve.windows(2) {
                    add_segment(pair[0], pair[1]);
                }
            } else if let Some(path) = data.tendon_path(id) {
                tendon_segments(model, data, path, curve_points, add_segment);
            }
        }
        let mut surface_draws = Vec::new();
        for (id, flex) in model.flexes().iter().enumerate() {
            if !visible(flex.group) || flex.rgba[3] <= 0. {
                continue;
            }
            let mut add = |mesh, pose: Isometry3<f64>, shape, size, center| {
                let index = self.instances.len() as u32;
                self.instances
                    .push(transform(&pose, shape, size, flex.rgba));
                let depth = camera.transform_point(&center).z;
                let material = if flex.dimension > 1 && flex.triangle_texcoords.is_empty() {
                    None
                } else {
                    flex.material
                };
                surface_draws.push((mesh, index, depth, flex.rgba[3], material));
            };
            let positions = &data.flex_positions()[flex.vertices.clone()];
            if flex.dimension == 1 {
                let boxes = data.flex_boxes(id);
                if boxes.is_empty() {
                    for &[a, b] in &flex.edges {
                        if let Some((pose, half_length)) = segment_pose(positions[a], positions[b])
                        {
                            add(
                                3,
                                pose,
                                Shape::Cylinder,
                                V3::new(flex.radius, flex.radius, half_length),
                                pose.translation.vector.into(),
                            );
                        }
                    }
                    for &point in positions {
                        let pose = Isometry3::from_parts(
                            Translation3::from(point),
                            UnitQuaternion::identity(),
                        );
                        add(
                            2,
                            pose,
                            Shape::Sphere,
                            V3::repeat(flex.radius),
                            point.into(),
                        );
                    }
                } else {
                    for cuboid in boxes.into_iter().flatten() {
                        add(
                            1,
                            cuboid.pose,
                            Shape::Box,
                            cuboid.half_size,
                            cuboid.pose.translation.vector.into(),
                        );
                    }
                }
            } else if let Some(mesh) = self.flex_geometry[id] {
                self.surface_vertices.clear();
                for (id, &indices) in flex.triangles.iter().enumerate() {
                    let [a, b, c] = indices.map(|vertex| positions[vertex]);
                    let Some(normal) = (b - a).cross(&(c - a)).try_normalize(1e-15) else {
                        continue;
                    };
                    let offset = normal * flex.radius;
                    let texcoords = flex.triangle_texcoords.get(id).copied();
                    let mut front = face_vertices([a + offset, b + offset, c + offset]);
                    if let Some(texcoords) = texcoords {
                        for (vertex, uv) in front.iter_mut().zip(texcoords) {
                            vertex.uv = uv;
                        }
                    }
                    self.surface_vertices.extend(front);
                    if flex.dimension == 2 {
                        let mut back = face_vertices([a - offset, c - offset, b - offset]);
                        if let Some([a, b, c]) = texcoords {
                            for (vertex, uv) in back.iter_mut().zip([a, c, b]) {
                                vertex.uv = uv;
                            }
                        }
                        self.surface_vertices.extend(back);
                    }
                }
                if !self.surface_vertices.is_empty() {
                    let geometry = &mut self.geometry[mesh];
                    geometry.count = self.surface_vertices.len() as u32;
                    self.queue.write_buffer(
                        &geometry.buffer,
                        0,
                        cast_slice(&self.surface_vertices),
                    );
                    let center = positions.iter().copied().sum::<V3>() / positions.len() as f64;
                    add(
                        mesh,
                        Isometry3::identity(),
                        Shape::Box,
                        V3::repeat(1.),
                        center.into(),
                    );
                }
            }
        }
        for (skin, &mesh) in model.skins().iter().zip(&self.skin_geometry) {
            let rgba = match skin.material {
                Some(id) if skin.rgba == [0.5, 0.5, 0.5, 1.] => model.materials()[id].rgba,
                _ => skin.rgba,
            };
            if !visible(skin.group) || rgba[3] <= 0. {
                continue;
            }
            skin.deform(data.body_poses(), &mut self.skin_vertices)?;
            self.surface_vertices.clear();
            self.surface_vertices
                .extend(skin.triangles.iter().flatten().map(|&id| {
                    let SkinVertex { position, normal } = self.skin_vertices[id];
                    Vertex {
                        position,
                        normal,
                        uv: skin.texcoords.get(id).copied().unwrap_or_default(),
                    }
                }));
            let geometry = &mut self.geometry[mesh];
            geometry.count = self.surface_vertices.len() as u32;
            self.queue
                .write_buffer(&geometry.buffer, 0, cast_slice(&self.surface_vertices));
            let id = self.instances.len() as u32;
            self.instances.push(transform(
                &Isometry3::identity(),
                Shape::Box,
                V3::repeat(1.),
                rgba,
            ));
            let center = data.body_poses()[skin.bones[0].body]
                .translation
                .vector
                .into();
            let depth = camera.transform_point(&center).z;
            surface_draws.push((mesh, id, depth, rgba[3], skin.material));
        }
        if !self.instances.is_empty() {
            let bytes = (self.instances.len() * std::mem::size_of::<Instance>()) as u64;
            if bytes > self.instance_buffer.size() {
                self.instance_buffer = self.device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("World transforms"),
                    size: bytes.next_power_of_two(),
                    usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            self.queue
                .write_buffer(&self.instance_buffer, 0, cast_slice(&self.instances));
        }
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor::default());
        let mesh = |shape| mesh_index(shape, model.meshes().len());
        if shadow_count > 0 {
            let geoms = model.geoms().iter().enumerate().filter_map(|(id, geom)| {
                (geom.cast_shadow && visible(geom.group) && geom.rgba[3] > 0.)
                    .then_some((mesh(geom.shape), id as u32))
            });
            let sites = model.sites().iter().enumerate().filter_map(|(id, site)| {
                (visible(site.group) && site.rgba[3] > 0.)
                    .then_some((mesh(site.shape), (model.geoms().len() + id) as u32))
            });
            let tendons = tendon_draws
                .iter()
                .map(|&(id, _, _, _)| (mesh(Shape::Capsule), id));
            let surfaces = surface_draws.iter().map(|&(mesh, id, _, _, _)| (mesh, id));
            let casters: Vec<_> = geoms.chain(sites).chain(tendons).chain(surfaces).collect();
            self.shadows.render(
                &mut encoder,
                shadow_count,
                &self.instance_buffer,
                &self.geometry,
                &casters,
            );
        }
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("MuJoCo view"),
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: &scene,
                    depth_slice: None,
                    resolve_target: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Clear(gpu::Color {
                            r: 0.095,
                            g: 0.115,
                            b: 0.145,
                            a: 1.,
                        }),
                        store: gpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.),
                        store: gpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            if let Some((pipeline, skybox)) = &self.skybox {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(1, &skybox.binding, &[]);
                pass.draw(0..3, 0..1);
            }
            pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            let mut transparent = Vec::new();
            pass.set_pipeline(&self.pipeline);
            let mut draw = |mesh, index, depth, alpha, material: Option<usize>| {
                let appearance = material.map_or(0, |id| id + 1);
                if alpha >= 1. && !self.appearances[appearance].transparent {
                    let geometry: &Geometry = &self.geometry[mesh];
                    pass.set_bind_group(1, &self.appearances[appearance].binding, &[]);
                    pass.set_vertex_buffer(0, geometry.buffer.slice(..));
                    pass.draw(0..geometry.count, index..index + 1);
                } else if alpha > 0. {
                    transparent.push((mesh, index, depth, appearance));
                }
            };
            for (index, (geom, pose)) in model.geoms().iter().zip(data.geom_poses()).enumerate() {
                if visible(geom.group) {
                    let depth = camera.transform_point(&pose.translation.vector.into()).z;
                    draw(
                        mesh(geom.shape),
                        index as u32,
                        depth,
                        geom.rgba[3],
                        geom.material,
                    );
                }
            }
            for (index, site) in model.sites().iter().enumerate() {
                if visible(site.group) {
                    let depth = camera
                        .transform_point(&data.site_poses()[index].translation.vector.into())
                        .z;
                    draw(
                        mesh(site.shape),
                        (model.geoms().len() + index) as u32,
                        depth,
                        site.rgba[3],
                        site.material,
                    );
                }
            }
            for (index, depth, alpha, material) in tendon_draws {
                draw(mesh(Shape::Capsule), index, depth, alpha, material);
            }
            for (mesh, index, depth, alpha, material) in surface_draws {
                draw(mesh, index, depth, alpha, material);
            }
            transparent.sort_by(|a, b| a.2.total_cmp(&b.2));
            if !transparent.is_empty() {
                pass.set_pipeline(&self.alpha_pipeline);
            }
            for (mesh, index, _, appearance) in transparent {
                let geometry = &self.geometry[mesh];
                pass.set_bind_group(1, &self.appearances[appearance].binding, &[]);
                pass.set_vertex_buffer(0, geometry.buffer.slice(..));
                pass.draw(0..geometry.count, index..index + 1);
            }
        }
        self.queue.submit([encoder.finish()]);
        frame.present();
        Ok(())
    }
}

fn segment_pose(a: V3, b: V3) -> Option<(Isometry3<f64>, f64)> {
    let delta = b - a;
    let length = delta.norm();
    if length <= 1e-15 {
        return None;
    }
    let rotation = UnitQuaternion::rotation_between(&V3::z(), &(delta / length))
        .unwrap_or_else(|| UnitQuaternion::from_axis_angle(&V3::x_axis(), std::f64::consts::PI));
    Some((
        Isometry3::from_parts(Translation3::from((a + b) * 0.5), rotation),
        length * 0.5,
    ))
}

fn scene_lights(model: &Model) -> impl Iterator<Item = (usize, &mujoco_core::Light)> {
    let headlight = usize::from(model.visual().headlight.active != HeadlightMode::Off);
    model
        .lights()
        .iter()
        .enumerate()
        .take(100 - headlight)
        .filter(|(_, light)| matches!(light.kind, LightKind::Directional | LightKind::Spot))
        .take(8 - headlight)
}

fn make_pipeline(
    device: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    format: gpu::TextureFormat,
    alpha: bool,
) -> gpu::RenderPipeline {
    device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("MuJoCo meshes"),
        layout: Some(layout),
        vertex: gpu::VertexState {
            module: shader,
            entry_point: Some("vertex"),
            compilation_options: Default::default(),
            buffers: &GEOMETRY_LAYOUTS,
        },
        primitive: gpu::PrimitiveState {
            cull_mode: Some(gpu::Face::Back),
            ..Default::default()
        },
        fragment: Some(gpu::FragmentState {
            module: shader,
            entry_point: Some(if alpha {
                "fragment_transparent"
            } else {
                "fragment"
            }),
            compilation_options: Default::default(),
            targets: &[Some(gpu::ColorTargetState {
                format,
                blend: alpha.then_some(gpu::BlendState::ALPHA_BLENDING),
                write_mask: gpu::ColorWrites::ALL,
            })],
        }),
        depth_stencil: Some(gpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(!alpha),
            depth_compare: Some(gpu::CompareFunction::Less),
            stencil: gpu::StencilState::default(),
            bias: gpu::DepthBiasState::default(),
        }),
        multisample: gpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn depth_texture(device: &gpu::Device, width: u32, height: u32) -> gpu::TextureView {
    device
        .create_texture(&gpu::TextureDescriptor {
            label: Some("MuJoCo depth"),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: DEPTH,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&gpu::TextureViewDescriptor::default())
}

fn skybox_pipeline(
    device: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    format: gpu::TextureFormat,
) -> gpu::RenderPipeline {
    device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("MuJoCo skybox"),
        layout: Some(layout),
        vertex: gpu::VertexState {
            module: shader,
            entry_point: Some("sky_vertex"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(gpu::FragmentState {
            module: shader,
            entry_point: Some("sky_fragment"),
            compilation_options: Default::default(),
            targets: &[Some(gpu::ColorTargetState {
                format,
                blend: None,
                write_mask: gpu::ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: Some(gpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(false),
            depth_compare: Some(gpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn dimensions(shape: Shape, size: V3, scale: f64) -> V3 {
    match shape {
        Shape::Plane => V3::new(
            if size.x > 0. { size.x } else { scale * 30. },
            if size.y > 0. { size.y } else { scale * 30. },
            1.,
        ),
        Shape::Sphere => V3::repeat(size.x),
        Shape::Capsule | Shape::Cylinder => V3::new(size.x, size.x, size.y),
        Shape::Box | Shape::Ellipsoid => size,
        Shape::Mesh(_) | Shape::HeightField(_) => V3::repeat(1.),
    }
}

fn transform(pose: &Isometry3<f64>, shape: Shape, dimensions: V3, rgba: [f32; 4]) -> Instance {
    let (scale, capsule_half_length) = if shape == Shape::Capsule {
        (V3::repeat(dimensions.x), dimensions.z as f32)
    } else {
        (dimensions, -1.)
    };
    let matrix = pose.to_homogeneous().prepend_nonuniform_scaling(&scale);
    let rotation = pose.rotation.to_rotation_matrix();
    let normal_scale = if shape == Shape::Ellipsoid {
        dimensions.map(f64::recip)
    } else {
        V3::repeat(1.)
    };
    Instance {
        transform: matrix.cast::<f32>().into(),
        rotation: std::array::from_fn(|column| {
            [
                (rotation[(0, column)] * normal_scale[column]) as f32,
                (rotation[(1, column)] * normal_scale[column]) as f32,
                (rotation[(2, column)] * normal_scale[column]) as f32,
                if column == 0 { capsule_half_length } else { 0. },
            ]
        }),
        rgba,
    }
}

fn mesh_index(shape: Shape, mesh_count: usize) -> usize {
    match shape {
        Shape::Plane => 0,
        Shape::Box => 1,
        Shape::Sphere | Shape::Ellipsoid => 2,
        Shape::Cylinder => 3,
        Shape::Capsule => 4,
        Shape::Mesh(index) => FIRST_MODEL_MESH + index,
        Shape::HeightField(index) => FIRST_MODEL_MESH + mesh_count + index,
    }
}

fn tendon_segments(
    model: &Model,
    data: &Data,
    path: &[TendonPoint],
    curve_points: u16,
    mut draw: impl FnMut(V3, V3),
) {
    let position = |point| match point {
        TendonPoint::Site(point)
        | TendonPoint::Wrap {
            position: point, ..
        } => Some(point),
        TendonPoint::Pulley => None,
    };
    for (i, points) in path.windows(2).enumerate() {
        let (Some(a), Some(b)) = (position(points[0]), position(points[1])) else {
            continue;
        };
        if let [TendonPoint::Wrap { geom, .. }, TendonPoint::Wrap { .. }] = points
            && let (Some(previous), Some(next)) = (
                i.checked_sub(1)
                    .and_then(|id| path.get(id))
                    .copied()
                    .and_then(position),
                path.get(i + 2).copied().and_then(position),
            )
            && let Some(geom_data) = model.geoms().get(*geom)
        {
            let pose = &data.geom_poses()[*geom];
            let (origin, radius) = (pose.translation.vector, geom_data.size.x);
            let axis = if geom_data.shape == Shape::Cylinder {
                pose.rotation * V3::z()
            } else {
                V3::zeros()
            };
            let [height_a, height_b] = [axis.dot(&(a - origin)), axis.dot(&(b - origin))];
            let u = a - origin - axis * height_a;
            let v = b - origin - axis * height_b;
            let normal = u.cross(&(a - previous)) + v.cross(&(next - b));
            let normal = if geom_data.shape == Shape::Cylinder {
                let winding = axis.dot(&normal);
                let winding = if winding.abs() < 1e-15 {
                    axis.dot(&u.cross(&v))
                } else {
                    winding
                };
                if winding >= 0. { axis } else { -axis }
            } else {
                normal.try_normalize(1e-15).unwrap_or_else(|| u.cross(&v))
            };
            if let (Some(u), Some(normal)) = (u.try_normalize(1e-15), normal.try_normalize(1e-15)) {
                let tangent = normal.cross(&u).normalize();
                let mut angle = tangent.dot(&v).atan2(u.dot(&v));
                if angle < -1e-6 {
                    angle += std::f64::consts::TAU;
                }
                let max_segments = f64::from(curve_points - 1);
                let count = (angle.max(0.) / std::f64::consts::PI * max_segments)
                    .round()
                    .clamp(1., max_segments) as u32;
                let mut start = a;
                for segment in 1..count {
                    let fraction = segment as f64 / count as f64;
                    let (sin, cos) = (angle * fraction).sin_cos();
                    let end = origin
                        + radius * (u * cos + tangent * sin)
                        + axis * (height_a + fraction * (height_b - height_a));
                    draw(start, end);
                    start = end;
                }
                draw(start, b);
                continue;
            }
        }
        draw(a, b);
    }
}

fn vertex(point: V3, normal: V3) -> Vertex {
    Vertex {
        position: point.cast::<f32>().into(),
        normal: normal.cast::<f32>().into(),
        uv: [(0.5 + 0.5 * point.x) as f32, (0.5 - 0.5 * point.y) as f32],
    }
}

fn plane() -> Vec<Vertex> {
    [
        (-1., -1.),
        (1., -1.),
        (1., 1.),
        (-1., -1.),
        (1., 1.),
        (-1., 1.),
    ]
    .into_iter()
    .map(|(x, y)| vertex(V3::new(x, y, 0.), V3::z()))
    .collect()
}

fn cube() -> Vec<Vertex> {
    let mut vertices = Vec::with_capacity(36);
    for normal in [V3::x(), -V3::x(), V3::y(), -V3::y(), V3::z(), -V3::z()] {
        let axis = if normal.z != 0. { V3::x() } else { V3::z() };
        let tangent = normal.cross(&axis);
        for (x, y) in [
            (-1., -1.),
            (1., -1.),
            (1., 1.),
            (-1., -1.),
            (1., 1.),
            (-1., 1.),
        ] {
            let mut corner = vertex(normal + x * axis + y * tangent, normal);
            corner.uv = [(0.5 + 0.5 * x) as f32, (0.5 - 0.5 * y) as f32];
            vertices.push(corner);
        }
    }
    vertices
}

fn sphere() -> Vec<Vertex> {
    let mut vertices = Vec::new();
    let (rows, cols) = (16, 24);
    let point = |row, col| {
        let theta = std::f64::consts::PI * f64::from(row) / f64::from(rows);
        let phi = std::f64::consts::TAU * f64::from(col) / f64::from(cols);
        V3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        )
    };
    for row in 0..rows {
        for col in 0..cols {
            let a = (row, col);
            let b = (row + 1, col);
            let c = (row + 1, col + 1);
            let d = (row, col + 1);
            vertices.extend([a, b, c, a, c, d].map(|(r, c)| {
                let point = point(r, c);
                let mut corner = vertex(point, point);
                corner.uv = [c as f32 / cols as f32, r as f32 / rows as f32];
                corner
            }));
        }
    }
    vertices
}

fn cylinder() -> Vec<Vertex> {
    let segments = 24;
    let mut vertices = Vec::with_capacity(segments * 12);
    let radial = |index| {
        let azimuth = std::f64::consts::TAU * (index as f64) / segments as f64;
        V3::new(azimuth.cos(), azimuth.sin(), 0.)
    };
    let up = V3::z();
    for i in 0..segments {
        let a = radial(i);
        let b = radial(i + 1);
        let (bottom_a, bottom_b) = (a - up, b - up);
        let (top_a, top_b) = (a + up, b + up);
        let side = |point: V3, normal, col| {
            let mut corner = vertex(point, normal);
            corner.uv = [col as f32 / segments as f32, (0.5 - 0.5 * point.z) as f32];
            corner
        };
        vertices.extend([
            side(bottom_a, a, i),
            side(bottom_b, b, i + 1),
            side(top_b, b, i + 1),
            side(bottom_a, a, i),
            side(top_b, b, i + 1),
            side(top_a, a, i),
            vertex(up, up),
            vertex(top_a, up),
            vertex(top_b, up),
            vertex(-up, -up),
            vertex(bottom_b, -up),
            vertex(bottom_a, -up),
        ]);
    }
    vertices
}

fn triangles(mesh: &Mesh, attributes: &MeshAttributes) -> Vec<Vertex> {
    mesh.faces
        .iter()
        .zip(
            attributes
                .face_normals
                .iter()
                .zip(&attributes.face_texcoords),
        )
        .flat_map(|(face, (normal_indices, texcoord_indices))| {
            let mut vertices = face_vertices(face.map(|i| mesh.vertices[i as usize]));
            for ((vertex, &index), &texcoord) in vertices
                .iter_mut()
                .zip(normal_indices)
                .zip(texcoord_indices)
            {
                if let Some(&normal) = attributes.normals.get(index as usize) {
                    let alignment = Vector3::from(normal).dot(&Vector3::from(vertex.normal));
                    if !attributes.texcoords.is_empty() || alignment >= 0.8 {
                        vertex.normal = normal;
                    }
                }
                if let Some(&uv) = attributes.texcoords.get(texcoord as usize) {
                    vertex.uv = uv;
                }
            }
            vertices
        })
        .collect()
}

fn face_vertices([a, b, c]: [V3; 3]) -> [Vertex; 3] {
    let normal = (b - a)
        .cross(&(c - a))
        .try_normalize(1e-15)
        .unwrap_or_else(V3::z);
    [vertex(a, normal), vertex(b, normal), vertex(c, normal)]
}

pub fn pick(
    model: &Model,
    data: &Data,
    origin: V3,
    direction: V3,
    scale: f64,
) -> Option<(usize, V3)> {
    let mut closest = None;
    let mut distance = f64::INFINITY;
    for (geom, pose) in model.geoms().iter().zip(data.geom_poses()) {
        if geom.rgba[3] <= 0. {
            continue;
        }
        let start = pose.inverse_transform_point(&origin.into()).coords;
        let ray = pose.inverse_transform_vector(&direction);
        let hit = match geom.shape {
            Shape::Sphere => {
                let projection = -start.dot(&ray);
                let discriminant =
                    projection * projection - start.norm_squared() + geom.size.x.powi(2);
                if discriminant < 0. {
                    None
                } else {
                    Some(projection - discriminant.sqrt())
                }
            }
            Shape::Ellipsoid => {
                let start = start.component_div(&geom.size);
                let ray = ray.component_div(&geom.size);
                let a = ray.norm_squared();
                let b = start.dot(&ray);
                let discriminant = b * b - a * (start.norm_squared() - 1.);
                if a > 0. && discriminant >= 0. {
                    let root = discriminant.sqrt();
                    [(-b - root) / a, (-b + root) / a]
                        .into_iter()
                        .find(|&t| t >= 0.)
                } else {
                    None
                }
            }
            Shape::Plane if ray.z < -1e-10 => {
                let t = -start.z / ray.z;
                let hit = start + ray * t;
                let size = dimensions(geom.shape, geom.size, scale);
                (hit.x.abs() <= size.x && hit.y.abs() <= size.y).then_some(t)
            }
            Shape::Plane => None,
            Shape::Box => {
                let mut enter: f64 = 0.;
                let mut leave = f64::INFINITY;
                for i in 0..3 {
                    if ray[i].abs() < 1e-12 {
                        if start[i].abs() > geom.size[i] {
                            leave = -1.;
                            break;
                        }
                    } else {
                        let a = (-geom.size[i] - start[i]) / ray[i];
                        let b = (geom.size[i] - start[i]) / ray[i];
                        enter = enter.max(a.min(b));
                        leave = leave.min(a.max(b));
                    }
                }
                (enter <= leave).then_some(enter)
            }
            Shape::Cylinder => ray_cylinder(start, ray, geom.size.x, geom.size.y, true),
            Shape::Capsule => {
                let mut hit = ray_cylinder(start, ray, geom.size.x, geom.size.y, false);
                for sign in [-1., 1.] {
                    let base = start - V3::z() * (sign * geom.size.y);
                    let projection = base.dot(&ray);
                    let discriminant =
                        projection * projection - base.norm_squared() + geom.size.x.powi(2);
                    if discriminant >= 0. {
                        for distance in [
                            -projection - discriminant.sqrt(),
                            -projection + discriminant.sqrt(),
                        ] {
                            if distance >= 0. && sign * (base.z + distance * ray.z) >= 0. {
                                hit = Some(hit.map_or(distance, |old| old.min(distance)));
                            }
                        }
                    }
                }
                hit
            }
            Shape::Mesh(i) => {
                let mesh = &model.meshes()[i];
                mesh.faces
                    .iter()
                    .filter_map(|face| {
                        ray_triangle(start, ray, face.map(|i| mesh.vertices[i as usize]))
                    })
                    .min_by(f64::total_cmp)
            }
            Shape::HeightField(id) => model.heightfields()[id]
                .triangles()
                .filter_map(|triangle| ray_triangle(start, ray, triangle))
                .min_by(f64::total_cmp),
        };
        if let Some(t) = hit
            && t > 0.
            && t < distance
        {
            distance = t;
            closest = Some(geom.body);
        }
    }
    let body = closest?;
    model
        .body_can_move(body)
        .then_some((body, origin + direction * distance))
}

fn ray_triangle(start: V3, ray: V3, [a, b, c]: [V3; 3]) -> Option<f64> {
    let (edge, other) = (b - a, c - a);
    let perpendicular = ray.cross(&other);
    let determinant = edge.dot(&perpendicular);
    if determinant <= 1e-12 {
        return None;
    }
    let translation = start - a;
    let u = translation.dot(&perpendicular) / determinant;
    if !(0. ..=1.).contains(&u) {
        return None;
    }
    let cross = translation.cross(&edge);
    let v = ray.dot(&cross) / determinant;
    let t = other.dot(&cross) / determinant;
    (v >= 0. && u + v <= 1. && t > 0.).then_some(t)
}

fn ray_cylinder(start: V3, ray: V3, radius: f64, half_height: f64, closed: bool) -> Option<f64> {
    let quadratic = ray.xy().norm_squared();
    let projection = start.xy().dot(&ray.xy());
    let discriminant =
        projection.powi(2) - quadratic * (start.xy().norm_squared() - radius.powi(2));
    let sides = (quadratic > 1e-24 && discriminant >= 0.)
        .then(|| [-discriminant.sqrt(), discriminant.sqrt()])
        .into_iter()
        .flatten()
        .map(|root| (-projection + root) / quadratic)
        .filter(|&t| (start.z + t * ray.z).abs() <= half_height);
    let caps = [-half_height, half_height]
        .into_iter()
        .filter(|_| closed && ray.z.abs() > 1e-12)
        .map(|z| (z - start.z) / ray.z)
        .filter(|&t| (start.xy() + t * ray.xy()).norm_squared() <= radius.powi(2));
    sides.chain(caps).filter(|&t| t > 0.).min_by(f64::total_cmp)
}
