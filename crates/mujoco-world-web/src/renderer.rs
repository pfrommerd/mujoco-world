//! Browser WebGPU rendering. Assets are uploaded once per canvas.
use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use mujoco_core::{Data, Mesh, MeshAttributes, Model, Shape, TendonPoint};
use nalgebra::{
    Isometry3, Matrix4, Orthographic3, Perspective3, Translation3, UnitQuaternion, Vector3,
};
use web_sys::HtmlCanvasElement;
use wgpu::{self as gpu, util::DeviceExt};

type V3 = Vector3<f64>;
type M4 = Matrix4<f64>;

const DEPTH: gpu::TextureFormat = gpu::TextureFormat::Depth24Plus;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    transform: [[f32; 4]; 4],
    rotation: [[f32; 4]; 3],
    rgba: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Light {
    vector: [f32; 4],
    ambient: [f32; 4],
    diffuse: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Scene {
    transform: [[f32; 4]; 4],
    lights: [Light; 8],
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
    instance_buffer: gpu::Buffer,
    instances: Vec<Instance>,
    geometry: Vec<Geometry>,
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
        let near = (orbit.scale * 0.001).clamp(0.0001, 0.05);
        let far = orbit.scale.max(1.) * 1000.;
        let (projection, pose) = if let Some(camera) = camera {
            let authored = &model.cameras()[camera];
            let projection = if authored.orthographic {
                let height = authored.fovy * 0.5;
                Orthographic3::new(
                    -height * aspect,
                    height * aspect,
                    -height,
                    height,
                    near,
                    far,
                )
                .to_homogeneous()
            } else {
                Perspective3::new(aspect, authored.fovy.to_radians(), near, far).to_homogeneous()
            };
            (projection, data.camera_pose(camera))
        } else {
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
        let camera = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("Camera uniform"),
            size: std::mem::size_of::<Scene>() as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("Camera layout"),
            entries: &[gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: gpu::ShaderStages::VERTEX_FRAGMENT,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&uniform_layout)],
            immediate_size: 0,
        });
        let bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("Camera binding"),
            layout: &uniform_layout,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let pipeline = make_pipeline(&device, &layout, &shader, config.format, false);
        let alpha_pipeline = make_pipeline(&device, &layout, &shader, config.format, true);
        let geometry = [plane(), cube(), sphere(), cylinder()]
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
            instance_buffer,
            instances: vec![Instance::zeroed(); count],
            geometry,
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
        groups: Option<&[u32]>,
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
        let mut uniforms = Scene {
            transform: view.matrix().cast::<f32>().into(),
            lights: [Light::zeroed(); 8],
        };
        if model.lights().is_empty() {
            uniforms.lights[0] = Light {
                vector: [-0.45, -0.35, 1., 0.],
                ambient: [0.55, 0.55, 0.55, 0.],
                diffuse: [0.45, 0.45, 0.45, 0.],
            };
        }
        for (uniform, light) in uniforms.lights.iter_mut().zip(model.lights()) {
            let pose = &data.body_poses()[light.body];
            let (vector, w) = if light.directional {
                (-pose.transform_vector(&light.direction), 0.)
            } else {
                (pose.transform_point(&light.position.into()).coords, 1.)
            };
            let [r, g, b] = light.ambient;
            let [x, y, z] = light.diffuse;
            *uniform = Light {
                vector: [vector.x as f32, vector.y as f32, vector.z as f32, w],
                ambient: [r, g, b, 0.],
                diffuse: [x, y, z, 0.],
            };
        }
        self.queue
            .write_buffer(&self.camera, 0, bytes_of(&uniforms));
        let visible = |group| groups.is_none_or(|groups| groups.contains(&group));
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
        for (id, tendon) in model.tendons().iter().enumerate() {
            if !visible(tendon.group) || tendon.rgba[3] <= 0. || tendon.width <= 0. {
                continue;
            }
            if let Some(path) = data.tendon_path(id) {
                tendon_segments(model, data, path, |a, b| {
                    let delta = b - a;
                    let length = delta.norm();
                    if length <= 1e-15 {
                        return;
                    }
                    let center = (a + b) * 0.5;
                    let rotation = UnitQuaternion::rotation_between(&V3::z(), &(delta / length))
                        .unwrap_or_else(|| {
                            UnitQuaternion::from_axis_angle(&V3::x_axis(), std::f64::consts::PI)
                        });
                    let pose = Isometry3::from_parts(Translation3::from(center), rotation);
                    let size = V3::new(tendon.width, tendon.width, length * 0.5);
                    let index = self.instances.len() as u32;
                    let depth = camera.transform_point(&center.into()).z;
                    self.instances
                        .push(transform(&pose, Shape::Cylinder, size, tendon.rgba));
                    tendon_draws.push((index, depth, tendon.rgba[3]));
                });
            }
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
            pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            let mut transparent = Vec::new();
            pass.set_pipeline(&self.pipeline);
            let mut draw = |mesh, index, depth, alpha| {
                if alpha >= 1. {
                    let geometry: &Geometry = &self.geometry[mesh];
                    pass.set_vertex_buffer(0, geometry.buffer.slice(..));
                    pass.draw(0..geometry.count, index..index + 1);
                } else if alpha > 0. {
                    transparent.push((mesh, index, depth));
                }
            };
            let mesh = |shape| mesh_index(shape, model.meshes().len());
            for (index, (geom, pose)) in model.geoms().iter().zip(data.geom_poses()).enumerate() {
                if visible(geom.group) {
                    let depth = camera.transform_point(&pose.translation.vector.into()).z;
                    draw(mesh(geom.shape), index as u32, depth, geom.rgba[3]);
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
                    );
                }
            }
            for (index, depth, alpha) in tendon_draws {
                draw(mesh(Shape::Cylinder), index, depth, alpha);
            }
            transparent.sort_by(|a, b| a.2.total_cmp(&b.2));
            if !transparent.is_empty() {
                pass.set_pipeline(&self.alpha_pipeline);
            }
            for (mesh, index, _) in transparent {
                let geometry = &self.geometry[mesh];
                pass.set_vertex_buffer(0, geometry.buffer.slice(..));
                pass.draw(0..geometry.count, index..index + 1);
            }
        }
        self.queue.submit([encoder.finish()]);
        frame.present();
        Ok(())
    }
}

fn make_pipeline(
    device: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    format: gpu::TextureFormat,
    alpha: bool,
) -> gpu::RenderPipeline {
    device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("MuJoCo meshes"), layout: Some(layout),
        vertex: gpu::VertexState {
            module: shader, entry_point: Some("vertex"), compilation_options: Default::default(),
            buffers: &[
                gpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: gpu::VertexStepMode::Vertex,
                    attributes: &gpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                },
                gpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Instance>() as u64, step_mode: gpu::VertexStepMode::Instance,
                    attributes: &gpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4, 4 => Float32x4,
                       5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4],
                },
            ],
        },
        primitive: gpu::PrimitiveState { cull_mode: Some(gpu::Face::Back), ..Default::default() },
        fragment: Some(gpu::FragmentState {
            module: shader, entry_point: Some("fragment"), compilation_options: Default::default(),
            targets: &[Some(gpu::ColorTargetState {
                format, blend: alpha.then_some(gpu::BlendState::ALPHA_BLENDING), write_mask: gpu::ColorWrites::ALL,
            })],
        }),
        depth_stencil: Some(gpu::DepthStencilState {
            format: DEPTH, depth_write_enabled: Some(!alpha), depth_compare: Some(gpu::CompareFunction::Less),
            stencil: gpu::StencilState::default(), bias: gpu::DepthBiasState::default(),
        }),
        multisample: gpu::MultisampleState::default(), multiview_mask: None, cache: None,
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

fn dimensions(shape: Shape, size: V3, scale: f64) -> V3 {
    match shape {
        Shape::Plane => V3::new(
            if size.x > 0. { size.x } else { scale * 30. },
            if size.y > 0. { size.y } else { scale * 30. },
            1.,
        ),
        Shape::Sphere => V3::repeat(size.x),
        Shape::Capsule => V3::new(size.x, size.x, size.x + size.y),
        Shape::Cylinder => V3::new(size.x, size.x, size.y),
        Shape::Box | Shape::Ellipsoid => size,
        Shape::Mesh(_) | Shape::HeightField(_) => V3::repeat(1.),
    }
}

fn transform(pose: &Isometry3<f64>, shape: Shape, dimensions: V3, rgba: [f32; 4]) -> Instance {
    let matrix = pose
        .to_homogeneous()
        .prepend_nonuniform_scaling(&dimensions);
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
                0.,
            ]
        }),
        rgba,
    }
}

fn mesh_index(shape: Shape, mesh_count: usize) -> usize {
    match shape {
        Shape::Plane => 0,
        Shape::Box => 1,
        Shape::Sphere | Shape::Capsule | Shape::Ellipsoid => 2,
        Shape::Cylinder => 3,
        Shape::Mesh(index) => 4 + index,
        Shape::HeightField(index) => 4 + mesh_count + index,
    }
}

fn tendon_segments(model: &Model, data: &Data, path: &[TendonPoint], mut draw: impl FnMut(V3, V3)) {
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
                let count = (angle.max(0.) / std::f64::consts::PI * 24.)
                    .round()
                    .clamp(1., 24.) as u32;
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
            vertices.push(vertex(normal + x * axis + y * tangent, normal));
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
            let a = point(row, col);
            let b = point(row + 1, col);
            let c = point(row + 1, col + 1);
            let d = point(row, col + 1);
            vertices.extend([a, b, c, a, c, d].map(|p| vertex(p, p)));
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
        vertices.extend([
            vertex(bottom_a, a),
            vertex(bottom_b, b),
            vertex(top_b, b),
            vertex(bottom_a, a),
            vertex(top_b, b),
            vertex(top_a, a),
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
        .zip(&attributes.face_normals)
        .flat_map(|(face, normal_indices)| {
            let mut vertices = face_vertices(face.map(|i| mesh.vertices[i as usize]));
            for (vertex, &index) in vertices.iter_mut().zip(normal_indices) {
                if let Some(&normal) = attributes.normals.get(index as usize) {
                    let alignment = Vector3::from(normal).dot(&Vector3::from(vertex.normal));
                    if !attributes.texcoords.is_empty() || alignment >= 0.8 {
                        vertex.normal = normal;
                    }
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
