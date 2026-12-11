use super::{DEPTH, GEOMETRY_LAYOUTS, Geometry, gpu};

pub(super) const TEXTURE_LAYOUT: gpu::BindGroupLayoutEntry = gpu::BindGroupLayoutEntry {
    binding: 1,
    visibility: gpu::ShaderStages::FRAGMENT,
    ty: gpu::BindingType::Texture {
        sample_type: gpu::TextureSampleType::Depth,
        view_dimension: gpu::TextureViewDimension::D2Array,
        multisampled: false,
    },
    count: None,
};

pub(super) const SAMPLER_LAYOUT: gpu::BindGroupLayoutEntry = gpu::BindGroupLayoutEntry {
    binding: 2,
    visibility: gpu::ShaderStages::FRAGMENT,
    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Comparison),
    count: None,
};

struct Layer {
    depth: gpu::TextureView,
    uniforms: gpu::Buffer,
    binding: gpu::BindGroup,
}

pub(super) struct ShadowMaps {
    pub texture: gpu::TextureView,
    pub sampler: gpu::Sampler,
    size: u32,
    layers: Vec<Layer>,
    pipeline: gpu::RenderPipeline,
}

impl ShadowMaps {
    pub fn new(device: &gpu::Device, shader: &gpu::ShaderModule, size: u32, count: u32) -> Self {
        let size = if count == 0 {
            1
        } else {
            size.min(device.limits().max_texture_dimension_2d)
        };
        let maps = device.create_texture(&gpu::TextureDescriptor {
            label: Some("MuJoCo shadow maps"),
            size: gpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: count.max(1),
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: DEPTH,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let texture = maps.create_view(&gpu::TextureViewDescriptor {
            dimension: Some(gpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("MuJoCo shadow comparison"),
            compare: Some(gpu::CompareFunction::LessEqual),
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            ..Default::default()
        });
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("MuJoCo shadow matrix layout"),
            entries: &[gpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: gpu::ShaderStages::VERTEX,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layers = (0..count)
            .map(|layer| {
                let depth = maps.create_view(&gpu::TextureViewDescriptor {
                    dimension: Some(gpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                let uniforms = device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("MuJoCo shadow matrix"),
                    size: 64,
                    usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let binding = device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("MuJoCo shadow matrix binding"),
                    layout: &layout,
                    entries: &[gpu::BindGroupEntry {
                        binding: 3,
                        resource: uniforms.as_entire_binding(),
                    }],
                });
                Layer {
                    depth,
                    uniforms,
                    binding,
                }
            })
            .collect();
        let layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("MuJoCo shadow pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("MuJoCo shadow depth"),
            layout: Some(&layout),
            vertex: gpu::VertexState {
                module: shader,
                entry_point: Some("shadow_vertex"),
                compilation_options: Default::default(),
                buffers: &GEOMETRY_LAYOUTS,
            },
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: Some(gpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(gpu::CompareFunction::Less),
                stencil: gpu::StencilState::default(),
                bias: gpu::DepthBiasState {
                    constant: 4,
                    slope_scale: 1.5,
                    clamp: 0.,
                },
            }),
            multisample: gpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        Self {
            texture,
            sampler,
            size,
            layers,
            pipeline,
        }
    }

    pub fn write_transform(&self, queue: &gpu::Queue, layer: usize, transform: &[[f32; 4]; 4]) {
        queue.write_buffer(
            &self.layers[layer].uniforms,
            0,
            bytemuck::bytes_of(transform),
        );
    }

    pub fn render(
        &self,
        encoder: &mut gpu::CommandEncoder,
        count: usize,
        instances: &gpu::Buffer,
        geometry: &[Geometry],
        casters: &[(usize, u32)],
    ) {
        for layer in &self.layers[..count] {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("MuJoCo shadow map"),
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &layer.depth,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.),
                        store: gpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if self.size > 2 {
                let interior = (self.size - 2) as f32;
                pass.set_viewport(1., 1., interior, interior, 0., 1.);
            }
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &layer.binding, &[]);
            pass.set_vertex_buffer(1, instances.slice(..));
            for &(mesh, index) in casters {
                let geometry = &geometry[mesh];
                pass.set_vertex_buffer(0, geometry.buffer.slice(..));
                pass.draw(0..geometry.count, index..index + 1);
            }
        }
    }
}
