use crate::graphics::texture::UploadTexture;
use bytemuck::cast_slice;
use mujoco_core::{Material, Model, Texture, TextureKind, TextureRole};
use wgpu::{self as gpu, util::DeviceExt};

pub(super) struct Appearance {
    pub(super) binding: gpu::BindGroup,
    pub(super) transparent: bool,
}

struct UploadedTexture {
    view: gpu::TextureView,
    cube: bool,
    transparent: bool,
}

pub(super) fn layout(device: &gpu::Device) -> gpu::BindGroupLayout {
    let entry = |binding, ty| gpu::BindGroupLayoutEntry {
        binding,
        visibility: gpu::ShaderStages::FRAGMENT,
        ty,
        count: None,
    };
    let texture = |dimension| gpu::BindingType::Texture {
        sample_type: gpu::TextureSampleType::Float { filterable: true },
        view_dimension: dimension,
        multisampled: false,
    };
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("Material textures"),
        entries: &[
            entry(0, texture(gpu::TextureViewDimension::D2)),
            entry(1, texture(gpu::TextureViewDimension::Cube)),
            entry(
                2,
                gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
            ),
            entry(
                3,
                gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
        ],
    })
}

pub(super) fn upload(
    device: &gpu::Device,
    queue: &gpu::Queue,
    layout: &gpu::BindGroupLayout,
    model: &Model,
) -> (Vec<Appearance>, Option<Appearance>) {
    let white = texture_view(
        device,
        queue,
        "Untextured material",
        1,
        1,
        false,
        false,
        &[[255; 4]],
    );
    let white_cube = texture_view(
        device,
        queue,
        "Untextured cube",
        1,
        1,
        true,
        false,
        &[[255; 24]],
    );
    let textures: Vec<_> = model
        .textures()
        .iter()
        .map(|texture| upload_texture(device, queue, texture))
        .collect();
    let sampler = device.create_sampler(&gpu::SamplerDescriptor {
        label: Some("MuJoCo textures"),
        address_mode_u: gpu::AddressMode::Repeat,
        address_mode_v: gpu::AddressMode::Repeat,
        mag_filter: gpu::FilterMode::Linear,
        min_filter: gpu::FilterMode::Linear,
        mipmap_filter: gpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    let bind = |material: Option<&Material>, texture: Option<usize>| {
        let ids = texture.or_else(|| {
            material.and_then(|m| m.texture(TextureRole::Rgba).or(m.texture(TextureRole::Rgb)))
        });
        let mut image = &white;
        let mut cube = &white_cube;
        let mut mode = 0.;
        let mut transparent = false;
        if let Some(id) = ids
            && let Some(Some(texture)) = textures.get(id)
        {
            if texture.cube {
                cube = &texture.view;
                mode = 2.;
            } else {
                image = &texture.view;
                mode = 1.;
                transparent = texture.transparent;
            }
        }
        let [u, v] = material.map_or([1.; 2], |m| m.repeat.map(|x| if x > 0. { x } else { 1. }));
        let uniform = f32::from(material.is_some_and(|m| m.uniform));
        let emission = material.map_or(0., |m| m.emission);
        let specular = material.map_or(0.5, |m| m.specular);
        let shininess = material.map_or(0.5, |m| m.shininess) * 128.;
        let buffer = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("Material uniforms"),
            contents: cast_slice(&[u, v, mode, uniform, emission, specular, shininess, 0.]),
            usage: gpu::BufferUsages::UNIFORM,
        });
        let binding = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("MuJoCo material"),
            layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(image),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(cube),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::Sampler(&sampler),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: buffer.as_entire_binding(),
                },
            ],
        });
        Appearance {
            binding,
            transparent,
        }
    };
    let materials = std::iter::once(bind(None, None))
        .chain(
            model
                .materials()
                .iter()
                .map(|material| bind(Some(material), None)),
        )
        .collect();
    let skybox = model
        .textures()
        .iter()
        .zip(&textures)
        .position(|(texture, upload)| {
            texture.kind == TextureKind::Skybox && upload.as_ref().is_some_and(|upload| upload.cube)
        })
        .map(|id| bind(None, Some(id)));
    (materials, skybox)
}

fn upload_texture(
    device: &gpu::Device,
    queue: &gpu::Queue,
    texture: &Texture,
) -> Option<UploadedTexture> {
    let image = texture.rgba8(device.limits().max_texture_dimension_2d)?;
    let transparent = !image.cube
        && image
            .levels
            .iter()
            .any(|level| level.chunks_exact(4).any(|pixel| pixel[3] < 255));
    let view = texture_view(
        device,
        queue,
        &texture.name,
        image.width,
        image.height,
        image.cube,
        image.srgb,
        &image.levels,
    );
    Some(UploadedTexture {
        view,
        cube: image.cube,
        transparent,
    })
}

fn texture_view(
    device: &gpu::Device,
    queue: &gpu::Queue,
    name: &str,
    width: u32,
    height: u32,
    cube: bool,
    srgb: bool,
    levels: &[impl AsRef<[u8]>],
) -> gpu::TextureView {
    let size = gpu::Extent3d {
        width,
        height,
        depth_or_array_layers: if cube { 6 } else { 1 },
    };
    let texture = device.create_texture(&gpu::TextureDescriptor {
        label: Some(name),
        size,
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: if srgb {
            gpu::TextureFormat::Rgba8UnormSrgb
        } else {
            gpu::TextureFormat::Rgba8Unorm
        },
        usage: gpu::TextureUsages::COPY_DST | gpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    for (level, data) in levels.iter().enumerate() {
        let width = (width >> level).max(1);
        let height = (height >> level).max(1);
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            data.as_ref(),
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            gpu::Extent3d {
                width,
                height,
                ..size
            },
        );
    }
    texture.create_view(&gpu::TextureViewDescriptor {
        dimension: Some(if cube {
            gpu::TextureViewDimension::Cube
        } else {
            gpu::TextureViewDimension::D2
        }),
        ..Default::default()
    })
}
