use crate::scene::{
    image::{Image, decode_png, pixel_count, resolve_color_space},
    is_ktx_file,
};
use crate::{Material, Texture, TextureColorSpace, TextureKind, TextureRole};

use super::{Attributes, Compiler, Element, apply_attributes, values};

pub(super) const TEXTURE_DEFAULT_ATTRIBUTES: &str = "type colorspace builtin width height nchannel rgb1 rgb2 mark markrgb random hflip vflip embed gridsize gridlayout";
pub(super) const MATERIAL_ATTRIBUTES: &str =
    "texture texrepeat texuniform rgba emission specular shininess reflectance metallic roughness";

const ROLES: [&str; 10] = [
    "user",
    "rgb",
    "occlusion",
    "roughness",
    "metallic",
    "normal",
    "opacity",
    "emissive",
    "rgba",
    "orm",
];
pub(super) type MaterialLayers = [Option<String>; 10];

pub(super) fn apply_texture_attributes(
    attrs: &mut Attributes,
    node: &Element,
) -> Result<(), String> {
    if node.attr("gridsize").is_some() && node.attr("gridlayout").is_none() {
        let inherited = attrs
            .get("gridsize")
            .map(|value| values(value))
            .transpose()?;
        let default = [1., 1.];
        if node.array("gridsize", default)? != inherited.as_deref().unwrap_or(&default) {
            attrs.remove("gridlayout");
        }
    }
    apply_attributes(attrs, &node.attrs);
    Ok(())
}

pub(super) fn apply_material_layers(
    layers: &mut MaterialLayers,
    node: &Element,
) -> Result<(), String> {
    if let Some(texture) = node.attr("texture") {
        if !node.children.is_empty() {
            return Err("A material with a texture attribute cannot have layer elements".into());
        }
        layers[TextureRole::Rgb as usize] = Some(texture.into());
    }
    for layer in &node.children {
        if layer.tag != "layer" {
            return Err(format!("Unknown material element <{}>", layer.tag));
        }
        layer.leaf("texture role")?;
        let role = layer.required("role")?;
        let index = ROLES
            .iter()
            .position(|&name| name == role)
            .ok_or_else(|| format!("Unknown texture role {role:?}"))?;
        layers[index] = Some(layer.required("texture")?.into());
    }
    Ok(())
}

pub(super) fn material_layer_nodes(layers: MaterialLayers) -> Vec<Element> {
    ROLES
        .into_iter()
        .zip(layers)
        .filter_map(|(role, texture)| {
            Some(Element {
                tag: "layer".into(),
                attrs: Attributes::from([
                    ("role".into(), role.into()),
                    ("texture".into(), texture?),
                ]),
                ..Element::default()
            })
        })
        .collect()
}

pub(super) fn texture_name(node: &Element) -> Option<&str> {
    node.attr("name")
        .or_else(|| {
            let basename = node.attr("file")?.rsplit(['/', '\\']).next()?;
            Some(basename.rsplit_once('.').map_or(basename, |(stem, _)| stem))
        })
        .or_else(|| (node.attr("type") == Some("skybox")).then_some(""))
}

impl Compiler<'_> {
    pub(super) fn texture(&mut self, node: &Element) -> Result<(), String> {
        node.leaf("name type colorspace file content_type builtin width height nchannel rgb1 rgb2 mark markrgb random hflip vflip embed gridsize gridlayout fileright fileleft fileup filedown filefront fileback")?;
        let mark = node.attr("mark").unwrap_or("none");
        if !matches!(mark, "none" | "edge" | "cross" | "random") {
            return Err(format!("Unsupported texture mark {mark:?}"));
        }
        let random = node.number("random", 0.01)?;
        let kind = match node.attr("type").unwrap_or("cube") {
            "2d" => TextureKind::TwoDimensional,
            "cube" => TextureKind::Cube,
            "skybox" => TextureKind::Skybox,
            kind => return Err(format!("Unknown texture type {kind:?}")),
        };
        let mut color_space = match node.attr("colorspace").unwrap_or("auto") {
            "auto" => TextureColorSpace::Auto,
            "linear" => TextureColorSpace::Linear,
            "sRGB" => TextureColorSpace::Srgb,
            space => return Err(format!("Unknown texture color space {space:?}")),
        };
        let channels = node.integer("nchannel", 3)?;
        let builtin = node.attr("builtin").filter(|builtin| *builtin != "none");
        let file = node.attr("file");
        let ktx = builtin.is_none()
            && file.is_some_and(|path| is_ktx_file(node.attr("content_type").unwrap_or(""), path));
        let name = texture_name(node).ok_or("Texture requires a name")?;
        let embed = node.attr("embed").unwrap_or("auto");
        let reference_requested = match embed {
            "true" => false,
            "false" => true,
            "auto" => node.source_compiler.as_ref().map_or(self.texture_passthrough, |source| {
                source.texture_passthrough
            }),
            _ => return Err(format!("Invalid texture embed policy {embed:?}")),
        };
        let unresolved_reference = if reference_requested {
            let eligible = builtin.is_none()
                && file.is_some_and(|file| !file.is_empty())
                && !node.boolean("hflip", false)?
                && !node.boolean("vflip", false)?
                && node.array("gridsize", [1., 1.])? == [1., 1.];
            if !eligible && embed == "false" {
                return Err(format!("Texture {name:?} cannot be loaded by reference"));
            }
            eligible && self.find_asset_path_in(node, file.unwrap(), &self.texture_dir)?.is_none()
        } else {
            false
        };
        let (width, height, channels, pixels) = if unresolved_reference {
            let channels = if ktx { 1 } else { channels };
            if !(1..=4).contains(&channels) {
                return Err("Invalid referenced texture channel count".into());
            }
            (0, 0, channels, Vec::new())
        } else if let Some(builtin) = builtin {
            if channels != 3 {
                return Err("Built-in textures require three channels".into());
            }
            let (width, height, pixels) = builtin_pixels(node, builtin, kind, mark, random)?;
            (width, height, channels, pixels)
        } else if let Some(file) = file.filter(|_| ktx) {
            if kind != TextureKind::TwoDimensional {
                return Err(
                    "Cube and skybox textures loaded from files must have 3 channels".into(),
                );
            }
            if node.boolean("hflip", false)? || node.boolean("vflip", false)? {
                return Err("Cannot flip KTX textures".into());
            }
            let path = self.asset_path_in(node, file, &self.texture_dir)?;
            let payload = self.assets.bytes(&path);
            let length = i32::try_from(payload.len())
                .ok()
                .filter(|&length| length > 0)
                .ok_or_else(|| format!("Invalid KTX texture size for {path:?}"))?;
            color_space = resolve_color_space(color_space, false);
            (length as u32, 1, 1, payload.to_vec())
        } else if let Some(file) = file {
            if !matches!(channels, 1 | 3 | 4)
                || (kind != TextureKind::TwoDimensional && channels != 3)
            {
                return Err("Invalid PNG texture channel count".into());
            }
            let image = self.texture_image(node, file, channels as usize)?;
            color_space = resolve_color_space(color_space, image.srgb);
            let (width, height, pixels) = if kind == TextureKind::TwoDimensional {
                (image.width, image.height, image.pixels)
            } else {
                cube_grid(node, image)?
            };
            (width, height, channels, pixels)
        } else if kind != TextureKind::TwoDimensional && channels == 3 {
            let (width, height, pixels) = self.cube_faces(node, &mut color_space)?;
            (width, height, channels, pixels)
        } else {
            return Err(format!(
                "Texture {name:?} requires a PNG file or a built-in pattern"
            ));
        };
        if !name.is_empty()
            && self
                .textures
                .insert(name.into(), self.model.textures.len())
                .is_some()
        {
            return Err(format!("Duplicate texture {name:?}"));
        }
        self.model.textures.push(Texture {
            name: name.into(),
            kind,
            color_space,
            width,
            height,
            channels: channels as u8,
            pixels: pixels.into(),
            ktx,
        });
        Ok(())
    }

    fn texture_image(&self, node: &Element, file: &str, channels: usize) -> Result<Image, String> {
        let path = self.asset_path_in(node, file, &self.texture_dir)?;
        if crate::scene::asset_content_type(node.attr("content_type").unwrap_or(""), &path)
            != "image/png"
        {
            return Err(format!("Unsupported texture content type for {file:?}"));
        }
        let mut image = decode_png(&self.assets.bytes(&path), channels)
            .map_err(|error| format!("{path}: {error}"))?;
        let (width, height) = (image.width as usize, image.height as usize);
        let row = width * channels;
        if node.boolean("hflip", false)? {
            for scanline in image.pixels.chunks_exact_mut(row) {
                for x in 0..width / 2 {
                    for channel in 0..channels {
                        scanline.swap(x * channels + channel, (width - 1 - x) * channels + channel);
                    }
                }
            }
        }
        if node.boolean("vflip", false)? {
            for y in 0..height / 2 {
                let (first, second) = image.pixels.split_at_mut((height - 1 - y) * row);
                first[y * row..(y + 1) * row].swap_with_slice(&mut second[..row]);
            }
        }
        Ok(image)
    }

    fn cube_faces(
        &self,
        node: &Element,
        color_space: &mut TextureColorSpace,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let mut images: [Option<Image>; 6] = std::array::from_fn(|_| None);
        let mut width = None;
        for (slot, attr) in images.iter_mut().zip([
            "fileright",
            "fileleft",
            "fileup",
            "filedown",
            "filefront",
            "fileback",
        ]) {
            if let Some(file) = node.attr(attr).filter(|name| !name.is_empty()) {
                let image = self.texture_image(node, file, 3)?;
                if image.width != image.height || width.is_some_and(|width| width != image.width) {
                    return Err("Cube texture faces must be square and the same size".into());
                }
                width = Some(image.width);
                *color_space = resolve_color_space(*color_space, image.srgb);
                *slot = Some(image);
            }
        }
        let width = width.ok_or("Cube texture requires at least one image")?;
        let (height, mut pixels) = init_cube(node, width)?;
        let face_size = pixels.len() / 6;
        for (output, image) in pixels.chunks_exact_mut(face_size).zip(images) {
            if let Some(image) = image {
                output.copy_from_slice(&image.pixels);
            }
        }
        Ok((width, height, pixels))
    }

    pub(super) fn material(&mut self, node: &Element) -> Result<(), String> {
        node.check(&format!("name {MATERIAL_ATTRIBUTES}"))?;
        let name = node.required("name")?;
        let mut textures = [None; 10];
        if !self.detach_appearance() {
            let mut layers = MaterialLayers::default();
            apply_material_layers(&mut layers, node)?;
            for (target, name) in textures.iter_mut().zip(layers) {
                if let Some(name) = name.filter(|name| !name.is_empty()) {
                    *target = Some(
                        self.textures
                            .get(&name)
                            .copied()
                            .ok_or_else(|| format!("Unknown texture {name:?}"))?,
                    );
                }
            }
        }
        if self
            .materials
            .insert(name.into(), self.model.materials.len())
            .is_some()
        {
            return Err(format!("Duplicate material {name:?}"));
        }
        self.model.materials.push(Material {
            name: name.into(),
            textures,
            repeat: node.array("texrepeat", [1.; 2])?.map(|x| x as f32),
            uniform: node.boolean("texuniform", false)?,
            rgba: node.array("rgba", [1.; 4])?.map(|x| x as f32),
            emission: node.number("emission", 0.)? as f32,
            specular: node.number("specular", 0.5)? as f32,
            shininess: node.number("shininess", 0.5)? as f32,
            reflectance: node.number("reflectance", 0.)? as f32,
            metallic: node.number("metallic", -1.)? as f32,
            roughness: node.number("roughness", -1.)? as f32,
        });
        Ok(())
    }

    pub(super) fn shape_material(
        &self,
        authored: Option<&str>,
        mesh: Option<usize>,
    ) -> Result<Option<usize>, String> {
        let material = authored
            .filter(|name| !name.is_empty())
            .or_else(|| mesh.and_then(|id| self.mesh_materials[id].as_deref()));
        self.material_id(material)
    }

    pub(super) fn material_id(&self, name: Option<&str>) -> Result<Option<usize>, String> {
        name.filter(|name| !self.detach_appearance() && !name.is_empty())
            .map(|name| {
                self.materials
                    .get(name)
                    .copied()
                    .ok_or_else(|| format!("Unknown material {name:?}"))
            })
            .transpose()
    }
}

fn init_cube(node: &Element, width: u32) -> Result<(u32, Vec<u8>), String> {
    let height = width.checked_mul(6).ok_or("Cube texture is too large")?;
    let fallback = node
        .array("rgb1", [0.8; 3])?
        .map(|value| (255. * value) as u8);
    let count = pixel_count(width, height, 3)?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(count)
        .map_err(|_| "Cube texture is too large")?;
    for _ in 0..count / 3 {
        pixels.extend(fallback);
    }
    Ok((height, pixels))
}

fn cube_grid(node: &Element, image: Image) -> Result<(u32, u32, Vec<u8>), String> {
    let [rows, columns] = node.array("gridsize", [1.0, 1.0])?;
    if rows < 1.
        || columns < 1.
        || rows * columns > 12.
        || rows.fract() != 0.
        || columns.fract() != 0.
    {
        return Err("Invalid cube texture gridsize".into());
    }
    let (rows, columns) = (rows as u32, columns as u32);
    let width = image.width / columns;
    if image.width % columns != 0 || image.height % rows != 0 || image.height / rows != width {
        return Err("Cube texture grid cells must be square".into());
    }
    if rows == 1 && columns == 1 {
        return Ok((width, width, image.pixels));
    }
    let cell_count = (rows * columns) as usize;
    let layout = node
        .attr("gridlayout")
        .map_or(&b"............"[..cell_count], str::as_bytes);
    if layout.len() != cell_count {
        return Err("Cube gridlayout must specify a symbol for each cell".into());
    }
    let (height, mut pixels) = init_cube(node, width)?;
    let side = width as usize;
    let stride = image.width as usize * 3;
    for (cell, &symbol) in layout.iter().enumerate() {
        if symbol == b'.' {
            continue;
        }
        let face = b"RLUDFB"
            .iter()
            .position(|&value| symbol == value)
            .ok_or("Unknown cube gridlayout symbol")?;
        let row = cell / columns as usize * side;
        let col = cell % columns as usize * side;
        for y in 0..side {
            let source = (row + y) * stride + col * 3;
            let target = (face * side + y) * side * 3;
            pixels[target..target + side * 3]
                .copy_from_slice(&image.pixels[source..source + side * 3]);
        }
    }
    Ok((width, height, pixels))
}

fn builtin_pixels(
    node: &Element,
    builtin: &str,
    kind: TextureKind,
    mark: &str,
    random: f64,
) -> Result<(u32, u32, Vec<u8>), String> {
    if !matches!(builtin, "flat" | "checker" | "gradient") {
        return Err(format!("Unknown built-in texture {builtin:?}"));
    }
    let width = node.integer("width", 0)?;
    let cube = kind != TextureKind::TwoDimensional;
    let side = if cube {
        width
    } else {
        node.integer("height", 0)?
    };
    let faces = if cube { 6 } else { 1 };
    let height = side.checked_mul(faces).ok_or("Texture is too tall")?;
    let rgb1 = node.array("rgb1", [0.8, 0.8, 0.8])?;
    let rgb2 = node.array("rgb2", [0.5, 0.5, 0.5])?;
    let mark_rgb = node.array("markrgb", [0.; 3])?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(pixel_count(width, height, 3)?)
        .map_err(|_| "Texture is too large")?;
    for face in 0..faces {
        for row in 0..side {
            for col in 0..width {
                let color = if mark == "edge"
                    && (row == 0 || col == 0 || row + 1 == side || col + 1 == width)
                    || mark == "cross" && (row == side / 2 || col == width / 2)
                {
                    mark_rgb
                } else {
                    match builtin {
                        "checker" if ((row < side / 2) == (col < width / 2)) != (face >= 4) => rgb1,
                        "checker" => rgb2,
                        "flat" if face != 3 => rgb1,
                        "flat" => rgb2,
                        _ => {
                            let x = 2. * f64::from(col) / f64::from((width - 1).max(1)) - 1.;
                            let y = 1. - 2. * f64::from(row) / f64::from((side - 1).max(1));
                            let (position, low, high) = if cube {
                                let radius = (1. + x * x + y * y).sqrt();
                                let elevation = match face {
                                    2 => 1. - radius.recip().acos() / std::f64::consts::FRAC_PI_2,
                                    3 => radius.recip().acos() / std::f64::consts::FRAC_PI_2 - 1.,
                                    _ => (y / radius).asin() / std::f64::consts::FRAC_PI_2,
                                };
                                (elevation, rgb2, rgb1)
                            } else {
                                (2. * x.hypot(y) - 1., rgb1, rgb2)
                            };
                            let blend = (0.5
                                * (1.
                                    + position / 1_f64.hypot(position) * std::f64::consts::SQRT_2))
                                .clamp(0., 1.);
                            std::array::from_fn(|i| blend * high[i] + (1. - blend) * low[i])
                        }
                    }
                };
                pixels.extend(color.map(|value| (255. * value) as u8));
            }
        }
    }
    if mark == "random" && random > 0. {
        let mark_rgb = mark_rgb.map(|value| (255. * value) as u8);
        let mut generator = TextureRandom::new();
        for pixel in pixels.chunks_exact_mut(3) {
            if generator.uniform() < random {
                pixel.copy_from_slice(&mark_rgb);
            }
        }
    }
    Ok((width, height, pixels))
}

// MuJoCo starts a fresh std::mt19937_64 with seed 42 for every texture.
const MT_WORDS: usize = 312;

struct TextureRandom {
    state: [u64; MT_WORDS],
    index: usize,
}

impl TextureRandom {
    fn new() -> Self {
        let mut state = [42; MT_WORDS];
        for i in 1..MT_WORDS {
            let previous = state[i - 1];
            state[i] = 6_364_136_223_846_793_005_u64
                .wrapping_mul(previous ^ (previous >> 62))
                .wrapping_add(i as u64);
        }
        Self {
            state,
            index: MT_WORDS,
        }
    }

    fn uniform(&mut self) -> f64 {
        if self.index == MT_WORDS {
            const LOWER: u64 = (1 << 31) - 1;
            for i in 0..MT_WORDS {
                let word = (self.state[i] & !LOWER) | (self.state[(i + 1) % MT_WORDS] & LOWER);
                let twist = (word & 1) * 0xb502_6f5a_a966_19e9;
                self.state[i] = self.state[(i + 156) % MT_WORDS] ^ (word >> 1) ^ twist;
            }
            self.index = 0;
        }
        let mut word = self.state[self.index];
        self.index += 1;
        word ^= (word >> 29) & 0x5555_5555_5555_5555;
        word ^= (word << 17) & 0x71d6_7fff_eda6_0000;
        word ^= (word << 37) & 0xfff7_eee0_0000_0000;
        word ^= word >> 43;
        // Sampling [0, 1) uses one 64-bit word, including the native rounding.
        (word as f64 / 18_446_744_073_709_551_616.).min(1_f64.next_down())
    }
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Geom, Material, Model, Site, Texture, TextureColorSpace, TextureRole};

    #[test]
    fn builtin_random_texture_marks_match_native_and_hermetic_mjb() {
        let xml = r#"<mujoco>
            <default>
                <texture type="2d" builtin="flat" width="20" height="18"
                         mark="random" rgb1="0 0 1" rgb2="0 1 0" markrgb="1 0 0"/>
                <default class="spotted"><texture random=".37"/></default>
            </default>
            <asset>
                <texture name="default"/>
                <texture name="spotted" class="spotted"/>
                <texture name="zero" class="spotted" random="0"/>
                <texture name="one" random="1"/>
                <texture name="map" class="spotted" type="cube"/>
                <texture name="sky" class="spotted" type="skybox"/>
            </asset>
        </mujoco>"#;
        let assets = Assets::new();
        let model = Model::from_xml(xml, &assets).unwrap();
        let textures = model.textures();
        let red_pixels = |texture: &Texture| {
            texture
                .pixels()
                .chunks_exact(3)
                .filter(|&rgb| rgb == [255, 0, 0])
                .count()
        };
        assert!(red_pixels(&textures[0]) > 0);
        assert!(red_pixels(&textures[0]) < red_pixels(&textures[1]));
        assert_eq!(red_pixels(&textures[2]), 0);
        assert_eq!(red_pixels(&textures[3]), 20 * 18);
        assert_eq!(&textures[4].pixels()[..20 * 18 * 3], textures[1].pixels());
        assert_eq!(textures[4].pixels(), textures[5].pixels());

        let compare = |restored: &[Texture]| {
            assert_eq!(restored.len(), textures.len());
            for (actual, expected) in restored.iter().zip(textures) {
                assert_eq!(
                    (actual.width, actual.height),
                    (expected.width, expected.height)
                );
                assert_eq!(
                    (actual.name.as_str(), actual.kind),
                    (expected.name.as_str(), expected.kind)
                );
                let different = actual
                    .pixels()
                    .iter()
                    .zip(expected.pixels())
                    .position(|(a, b)| a != b);
                assert_eq!(actual.pixels().len(), expected.pixels().len());
                assert_eq!(different, None, "{} pixel data differs", expected.name);
            }
        };
        let binary = model.to_hermetic_mjb().unwrap();
        compare(
            Model::from_bytes("model.mjb", &binary, &assets)
                .unwrap()
                .textures(),
        );
        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let native = library
                .load_bundle("model.xml", xml.as_bytes(), &assets)
                .unwrap();
            compare(&native.scene().textures);
            compare(&library.load_mjb(&binary).unwrap().scene().textures);
            let from_native = native.to_hermetic_mjb().unwrap();
            compare(
                Model::from_bytes("model.mjb", &from_native, &assets)
                    .unwrap()
                    .textures(),
            );
        }
    }

    #[test]
    fn asset_content_types_match_native_and_survive_mjb_transfer() {
        let mut png_bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut png_bytes, 2, 2);
        encoder.set_color(png::ColorType::Grayscale);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[0, 64, 128, 255])
            .unwrap();
        let mesh =
            b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
        let msh: Vec<_> = [4_i32, 0, 0, 4]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .chain(
                [0_f32, 0., 0., 0.21, 0., 0., 0., 0.17, 0., 0., 0., 0.13]
                    .into_iter()
                    .flat_map(f32::to_le_bytes),
            )
            .chain(
                [0_i32, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]
                    .into_iter()
                    .flat_map(i32::to_le_bytes),
            )
            .collect();
        let legacy_obj = b"v 0\rv .21\rv 0 .17\rv 0 0 .13\rvt .25\rvn 1\rf 1/1/1 3/1/1 2/1/1\rf 1/1/1 2/1/1 4/1/1\rf 2/1/1 3/1/1 4/1/1\rf 3/1/1 1/1/1 4/1/1\r";
        let template = r#"<mujoco>
            <option><flag contact="disable"/></option>
            <asset>
                <mesh name="arm" file="ARM_FILE" content_type="MESH_TYPE"/>
                <texture name="surface" type="2d" file="IMAGE_FILE" content_type="IMAGE_TYPE"/>
                <hfield name="terrain" file="IMAGE_FILE" content_type="IMAGE_TYPE" size="1 1 .05 .01"/>
                <material name="coating" texture="surface"/>
            </asset>
            <worldbody>
                <geom type="hfield" hfield="terrain"/>
                <body pos="0 0 1">
                    <joint name="slide" type="slide"/>
                    <geom type="mesh" mesh="arm" material="coating"/>
                </body>
            </worldbody>
        </mujoco>"#;
        #[cfg(feature = "native-bindings")]
        let library = std::env::var_os("MUJOCO_CORE_LIBRARY")
            .map(|_| crate::native::Library::open_installed().unwrap());
        for (mesh_path, mesh_bytes, image_path, mesh_type, image_type) in [
            ("arm.OBJ", mesh.as_slice(), "surface.PNG", "", ""),
            ("arm.obj", legacy_obj.as_slice(), "surface.PNG", "", ""),
            (
                "arm.obj",
                mesh.as_slice(),
                "surface.PNG",
                "application/octet-stream",
                "",
            ),
            (
                "arm.obj",
                mesh.as_slice(),
                "surface.data",
                "model/obj;profile=robot",
                "image/png;profile=gray",
            ),
            (
                "arm.data",
                msh.as_slice(),
                "surface.data",
                "model/vnd.mujoco.msh;profile=robot",
                "image/png;profile=gray",
            ),
        ] {
            let xml = template
                .replace("ARM_FILE", mesh_path)
                .replace("IMAGE_FILE", image_path)
                .replace("MESH_TYPE", mesh_type)
                .replace("IMAGE_TYPE", image_type);
            let assets = Assets::from([
                (mesh_path.into(), mesh_bytes.to_vec()),
                (image_path.into(), png_bytes.clone()),
            ]);
            #[cfg(feature = "native-bindings")]
            let native = library.as_ref().map(|library| {
                library
                    .load_bundle("assets.xml", xml.as_bytes(), &assets)
                    .unwrap()
            });
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let image = rust.to_hermetic_mjb().unwrap();
            let restored = Model::from_bytes("assets.mjb", &image, &Assets::new()).unwrap();
            assert_eq!(restored.meshes()[0].faces, rust.meshes()[0].faces);
            assert_eq!(restored.textures()[0].pixels(), rust.textures()[0].pixels());
            assert_eq!(
                restored.heightfields()[0].elevations,
                rust.heightfields()[0].elevations
            );
            #[cfg(feature = "native-bindings")]
            if let Some((library, native)) = library.as_ref().zip(native) {
                let from_rust = library.load_mjb(&image).unwrap();
                let from_native = Model::from_bytes(
                    "native.mjb",
                    &native.to_hermetic_mjb().unwrap(),
                    &Assets::new(),
                )
                .unwrap();
                assert_eq!(from_native.meshes()[0].faces, rust.meshes()[0].faces);
                assert_eq!(
                    from_native.textures()[0].pixels(),
                    rust.textures()[0].pixels()
                );
                assert_eq!(
                    from_native.heightfields()[0].elevations,
                    rust.heightfields()[0].elevations
                );
                let mut expected = native.make_data().unwrap();
                let mut exported = from_rust.make_data().unwrap();
                let mut imported = from_native.make_data().unwrap();
                for _ in 0..10 {
                    expected.step();
                    exported.step();
                    imported.step().unwrap();
                }
                for actual in [exported.qpos(), imported.qpos()] {
                    assert!((actual[0] - expected.qpos()[0]).abs() < 1e-12);
                }
            }
        }
        let mismatch = r#"<mujoco><asset>
            <mesh file="arm.data" content_type="model/obj;profile=robot"/>
        </asset></mujoco>"#;
        let assets = Assets::from([("arm.data".into(), mesh.to_vec())]);
        assert!(Model::from_xml(mismatch, &assets).is_err());
        #[cfg(feature = "native-bindings")]
        if let Some(library) = library {
            assert!(
                library
                    .load_bundle("assets.xml", mismatch.as_bytes(), &assets)
                    .is_err()
            );
        }
    }

    #[test]
    fn asset_defaults_and_mesh_materials_match_native_after_mjb_transfer() {
        let model = br#"<mujoco model="materials">
            <option><flag contact="disable"/></option>
            <default>
                <texture type="2d" builtin="flat" colorspace="linear" width="2" height="2" rgb1="1 0 0"/>
                <material rgba=".22 .35 .46 1" texrepeat="2 3">
                    <layer role="rgb" texture="red"/>
                    <layer role="emissive" texture="red"/>
                </material>
                <default class="green">
                    <texture rgb1="0 1 0"/>
                    <material rgba=".3 .6 .2 1"><layer role="emissive" texture="green"/></material>
                </default>
                <default class="direct"><geom material="explicit"/></default>
            </default>
            <asset>
                <texture name="red"/>
                <texture name="green" class="green" width="3"/>
                <material name="inherited" class="green"/>
                <material name="explicit" texture="green"/>
                <mesh name="surface" material="inherited"
                      vertex="0 0 0 .24 0 0 0 .19 0 0 0 .13"
                      face="0 2 1 0 1 3 0 3 2 1 2 3"/>
            </asset>
            <worldbody>
                <body name="arm" pos="0 0 1">
                    <joint name="hinge" axis="1 0 0"/>
                    <geom name="fallback" type="mesh" mesh="surface" mass="1"/>
                    <geom name="empty" type="mesh" mesh="surface" material="" pos=".3 0 0" mass="0"/>
                    <geom name="explicit" type="mesh" mesh="surface" material="explicit" mass="0"/>
                    <geom name="class" type="mesh" mesh="surface" class="direct" mass="0"/>
                    <geom name="fitted" type="box" mesh="surface" mass="0"/>
                    <site name="fallback_site" type="mesh" mesh="surface"/>
                    <site name="explicit_site" type="mesh" mesh="surface" material="explicit"/>
                </body>
            </worldbody>
        </mujoco>"#;
        let assembly = br#"<mujoco model="assembly">
            <default><material rgba="1 1 0 1"/></default>
            <asset><model name="part" file="part/asset.xml"/></asset>
            <worldbody><attach model="part" prefix="part_"/></worldbody>
        </mujoco>"#;
        let check =
            |geoms: &[Geom], sites: &[Site], materials: &[Material], textures: &[Texture]| {
                assert_eq!(
                    geoms.iter().map(|geom| geom.material).collect::<Vec<_>>(),
                    [Some(0), Some(0), Some(1), Some(1), Some(0)],
                );
                assert_eq!(
                    sites.iter().map(|site| site.material).collect::<Vec<_>>(),
                    [Some(0), Some(1)],
                );
                assert_eq!(geoms[0].rgba, [0.3, 0.6, 0.2, 1.]);
                assert_eq!(geoms[2].rgba, [0.22, 0.35, 0.46, 1.]);
                assert_eq!(materials[0].repeat, [2., 3.]);
                assert_eq!(materials[0].texture(TextureRole::Rgb), Some(0));
                assert_eq!(materials[0].texture(TextureRole::Emissive), Some(1));
                assert_eq!(materials[1].texture(TextureRole::Rgb), Some(1));
                assert_eq!(materials[1].texture(TextureRole::Emissive), Some(0));
                assert_eq!(textures[0].pixels(), [255, 0, 0].repeat(4));
                assert_eq!((textures[1].width, textures[1].height), (3, 2));
                assert_eq!(textures[1].pixels(), [0, 255, 0].repeat(6));
                assert_eq!(textures[1].color_space, TextureColorSpace::Linear);
            };
        let bundle = Assets::from([("part/asset.xml".into(), model.to_vec())]);
        for (entry, source, assets) in [
            ("asset.xml", model.as_slice(), Assets::new()),
            ("assembly.xml", assembly.as_slice(), bundle),
        ] {
            #[cfg(feature = "native-bindings")]
            let native = if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                let library = crate::native::Library::open_installed().unwrap();
                let native = library.load_bundle(entry, source, &assets).unwrap();
                let scene = native.scene();
                check(
                    &scene.geoms,
                    &scene.sites,
                    &scene.materials,
                    &scene.textures,
                );
                Some((library, native))
            } else {
                None
            };
            let model = Model::from_bytes(entry, source, &assets).unwrap();
            check(
                model.geoms(),
                model.sites(),
                model.materials(),
                model.textures(),
            );
            let bytes = model.to_hermetic_mjb().unwrap();
            let restored = Model::from_bytes("restored.mjb", &bytes, &Assets::new()).unwrap();
            check(
                restored.geoms(),
                restored.sites(),
                restored.materials(),
                restored.textures(),
            );
            #[cfg(feature = "native-bindings")]
            if let Some((library, native)) = native {
                let exported = library.load_mjb(&bytes).unwrap();
                let scene = exported.scene();
                check(
                    &scene.geoms,
                    &scene.sites,
                    &scene.materials,
                    &scene.textures,
                );
                let native_bytes = native.to_hermetic_mjb().unwrap();
                let imported =
                    Model::from_bytes("native.mjb", &native_bytes, &Assets::new()).unwrap();
                check(
                    imported.geoms(),
                    imported.sites(),
                    imported.materials(),
                    imported.textures(),
                );
            }
        }
        let source = std::str::from_utf8(model)
            .unwrap()
            .replace("<option>", "<compiler discardvisual=\"true\"/><option>");
        let pruned = Model::from_xml(&source, &Assets::new()).unwrap();
        assert!(pruned.materials().is_empty());
        assert!(pruned.textures().is_empty());
        assert!(pruned.geoms().iter().all(|geom| geom.material.is_none()));
        assert!(pruned.sites().iter().all(|site| site.material.is_none()));
    }

    #[test]
    fn changing_cube_grid_size_clears_the_inherited_layout() {
        let model = br#"<mujoco>
            <default><texture type="cube" gridsize="2 2" gridlayout="RLUD" rgb1="0 0 1"/></default>
            <asset>
                <texture name="original" file="square.png"/>
                <texture name="resized" file="strip.png" gridsize="1 4"/>
            </asset>
        </mujoco>"#;
        let image = |width, height| {
            let mut bytes = Vec::new();
            let mut encoder = png::Encoder::new(&mut bytes, width, height);
            encoder.set_color(png::ColorType::Rgb);
            encoder
                .write_header()
                .unwrap()
                .write_image_data(&[255, 0, 0].repeat((width * height) as usize))
                .unwrap();
            bytes
        };
        let assets = Assets::from([
            ("square.png".into(), image(2, 2)),
            ("strip.png".into(), image(4, 1)),
        ]);
        let rust = Model::from_bytes("cube.xml", model, &assets).unwrap();
        let textures = rust.textures();
        let (authored_faces, other_faces) = textures[0].pixels().split_at(12);
        assert_eq!(authored_faces, [255, 0, 0].repeat(4));
        assert_eq!(other_faces, [0, 0, 255].repeat(2));
        assert_eq!(textures[1].pixels(), [0, 0, 255].repeat(6));
        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let native = library.load_bundle("cube.xml", model, &assets).unwrap();
            let scene = native.scene();
            assert_eq!(textures.len(), scene.textures.len());
            for (rust, native) in textures.iter().zip(&scene.textures) {
                assert_eq!(rust.pixels(), native.pixels());
            }
        }
    }

    fn ktx_rgba() -> Vec<u8> {
        let mut bytes = b"\xABKTX 11\xBB\r\n\x1A\n".to_vec();
        let header = [
            0x0403_0201_u32, // Little endian
            0x1401,          // GL_UNSIGNED_BYTE
            1,               // Component size
            0x1908,          // GL_RGBA
            0x8058,          // GL_RGBA8
            0x1908,          // GL_RGBA
            1,
            1,
            0, // Width, height, depth
            0,
            1,
            1, // Array elements, faces, mip levels
            0, // Key-value bytes
            4, // Mip payload bytes
        ];
        bytes.extend(header.into_iter().flat_map(u32::to_le_bytes));
        bytes.extend_from_slice(&[0, 32, 172, 127]);
        bytes
    }

    #[test]
    fn ktx_textures_embed_and_match_native_mjb() {
        let xml = r#"<mujoco>
            <compiler passthrough="textures"/>
            <asset>
                <texture name="from-extension" type="2d" file="texture.ktx" embed="true"/>
                <texture name="from-content-type" type="2d" file="opaque.bin"
                         content_type="image/ktx" nchannel="4" colorspace="sRGB"/>
                <texture name="ordinary" type="2d" builtin="flat" width="2" height="2"/>
                <material name="surface" texture="from-content-type"/>
            </asset>
            <worldbody>
                <body pos="0 0 1"><freejoint/><geom size=".1" material="surface"/></body>
            </worldbody>
        </mujoco>"#;
        let payload = ktx_rgba();
        let assets = Assets::from([
            ("texture.ktx".into(), payload.clone()),
            ("opaque.bin".into(), payload.clone()),
        ]);
        let model = Model::from_xml(xml, &assets).unwrap();
        let bytes = model.to_hermetic_mjb().unwrap();
        let restored = Model::from_bytes("rust.mjb", &bytes, &Assets::new()).unwrap();
        let check = |textures: &[crate::Texture]| {
            assert_eq!(textures.len(), 3);
            for (index, color_space) in [TextureColorSpace::Linear, TextureColorSpace::Srgb]
                .into_iter()
                .enumerate()
            {
                let texture = &textures[index];
                assert_eq!(
                    (texture.width, texture.height, texture.channels),
                    (payload.len() as u32, 1, 1)
                );
                assert_eq!(texture.color_space, color_space);
                assert_eq!(texture.ktx_bytes(), Some(payload.as_slice()));

            }
            assert_eq!(textures[2].ktx_bytes(), None);
            assert_eq!(textures[2].pixels().len(), 12);
        };
        check(model.textures());
        check(restored.textures());

        let flipped = xml.replace(
            "file=\"texture.ktx\"",
            "file=\"texture.ktx\" hflip=\"true\"",
        );
        assert!(Model::from_xml(&flipped, &assets).is_err());

        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let native = library
                .load_bundle("texture.xml", xml.as_bytes(), &assets)
                .unwrap();
            check(&native.scene().textures);
            let native_mjb = native.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("native.mjb", &native_mjb, &Assets::new()).unwrap();
            check(imported.textures());
            let exported = library.load_mjb(&bytes).unwrap();
            check(&exported.scene().textures);
            assert!(
                library
                    .load_bundle("flipped.xml", flipped.as_bytes(), &assets)
                    .is_err()
            );
            let mut rust = imported.make_data().unwrap();
            let mut native = exported.make_data().unwrap();
            rust.step().unwrap();
            native.step();
            assert_eq!(rust.qpos(), native.qpos());
        }
    }
}
