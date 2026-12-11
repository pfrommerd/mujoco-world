//! Convert material textures into tightly packed RGBA8 faces for GPU upload.
use mujoco_core::{Texture, TextureColorSpace, TextureKind};

/// Texture mip levels, with cubemap faces in +X, -X, +Y, -Y, +Z, -Z order.
pub struct TextureRgba8 {
    pub width: u32,
    pub height: u32,
    pub cube: bool,
    pub srgb: bool,
    /// Tightly packed RGBA8, starting at the largest level.
    pub levels: Vec<Vec<u8>>,
}

pub(crate) trait UploadTexture {
    fn rgba8(&self, max_dimension: u32) -> Option<TextureRgba8>;
}
impl UploadTexture for Texture {
    /// Decode the texture, subject to the GPU's maximum dimension.
    ///
    /// Supports raw MuJoCo pixels and KTX1 with unsigned-byte texels or BC1–3 blocks.
    fn rgba8(&self, max_dimension: u32) -> Option<TextureRgba8> {
        if let Some(bytes) = self.ktx_bytes() {
            return decode_ktx1(bytes, max_dimension);
        }
        let cube = self.kind != TextureKind::TwoDimensional;
        let height = if cube { self.width } else { self.height };
        validate_size(self.width, height, max_dimension)?;
        let layout = match self.channels {
            1 => Channels::Red,
            3 => Channels::Rgb,
            4 => Channels::Rgba,
            _ => return None,
        };
        let faces = if cube { 6 } else { 1 };
        let repeat = cube && self.height == height;
        if !repeat && self.height != height.checked_mul(faces)? {
            return None;
        }
        let row = (self.width as usize).checked_mul(layout.count())?;
        let length = row.checked_mul(self.height as usize)?;
        if self.pixels().len() != length {
            return None;
        }
        let mut pixels = reserve_pixels(self.width, height, faces as usize)?;
        append_rows(&mut pixels, self.pixels(), row, row, layout);
        if repeat {
            let face = pixels.len();
            for _ in 1..faces {
                pixels.extend_from_within(..face);
            }
        }
        Some(TextureRgba8 {
            width: self.width,
            height,
            cube,
            srgb: self.color_space == TextureColorSpace::Srgb,
            levels: vec![pixels],
        })
    }
}

fn validate_size(width: u32, height: u32, max_dimension: u32) -> Option<()> {
    (width > 0 && height > 0 && width <= max_dimension && height <= max_dimension).then_some(())
}

fn reserve_pixels(width: u32, height: u32, faces: usize) -> Option<Vec<u8>> {
    let length = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(faces)?
        .checked_mul(4)?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(length).ok()?;
    Some(pixels)
}

#[derive(Clone, Copy)]
enum Channels {
    Red,
    Rg,
    Luminance,
    LuminanceAlpha,
    Rgb,
    Bgr,
    Rgba,
    Bgra,
}

impl Channels {
    fn count(self) -> usize {
        match self {
            Self::Red | Self::Luminance => 1,
            Self::Rg | Self::LuminanceAlpha => 2,
            Self::Rgb | Self::Bgr => 3,
            Self::Rgba | Self::Bgra => 4,
        }
    }

    fn texel(self, input: &[u8]) -> [u8; 4] {
        match self {
            Self::Red => [input[0], 0, 0, 255],
            Self::Rg => [input[0], input[1], 0, 255],
            Self::Luminance => [input[0], input[0], input[0], 255],
            Self::LuminanceAlpha => [input[0], input[0], input[0], input[1]],
            Self::Rgb => [input[0], input[1], input[2], 255],
            Self::Bgr => [input[2], input[1], input[0], 255],
            Self::Rgba => input.try_into().unwrap(),
            Self::Bgra => [input[2], input[1], input[0], input[3]],
        }
    }
}

fn append_rows(output: &mut Vec<u8>, bytes: &[u8], stride: usize, row: usize, layout: Channels) {
    for line in bytes.chunks_exact(stride) {
        for texel in line[..row].chunks_exact(layout.count()) {
            output.extend_from_slice(&layout.texel(texel));
        }
    }
}

fn decode_ktx1(bytes: &[u8], max_dimension: u32) -> Option<TextureRgba8> {
    let bytes = bytes.strip_prefix(b"\xabKTX 11\xbb\r\n\x1a\n")?;
    let word = match bytes.first_chunk::<4>()? {
        [1, 2, 3, 4] => u32::from_le_bytes,
        [4, 3, 2, 1] => u32::from_be_bytes,
        _ => return None,
    };
    let read = |offset| bytes.get(offset..)?.first_chunk().copied().map(word);
    let gl_type = read(4)?;
    let type_size = read(8)?;
    let format = read(12)?;
    let internal_format = read(16)?;
    let width = read(24)?;
    let height = read(28)?;
    let depth = read(32)?;
    let arrays = read(36)?;
    let faces = read(40)? as usize;
    let metadata = read(48)? as usize;
    validate_size(width, height, max_dimension)?;
    if depth != 0 || arrays != 0 || !matches!(faces, 1 | 6) || (faces == 6 && width != height) {
        return None;
    }

    let level_count = read(44)?.max(1);
    if type_size != 1 || level_count > width.max(height).ilog2() + 1 {
        return None;
    }
    let encoding = match (gl_type, format) {
        (0, 0) => Encoding::Blocks(match internal_format {
            0x83f0 | 0x8c4c => Bc::Bc1 {
                punchthrough: false,
            },
            0x83f1 | 0x8c4d => Bc::Bc1 { punchthrough: true },
            0x83f2 | 0x8c4e => Bc::Bc2,
            0x83f3 | 0x8c4f => Bc::Bc3,
            _ => return None,
        }),
        (0x1401, format) => Encoding::Texels(match format {
            0x1903 => Channels::Red,
            0x8227 => Channels::Rg,
            0x1909 => Channels::Luminance,
            0x190a => Channels::LuminanceAlpha,
            0x1907 => Channels::Rgb,
            0x80e0 => Channels::Bgr,
            0x1908 => Channels::Rgba,
            0x80e1 => Channels::Bgra,
            _ => return None,
        }),
        _ => return None,
    };
    let mut levels = Vec::with_capacity(level_count as usize);
    let mut offset = 52_usize.checked_add(metadata)?;
    for level in 0..level_count {
        let w = (width >> level).max(1);
        let h = (height >> level).max(1);
        let face_size = read(offset)? as usize;
        let stride = face_size.checked_next_multiple_of(4)?;
        let start = offset.checked_add(4)?;
        offset = start.checked_add(stride.checked_mul(faces)?)?;
        let data = bytes.get(start..offset)?;
        if encoding.face_size(w as usize, h as usize)? != face_size {
            return None;
        }

        let mut pixels = reserve_pixels(w, h, faces)?;
        for face in data.chunks_exact(stride) {
            encoding.append_face(&mut pixels, &face[..face_size], w as usize, h as usize);
        }
        levels.push(pixels);
    }
    Some(TextureRgba8 {
        width,
        height,
        cube: faces == 6,
        srgb: matches!(internal_format, 0x8c40..=0x8c43 | 0x8c4c..=0x8c4f),
        levels,
    })
}

enum Encoding {
    Texels(Channels),
    Blocks(Bc),
}

impl Encoding {
    fn face_size(&self, width: usize, height: usize) -> Option<usize> {
        match *self {
            Self::Texels(layout) => width
                .checked_mul(layout.count())?
                .checked_next_multiple_of(4)?
                .checked_mul(height),
            Self::Blocks(compression) => width
                .div_ceil(4)
                .checked_mul(height.div_ceil(4))?
                .checked_mul(compression.block_size()),
        }
    }

    fn append_face(&self, output: &mut Vec<u8>, bytes: &[u8], width: usize, height: usize) {
        match *self {
            Self::Texels(layout) => {
                let row = width * layout.count();
                append_rows(output, bytes, row.next_multiple_of(4), row, layout);
            }
            Self::Blocks(compression) => append_blocks(output, bytes, width, height, compression),
        }
    }
}

#[derive(Clone, Copy)]
enum Bc {
    Bc1 { punchthrough: bool },
    Bc2,
    Bc3,
}

impl Bc {
    fn block_size(self) -> usize {
        match self {
            Self::Bc1 { .. } => 8,
            Self::Bc2 | Self::Bc3 => 16,
        }
    }

    fn decode(self, bytes: &[u8]) -> [[u8; 4]; 16] {
        let [low, high] = match self {
            Self::Bc1 { .. } => [0, 8],
            Self::Bc2 | Self::Bc3 => [8, 16],
        };
        let colors = &bytes[low..high];
        let a = u16::from_le_bytes([colors[0], colors[1]]);
        let b = u16::from_le_bytes([colors[2], colors[3]]);
        let unpack = |packed: u16| {
            let red = (packed >> 11) as u8;
            let green = ((packed >> 5) & 63) as u8;
            let blue = (packed & 31) as u8;
            [
                (red << 3) | (red >> 2),
                (green << 2) | (green >> 4),
                (blue << 3) | (blue >> 2),
                255,
            ]
        };
        let [a_rgb, b_rgb] = [unpack(a), unpack(b)];
        let palette = if let Self::Bc1 { punchthrough } = self
            && a <= b
        {
            [
                a_rgb,
                b_rgb,
                std::array::from_fn(|i| ((u16::from(a_rgb[i]) + u16::from(b_rgb[i])) / 2) as u8),
                [0, 0, 0, if punchthrough { 0 } else { 255 }],
            ]
        } else {
            let blend = |aw, bw| {
                std::array::from_fn(|i| {
                    ((aw * u16::from(a_rgb[i]) + bw * u16::from(b_rgb[i])) / 3) as u8
                })
            };
            [a_rgb, b_rgb, blend(2, 1), blend(1, 2)]
        };
        let indices = u32::from_le_bytes(colors[4..8].try_into().unwrap());
        let mut block = std::array::from_fn(|i| palette[((indices >> (i * 2)) & 3) as usize]);
        match self {
            Self::Bc1 { .. } => {}
            Self::Bc2 => {
                let alpha = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                for (i, texel) in block.iter_mut().enumerate() {
                    texel[3] = ((alpha >> (4 * i)) as u8 & 15) * 17;
                }
            }
            Self::Bc3 => {
                let [a, b] = [u16::from(bytes[0]), u16::from(bytes[1])];
                let mut opacity = [0_u8; 8];
                opacity[..2].copy_from_slice(&bytes[..2]);
                let count = if a > b { 6 } else { 4 };
                for i in 1..=count {
                    opacity[(i + 1) as usize] = (((count + 1 - i) * a + i * b) / (count + 1)) as u8;
                }
                if count == 4 {
                    opacity[7] = 255;
                }
                let indices = u64::from_le_bytes(bytes[..8].try_into().unwrap()) >> 16;
                for (i, texel) in block.iter_mut().enumerate() {
                    texel[3] = opacity[((indices >> (3 * i)) & 7) as usize];
                }
            }
        }
        block
    }
}

fn append_blocks(output: &mut Vec<u8>, bytes: &[u8], width: usize, height: usize, compression: Bc) {
    let start = output.len();
    output.resize(start + width * height * 4, 0);
    let blocks_x = width.div_ceil(4);
    for (index, bytes) in bytes.chunks_exact(compression.block_size()).enumerate() {
        let tile = compression.decode(bytes);
        let x = 4 * (index % blocks_x);
        let y = 4 * (index / blocks_x);
        for row in 0..4.min(height - y) {
            let offset = start + ((y + row) * width + x) * 4;
            let count = 4.min(width - x);
            output[offset..offset + 4 * count]
                .copy_from_slice(tile[row * 4..row * 4 + count].as_flattened());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: [u32; 12], big_endian: bool, faces: &[&[u8]]) -> Vec<u8> {
        let mut bytes = b"\xabKTX 11\xbb\r\n\x1a\n".to_vec();
        let encode = if big_endian {
            u32::to_be_bytes
        } else {
            u32::to_le_bytes
        };
        bytes.extend(encode(0x0403_0201));
        bytes.extend(header.into_iter().flat_map(encode));
        bytes.extend(encode(faces[0].len() as u32));
        for face in faces {
            bytes.extend_from_slice(face);
        }
        bytes
    }

    #[test]
    fn ktx1_skips_rgb_row_padding_and_reads_both_byte_orders() {
        let header = [0x1401, 1, 0x1907, 0x8c41, 0x1907, 1, 2, 0, 0, 1, 1, 0];
        let face = &[12, 80, 192, 254, 78, 25, 16, 253];
        for big_endian in [false, true] {
            let bytes = file(header, big_endian, &[face]);
            let decoded = decode_ktx1(&bytes, 2).unwrap();
            assert_eq!((decoded.width, decoded.height, decoded.cube), (1, 2, false));
            assert!(decoded.srgb);
            assert_eq!(decoded.levels[0], [12, 80, 192, 255, 78, 25, 16, 255]);
            assert!(decode_ktx1(&bytes, 1).is_none());
            assert!(decode_ktx1(&bytes[..bytes.len() - 1], 2).is_none());
        }
    }

    #[test]
    fn ktx1_cubemap_preserves_distinct_faces() {
        let header = [0x1401, 1, 0x1908, 0x8058, 0x1908, 1, 1, 0, 0, 6, 1, 0];
        let colors = std::array::from_fn::<_, 6, _>(|id| [25 * id as u8, 12, 64, 255]);
        let bytes = file(
            header,
            false,
            &colors.each_ref().map(|color| color.as_slice()),
        );
        let decoded = decode_ktx1(&bytes, 16).unwrap();
        assert!(decoded.cube);
        assert!(!decoded.srgb);
        assert_eq!((decoded.width, decoded.height), (1, 1));
        assert_eq!(decoded.levels[0], colors.as_flattened());
    }

    #[test]
    fn ktx1_preserves_authored_mip_levels() {
        let header = [0x1401, 1, 0x1908, 0x8058, 0x1908, 2, 1, 0, 0, 1, 2, 0];
        let mut bytes = file(header, false, &[&[0, 5, 3, 255, 8, 20, 10, 255]]);
        assert!(decode_ktx1(&bytes, 2).is_none());
        bytes.extend(4_u32.to_le_bytes());
        bytes.extend([4, 13, 6, 255]);
        let decoded = decode_ktx1(&bytes, 2).unwrap();
        assert_eq!(
            decoded.levels,
            [vec![0, 5, 3, 255, 8, 20, 10, 255], vec![4, 13, 6, 255]]
        );
    }

    #[test]
    fn ktx1_bc_blocks_keep_alpha_and_clip_to_texel_extent() {
        let bc1_header = [0, 1, 0, 0x8c4d, 0x1908, 3, 2, 0, 0, 1, 1, 0];
        // In BC1's three-color mode, selector 3 encodes transparent black.
        let bytes = file(
            bc1_header,
            false,
            &[&[0, 0, 255, 255, 0xff, 0xff, 0xff, 0xff]],
        );
        let decoded = decode_ktx1(&bytes, 3).unwrap();
        assert!(decoded.srgb);
        assert_eq!(decoded.levels[0], [0; 24]);

        let bc3_header = [0, 1, 0, 0x83f3, 0x1908, 3, 2, 0, 0, 1, 1, 0];
        let bytes = file(
            bc3_header,
            false,
            &[&[127, 0, 0, 0, 0, 0, 0, 0, 0, 248, 0, 0, 0, 0, 0, 0]],
        );
        let decoded = decode_ktx1(&bytes, 3).unwrap();
        assert!(!decoded.srgb);
        assert_eq!(decoded.levels[0], [255, 0, 0, 127].repeat(6));
    }
}

#[cfg(feature = "rust-engine")]
#[test]
fn compiled_ktx_upload() {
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

    let assets = mujoco_core::Assets::from([("texture.ktx".into(), ktx_rgba())]);
    let model=mujoco_core::Model::from_xml(r#"<mujoco><compiler passthrough="textures"/><asset><texture name="t" type="2d" file="texture.ktx" embed="true"/></asset></mujoco>"#,&assets).unwrap();
    let texture = &model.textures()[0];
    let image = texture.rgba8(8).unwrap();
    assert_eq!((image.width, image.height, image.cube), (1, 1, false));
    assert!(!image.srgb, "KTX uses the pixel encoding from its header");
    assert_eq!(image.levels, [vec![0, 32, 172, 127]]);
}
