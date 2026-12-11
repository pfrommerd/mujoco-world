use std::io::Cursor;

use super::TextureColorSpace;

pub(crate) struct Image {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) srgb: bool,
    pub(crate) pixels: Vec<u8>,
}

pub(crate) fn resolve_color_space(color_space: TextureColorSpace, srgb: bool) -> TextureColorSpace {
    match (color_space, srgb) {
        (TextureColorSpace::Auto, true) => TextureColorSpace::Srgb,
        (TextureColorSpace::Auto, false) => TextureColorSpace::Linear,
        (space, _) => space,
    }
}

pub(crate) fn decode_png(bytes: &[u8], channels: usize) -> Result<Image, String> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|error| error.to_string())?;
    let srgb = reader.info().srgb.is_some();
    let mut input = vec![
        0;
        reader
            .output_buffer_size()
            .ok_or("PNG texture is too large")?
    ];
    let info = reader
        .next_frame(&mut input)
        .map_err(|error| error.to_string())?;
    use png::ColorType::*;
    let mut out = Vec::new();
    out.try_reserve_exact(pixel_count(info.width, info.height, channels)?)
        .map_err(|_| "PNG texture is too large")?;
    for sample in input[..info.buffer_size()].chunks_exact(info.color_type.samples()) {
        let [r, g, b, a] = match info.color_type {
            Grayscale => [sample[0], sample[0], sample[0], 255],
            GrayscaleAlpha => [sample[0], sample[0], sample[0], sample[1]],
            Rgb => [sample[0], sample[1], sample[2], 255],
            Rgba => [sample[0], sample[1], sample[2], sample[3]],
            Indexed => return Err("PNG palette did not expand".into()),
        };
        match channels {
            1 if r == g && g == b => out.push(r),
            1 => return Err("A single-channel PNG texture requires grayscale data".into()),
            3 => out.extend([r, g, b]),
            4 => out.extend([r, g, b, a]),
            _ => unreachable!(),
        }
    }
    Ok(Image {
        width: info.width,
        height: info.height,
        srgb,
        pixels: out,
    })
}

pub(crate) fn pixel_count(width: u32, height: u32, channels: usize) -> Result<usize, String> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(channels))
        .filter(|&count| {
            width > 0
                && height > 0
                && width <= i32::MAX as u32
                && height <= i32::MAX as u32
                && count <= i32::MAX as usize
        })
        .ok_or_else(|| "Invalid texture dimensions".into())
}
