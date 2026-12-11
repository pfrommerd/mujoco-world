use std::io::Cursor;

use super::{Compiler, Element, values};
use crate::HeightField;

impl Compiler<'_> {
    pub(super) fn heightfield(&mut self, node: &Element) -> Result<(), String> {
        node.leaf("name file content_type size nrow ncol elevation")?;
        let size = node.array("size", [0.; 4])?;
        if size.iter().any(|&value| value <= 0.) {
            return Err("Heightfield size components must be positive".into());
        }
        let file = node.attr("file");
        let name = node
            .attr("name")
            .or_else(|| {
                let basename = file?.rsplit(['/', '\\']).next()?;
                Some(basename.rsplit_once('.').map_or(basename, |(stem, _)| stem))
            })
            .filter(|name| !name.is_empty())
            .ok_or("Heightfield requires a name")?;
        if self.heightfields.contains_key(name) {
            return Err(format!("Duplicate heightfield {name:?}"));
        }
        let (rows, cols, mut samples) = if let Some(file) = file {
            if node.integer("nrow", 0)? != 0 || node.integer("ncol", 0)? != 0 {
                return Err(
                    "Heightfield file and nonzero inline dimensions are mutually exclusive".into(),
                );
            }
            let path = self.asset_path(node, file)?;
            let bytes = self.assets.bytes(&path);
            match crate::scene::asset_content_type(node.attr("content_type").unwrap_or(""), &path) {
                "image/png" => read_png(&bytes)?,
                "" | "image/vnd.mujoco.hfield" => read_binary(&bytes)?,
                kind => return Err(format!("Unsupported heightfield content type {kind:?}")),
            }
        } else {
            let rows = node.integer("nrow", 0)? as usize;
            let cols = node.integer("ncol", 0)? as usize;
            let length = grid_size(rows, cols)?;
            let samples = match node
                .attr("elevation")
                .filter(|data| !data.trim().is_empty())
            {
                Some(data) => {
                    let values = values(data)?;
                    if values.len() != length {
                        return Err("Heightfield elevation data length must match nrow*ncol".into());
                    }
                    values
                        .chunks_exact(cols)
                        .rev()
                        .flatten()
                        .map(|&value| value as f32)
                        .collect()
                }
                None => {
                    let mut zero = Vec::new();
                    zero.try_reserve_exact(length)
                        .map_err(|_| "Heightfield grid is too large")?;
                    zero.resize(length, 0.);
                    zero
                }
            };
            (rows, cols, samples)
        };
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(format!("Invalid elevations in heightfield {name:?}"));
        }
        let (min, max) = samples
            .iter()
            .fold((1e10_f32, -1e10_f32), |(min, max), &value| {
                (min.min(value), max.max(value))
            });
        let scale = max - min;
        if !scale.is_finite() {
            return Err(format!("Invalid elevation range in heightfield {name:?}"));
        }
        for sample in &mut samples {
            *sample -= min;
            if scale as f64 > 1e-14 {
                *sample /= scale;
            }
        }
        self.heightfields
            .insert(name.into(), self.model.heightfields.len());
        self.model.heightfields.push(HeightField {
            name: name.into(),
            rows,
            cols,
            size,
            elevations: samples.into(),
        });
        Ok(())
    }
}

fn grid_size(rows: usize, cols: usize) -> Result<usize, String> {
    if rows < 2 || cols < 2 {
        return Err("Heightfield dimensions must be at least 2".into());
    }
    rows.checked_mul(cols)
        .filter(|&count| count <= i32::MAX as usize)
        .ok_or_else(|| "Heightfield grid is too large".into())
}

fn read_binary(bytes: &[u8]) -> Result<(usize, usize, Vec<f32>), String> {
    let (header, data) = bytes
        .split_at_checked(8)
        .ok_or("Truncated heightfield header")?;
    let dimension = |offset| {
        let raw = i32::from_le_bytes(header[offset..offset + 4].try_into().unwrap());
        usize::try_from(raw).map_err(|_| "Invalid heightfield dimensions")
    };
    let (rows, cols) = (dimension(0)?, dimension(4)?);
    if grid_size(rows, cols)?.checked_mul(4) != Some(data.len()) {
        return Err("Invalid binary heightfield length".into());
    }
    let samples = data
        .chunks_exact(4)
        .map(|sample| f32::from_le_bytes(sample.try_into().unwrap()))
        .collect();
    Ok((rows, cols, samples))
}

fn read_png(bytes: &[u8]) -> Result<(usize, usize, Vec<f32>), String> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|error| error.to_string())?;
    let length = reader
        .output_buffer_size()
        .ok_or("PNG heightfield is too large")?;
    let mut pixels = vec![0; length];
    let info = reader
        .next_frame(&mut pixels)
        .map_err(|error| error.to_string())?;
    let (rows, cols) = (info.height as usize, info.width as usize);
    let count = grid_size(rows, cols)?;
    let channels = info.color_type.samples();
    let line = cols * channels;
    let mut samples = Vec::with_capacity(count);
    // Upstream uses the first color channel and stores increasing local Y.
    for row in pixels[..info.buffer_size()].chunks_exact(line).rev() {
        samples.extend(row.iter().step_by(channels).map(|&value| f32::from(value)));
    }
    Ok((rows, cols, samples))
}

#[cfg(all(test, feature = "native-bindings"))]
#[test]
fn heightfield_png_color_conversion_matches_native() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
        <asset><hfield name="ground" file="height.png" size="1 1 1 .1"/></asset>
        <worldbody><geom type="hfield" hfield="ground"/></worldbody>
        </mujoco>"#;
    for (color_type, depth, pixels) in [
        (
            png::ColorType::Rgb,
            png::BitDepth::Eight,
            vec![1, 0, 9, 64, 23, 64, 128, 128, 0, 255, 10, 255],
        ),
        (
            png::ColorType::Rgba,
            png::BitDepth::Eight,
            vec![0, 10, 0, 0, 64, 9, 64, 1, 128, 128, 10, 2, 255, 0, 255, 3],
        ),
        (
            png::ColorType::Grayscale,
            png::BitDepth::Sixteen,
            vec![0, 250, 64, 4, 128, 3, 255, 0],
        ),
    ] {
        let mut png = Vec::new();
        let mut encoder = png::Encoder::new(&mut png, 2, 2);
        encoder.set_color(color_type);
        encoder.set_depth(depth);
        encoder.write_header().unwrap().write_image_data(&pixels).unwrap();
        let assets = crate::Assets::from([("height.png".into(), png)]);
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        let rust = crate::Model::from_xml(xml, &assets).unwrap();
        assert_eq!(rust.heightfields()[0].elevations(), native.heightfields()[0].elevations(), "{color_type:?} {depth:?}");
    }
}

#[test]
fn heightfield_file_accepts_default_dimensions_and_inline_empty_data() {
    let mut assets = crate::Assets::new();
    let mut binary = Vec::new();
    binary.extend(2_i32.to_le_bytes());
    binary.extend(2_i32.to_le_bytes());
    for elevation in [0_f32, 1., 2., 3.] {
        binary.extend(elevation.to_le_bytes());
    }
    assets.insert("height.bin".into(), binary);
    let xml = r#"<mujoco><asset>
        <hfield name="file" size="1 1 1 1" file="height.bin" nrow="0" ncol="0" elevation="8 8 8 8"/>
        <hfield name="inline" size="1 1 1 1" nrow="2" ncol="2" elevation=""/>
        </asset><worldbody>
        <geom type="hfield" hfield="file"/><geom type="hfield" hfield="inline" pos="3 0 0"/>
        </worldbody></mujoco>"#;
    let model = crate::Model::from_xml(xml, &assets).unwrap();
    #[cfg(feature = "native-bindings")]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
        for (rust, upstream) in model.heightfields().iter().zip(native.heightfields()) {
            assert_eq!(rust.elevations(), upstream.elevations());
        }
        let explicit = xml.replace(
            "file=\"height.bin\"",
            "file=\"height.bin\" content_type=\"image/vnd.mujoco.hfield;profile=terrain\"",
        );
        let native = crate::backends::native::Model::from_xml(&explicit, &assets).unwrap();
        let rust = crate::Model::from_xml(&explicit, &assets).unwrap();
        assert_eq!(rust.heightfields()[0].elevations(), native.heightfields()[0].elevations());
    }
    assert_eq!(
        &*model.heightfields()[0].elevations,
        &[0., 1. / 3., 2. / 3., 1.]
    );
    assert_eq!(&*model.heightfields()[1].elevations, &[0.; 4]);
    assert!(crate::Model::from_xml(&xml.replace("nrow=\"0\"", "nrow=\"2\""), &assets).is_err());
}
