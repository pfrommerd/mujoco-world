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
            if ["nrow", "ncol", "elevation"]
                .iter()
                .any(|attr| node.attr(attr).is_some())
            {
                return Err(
                    "Heightfield file and inline dimensions or elevations are mutually exclusive"
                        .into(),
                );
            }
            let path = self.asset_path(node, file)?;
            let bytes = &self.assets[&path];
            let png = path
                .rsplit_once('.')
                .is_some_and(|(_, suffix)| suffix.eq_ignore_ascii_case("png"));
            match node.attr("content_type") {
                Some("image/png") => read_png(bytes)?,
                Some("image/vnd.mujoco.hfield") => read_binary(bytes)?,
                None if png => read_png(bytes)?,
                None => read_binary(bytes)?,
                Some(kind) => return Err(format!("Unsupported heightfield content type {kind:?}")),
            }
        } else {
            let rows = node.integer("nrow", 0)? as usize;
            let cols = node.integer("ncol", 0)? as usize;
            let length = grid_size(rows, cols)?;
            let samples = match node.attr("elevation") {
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
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), &value| {
                (min.min(value), max.max(value))
            });
        let scale = max - min;
        if !scale.is_finite() {
            return Err(format!("Invalid elevation range in heightfield {name:?}"));
        }
        for sample in &mut samples {
            *sample -= min;
            if scale > 1e-15 {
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
