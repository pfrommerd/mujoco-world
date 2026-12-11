//! Read the MuJoCo 4.0.1 MJB layout and embed texture references from a bundle.
use std::{borrow::Cow, collections::BTreeMap, ffi::CStr};

use crate::{
    Assets, TextureColorSpace, TextureKind,
    mjb_layout::{ARRAYS, RECORD_BYTES, SIZES},
    scene::{
        KTX_CONTENT_TYPE, asset_content_type,
        image::{decode_png, resolve_color_space},
    },
};

const HEADER: [i32; 5] = [54321, 8, SIZES.len() as i32, 4_000_001, ARRAYS.len() as i32];
pub(crate) const PLUGIN_TEXT: &str = "mujoco_world.plugins";

pub(crate) fn invalid(field: &str) -> String {
    format!("Invalid MuJoCo 4.0.1 MJB field {field}")
}

fn take<'a>(bytes: &mut &'a [u8], length: usize, field: &str) -> Result<&'a [u8], String> {
    let (head, tail) = bytes
        .split_at_checked(length)
        .ok_or_else(|| invalid(field))?;
    *bytes = tail;
    Ok(head)
}

pub(crate) fn entry<const N: usize>(
    bytes: &[u8],
    index: usize,
    field: &str,
) -> Result<[u8; N], String> {
    index
        .checked_mul(N)
        .and_then(|offset| bytes.get(offset..))
        .and_then(<[u8]>::first_chunk)
        .copied()
        .ok_or_else(|| invalid(field))
}

pub(crate) struct File<'a> {
    sizes: BTreeMap<&'static str, i64>,
    pub(crate) arrays: BTreeMap<&'static str, &'a [u8]>,
    pub(crate) options: &'a [u8],
}

impl<'a> File<'a> {
    pub(crate) fn read(mut bytes: &'a [u8]) -> Result<Self, String> {
        for expected in HEADER {
            let value = i32::from_le_bytes(take(&mut bytes, 4, "header")?.try_into().unwrap());
            if value != expected {
                return Err(invalid("header"));
            }
        }
        let mut sizes = BTreeMap::new();
        let mut counts = Vec::with_capacity(SIZES.len());
        for &name in SIZES {
            let value = i64::from_le_bytes(take(&mut bytes, 8, name)?.try_into().unwrap());
            let count = match (name, value) {
                ("njmax" | "nconmax", -1) => Some(0),
                ("narena", _) => usize::try_from(value).ok(),
                _ => i32::try_from(value)
                    .ok()
                    .and_then(|size| usize::try_from(size).ok()),
            };
            counts.push(count.ok_or_else(|| invalid(name))?);
            sizes.insert(name, value);
        }
        let options = take(&mut bytes, RECORD_BYTES, "options")?;
        let mut arrays = BTreeMap::new();
        for &(name, width, rows, cols, col_size) in ARRAYS {
            let count = counts[rows]
                .checked_mul(cols)
                .and_then(|size| size.checked_mul(col_size.map_or(1, |i| counts[i])))
                .and_then(|size| size.checked_mul(width))
                .ok_or_else(|| invalid(name))?;
            arrays.insert(name, take(&mut bytes, count, name)?);
        }
        if !bytes.is_empty() {
            return Err(invalid("trailing bytes"));
        }
        Ok(Self {
            sizes,
            arrays,
            options,
        })
    }

    pub(crate) fn count(&self, field: &str) -> usize {
        self.sizes[field].max(0) as usize
    }

    #[cfg(feature = "rust-engine")]
    pub(crate) fn legacy_size(&self, field: &str) -> Option<usize> {
        usize::try_from(self.sizes[field]).ok()
    }

    pub(crate) fn int(&self, field: &str, index: usize) -> Result<i32, String> {
        Ok(i32::from_le_bytes(entry(self.arrays[field], index, field)?))
    }

    pub(crate) fn path(&self, field: &str, index: usize) -> Result<Cow<'a, str>, String> {
        let address = self.int(field, index)?;
        if address == -1 {
            return Ok(Cow::Borrowed(""));
        }
        self.arrays["paths"]
            .get(address as usize..)
            .and_then(|bytes| CStr::from_bytes_until_nul(bytes).ok())
            .map(CStr::to_string_lossy)
            .ok_or_else(|| invalid(field))
    }

    fn write_textures(&self, replacements: &BTreeMap<&str, Vec<u8>>) -> Result<Vec<u8>, String> {
        let ntexdata =
            i32::try_from(replacements["tex_data"].len()).map_err(|_| invalid("ntexdata"))?;
        let arrays = ARRAYS.iter().map(|(name, ..)| {
            replacements
                .get(name)
                .map_or(self.arrays[name], Vec::as_slice)
        });
        let mut offset = 0_usize;
        let mut length = 0_usize;
        for array in arrays.clone() {
            offset = offset
                .checked_next_multiple_of(64)
                .and_then(|offset| offset.checked_add(array.len()))
                .ok_or_else(|| invalid("nbuffer"))?;
            length = length
                .checked_add(array.len())
                .ok_or_else(|| invalid("nbuffer"))?;
        }
        let nbuffer = offset
            .checked_add(63)
            .and_then(|offset| i32::try_from(offset).ok())
            .ok_or_else(|| invalid("nbuffer"))?;
        let header_bytes = HEADER.len() * 4 + SIZES.len() * 8 + RECORD_BYTES;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(header_bytes + length)
            .map_err(|_| invalid("nbuffer"))?;
        bytes.extend(HEADER.into_iter().flat_map(i32::to_le_bytes));
        for name in SIZES {
            let size = match *name {
                "nbuffer" => i64::from(nbuffer),
                "ntexdata" => i64::from(ntexdata),
                _ => self.sizes[name],
            };
            bytes.extend(size.to_le_bytes());
        }
        bytes.extend_from_slice(self.options);
        for array in arrays {
            bytes.extend_from_slice(array);
        }
        Ok(bytes)
    }
}

/// Resolve the reference paths from the supplied bytes, then retain the full native model.
pub(crate) fn embed_textures<'a>(
    entry: &str,
    bytes: &'a [u8],
    assets: &Assets,
) -> Result<Cow<'a, [u8]>, String> {
    embed_available_textures_from(bytes, |path| {
        let key = find_asset_path(
            entry,
            path,
            |key| assets.contains_key(key),
            assets.keys().map(String::as_str),
        )?;
        Ok(key.map(|key| Cow::Borrowed(assets[&key].as_slice())))
    })
}

pub(crate) fn embed_available_textures_from<'a, 'asset>(
    bytes: &'a [u8],
    mut resolve: impl FnMut(&str) -> Result<Option<Cow<'asset, [u8]>>, String>,
) -> Result<Cow<'a, [u8]>, String> {
    let file = File::read(bytes)?;
    let addresses = file.arrays["tex_adr"]
        .chunks_exact(8)
        .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()));
    if !addresses.clone().any(|address| address == -1) {
        return Ok(Cow::Borrowed(bytes));
    }

    let mut arrays: BTreeMap<_, _> = ["tex_width", "tex_height", "tex_colorspace"]
        .into_iter()
        .map(|field| (field, file.arrays[field].to_vec()))
        .collect();
    let mut packed_addresses = Vec::with_capacity(addresses.len() * 8);
    let mut payload = Vec::new();
    for (id, address) in addresses.enumerate() {
        let channels = file.int("tex_nchannel", id)?;
        if address == -1 {
            let path = file.path("tex_pathadr", id)?;
            let content_type = file.path("tex_contenttypeadr", id)?;
            let Some(source) = resolve(&path)? else {
                packed_addresses.extend_from_slice(&(-1i64).to_le_bytes());
                continue;
            };
            packed_addresses.extend_from_slice(&(payload.len() as i64).to_le_bytes());
            let mime = asset_content_type(&content_type, &path);
            let kind = TextureKind::from_code(file.int("tex_type", id)?)
                .ok_or_else(|| invalid("tex_type"))?;
            let color_space = TextureColorSpace::from_code(file.int("tex_colorspace", id)?)
                .ok_or_else(|| invalid("tex_colorspace"))?;
            let (width, height, srgb, pixels) = if mime == KTX_CONTENT_TYPE {
                if channels != 1 || source.is_empty() {
                    return Err(format!("Invalid KTX texture {path:?}"));
                }
                let length = i32::try_from(source.len()).map_err(|_| invalid("tex_width"))?;
                (length, 1, false, source)
            } else {
                if mime != "image/png" || !matches!(channels, 1 | 3 | 4) {
                    return Err(format!("Unsupported texture content for {path:?}"));
                }
                let image = decode_png(&source, channels as usize)
                    .map_err(|error| format!("{path}: {error}"))?;
                (
                    image.width as i32,
                    image.height as i32,
                    image.srgb,
                    Cow::Owned(image.pixels),
                )
            };
            if kind != TextureKind::TwoDimensional && (width != height || channels != 3) {
                return Err(format!(
                    "Cube texture {path:?} must be square with three channels"
                ));
            }
            for (field, value) in [
                ("tex_width", width),
                ("tex_height", height),
                (
                    "tex_colorspace",
                    resolve_color_space(color_space, srgb) as i32,
                ),
            ] {
                arrays.get_mut(field).unwrap()[4 * id..4 * (id + 1)]
                    .copy_from_slice(&value.to_le_bytes());
            }
            append_texture(&mut payload, &pixels)?;
        } else {
            packed_addresses.extend_from_slice(&(payload.len() as i64).to_le_bytes());
            let start = usize::try_from(address).map_err(|_| invalid("tex_adr"))?;
            let width = file.int("tex_width", id)?;
            let height = file.int("tex_height", id)?;
            let count = usize::try_from(width)
                .ok()
                .and_then(|width| width.checked_mul(height.try_into().ok()?))
                .and_then(|area| area.checked_mul(channels.try_into().ok()?))
                .ok_or_else(|| invalid("tex_data"))?;
            let texture = file.arrays["tex_data"]
                .get(
                    start
                        ..start
                            .checked_add(count)
                            .ok_or_else(|| invalid("tex_data"))?,
                )
                .ok_or_else(|| invalid("tex_data"))?;
            append_texture(&mut payload, texture)?;
        }
    }
    arrays.insert("tex_adr", packed_addresses);
    arrays.insert("tex_data", payload);
    file.write_textures(&arrays).map(Cow::Owned)
}

fn append_texture(payload: &mut Vec<u8>, data: &[u8]) -> Result<(), String> {
    if payload.len().saturating_add(data.len()) > i32::MAX as usize {
        return Err(invalid("ntexdata"));
    }
    payload
        .try_reserve(data.len())
        .map_err(|_| invalid("ntexdata"))?;
    payload.extend_from_slice(data);
    Ok(())
}

#[cfg(test)]
fn resolve_asset<'a>(entry: &str, path: &str, assets: &'a Assets) -> Result<&'a [u8], String> {
    let key = resolve_asset_path(
        entry,
        path,
        |key| assets.contains_key(key),
        assets.keys().map(String::as_str),
    )?;
    Ok(&assets[&key])
}

pub(crate) fn resolve_asset_path<'key>(
    entry: &str,
    path: &str,
    contains: impl Fn(&str) -> bool,
    keys: impl Iterator<Item = &'key str>,
) -> Result<String, String> {
    find_asset_path(entry, path, contains, keys)?
        .ok_or_else(|| format!("Missing bundled texture {path:?}"))
}

pub(crate) fn find_asset_path<'key>(
    entry: &str,
    path: &str,
    contains: impl Fn(&str) -> bool,
    keys: impl Iterator<Item = &'key str>,
) -> Result<Option<String>, String> {
    if path.is_empty() {
        return Err(invalid("tex_pathadr"));
    }
    if contains(path) {
        return Ok(Some(path.to_owned()));
    }
    if let Some((parent, _)) = entry.rsplit_once('/') {
        let relative = format!("{parent}/{path}");
        if contains(&relative) {
            return Ok(Some(relative));
        }
    }
    // A moved bundle can have a different root directory than the compiled path.
    let mut best_match = None;
    let mut best_depth = 0;
    for key in keys {
        let depth = path
            .rsplit(['/', '\\'])
            .zip(key.rsplit(['/', '\\']))
            .take_while(|(a, b)| a.eq_ignore_ascii_case(b))
            .count();
        if depth > best_depth {
            best_depth = depth;
            best_match = Some(key);
        } else if depth == best_depth {
            best_match = None;
        }
    }
    match best_match {
        Some(key) => Ok(Some(key.to_owned())),
        None if best_depth > 0 => Err(format!("Ambiguous bundled texture {path:?}")),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_references_use_the_most_specific_bundled_path() {
        let assets = Assets::from([
            ("scene/arm/surface.png".into(), vec![1]),
            ("scene/tool/surface.png".into(), vec![2]),
            ("exact.png".into(), vec![3]),
        ]);
        let entry = "scene/model.mjb";
        assert_eq!(resolve_asset(entry, "exact.png", &assets).unwrap(), [3]);
        assert_eq!(
            resolve_asset(entry, "arm/surface.png", &assets).unwrap(),
            [1]
        );
        assert_eq!(
            resolve_asset(entry, "/original/tool/surface.png", &assets).unwrap(),
            [2]
        );
        assert!(
            resolve_asset(entry, "/original/surface.png", &assets)
                .unwrap_err()
                .contains("Ambiguous")
        );
    }
}
