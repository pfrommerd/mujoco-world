//! Gmsh MSH 2.2 and 4.1 triangular and tetrahedral meshes.

use std::collections::{BTreeMap, btree_map::Entry};

use super::Vec3;
use crate::Mesh;

pub(super) struct GmshMesh {
    pub dimension: usize,
    pub points: Vec<Vec3>,
    pub elements: Vec<usize>,
}

pub(super) fn matches_file(path: &str, content_type: &str) -> bool {
    let media_type = crate::scene::asset_content_type(content_type, path);
    media_type == "model/vnd.gmsh"
        || (media_type.is_empty()
            && path
                .rsplit_once('.')
                .is_some_and(|(_, extension)| extension.eq_ignore_ascii_case("gmsh")))
}

pub(super) fn read(bytes: &[u8]) -> Result<GmshMesh, String> {
    let mut format = section(bytes, b"$MeshFormat")?;
    let version = format.token()?;
    let binary = match format.token()? {
        b"0" => false,
        b"1" => true,
        _ => return Err("Invalid Gmsh file encoding".into()),
    };
    let declared_width = format.ascii_usize()?;
    let mut little_endian = true;
    if binary {
        format.end_line()?;
        little_endian = match format.take(4)? {
            [1, 0, 0, 0] => true,
            [0, 0, 0, 1] => false,
            _ => return Err("Invalid Gmsh byte-order marker".into()),
        };
    }
    format.end(b"$EndMeshFormat")?;
    let mut nodes = section(bytes, b"$Nodes")?;
    let mut elements = section(bytes, b"$Elements")?;
    // MuJoCo uses 64-bit size fields in binary 4.1 regardless of the header.
    // Keep accepting 32-bit files when their first two fields identify them:
    // the required single-block count followed by a nonzero node count.
    let width = if binary && version == b"4.1" && declared_width == 4 {
        let mut header = Input { binary, little_endian, ..nodes };
        if header.read_u64()? == 1 { 8 } else { 4 }
    } else {
        8
    };
    for input in [&mut nodes, &mut elements] {
        input.binary = binary;
        input.little_endian = little_endian;
        input.width = width;
    }
    let (points, dimension, elements) = match version {
        b"2.2" => {
            let (points, encounter_order) = nodes_22(&mut nodes)?;
            let (dimension, elements) = elements_22(&mut elements, points.len())?;
            // The native 2.2 decoder builds surface vertices in file order.
            // Tetrahedra use its separate node array indexed by tag.
            let points = if dimension == 2 {
                encounter_order.into_iter().map(|id| points[id]).collect()
            } else {
                points
            };
            (points, dimension, elements)
        }
        b"4.1" => {
            let points = nodes_41(&mut nodes)?;
            let (dimension, elements) = elements_41(&mut elements, points.len())?;
            (points, dimension, elements)
        }
        _ => return Err("Expected Gmsh format 2.2 or 4.1".into()),
    };
    if !matches!(dimension, 2 | 3) || elements.is_empty() {
        return Err("Gmsh assets need triangle or tetrahedron elements".into());
    }
    Ok(GmshMesh {
        dimension,
        points,
        elements,
    })
}

fn nodes_22(input: &mut Input<'_>) -> Result<(Vec<Vec3>, Vec<usize>), String> {
    let count = input.ascii_usize()?;
    input.check_count(count, if input.binary { 28 } else { 7 })?;
    if input.binary {
        input.end_line()?;
    }
    let mut points = vec![None; count];
    let mut encounter_order = Vec::with_capacity(count);
    for _ in 0..count {
        let id = input.index(count, false)?;
        if points[id].replace(input.point()?).is_some() {
            return Err("Repeated Gmsh node tag".into());
        }
        encounter_order.push(id);
    }
    input.end(b"$EndNodes")?;
    Ok((
        points.into_iter().map(Option::unwrap).collect(),
        encounter_order,
    ))
}

fn elements_22(input: &mut Input<'_>, points: usize) -> Result<(usize, Vec<usize>), String> {
    let count = input.ascii_usize()?;
    input.check_count(count, if input.binary { 16 } else { 9 })?;
    let mut elements = Vec::with_capacity(count * 4);
    let mut dimension = 0;
    if input.binary {
        input.end_line()?;
        let mut left = count;
        while left > 0 {
            let next = element_dimension(input.int()?)?;
            let block = input.int()?;
            let tags = input.int()?;
            if block == 0 || block > left || (dimension != 0 && dimension != next) {
                return Err("Invalid Gmsh element block".into());
            }
            dimension = next;
            for _ in 0..block {
                input.int()?;
                input.skip_tags(tags)?;
                for _ in 0..=dimension {
                    elements.push(input.index(points, false)?);
                }
            }
            left -= block;
        }
    } else {
        for _ in 0..count {
            input.int()?;
            let next = element_dimension(input.int()?)?;
            let tags = input.int()?;
            if dimension == 0 {
                dimension = next;
            }
            if next < dimension {
                return Err("Inconsistent Gmsh element dimension".into());
            }
            input.skip_tags(tags)?;
            for i in 0..=next {
                let index = input.index(points, false)?;
                if i <= dimension {
                    elements.push(index);
                }
            }
        }
    }
    input.end(b"$EndElements")?;
    Ok((dimension, elements))
}

fn nodes_41(input: &mut Input<'_>) -> Result<Vec<Vec3>, String> {
    let blocks = input.size()?;
    let count = input.size()?;
    let min = input.size()?;
    let max = input.size()?;
    if blocks != 1 || min != 1 || max != count {
        return Err("Gmsh 4.1 needs one node block with sequential tags starting at one".into());
    }
    input.check_count(count, if input.binary { input.width + 24 } else { 7 })?;
    let entity_dimension = input.int()?;
    input.int()?;
    let parametric = input.int()?;
    if entity_dimension > 3 || parametric > 1 || input.size()? != count {
        return Err("Invalid Gmsh node block".into());
    }
    for i in 0..count {
        if input.size()? != i + 1 {
            return Err("Gmsh 4.1 node tags must be sequential".into());
        }
    }
    let mut points = Vec::with_capacity(count);
    for _ in 0..count {
        points.push(input.point()?);
        for _ in 0..parametric * entity_dimension {
            input.number()?;
        }
    }
    input.end(b"$EndNodes")?;
    Ok(points)
}

fn elements_41(input: &mut Input<'_>, points: usize) -> Result<(usize, Vec<usize>), String> {
    let blocks = input.size()?;
    let count = input.size()?;
    input.size()?;
    input.size()?;
    if blocks != 1 {
        return Err("Gmsh 4.1 needs one element block".into());
    }
    input.check_count(count, if input.binary { 4 * input.width } else { 7 })?;
    let entity_dimension = input.int()?;
    input.int()?;
    let dimension = element_dimension(input.int()?)?;
    if dimension != entity_dimension || input.size()? != count {
        return Err("Invalid Gmsh element block".into());
    }
    let mut elements = Vec::with_capacity(count * (dimension + 1));
    for _ in 0..count {
        input.size()?;
        for _ in 0..=dimension {
            elements.push(input.index(points, true)?);
        }
    }
    input.end(b"$EndElements")?;
    Ok((dimension, elements))
}

fn element_dimension(kind: usize) -> Result<usize, String> {
    match kind {
        2 => Ok(2),
        4 => Ok(3),
        _ => Err(format!("Unsupported Gmsh element type {kind}")),
    }
}

impl GmshMesh {
    pub fn into_surface(self) -> Mesh {
        let Self {
            dimension,
            points,
            elements,
        } = self;
        let to_vertex = |point: Vec3| point.cast::<f32>().cast::<f64>();
        if dimension == 2 {
            return Mesh {
                vertices: points.into_iter().map(to_vertex).collect(),
                faces: elements
                    .chunks_exact(3)
                    .map(|face| [face[0] as u32, face[1] as u32, face[2] as u32])
                    .collect(),
            };
        }

        // Count shared faces by sorted node IDs, while keeping the original
        // encounter order and winding for the surviving exterior triangles.
        let mut candidates = Vec::new();
        let mut indices = BTreeMap::new();
        for tet in elements.chunks_exact(4) {
            let [mut a, mut b, c, d] = [tet[0], tet[1], tet[2], tet[3]];
            let origin = points[a];
            let volume = (points[b] - origin)
                .cross(&(points[c] - origin))
                .dot(&(points[d] - origin));
            if volume < 0. {
                std::mem::swap(&mut a, &mut b);
            }
            for face in [[b, c, d], [a, d, c], [a, b, d], [a, c, b]] {
                let mut key = face;
                key.sort_unstable();
                match indices.entry(key) {
                    Entry::Vacant(entry) => {
                        entry.insert(candidates.len());
                        candidates.push(Some(face));
                    }
                    Entry::Occupied(entry) => candidates[*entry.get()] = None,
                }
            }
        }
        let mut used = vec![false; points.len()];
        for &node in candidates.iter().flatten().flatten() {
            used[node] = true;
        }
        let mut remap = vec![0; points.len()];
        let mut vertices = Vec::new();
        for (id, point) in points.into_iter().enumerate() {
            if used[id] {
                remap[id] = vertices.len() as u32;
                vertices.push(to_vertex(point));
            }
        }
        let faces = candidates
            .into_iter()
            .flatten()
            .map(|face| face.map(|node| remap[node]))
            .collect();
        Mesh { vertices, faces }
    }
}

struct Input<'a> {
    bytes: &'a [u8],
    binary: bool,
    little_endian: bool,
    width: usize,
}

fn section<'a>(bytes: &'a [u8], name: &[u8]) -> Result<Input<'a>, String> {
    let mut at_line_start = true;
    for (index, &byte) in bytes.iter().enumerate() {
        if at_line_start && bytes[index..].starts_with(name) {
            let rest = &bytes[index + name.len()..];
            if let Some(bytes) = rest
                .strip_prefix(b"\n")
                .or_else(|| rest.strip_prefix(b"\r\n"))
            {
                return Ok(Input {
                    bytes,
                    binary: false,
                    little_endian: true,
                    width: 0,
                });
            }
        }
        at_line_start = byte == b'\n';
    }
    Err(format!(
        "Missing Gmsh section {}",
        String::from_utf8_lossy(name)
    ))
}

impl<'a> Input<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], String> {
        let (value, rest) = self
            .bytes
            .split_at_checked(count)
            .ok_or("Truncated Gmsh data")?;
        self.bytes = rest;
        Ok(value)
    }

    fn token(&mut self) -> Result<&'a [u8], String> {
        let start = self
            .bytes
            .iter()
            .position(|byte| !byte.is_ascii_whitespace())
            .ok_or("Truncated Gmsh data")?;
        self.bytes = &self.bytes[start..];
        let end = self
            .bytes
            .iter()
            .position(u8::is_ascii_whitespace)
            .unwrap_or(self.bytes.len());
        self.take(end)
    }

    fn end_line(&mut self) -> Result<(), String> {
        let end = self
            .bytes
            .iter()
            .position(|&byte| byte == b'\n')
            .ok_or("Truncated Gmsh header")?;
        if !self.take(end + 1)?.iter().all(u8::is_ascii_whitespace) {
            return Err("Unexpected data at the end of a Gmsh header".into());
        }
        Ok(())
    }

    fn end(&mut self, end: &[u8]) -> Result<(), String> {
        if self.token()? != end {
            return Err(format!(
                "Expected Gmsh section terminator {}",
                String::from_utf8_lossy(end)
            ));
        }
        Ok(())
    }

    fn ascii<T: std::str::FromStr>(&mut self) -> Result<T, String> {
        std::str::from_utf8(self.token()?)
            .map_err(|_| "Invalid text in Gmsh data")?
            .parse()
            .map_err(|_| "Invalid Gmsh number".into())
    }

    fn ascii_usize(&mut self) -> Result<usize, String> {
        self.ascii()
    }

    fn int(&mut self) -> Result<usize, String> {
        if !self.binary {
            return self.ascii_usize();
        }
        let bytes = self.take(4)?.try_into().unwrap();
        let value = if self.little_endian {
            i32::from_le_bytes(bytes)
        } else {
            i32::from_be_bytes(bytes)
        };
        usize::try_from(value).map_err(|_| "Invalid negative Gmsh integer".into())
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let bytes = self.take(8)?.try_into().unwrap();
        Ok(if self.little_endian {
            u64::from_le_bytes(bytes)
        } else {
            u64::from_be_bytes(bytes)
        })
    }

    fn size(&mut self) -> Result<usize, String> {
        if !self.binary || self.width == 4 {
            return self.int();
        }
        usize::try_from(self.read_u64()?).map_err(|_| "Gmsh index exceeds platform size".into())
    }

    fn number(&mut self) -> Result<f64, String> {
        let value = if self.binary {
            f64::from_bits(self.read_u64()?)
        } else {
            self.ascii()?
        };
        if value.is_finite() {
            Ok(value)
        } else {
            Err("Nonfinite Gmsh coordinate".into())
        }
    }

    fn point(&mut self) -> Result<Vec3, String> {
        Ok(Vec3::new(self.number()?, self.number()?, self.number()?))
    }

    fn index(&mut self, count: usize, wide: bool) -> Result<usize, String> {
        let tag = if wide { self.size()? } else { self.int()? };
        if tag == 0 || tag > count {
            return Err("Invalid Gmsh node tag".into());
        }
        Ok(tag - 1)
    }

    fn skip_tags(&mut self, count: usize) -> Result<(), String> {
        if self.binary {
            let bytes = count.checked_mul(4).ok_or("Invalid Gmsh tag count")?;
            self.take(bytes)?;
        } else {
            for _ in 0..count {
                self.ascii::<i32>()?;
            }
        }
        Ok(())
    }

    fn check_count(&self, count: usize, minimum: usize) -> Result<(), String> {
        if count == 0 || count > self.bytes.len() / minimum || count > i32::MAX as usize / 4 {
            return Err("Invalid Gmsh record count".into());
        }
        Ok(())
    }
}
