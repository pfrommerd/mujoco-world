//! Expand procedural flex components before attachments and keyframes are compiled.

use super::super::mesh::builtin;
use super::super::{
    Bundle, Compiler, Defaults, Element, Pose, Softness, Vec3, bundle_asset_path, gmsh, values,
};
use crate::{Mesh, MeshAttributes};
use std::collections::BTreeMap;

mod box_shape;
pub(in crate::mjcf) use box_shape::BoxShape;
mod interpolation;
mod surface;

struct Geometry {
    dimension: usize,
    points: Vec<Vec3>,
    elements: Vec<usize>,
    texture: Texture,
}

fn gmsh_geometry(
    decoded: gmsh::GmshMesh,
    node: &Element,
    asset: Option<&Element>,
    force_gmsh: bool,
) -> Result<Geometry, String> {
    let mut attributes = MeshAttributes::default();
    if let Some(asset) = asset {
        attributes.read_inline(asset)?;
    }
    if decoded.dimension == 3 {
        let mut mesh = Mesh {
            vertices: decoded.points,
            faces: Vec::new(),
        };
        if let Some(asset) = asset {
            surface::orient_asset(&mut mesh, &mut attributes, asset)?;
        }
        let coordinates = attributes.texcoords;
        return Ok(Geometry {
            dimension: 3,
            elements: decoded.elements,
            texture: Texture {
                coordinates: if coordinates.len() == mesh.vertices.len() {
                    coordinates
                } else {
                    Vec::new()
                },
                corners: Vec::new(),
            },
            points: mesh.vertices,
        });
    }

    let mut mesh = decoded.into_surface();
    if let Some(asset) = asset {
        surface::set_vertex_texcoords(&mesh, &mut attributes);
        surface::orient_asset(&mut mesh, &mut attributes, asset)?;
    } else {
        surface::weld(&mut mesh, &mut attributes);
    }
    let dimension = if force_gmsh {
        2
    } else {
        node.integer("dim", 2)? as usize
    };
    let origin = node
        .attr("origin")
        .map(|_| node.array("origin", [0.; 3]).map(Vec3::from))
        .transpose()?;
    surface::geometry(mesh, attributes, dimension, origin)
}

#[derive(Default)]
struct Texture {
    coordinates: Vec<[f32; 2]>,
    corners: Vec<i32>,
}

impl Texture {
    fn retain_vertices(&mut self, used: &[bool]) {
        if self.corners.is_empty() && !self.coordinates.is_empty() {
            let mut i = 0;
            self.coordinates.retain(|_| {
                let keep = used[i];
                i += 1;
                keep
            });
        }
    }

    fn write(self, flex: &mut Element) {
        if !self.coordinates.is_empty() {
            list(flex, "texcoord", self.coordinates.into_iter().flatten());
        }
        if !self.corners.is_empty() {
            list(flex, "elemtexcoord", self.corners);
        }
    }
}

pub(in crate::mjcf) fn expand(root: &mut Element, assets: &Bundle<'_>) -> Result<(), String> {
    if !contains_component(root) {
        return Ok(());
    }
    let compiler = root.children.iter().find(|node| node.tag == "compiler");
    let attr = |key| compiler.and_then(|node| node.attr(key));
    let angle = match attr("angle").unwrap_or("degree") {
        "degree" => std::f64::consts::PI / 180.,
        "radian" => 1.,
        value => return Err(format!("Unsupported compiler angle {value:?}")),
    };
    let sequence = attr("eulerseq").unwrap_or("xyz").as_bytes();
    let sequence = sequence
        .try_into()
        .ok()
        .filter(|sequence: &[u8; 3]| sequence.iter().all(|axis| b"xyzXYZ".contains(axis)))
        .ok_or("MJCF eulerseq requires three axes from xyzXYZ")?;
    let mesh_dir = attr("meshdir")
        .or_else(|| attr("assetdir"))
        .unwrap_or("")
        .to_owned();
    let strip_path = compiler.map_or(Ok(false), |node| node.boolean("strippath", false))?;
    let Some(world_index) = root
        .children
        .iter()
        .position(|section| section.tag == "worldbody")
    else {
        return Ok(());
    };
    let mut defaults = BTreeMap::from([(String::new(), Defaults::default())]);
    if let Some(section) = root
        .children
        .iter()
        .find(|section| section.tag == "default")
    {
        Compiler::default_class(&mut defaults, section, &Defaults::default())?;
    }
    let mut world = std::mem::take(&mut root.children[world_index]);
    let mut generated = Generated {
        assets,
        model_dir: &root.directory,
        mesh_dir,
        strip_path,
        defaults,
        mesh_assets: root
            .children
            .iter()
            .find(|section| section.tag == "asset")
            .map_or(&[], |section| &section.children),
        flexes: Vec::new(),
        equalities: Vec::new(),
        world_bodies: Vec::new(),
    };
    generated.bodies(
        &mut world,
        "world",
        Some(EnclosingFrame::default()),
        angle,
        sequence,
    )?;
    let Generated {
        flexes, equalities, ..
    } = generated;
    root.children[world_index] = world;
    for (tag, children) in [("deformable", flexes), ("equality", equalities)] {
        if let Some(section) = root.children.iter_mut().find(|section| section.tag == tag) {
            section.children.extend(children);
        } else if !children.is_empty() {
            let mut section = element(tag);
            section.children = children;
            root.children.push(section);
        }
    }
    Ok(())
}

fn contains_component(node: &Element) -> bool {
    node.tag == "flexcomp" || node.children.iter().any(contains_component)
}

#[derive(Clone, Copy, Default)]
struct EnclosingFrame {
    pose: Pose,
    depth: usize,
}

struct Generated<'a> {
    assets: &'a Bundle<'a>,
    model_dir: &'a str,
    mesh_dir: String,
    strip_path: bool,
    defaults: BTreeMap<String, Defaults>,
    mesh_assets: &'a [Element],
    flexes: Vec<Element>,
    equalities: Vec<Element>,
    world_bodies: Vec<Element>,
}

impl Generated<'_> {
    fn load_file(&self, context: &Element, file: &str) -> Result<String, String> {
        bundle_asset_path(
            self.assets,
            self.model_dir,
            &context.directory,
            &self.mesh_dir,
            self.strip_path,
            file,
        )
    }

    fn load_flex_surface(&self, node: &Element, force_gmsh: bool) -> Result<Geometry, String> {
        let asset = node
            .attr("mesh")
            .filter(|name| !name.is_empty())
            .map(|name| {
                self.mesh_assets
                    .iter()
                    .find(|asset| {
                        asset.tag == "mesh"
                            && super::super::mesh::mesh_name(asset).ok() == Some(name)
                    })
                    .ok_or_else(|| format!("Unknown flex mesh asset {name:?}"))
            })
            .transpose()?;
        let asset = asset
            .map(|asset| {
                if asset.source_compiler.is_some() {
                    Ok(asset.clone())
                } else {
                    Compiler::apply_defaults(&self.defaults, asset, "", "mesh")
                }
            })
            .transpose()?;
        let asset = asset.as_ref();
        let mesh_node = asset.unwrap_or(node);
        let (mut mesh, mut attributes) =
            if let Some(file) = mesh_node.attr("file").filter(|file| !file.is_empty()) {
                let path = self.load_file(mesh_node, file)?;
                if gmsh::matches_file(file, mesh_node.attr("content_type").unwrap_or(""))
                    || (force_gmsh && asset.is_none())
                {
                    let decoded = gmsh::read(&self.assets.bytes(&path))
                        .map_err(|error| format!("{path}: {error}"))?;
                    return gmsh_geometry(decoded, node, asset, force_gmsh);
                }
                if asset.is_none() && file.to_ascii_lowercase().ends_with(".msh") {
                    return Err("Use type=\"gmsh\" for a Gmsh flex file".into());
                }
                Mesh::from_file(&self.assets.bytes(&path), file, mesh_node)
                    .map_err(|error| format!("{path}: {error}"))?
            } else if let Some(asset) = asset {
                if let Some(kind) = asset.attr("builtin") {
                    let params = values(asset.required("params")?)?;
                    if matches!(kind, "grid" | "box" | "cylinder" | "ellipsoid") {
                        let lattice = builtin::lattice(kind, &params)?;
                        if lattice.dimension == 3 {
                            let mut mesh = Mesh {
                                vertices: lattice.points,
                                faces: Vec::new(),
                            };
                            let mut attributes = MeshAttributes::default();
                            attributes.read_inline(asset)?;
                            surface::orient_asset(&mut mesh, &mut attributes, asset)?;
                            return Ok(Geometry {
                                dimension: 3,
                                points: mesh.vertices,
                                elements: lattice.cells,
                                texture: Texture {
                                    coordinates: attributes.texcoords,
                                    corners: Vec::new(),
                                },
                            });
                        }
                        (lattice.into_mesh(), MeshAttributes::default())
                    } else {
                        let (mesh, attributes, _) = builtin::create(kind, &params)?;
                        (mesh, attributes)
                    }
                } else {
                    (Mesh::from_inline(mesh_node)?, MeshAttributes::default())
                }
            } else {
                return Err("Mesh flex component requires a file or a mesh asset".into());
            };
        if let Some(asset) = asset {
            attributes.read_inline(asset)?;
            mesh.ensure_faces(&asset.name())?;
            surface::set_vertex_texcoords(&mesh, &mut attributes);
            surface::orient_asset(&mut mesh, &mut attributes, asset)?;
        } else {
            // Native welds vertices when a flex reads a file directly. An
            // asset has its own vertex indices, including coincident vertices.
            surface::weld(&mut mesh, &mut attributes);
        }
        if mesh.faces.is_empty() {
            return Err("Mesh flex component requires triangular faces".into());
        }
        let origin = node
            .attr("origin")
            .map(|_| node.array("origin", [0.; 3]).map(Vec3::from))
            .transpose()?;
        surface::geometry(mesh, attributes, node.integer("dim", 2)? as usize, origin)
    }

    fn bodies(
        &mut self,
        node: &mut Element,
        parent: &str,
        enclosing: Option<EnclosingFrame>,
        angle: f64,
        sequence: [u8; 3],
    ) -> Result<(), String> {
        for mut child in std::mem::take(&mut node.children) {
            match child.tag.as_str() {
                "flexcomp" => {
                    let enclosing =
                        enclosing.ok_or("A flex component's parent body must have a name")?;
                    let pose = enclosing.pose * child.pose(angle, sequence)?;
                    // Native adds the particles to the owning body and only uses
                    // the authored frame poses to place the generated flex.
                    let start = node.children.len();
                    self.component(&child, parent, pose, &mut node.children)?;
                    for body in &mut node.children[start..] {
                        body.flex_frame_depth = enclosing.depth;
                    }
                    if node.tag == "worldbody" {
                        node.children.append(&mut self.world_bodies);
                    }
                    continue;
                }
                "body" if contains_component(&child) => {
                    let name = child.name();
                    self.bodies(
                        &mut child,
                        &name,
                        Some(EnclosingFrame::default()),
                        angle,
                        sequence,
                    )?;
                }
                "frame" if contains_component(&child) => {
                    let pose = child.pose(angle, sequence)?;
                    let frame = enclosing.map(|outer| EnclosingFrame {
                        pose: outer.pose * pose,
                        depth: outer.depth + 1,
                    });
                    self.bodies(&mut child, parent, frame, angle, sequence)?;
                }
                "replicate" if contains_component(&child) => {
                    self.bodies(&mut child, parent, None, angle, sequence)?;
                }
                _ => {}
            }
            node.children.push(child);
            if node.tag == "worldbody" {
                node.children.append(&mut self.world_bodies);
            }
        }
        Ok(())
    }

    fn component(
        &mut self,
        node: &Element,
        parent: &str,
        pose: Pose,
        bodies: &mut Vec<Element>,
    ) -> Result<(), String> {
        node.check("name type count spacing scale mass inertiabox material rgba flatskin dim radius group pos quat euler axisangle xyaxes zaxis rigid point element dof cellcount file mesh origin texcoord")?;
        let name = node.required("name")?;
        if name.is_empty() || parent.is_empty() {
            return Err("Flex component and parent body must have names".into());
        }
        let has_mesh = node.attr("mesh").is_some_and(|mesh| !mesh.is_empty());
        if has_mesh && node.attr("file").is_some_and(|file| !file.is_empty()) {
            return Err("Flex component cannot specify both a file and a mesh asset".into());
        }
        let kind = node
            .attr("type")
            .unwrap_or(if has_mesh { "mesh" } else { "grid" });
        if has_mesh && !matches!(kind, "mesh" | "gmsh") {
            return Err("A flex mesh asset requires type=\"mesh\" or type=\"gmsh\"".into());
        }
        let indexed = matches!(kind, "direct" | "gmsh" | "mesh");
        let box_shape = box_shape::BoxShape::parse(kind);
        let dof = node.attr("dof").unwrap_or("full");
        if !matches!(dof, "full" | "radial" | "2d" | "trilinear" | "quadratic") {
            return Err(format!("Unsupported flex component dof {dof:?}"));
        }
        let file_mesh = if matches!(kind, "gmsh" | "mesh") {
            Some(self.load_flex_surface(node, kind == "gmsh")?)
        } else {
            None
        };
        let dimension = if let Some(mesh) = &file_mesh {
            if node.integer("dim", mesh.dimension as u32)? as usize != mesh.dimension {
                return Err("Flex component dimension does not match its mesh".into());
            }
            mesh.dimension
        } else if matches!(kind, "square" | "disc") {
            2
        } else {
            node.integer("dim", 2)? as usize
        };
        if !matches!(dimension, 1..=3) {
            return Err("Flex component dimension must be between 1 and 3".into());
        }
        let mut count = [10; 3];
        let sizes = indices(node, "count")?;
        if sizes.len() > 3 {
            return Err("Flex component count needs at most three values".into());
        }
        count[..sizes.len()].copy_from_slice(&sizes);
        if count.contains(&0) || (dof == "radial" && dimension == 3 && count.contains(&1)) {
            return Err("Flex component count is too small".into());
        }

        let spacing = node.partial_array("spacing", [0.02; 3])?;
        let scale = Vec3::from(node.partial_array("scale", [1.; 3])?);
        let mass = node.number("mass", 1.)?;
        let box_size = node.number("inertiabox", 0.005)?;
        let radius = node.number("radius", 0.005)?;
        if scale.min() < 1e-15 || mass < 1e-15 || box_size < 1e-15 {
            return Err("Invalid flex component scale, mass, or inertia box".into());
        }

        let mut flex = element("flex");
        for key in ["name", "material", "rgba", "radius", "group"] {
            if let Some(value) = node.attr(key) {
                flex.attrs.insert(key.into(), value.into());
            }
        }
        set(&mut flex, "dim", dimension);
        let flat = node.boolean(
            "flatskin",
            matches!(kind, "box" | "cylinder") || kind == "grid" && dimension == 3,
        )?;
        set(&mut flex, "flatskin", flat);
        let mut edge = None;
        let mut contact = None;
        let mut elasticity = None;
        for child in &node.children {
            match child.tag.as_str() {
                "pin" => child.leaf("id range grid gridrange")?,
                "edge" if edge.is_none() => {
                    child.leaf("equality solref solimp stiffness damping")?;
                    edge = Some(child);
                    let mut lowered = child.clone();
                    lowered
                        .attrs
                        .retain(|key, _| matches!(key.as_str(), "stiffness" | "damping"));
                    flex.children.push(lowered);
                }
                "contact" if contact.is_none() => {
                    contact = Some(child);
                    flex.children.push(child.clone());
                }
                "elasticity" if elasticity.is_none() => {
                    elasticity = Some(child);
                    flex.children.push(child.clone());
                }
                tag => return Err(format!("Unsupported flex component child <{tag}>")),
            }
        }
        let authored_texcoords = super::texcoord_pairs(node.attr("texcoord").unwrap_or_default())?;
        let (points, mut cells, mut texture) = if let Some(mesh) = file_mesh {
            let mut texture = mesh.texture;
            if texture.coordinates.is_empty() {
                texture.coordinates = authored_texcoords;
            }
            (
                mesh.points
                    .into_iter()
                    .map(|point| scale.component_mul(&point))
                    .collect(),
                mesh.elements,
                texture,
            )
        } else if kind == "direct" {
            let coordinates = values(node.required("point")?)?;
            if !coordinates.len().is_multiple_of(3) {
                return Err("Flex component points require three coordinates each".into());
            }
            let points: Vec<_> = coordinates
                .chunks_exact(3)
                .map(|point| scale.component_mul(&Vec3::from_column_slice(point)))
                .collect();
            let mut cells = indices(node, "element")?;
            if dimension == 1 && cells.is_empty() {
                cells.extend((1..points.len()).flat_map(|i| [i - 1, i]));
            }
            (
                points,
                cells,
                Texture {
                    coordinates: authored_texcoords,
                    ..Texture::default()
                },
            )
        } else {
            let margin = contact.map_or(Ok(0.), |contact| contact.number("margin", 0.))?;
            if spacing
                .iter()
                .any(|&distance| distance < 2. * radius + margin)
            {
                return Err("Flex component spacing is smaller than its geometry".into());
            }
            let generate_uv = authored_texcoords.is_empty()
                && node.attr("material").is_some_and(|name| !name.is_empty());
            let (points, cells, coordinates) = if let Some(shape) = box_shape {
                let (points, cells, generated) =
                    shape.geometry(dimension, count, spacing, generate_uv)?;
                (
                    points,
                    cells,
                    if generate_uv {
                        generated
                    } else {
                        authored_texcoords
                    },
                )
            } else {
                let (points, cells) = grid(kind, dimension, count, spacing)?;
                let coordinates = if generate_uv && dimension > 1 {
                    let depth = if dimension == 3 { count[2] } else { 1 };
                    (0..points.len())
                        .map(|index| {
                            let x = index / (count[1] * depth);
                            let y = (index / depth) % count[1];
                            [
                                x as f32 / (count[0] - 1).max(1) as f32,
                                y as f32 / (count[1] - 1).max(1) as f32,
                            ]
                        })
                        .collect()
                } else {
                    authored_texcoords
                };
                (points, cells, coordinates)
            };
            (
                points,
                cells,
                Texture {
                    coordinates,
                    ..Texture::default()
                },
            )
        };
        if cells.is_empty()
            || !cells.len().is_multiple_of(dimension + 1)
            || cells.iter().any(|&index| index >= points.len())
        {
            return Err("Invalid flex component elements".into());
        }
        if texture.corners.is_empty()
            && !texture.coordinates.is_empty()
            && texture.coordinates.len() != points.len()
        {
            return Err("Flex component requires one texture coordinate pair per vertex".into());
        }
        if matches!(dof, "trilinear" | "quadratic") {
            if dimension < 2 {
                return Err("Interpolated flex source requires a surface or a volume".into());
            }
            let rigid = interpolation::lower(
                node,
                &mut flex,
                parent,
                pose,
                &points,
                &mut cells,
                &mut texture,
                indexed,
                indexed || matches!(kind, "cylinder" | "ellipsoid"),
                mass,
                box_size,
                bodies,
            )?;
            list(&mut flex, "element", cells);
            texture.write(&mut flex);
            self.flexes.push(flex);
            return self.edge_equality(name, edge, rigid);
        }
        let mut pins = vec![node.boolean("rigid", false)?; points.len()];
        if !pins[0] {
            for pin in node.children.iter().filter(|child| child.tag == "pin") {
                pin_vertices(pin, &mut pins, kind == "grid", dimension, count)?;
            }
            if dof == "radial" {
                pins[0] = true;
            }
        }

        let mut used = vec![!indexed; points.len()];
        for &index in &cells {
            used[index] = true;
        }
        texture.retain_vertices(&used);
        let mut remap = vec![0; points.len()];
        let mut vertices = Vec::new();
        for (index, point) in points
            .into_iter()
            .enumerate()
            .filter(|(index, _)| used[*index])
        {
            remap[index] = vertices.len();
            vertices.push((pose.transform_point(&point.into()).coords, pins[index]));
        }
        for index in &mut cells {
            *index = remap[*index];
        }

        let rigid = vertices.iter().all(|&(_, pinned)| pinned);
        let body_mass = mass / vertices.len() as f64;
        let inertia = body_mass * (2. * box_size * box_size) / 3.;
        if let Some(rod) = elasticity
            && !rigid
            && dimension == 1
            && rod.number("young", 0.)? > 0.
        {
            if dof != "full" && rod.attr("section") == Some("box") {
                return Err(
                    "A rectangular rod flex component requires full degrees of freedom".into(),
                );
            }
            if dof == "full" {
                let mut adjacent = vec![Vec::new(); vertices.len()];
                for edge in cells.chunks_exact(2) {
                    adjacent[edge[0]].push(edge[1]);
                    adjacent[edge[1]].push(edge[0]);
                }
                if let Some(chain) =
                    super::elasticity::open_chain(&adjacent, cells.len() / 2, cells[0])
                {
                    let edges = chain.len() - 1;
                    let root_clamped = vertices[chain[0]].1 && vertices[chain[1]].1;
                    let tail_clamped =
                        edges >= 3 && vertices[chain[edges - 1]].1 && vertices[chain[edges]].1;
                    let polar = if rod.attr("section") == Some("box") {
                        let size = rod.array("sectionsize", [0.; 2])?;
                        (size[0].powi(2) + size[1].powi(2)) / 3.
                    } else {
                        radius.powi(2) / 2.
                    };
                    let twist_inertia = mass * polar / edges as f64;
                    let twist_inertia = if twist_inertia > 1e-15 {
                        twist_inertia
                    } else {
                        body_mass
                    };
                    for id in usize::from(root_clamped)..edges - usize::from(tail_clamped) {
                        let name = if id + 1 < edges {
                            format!("{name}_twist_{id}")
                        } else {
                            format!("{name}_twist")
                        };
                        let mut body = particle(&name, 1e-9, twist_inertia.max(1e-9));
                        let mut joint = element("joint");
                        set(&mut joint, "name", &name);
                        set(&mut joint, "type", "hinge");
                        list(&mut joint, "axis", [1, 0, 0]);
                        body.children.push(joint);
                        self.world_bodies.push(body);
                    }
                }
            }
        }
        let mut names = Vec::new();
        let mut offsets = Vec::new();
        for (index, (point, pinned)) in vertices.into_iter().enumerate() {
            if pinned {
                names.push(parent.to_owned());
                offsets.extend_from_slice(point.as_slice());
                continue;
            }
            let body_name = format!("{name}_{index}");
            let mut body = particle(&body_name, body_mass, inertia);
            list(&mut body, "pos", point.iter());
            let radial = if dof == "radial" {
                Some(super::super::unit(point)?.into_inner())
            } else {
                None
            };
            let axes: &[Vec3] = match dof {
                "2d" => &[Vec3::x(), Vec3::y()],
                "radial" => radial.as_slice(),
                _ => &[Vec3::x(), Vec3::y(), Vec3::z()],
            };
            for axis in axes {
                let mut joint = element("joint");
                set(&mut joint, "type", "slide");
                list(&mut joint, "axis", axis.iter());
                body.children.push(joint);
            }
            bodies.push(body);
            names.push(body_name);
            offsets.extend([0.; 3]);
        }
        set(&mut flex, "body", names.join(" "));
        list(&mut flex, "vertex", offsets);
        list(&mut flex, "element", cells);
        texture.write(&mut flex);
        self.flexes.push(flex);
        self.edge_equality(name, edge, rigid)
    }

    fn edge_equality(
        &mut self,
        name: &str,
        edge: Option<&Element>,
        rigid: bool,
    ) -> Result<(), String> {
        if let Some(edge) = edge {
            match edge.attr("equality") {
                None | Some("false") => {}
                Some("true" | "strain") if !rigid => {
                    let tag = if edge.attr("equality") == Some("strain") {
                        "flexstrain"
                    } else {
                        "flex"
                    };
                    let mut equality = element(tag);
                    set(&mut equality, "flex", name);
                    set(&mut equality, "active", true);
                    let softness = Softness::read(edge, false)?;
                    list(&mut equality, "solref", softness.reference);
                    list(&mut equality, "solimp", softness.impedance);
                    self.equalities.push(equality);
                }
                Some("true" | "strain") if rigid => {}
                Some(mode) => return Err(format!("Unsupported flex component equality {mode:?}")),
            }
        }
        Ok(())
    }
}

fn particle(name: &str, mass: f64, inertia: f64) -> Element {
    let mut body = element("body");
    set(&mut body, "name", name);
    set(&mut body, "childclass", "");
    let mut inertial = element("inertial");
    set(&mut inertial, "mass", mass);
    list(&mut inertial, "diaginertia", [inertia; 3]);
    body.children.push(inertial);
    body
}

fn pin_vertices(
    node: &Element,
    pins: &mut [bool],
    grid: bool,
    dimension: usize,
    count: [usize; 3],
) -> Result<(), String> {
    let ids = indices(node, "id")?;
    let ranges = indices(node, "range")?;
    if ids.iter().chain(&ranges).any(|&i| i >= pins.len()) || !ranges.len().is_multiple_of(2) {
        return Err("Invalid flex component pin indices".into());
    }
    for i in ids {
        pins[i] = true;
    }
    for pair in ranges.chunks_exact(2) {
        for i in pair[0]..=pair[1] {
            pins[i] = true;
        }
    }
    for (key, corners) in [("grid", 1), ("gridrange", 2)] {
        let coordinates = indices(node, key)?;
        if coordinates.is_empty() {
            continue;
        }
        let width = corners * dimension;
        if !grid || dimension == 1 || !coordinates.len().is_multiple_of(width) {
            return Err(format!("Invalid flex component pin {key}"));
        }
        for region in coordinates.chunks_exact(width) {
            if region
                .iter()
                .enumerate()
                .any(|(i, &x)| x >= count[i % dimension])
            {
                return Err(format!("Flex component pin {key} is out of bounds"));
            }
            let corner = |i| {
                [
                    region[i],
                    region[i + 1],
                    if dimension == 3 { region[i + 2] } else { 0 },
                ]
            };
            let [i, j, k] = corner(0);
            let [x, y, z] = corner(width - dimension);
            for a in i..=x {
                for b in j..=y {
                    for c in k..=z {
                        pins[(a * count[1] + b) * if dimension == 3 { count[2] } else { 1 } + c] =
                            true;
                    }
                }
            }
        }
    }
    Ok(())
}

pub(in crate::mjcf) fn grid(
    kind: &str,
    dimension: usize,
    count: [usize; 3],
    spacing: [f64; 3],
) -> Result<(Vec<Vec3>, Vec<usize>), String> {
    if kind == "circle" && dimension == 1 {
        let vertices = count[0] - 1;
        if vertices < 3 || vertices > (i32::MAX as usize) / 2 {
            return Err("Invalid flex circle vertex count".into());
        }
        let turn = std::f64::consts::TAU / vertices as f64;
        let radius = spacing[0] / (2. * (0.5 * turn).sin());
        let mut points = Vec::new();
        let mut segments = Vec::new();
        points
            .try_reserve_exact(vertices)
            .map_err(|error| error.to_string())?;
        segments
            .try_reserve_exact(2 * vertices)
            .map_err(|error| error.to_string())?;
        for i in 0..vertices {
            let (sin, cos) = (i as f64 * turn).sin_cos();
            points.push(Vec3::new(radius * cos, radius * sin, 0.));
            segments.extend([i, (i + 1) % vertices]);
        }
        return Ok((points, segments));
    }
    if !matches!(kind, "grid" | "square" | "disc" | "circle") {
        return Err(format!("Unsupported flex component type {kind:?}"));
    }
    if dimension == 2 && count[2] != 1 {
        return Err("A two-dimensional flex grid needs one point along z".into());
    }
    let shape = std::array::from_fn::<_, 3, _>(|i| if i < dimension { count[i] } else { 1 });
    let vertices = shape
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&n| n <= i32::MAX as usize / 24)
        .ok_or("Flex grid is too large")?;
    let [nx, ny, nz] = shape;
    let disc = kind == "disc";
    let extent = Vec3::new(
        0.5 * spacing[0] * (nx - 1) as f64,
        0.5 * spacing[1] * (ny - 1) as f64,
        0.,
    );
    let mut points = Vec::new();
    let mut cells = Vec::new();
    points
        .try_reserve_exact(vertices)
        .map_err(|error| error.to_string())?;
    let index = |i, j, k| (i * count[1] + j) * count[2] + k;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let location = [i, j, k];
                let point = Vec3::from_fn(|axis, _| {
                    spacing[axis] * (location[axis] as f64 - 0.5 * (shape[axis] - 1) as f64)
                });
                let projected = if disc && point.norm_squared() > 0. {
                    point.normalize().component_mul(&extent) * point.amax()
                } else {
                    point
                };
                points.push(projected);
                if i + 1 == nx {
                    continue;
                }
                if dimension == 1 {
                    cells.extend([i, i + 1]);
                } else if j + 1 < ny && dimension == 2 {
                    let [a, b, c, d] = [
                        index(i, j, 0),
                        index(i + 1, j, 0),
                        index(i + 1, j + 1, 0),
                        index(i, j + 1, 0),
                    ];
                    if disc && ((point.x < -1e-15) != (point.y < -1e-15)) {
                        cells.extend([a, b, d, b, c, d]);
                    } else {
                        cells.extend([a, b, c, a, c, d]);
                    }
                } else if j + 1 < ny && k + 1 < nz {
                    let [a, b, c, d] = [
                        index(i, j, k),
                        index(i + 1, j, k),
                        index(i + 1, j + 1, k),
                        index(i, j + 1, k),
                    ];
                    let [e, f, g, h] = [a + 1, b + 1, c + 1, d + 1];
                    cells.extend([
                        a, d, b, h, a, b, e, h, b, d, c, h, b, c, g, h, b, f, e, h, b, g, f, h,
                    ]);
                }
            }
        }
    }
    Ok((points, cells))
}

fn indices(node: &Element, key: &str) -> Result<Vec<usize>, String> {
    node.attr(key)
        .unwrap_or_default()
        .split_whitespace()
        .map(|word| {
            word.parse()
                .map_err(|_| format!("Invalid <{}> {key} index {word:?}", node.tag))
        })
        .collect()
}

fn element(tag: &str) -> Element {
    Element {
        tag: tag.into(),
        ..Element::default()
    }
}

fn set(node: &mut Element, key: &str, value: impl ToString) {
    node.attrs.insert(key.into(), value.to_string());
}

fn list(node: &mut Element, key: &str, values: impl IntoIterator<Item = impl ToString>) {
    let values: Vec<_> = values.into_iter().map(|value| value.to_string()).collect();
    set(node, key, values.join(" "));
}
