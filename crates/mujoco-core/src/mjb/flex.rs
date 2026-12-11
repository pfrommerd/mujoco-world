//! Compiled flex topology and elasticity.

use nalgebra::{Matrix3, Vector2};

use super::{Image, checked_range, invalid, unsupported};
use crate::{
    Flex, Material,
    mjcf::{ContactMaterial, FlexContact, Softness, Vec3, valid_dimension},
    scene::{appearance, flex_triangle_texcoords},
};
mod grid;
pub(crate) use grid::{CutCells, FlexGrid, GridElement};

#[derive(Clone, Debug)]
pub(crate) struct EdgeFlex {
    pub compiled_rigid: Option<bool>,
    pub info: Flex,
    pub interpolation: bool,
    pub collision_bvh: Vec<FlexBvhNode>,
    pub vertices: Vec<(usize, Vec3)>,
    pub active_edges: Vec<FlexEdge>,
    pub stiffness: f64,
    pub damping: f64,
    pub elasticity: FlexElasticity,
    pub source: Option<FlexTopology>,
    pub contact: FlexContact,
    pub elements: Vec<usize>,
    pub layers: Vec<i32>,
    pub grid: Option<FlexGrid>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum FlexBvhNode {
    Element(usize),
    Branch([usize; 2]),
}

struct FlexElementBounds {
    element: usize,
    min: Vec3,
    max: Vec3,
}

impl FlexBvhNode {
    pub(crate) fn build(
        dimension: usize,
        elements: &[usize],
        layers: &[i32],
        positions: &[Vec3],
        active_layers: i32,
        radius: f64,
    ) -> Vec<Self> {
        let pad = Vec3::repeat(radius);
        let mut bounds: Vec<_> = elements
            .chunks_exact(dimension + 1)
            .enumerate()
            .filter(|(id, _)| dimension != 3 || layers[*id] < active_layers)
            .map(|(element, indices)| {
                let first = positions[indices[0]];
                let (min, max) = indices[1..].iter().fold((first, first), |(min, max), &id| {
                    (min.inf(&positions[id]), max.sup(&positions[id]))
                });
                FlexElementBounds { element, min: min - pad, max: max + pad }
            })
            .collect();
        let mut nodes = Vec::new();
        if !bounds.is_empty() {
            Self::append(&mut nodes, &mut bounds);
        }
        nodes
    }

    fn append(nodes: &mut Vec<Self>, bounds: &mut [FlexElementBounds]) {
        if bounds.len() == 1 {
            nodes.push(Self::Element(bounds[0].element));
            return;
        }
        let (min, max) = bounds[1..].iter().fold((bounds[0].min, bounds[0].max), |(lo, hi), item| {
            (lo.inf(&item.min), hi.sup(&item.max))
        });
        let span = max - min;
        let mut axis = 0;
        for i in 1..3 {
            if span[i] >= span[axis] + 1e-14 {
                axis = i;
            }
        }
        let split = bounds.len() / 2;
        bounds.select_nth_unstable_by(split, |a, b| {
            (a.min[axis] + a.max[axis])
                .total_cmp(&(b.min[axis] + b.max[axis]))
                .then(a.element.cmp(&b.element))
        });
        let left = nodes.len() + 1;
        nodes.push(Self::Branch([left, left + 2 * split - 1]));
        let (first, second) = bounds.split_at_mut(split);
        Self::append(nodes, first);
        Self::append(nodes, second);
    }
}

fn read_collision_bvh(
    image: &Image<'_>,
    id: usize,
    elements: usize,
) -> Result<Option<Vec<FlexBvhNode>>, String> {
    let Some(root) = image.optional_index("flex_bvhadr", id, image.count("nbvh"))? else {
        return Ok(None);
    };
    let range = checked_range(root as i32, image.int("flex_bvhnum", id)?, image.count("nbvh"), "flex BVH")?;
    let count = range.len();
    if count == 0 || root < image.count("nbvhstatic") {
        return Err(invalid("flex BVH"));
    }
    let mut has_parent = vec![false; count];
    range.enumerate()
        .map(|(local, index)| {
            if let Some(element) = image.optional_index("bvh_nodeid", index, elements)? {
                return Ok(FlexBvhNode::Element(element));
            }
            let children = [
                image.index("bvh_child", 2 * index, count)?,
                image.index("bvh_child", 2 * index + 1, count)?,
            ];
            if children.into_iter().any(|child| {
                child <= local || std::mem::replace(&mut has_parent[child], true)
            }) {
                return Err(invalid("flex BVH child order"));
            }
            Ok(FlexBvhNode::Branch(children))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

impl EdgeFlex {
    pub(crate) fn rod_box_size(&self) -> Option<[f64; 2]> {
        let RodBendKind::Single {
            stiffness,
            anisotropy,
            signed_half_size,
            ..
        } = self.elasticity.rod.first()?.kind
        else {
            return None;
        };
        if stiffness <= 0. || signed_half_size == 0. {
            return None;
        }
        let minor = signed_half_size.abs();
        Some([minor * (1. + anisotropy / stiffness).max(1.).sqrt(), minor])
    }

    pub(crate) fn plastic_stretch_size(&self) -> usize {
        if let Some(grid) = &self.grid {
            return if self.elasticity.yield_strain[0] > 0. {
                grid.plastic_size()
            } else {
                0
            };
        }
        self.elasticity
            .stretch
            .as_ref()
            .filter(|_| self.elasticity.yield_strain[0] > 0.)
            .map_or(0, |stretch| {
                stretch.elements.len() * 3 * (self.info.dimension as usize - 1)
            })
    }

    pub(crate) fn plastic_bending_size(&self) -> usize {
        if self.elasticity.yield_strain[1] > 0. && self.elasticity.shell_thickness > 0. {
            self.elasticity.bending.len()
        } else {
            0
        }
    }

    pub(crate) fn plastic_mode(&self) -> i32 {
        i32::from(self.plastic_bending_size() > 0)
            | (i32::from(self.plastic_stretch_size() > 0) << 1)
    }

    pub(crate) fn plastic_size(&self) -> usize {
        self.plastic_stretch_size()
            + self.plastic_bending_size()
            + self
                .elasticity
                .rod_chain
                .as_ref()
                .map_or(0, RodChain::state_size)
    }

    pub(crate) fn is_rigid(&self) -> bool {
        if let Some(rigid) = self.compiled_rigid {
            return rigid;
        }
        if let Some(grid) = &self.grid {
            return grid.rigid;
        }
        self.vertices
            .iter()
            .all(|vertex| vertex.0 == self.vertices[0].0)
    }

    pub(crate) fn has_elasticity(&self) -> bool {
        if self.is_rigid() {
            return false;
        }
        self.elasticity.stretch.is_some()
            || !self.elasticity.rod.is_empty()
            || self
                .elasticity
                .bending
                .iter()
                .any(|hinge| hinge.coefficients.iter().any(|&value| value != 0.))
            || self.grid.as_ref().is_some_and(|grid| {
                grid.has_stretch() || grid.bending.iter().any(|hinge| hinge.stiffness != 0.)
            })
    }

    pub(crate) fn uses_passive_contact(&self) -> bool {
        self.contact.passive && self.info.dimension >= 2 && !self.is_rigid()
    }

    pub(crate) fn has_metric_terms(&self) -> bool {
        self.has_elasticity() || self.uses_passive_contact()
    }

    pub(crate) fn attachment_bodies(&self) -> impl Iterator<Item = usize> + '_ {
        self.grid
            .as_ref()
            .map_or(&self.vertices, |grid| &grid.nodes)
            .iter()
            .map(|&(body, _)| body)
    }

    pub(crate) fn twist_joints(&self) -> impl Iterator<Item = usize> + '_ {
        self.elasticity
            .rod_chain
            .iter()
            .flat_map(|chain| chain.joints.iter().flatten().copied())
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FlexElasticity {
    pub stretch: Option<FlexStretch>,
    pub bending: Vec<ShellBend>,
    pub rod: Vec<RodBend>,
    pub rod_chain: Option<RodChain>,
    pub damping: f64,
    pub yield_strain: [f64; 2],
    pub shell_thickness: f64,
    pub plastic_address: Option<usize>,
}

impl FlexElasticity {
    pub fn is_active(&self) -> bool {
        self.stretch.is_some() || !self.bending.is_empty() || !self.rod.is_empty()
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RodBend {
    pub vertices: [usize; 3],
    pub kind: RodBendKind,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RodBendKind {
    Single {
        stiffness: f64,
        anisotropy: f64,
        curvature: f64,
        torsion: f64,
        next_joint: Option<usize>,
        signed_half_size: f64,
    },
    Pair {
        last: usize,
        stiffness: [f64; 2],
        curvature: [f64; 2],
        torsion: [f64; 2],
    },
}

impl RodBend {
    pub(super) fn record(&self) -> [f64; 10] {
        let [a, b, c] = self.vertices.map(|vertex| vertex as f64);
        match self.kind {
            RodBendKind::Single {
                stiffness,
                anisotropy,
                curvature,
                torsion,
                next_joint,
                signed_half_size,
            } => [
                a,
                b,
                c,
                -1.,
                stiffness,
                anisotropy,
                curvature,
                next_joint.map_or(-1., |id| id as f64),
                torsion,
                signed_half_size,
            ],
            RodBendKind::Pair {
                last,
                stiffness: [k0, k1],
                curvature: [r0, r1],
                torsion: [tc, ts],
            } => [a, b, c, last as f64, k0, k1, r0, r1, tc, ts],
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RodChain {
    pub vertices: Vec<usize>,
    pub joints: Vec<Option<usize>>,
    pub clamped: [bool; 2],
    pub quarter_turn: bool,
    pub reference: Option<RodReference>,
    pub elements: Vec<Option<(usize, f64)>>,
    pub vertex_elements: Vec<Option<usize>>,
}

#[derive(Clone, Debug)]
pub(crate) struct RodReference {
    pub bodies: [usize; 2],
    pub world_root: [Vec3; 2],
    pub local_ends: [[Vec3; 2]; 2],
    pub curvature: Vec<Vector2<f64>>,
}

impl RodChain {
    pub(crate) fn from_hinges(
        hinges: &[RodBend],
        attachments: &[(usize, Vec3)],
        elements: &[usize],
        joint_count: usize,
    ) -> Result<Option<Self>, String> {
        if !hinges.iter().any(|hinge| match hinge.kind {
            RodBendKind::Single {
                next_joint,
                signed_half_size,
                ..
            } => next_joint.is_some() || signed_half_size != 0.,
            RodBendKind::Pair { .. } => false,
        }) {
            return Ok(None);
        }
        let first = hinges[0].vertices;
        let last = hinges.last().unwrap().vertices;
        let mut vertices = vec![first[0], first[1]];
        let mut joints = vec![None];
        let clamped = [
            attachments[first[0]].0 == attachments[first[1]].0,
            hinges.len() > 1 && attachments[last[1]].0 == attachments[last[2]].0,
        ];
        for hinge in hinges {
            let RodBendKind::Single { next_joint, .. } = hinge.kind else {
                return Err(invalid("rod chain"));
            };
            if vertices[vertices.len() - 2..] != hinge.vertices[..2]
                || next_joint.is_some_and(|id| id >= joint_count)
            {
                return Err(invalid("rod chain"));
            }
            vertices.push(hinge.vertices[2]);
            joints.push(next_joint);
        }
        if !clamped[0] {
            joints[0] = joints[1].and_then(|id| id.checked_sub(1));
        }
        if vertices
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != vertices.len()
        {
            return Err(invalid("rod chain vertices"));
        }
        let quarter_turn = matches!(hinges[0].kind,
            RodBendKind::Single { signed_half_size, .. } if signed_half_size < 0.
        );
        let mut edges = std::collections::BTreeMap::new();
        for (edge, vertices) in vertices.windows(2).enumerate() {
            edges.insert((vertices[0], vertices[1]), (edge, 1.));
            edges.insert((vertices[1], vertices[0]), (edge, -1.));
        }
        let element_edges: Vec<_> = elements
            .chunks_exact(2)
            .map(|indices| edges.get(&(indices[0], indices[1])).copied())
            .collect();
        let mut vertex_elements = vec![None; attachments.len()];
        let mut chain_elements = vec![None; joints.len()];
        for (e, (pair, edge)) in elements.chunks_exact(2).zip(&element_edges).enumerate() {
            for &vertex in pair {
                vertex_elements[vertex].get_or_insert(e);
            }
            if let Some((edge, _)) = edge {
                let found = &mut chain_elements[*edge];
                if found.is_none() || e == *edge {
                    *found = Some(e);
                }
            }
        }
        for (offset, &vertex) in vertices.iter().enumerate() {
            if let Some(e) = chain_elements[offset.min(joints.len() - 1)] {
                vertex_elements[vertex] = Some(e);
            }
        }
        Ok(Some(Self {
            vertices,
            joints,
            clamped,
            quarter_turn,
            reference: None,
            elements: element_edges,
            vertex_elements,
        }))
    }

    pub(crate) fn state_size(&self) -> usize {
        6 * self.joints.len() + self.joints.len() - 1
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ShellBend {
    pub opposite: [Option<usize>; 2],
    pub coefficients: [f64; 17],
    pub rest_length: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct FlexStretch {
    pub elements: Vec<StretchElement>,
    pub rest_lengths: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct StretchElement {
    pub edges: [usize; 6],
    /// Packed symmetric edge metric, padded to the size of a tetrahedron record.
    pub stiffness: [f64; 24],
    /// Rest vectors from the first vertex to the other three for SNH tetrahedra.
    pub snh_reference: Option<Matrix3<f64>>,
}

#[derive(Clone, Debug)]
pub(crate) struct FlexTopology {
    pub element_edges: Vec<usize>,
    pub shell: Vec<usize>,
    pub texcoords: Vec<[f32; 2]>,
    pub texcoord_indices: Vec<i32>,
    pub rgba: [f32; 4],
    pub flat_skin: bool,
    pub length_scale: f64,
    pub bending_plastic_scale: f64,
}

impl FlexTopology {
    pub(crate) fn edge_flaps(&self, vertices: &[usize], edges: usize) -> Vec<[Option<usize>; 2]> {
        let mut flaps = vec![[None; 2]; edges];
        for (triangle, edge_ids) in vertices.chunks_exact(3).zip(self.element_edges.chunks_exact(3)) {
            for (&vertex, &edge) in triangle.iter().zip(edge_ids) {
                let opposite = &mut flaps[edge];
                let slot = usize::from(opposite[0].is_some());
                opposite[slot] = Some(vertex);
            }
        }
        flaps
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FlexEdge {
    pub endpoints: [usize; 2],
    pub rest_length: f64,
    pub inverse_weight: f64,
}

pub(super) fn read(
    image: &Image<'_>,
    materials: &[Material],
    bodies: usize,
    joints: usize,
    nplastic: &mut usize,
) -> Result<Vec<EdgeFlex>, String> {
    let total_vertices = image.count("nflexvert");
    let texcoord_addresses = (0..image.count("nflex"))
        .map(|id| image.optional_index("flex_texcoordadr", id, image.count("nflextexcoord")))
        .collect::<Result<Vec<_>, _>>()?;
    let mut next_vertex = 0;
    let flexes = (0..image.count("nflex"))
        .map(|id| {
            let dimension = image.int("flex_dim", id)?;
            let interpolation = image.int("flex_interp", id)?;
            if !matches!(dimension, 1..=3) || !matches!(interpolation, -2..=2) {
                return Err(unsupported("flex dimension or interpolation"));
            }
            let contact = read_contact(image, id)?;
            let equality_mode = image.int("flex_edgeequality", id)?;
            if !matches!((interpolation != 0, equality_mode), (_, 0 | 1) | (true, 3)) {
                return Err(unsupported("flex constraints"));
            }
            let vertex_range = checked_range(
                image.int("flex_vertadr", id)?,
                image.int("flex_vertnum", id)?,
                total_vertices,
                "flex vertices",
            )?;
            if vertex_range.is_empty() || vertex_range.start != next_vertex {
                return Err(invalid("flex vertices"));
            }
            next_vertex = vertex_range.end;
            let centered = image.flag("flex_centered", id)?;
            let attachments = if interpolation == 0 {
                vertex_range.clone()
            } else {
                0..0
            };
            let vertices: Vec<_> = attachments
                .clone()
                .map(|i| {
                    let body = image.index("flex_vertbodyid", i, bodies)?;
                    let offset = if centered {
                        Vec3::zeros()
                    } else {
                        image.doubles("flex_vert", i)?.into()
                    };
                    Ok((body, offset))
                })
                .collect::<Result<_, String>>()?;

            let edge_range = checked_range(
                image.int("flex_edgeadr", id)?,
                image.int("flex_edgenum", id)?,
                image.count("nflexedge"),
                "flex edges",
            )?;
            let length = vertex_range.len();
            let rigid = image.flag("flex_rigid", id)?;
            let mut edges = Vec::with_capacity(edge_range.len());
            let mut active_edges = Vec::new();
            for edge in edge_range.clone() {
                let endpoints = [
                    image.index("flex_edge", 2 * edge, length)?,
                    image.index("flex_edge", 2 * edge + 1, length)?,
                ];
                edges.push(endpoints);
                if interpolation == 0 && !rigid && !image.flag("flexedge_rigid", edge)? {
                    let rest_length = image.double("flexedge_length0", edge)?;
                    let inverse_weight = image.double("flexedge_invweight0", edge)?;
                    if rest_length < 0. || inverse_weight < 0. {
                        return Err(invalid("flex edge constants"));
                    }
                    active_edges.push(FlexEdge {
                        endpoints,
                        rest_length,
                        inverse_weight,
                    });
                }
            }
            let triangles = match dimension {
                2 => read_triangles(
                    image,
                    id,
                    length,
                    "flex_elem",
                    "flex_elemdataadr",
                    "flex_elemnum",
                    "nflexelemdata",
                )?,
                3 => read_triangles(
                    image,
                    id,
                    length,
                    "flex_shell",
                    "flex_shelldataadr",
                    "flex_shellnum",
                    "nflexshelldata",
                )?,
                _ => Vec::new(),
            };
            let radius = image.double("flex_radius", id)?;
            let stiffness = image.double("flex_edgestiffness", id)?;
            let damping = image.double("flex_edgedamping", id)?;
            if radius < 0. || (dimension < 3 && radius == 0.) || stiffness < 0. || damping < 0. {
                return Err(invalid("flex properties"));
            }
            let first_element = image.index("flex_elemadr", id, image.count("nflexelem"))?;
            let element_count = usize::try_from(image.int("flex_elemnum", id)?)
                .map_err(|_| invalid("flex_elemnum"))?;
            let layer_range = checked_range(
                first_element as i32,
                element_count as i32,
                image.count("nflexelem"),
                "flex element layers",
            )?;
            let data_range = checked_range(
                image.int("flex_elemdataadr", id)?,
                element_count
                    .checked_mul(dimension as usize + 1)
                    .and_then(|count| i32::try_from(count).ok())
                    .ok_or_else(|| invalid("flex element indices"))?,
                image.count("nflexelemdata"),
                "flex element indices",
            )?;
            let triangle_texcoords = if let Some(start) = texcoord_addresses[id] {
                let end = texcoord_addresses[id + 1..]
                    .iter()
                    .find_map(|&address| address)
                    .unwrap_or_else(|| image.count("nflextexcoord"));
                if end <= start {
                    return Err(invalid("flex_texcoordadr"));
                }
                let coordinates = (start..end)
                    .map(|index| image.floats("flex_texcoord", index))
                    .collect::<Result<Vec<_>, _>>()?;
                let indices = data_range
                    .clone()
                    .map(|corner| {
                        image
                            .index("flex_elemtexcoord", corner, coordinates.len())
                            .map(|index| index as i32)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                flex_triangle_texcoords(dimension as u32, &triangles, &coordinates, &indices)
            } else {
                Vec::new()
            };
            // Keep source arrays as well as their compiled rendering form. MJB
            // stores these independently, so dropping them prevents MJB roundtrips.
            let source_texcoords = if let Some(start) = texcoord_addresses[id] {
                let end = texcoord_addresses[id + 1..]
                    .iter()
                    .find_map(|&address| address)
                    .unwrap_or_else(|| image.count("nflextexcoord"));
                (start..end)
                    .map(|index| image.floats("flex_texcoord", index))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                Vec::new()
            };
            let source_texcoord_indices = if source_texcoords.is_empty() {
                Vec::new()
            } else {
                data_range
                    .clone()
                    .map(|corner| {
                        image
                            .index("flex_elemtexcoord", corner, source_texcoords.len())
                            .map(|index| index as i32)
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            let elements = data_range
                .map(|index| image.index("flex_elem", index, length))
                .collect::<Result<Vec<_>, _>>()?;
            let layers = layer_range
                .map(|index| image.int("flex_elemlayer", index))
                .collect::<Result<Vec<_>, _>>()?;
            let material = image.optional_index("flex_matid", first_element, materials.len())?;
            let group = image.int("flex_group", id)? as u32;
            let (stretch, bending, rod, grid) = if interpolation != 0 {
                let grid = grid::read(
                    image,
                    id,
                    interpolation,
                    equality_mode == 3,
                    vertex_range.clone(),
                    bodies,
                )?;
                (None, Vec::new(), Vec::new(), Some(grid))
            } else {
                let stretch = read_stretch(
                    image,
                    id,
                    dimension,
                    edge_range.clone(),
                    vertex_range.start,
                    &elements,
                )?;
                if dimension == 1 {
                    (
                        stretch,
                        Vec::new(),
                        read_rod_bending(image, id, length)?,
                        None,
                    )
                } else {
                    (
                        stretch,
                        read_shell_bending(image, id, dimension, edge_range.clone(), length)?,
                        Vec::new(),
                        None,
                    )
                }
            };
            let rod_chain = RodChain::from_hinges(&rod, &vertices, &elements, joints)?;
            let yield_strain: [f64; 2] = image.doubles("flex_yield", id)?;
            if yield_strain
                .iter()
                .any(|&strain| !strain.is_finite() || strain < 0.)
                || (dimension == 1 && yield_strain != [0.; 2])
                || (dimension != 2 && yield_strain[1] > 0.)
            {
                return Err(invalid("flex_yield"));
            }
            let stiffness_address = image.int("flex_stiffnessadr", id)?;
            let shell_thickness = if dimension == 2 && !bending.is_empty() && stiffness_address >= 0
            {
                image.double("flex_stiffness", stiffness_address as usize + 6)?
            } else {
                0.
            };
            let element_edge_count =
                element_count * dimension as usize * (dimension as usize + 1) / 2;
            let element_edge_start =
                image.index("flex_elemedgeadr", id, image.count("nflexelemedge") + 1)?;
            let element_edges = (element_edge_start..element_edge_start + element_edge_count)
                .map(|index| image.index("flex_elemedge", index, edge_range.len()))
                .collect::<Result<Vec<_>, _>>()?;
            let shell_count = image.int("flex_shellnum", id)? as usize * dimension as usize;
            let shell_start =
                image.optional_index("flex_shelldataadr", id, image.count("nflexshelldata"))?;
            let shell = if let Some(start) = shell_start {
                (start..start + shell_count)
                    .map(|index| image.index("flex_shell", index, length))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                Vec::new()
            };
            let source = FlexTopology {
                element_edges,
                shell,
                texcoords: source_texcoords,
                texcoord_indices: source_texcoord_indices,
                rgba: image.floats("flex_rgba", id)?,
                flat_skin: image.flag("flex_flatskin", id)?,
                length_scale: 1.,
                bending_plastic_scale: 1.,
            };
            let rayleigh = image.double("flex_damping", id)?;
            if rayleigh < 0. {
                return Err(invalid("flex_damping"));
            }
            let collision_bvh = read_collision_bvh(image, id, element_count)?.unwrap_or_default();
            let mut flex = EdgeFlex {
                compiled_rigid: Some(rigid),
                info: Flex {
                    name: image.name("name_flexadr", id)?,
                    dimension: dimension as u32,
                    vertices: vertex_range,
                    edges,
                    triangles,
                    triangle_texcoords,
                    radius,
                    rgba: appearance(
                        image.floats("flex_rgba", id)?,
                        material.map(|id| &materials[id]),
                    ),
                    group,
                    material,
                },
                interpolation: interpolation != 0,
                collision_bvh,
                vertices,
                active_edges,
                stiffness,
                damping,
                elasticity: FlexElasticity {
                    stretch,
                    bending,
                    rod,
                    rod_chain,
                    damping: rayleigh,
                    yield_strain,
                    shell_thickness,
                    plastic_address: None,
                },
                source: Some(source),
                elements,
                layers,
                grid,
                contact,
            };
            let mode = image.int("flex_plasticmode", id)?;
            if mode != flex.plastic_mode() {
                return Err(unsupported("flex plasticity mode"));
            }
            let size = flex.plastic_size();
            let address = image.int("flex_plasticadr", id)?;
            if size > 0 {
                if usize::try_from(address).ok() != Some(*nplastic) {
                    return Err(invalid("flex_plasticadr"));
                }
                flex.elasticity.plastic_address = Some(*nplastic);
                *nplastic = nplastic
                    .checked_add(size)
                    .ok_or_else(|| invalid("nplastic"))?;
            } else if address != -1 {
                return Err(unsupported("flex plastic state"));
            }
            Ok(flex)
        })
        .collect::<Result<_, String>>()?;
    if next_vertex != total_vertices {
        return Err(invalid("nflexvert"));
    }
    Ok(flexes)
}

fn read_contact(image: &Image<'_>, id: usize) -> Result<FlexContact, String> {
    let dimension = image.int("flex_condim", id)? as u32;
    let self_collision = image.int("flex_selfcollide", id)?;
    let active_layers = image.int("flex_activelayers", id)?;
    if !valid_dimension(dimension) || !matches!(self_collision, 0..=4) {
        return Err(invalid("flex contact parameters"));
    }
    Ok(FlexContact {
        masks: [
            image.int("flex_contype", id)? as u32,
            image.int("flex_conaffinity", id)? as u32,
        ],
        material: ContactMaterial {
            dimension,
            softness: Softness {
                reference: image.doubles("flex_solref", id)?,
                impedance: image.doubles("flex_solimp", id)?,
                margin: image.double("flex_margin", id)?,
            },
            friction: image.doubles("flex_friction", id)?,
            gap: image.double("flex_gap", id)?,
            priority: image.int("flex_priority", id)?,
            solmix: image.double("flex_solmix", id)?,
            adhesion: 0.,
        },
        self_collision,
        active_layers,
        passive: image.int("flex_passive", id)? != 0,
    })
}

fn read_stretch(
    image: &Image<'_>,
    id: usize,
    dimension: i32,
    edges: std::ops::Range<usize>,
    first_vertex: usize,
    vertices: &[usize],
) -> Result<Option<FlexStretch>, String> {
    let address = image.int("flex_stiffnessadr", id)?;
    if address == -1 {
        return Ok(None);
    }
    if dimension == 1 {
        return Err(unsupported("1D continuum flex elasticity"));
    }
    let elements = image.int("flex_elemnum", id)?;
    let (edge_count, stride) = if dimension == 2 { (3, 21) } else { (6, 24) };
    let record = |address, width: i32, size, field| {
        let count = elements.checked_mul(width).ok_or_else(|| invalid(field))?;
        checked_range(address, count, image.count(size), field)
    };
    let stiffness = record(address, stride, "nflexstiffness", "flex_stiffness")?;
    let snh = dimension == 3
        && !stiffness.is_empty()
        && image.double("flex_stiffness", stiffness.start + 21)? != 0.;
    // Native MuJoCo can allocate a zeroed metric for an inelastic flex.
    if stiffness.is_empty()
        || (!snh && image.double("flex_stiffness", stiffness.start)? == 0.)
        || image.flag("flex_rigid", id)?
    {
        return Ok(None);
    }
    let element_edges = record(
        image.int("flex_elemedgeadr", id)?,
        edge_count,
        "nflexelemedge",
        "flex_elemedge",
    )?;
    let mut stretch_elements = Vec::with_capacity(elements as usize);
    let size = if snh {
        Vec3::from(image.doubles("flex_size", id)?)
    } else {
        Vec3::zeros()
    };
    for index in 0..elements as usize {
        let mut element = StretchElement {
            edges: [0; 6],
            stiffness: [0.; 24],
            snh_reference: None,
        };
        for j in 0..stride as usize {
            element.stiffness[j] = image.double(
                "flex_stiffness",
                stiffness.start + index * stride as usize + j,
            )?;
        }
        if snh {
            let rest_point = |local: usize| {
                let vertex = first_vertex + vertices[index * 4 + local];
                image.doubles("flex_vert0", vertex).map(Vec3::from)
            };
            let origin = rest_point(0)?;
            let [a, b, c] = [rest_point(1)?, rest_point(2)?, rest_point(3)?]
                .map(|point| (point - origin).component_mul(&(2. * size)));
            element.snh_reference = Some(Matrix3::from_columns(&[a, b, c]));
        }
        for j in 0..edge_count as usize {
            element.edges[j] = image.index(
                "flex_elemedge",
                element_edges.start + index * edge_count as usize + j,
                edges.len(),
            )?;
        }
        stretch_elements.push(element);
    }
    let rest_lengths = edges
        .map(|edge| image.double("flexedge_length0", edge))
        .collect::<Result<Vec<_>, _>>()?;
    if rest_lengths.iter().any(|&length| length < 0.) {
        return Err(invalid("flexedge_length0"));
    }
    Ok(Some(FlexStretch {
        elements: stretch_elements,
        rest_lengths,
    }))
}

fn read_rod_bending(image: &Image<'_>, id: usize, vertices: usize) -> Result<Vec<RodBend>, String> {
    let address = image.int("flex_bendingadr", id)?;
    if address == -1 {
        return Ok(Vec::new());
    }
    let address = usize::try_from(address).map_err(|_| invalid("flex_bendingadr"))?;
    let count = image.double("flex_bending", address)?;
    let available = image.count("nflexbending") - address - 1;
    if count < 0. || count.fract() != 0. || count > (available / 10) as f64 {
        return Err(invalid("flex_bending"));
    }
    let vertex = |value: f64| {
        if value < 0. || value.fract() != 0. || value >= vertices as f64 {
            return Err(invalid("rod hinge vertex"));
        }
        Ok(value as usize)
    };
    (0..count as usize)
        .map(|index| {
            let start = address + 1 + 10 * index;
            let mut record = [0.; 10];
            for (slot, value) in record.iter_mut().enumerate() {
                *value = image.double("flex_bending", start + slot)?;
            }
            let [a, b, c, d, k0, k1, r0, r1, tc, ts] = record;
            let kind = if d == -1. {
                if r1 < -1. || r1.fract() != 0. || r1 >= i32::MAX as f64 {
                    return Err(invalid("rod twist joint"));
                }
                RodBendKind::Single {
                    stiffness: k0,
                    anisotropy: k1,
                    curvature: r0,
                    torsion: tc,
                    next_joint: (r1 >= 0.).then_some(r1 as usize),
                    signed_half_size: ts,
                }
            } else {
                RodBendKind::Pair {
                    last: vertex(d)?,
                    stiffness: [k0, k1],
                    curvature: [r0, r1],
                    torsion: [tc, ts],
                }
            };
            Ok(RodBend {
                vertices: [vertex(a)?, vertex(b)?, vertex(c)?],
                kind,
            })
        })
        .collect()
}

fn read_shell_bending(
    image: &Image<'_>,
    id: usize,
    dimension: i32,
    edges: std::ops::Range<usize>,
    vertices: usize,
) -> Result<Vec<ShellBend>, String> {
    let address = image.int("flex_bendingadr", id)?;
    if address == -1 {
        return Ok(Vec::new());
    }
    if dimension != 2 {
        return Err(unsupported("volume flex bending"));
    }
    let count = (edges.len() as i32)
        .checked_mul(17)
        .ok_or_else(|| invalid("flex_bending"))?;
    let records = checked_range(address, count, image.count("nflexbending"), "flex_bending")?;
    if image.flag("flex_rigid", id)? {
        return Ok(Vec::new());
    }
    edges
        .zip(records.step_by(17))
        .map(|(edge, start)| {
            let opposite = [
                image.optional_index("flex_edgeflap", 2 * edge, vertices)?,
                image.optional_index("flex_edgeflap", 2 * edge + 1, vertices)?,
            ];
            if opposite[0].is_none() && opposite[1].is_some() {
                return Err(invalid("flex_edgeflap"));
            }
            let mut coefficients = [0.; 17];
            for (slot, value) in coefficients.iter_mut().enumerate() {
                *value = image.double("flex_bending", start + slot)?;
            }
            Ok(ShellBend {
                opposite,
                coefficients,
                rest_length: image.double("flexedge_length0", edge)?,
            })
        })
        .collect()
}

fn read_triangles(
    image: &Image<'_>,
    id: usize,
    vertices: usize,
    indices: &str,
    address: &str,
    count: &str,
    size: &str,
) -> Result<Vec<[usize; 3]>, String> {
    let count = image
        .int(count, id)?
        .checked_mul(3)
        .ok_or_else(|| invalid(count))?;
    let range = checked_range(image.int(address, id)?, count, image.count(size), indices)?;
    range
        .step_by(3)
        .map(|i| {
            Ok([
                image.index(indices, i, vertices)?,
                image.index(indices, i + 1, vertices)?,
                image.index(indices, i + 2, vertices)?,
            ])
        })
        .collect()
}
