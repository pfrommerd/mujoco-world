use std::{collections::BTreeMap, ops::Range};

use super::{Image, Vec3, checked_range, invalid, unsupported};

mod bending;
mod cut;
mod stiffness;
mod strain;

pub(crate) use cut::CutCells;

type CellRange = ([usize; 3], [usize; 3]);
type NodalWeights = Vec<(usize, f64)>;

#[derive(Clone, Debug)]
pub(crate) struct FlexGrid {
    pub rigid: bool,
    pub strain: bool,
    pub nodes: Vec<(usize, Vec3)>,
    pub reference: Vec<Vec3>,
    pub coordinates: Vec<Vec3>,
    pub vertex_cells: Vec<Option<usize>>,
    pub vertex_weights: Vec<NodalWeights>,
    cell_ranges: Vec<CellRange>,
    pub elements: Vec<GridElement>,
    pub bending: Vec<GridBend>,
    element_count: usize,
    lattice: Lattice,
}

#[derive(Clone, Debug)]
pub(crate) struct GridElement {
    pub index: usize,
    pub nodes: Vec<usize>,
    pub normal: Option<usize>,
    pub stiffness: Box<[f64]>,
    pub strain_modes: Box<[f64]>,
    pub derivatives: Vec<Vec3>,
}

#[derive(Clone, Debug)]
pub(crate) struct GridBend {
    pub faces: [usize; 2],
    samples: [[f64; 2]; 2],
    pub derivatives: [Vec<[f64; 2]>; 2],
    pub stiffness: f64,
    pub reference_jump: Vec3,
}

impl GridBend {
    pub(crate) fn record(&self) -> [f64; 10] {
        let [[u0, v0], [u1, v1]] = self.samples;
        let [x, y, z] = self.reference_jump.into();
        [
            self.faces[0] as f64,
            self.faces[1] as f64,
            u0,
            v0,
            u1,
            v1,
            self.stiffness,
            x,
            y,
            z,
        ]
    }
}

#[derive(Clone, Debug)]
struct Lattice {
    cells: [usize; 3],
    size: [usize; 3],
    order: usize,
    shell: bool,
}

impl Lattice {
    fn node(&self, [i, j, k]: [usize; 3]) -> usize {
        (i * self.size[1] + j) * self.size[2] + k
    }

    fn unflatten(index: usize, size: [usize; 3]) -> [usize; 3] {
        [
            index / (size[1] * size[2]),
            (index / size[2]) % size[1],
            index % size[2],
        ]
    }

    fn cell(&self, coordinate: Vec3) -> usize {
        let [i, j, k] = std::array::from_fn(|axis| {
            ((coordinate[axis] * self.cells[axis] as f64).floor() as usize)
                .min(self.cells[axis] - 1)
        });
        (i * self.cells[1] + j) * self.cells[2] + k
    }

    fn stencils(&self) -> Vec<(Vec<usize>, Vec<Vec3>, Option<usize>)> {
        if self.shell {
            self.shell_stencils()
        } else {
            self.volume_stencils().collect()
        }
    }

    fn vertex_stencils(
        &self,
        coordinates: &[Vec3],
        preferred: &[Option<usize>],
    ) -> (Vec<NodalWeights>, Vec<CellRange>) {
        coordinates
            .iter()
            .zip(preferred)
            .map(|(&coordinate, &preferred)| {
                let range = if let Some(cell) = preferred
                    && cell != self.cell(coordinate)
                {
                    let fixed = Self::unflatten(cell, self.cells);
                    (fixed, fixed)
                } else {
                    let cell = |shift| {
                        Self::unflatten(self.cell(coordinate.add_scalar(shift)), self.cells)
                    };
                    (cell(-1e-6), cell(1e-6))
                };
                (self.weights(coordinate, preferred), range)
            })
            .unzip()
    }

    fn basis(&self, x: f64) -> [f64; 3] {
        if self.order == 1 {
            [1. - x, x, 0.]
        } else {
            [
                (1. - x) * (1. - 2. * x),
                4. * x * (1. - x),
                x * (2. * x - 1.),
            ]
        }
    }

    fn basis_derivative(&self, x: f64) -> [f64; 3] {
        if self.order == 1 {
            [-1., 1., 0.]
        } else {
            [4. * x - 3., 4. - 8. * x, 4. * x - 1.]
        }
    }

    fn face_derivatives(&self, [u, v]: [f64; 2]) -> Vec<[f64; 2]> {
        let (left, right) = (self.basis(u), self.basis(v));
        let (du, dv) = (self.basis_derivative(u), self.basis_derivative(v));
        (0..=self.order)
            .flat_map(|i| (0..=self.order).map(move |j| [du[i] * right[j], left[i] * dv[j]]))
            .collect()
    }

    fn weights(&self, coord: Vec3, cell: Option<usize>) -> Vec<(usize, f64)> {
        let scaled: [f64; 3] = std::array::from_fn(|axis| coord[axis] * self.cells[axis] as f64);
        let natural =
            std::array::from_fn(|axis| (scaled[axis].floor() as usize).min(self.cells[axis] - 1));
        let cell = cell.map_or(natural, |index| Self::unflatten(index, self.cells));
        let extrapolation = if natural == cell { 0. } else { 0.02 };
        let basis: [[f64; 3]; 3] = std::array::from_fn(|axis| {
            self.basis((scaled[axis] - cell[axis] as f64).clamp(-extrapolation, 1. + extrapolation))
        });
        let start = cell.map(|axis| axis * self.order);
        let mut weights = BTreeMap::new();
        for i in 0..=self.order {
            for j in 0..=self.order {
                for k in 0..=self.order {
                    let weight = basis[0][i] * basis[1][j] * basis[2][k];
                    if weight != 0. {
                        self.add_weight(
                            [start[0] + i, start[1] + j, start[2] + k],
                            weight,
                            &mut weights,
                        );
                    }
                }
            }
        }
        weights
            .into_iter()
            .filter(|&(_, weight)| weight != 0.)
            .collect()
    }

    fn add_weight(&self, index: [usize; 3], weight: f64, weights: &mut BTreeMap<usize, f64>) {
        let end = self.size.map(|count| count - 1);
        if !self.shell || (0..3).any(|axis| index[axis] == 0 || index[axis] == end[axis]) {
            *weights.entry(self.node(index)).or_default() += weight;
            return;
        }
        // Coons interpolation extends the boundary of a shell to its interior
        // lattice nodes. Inclusion-exclusion counts each boundary term once.
        for mask in 1_u8..8 {
            let axes = mask.count_ones();
            let sign = if axes % 2 == 0 { -1. } else { 1. };
            for high in 0..8 {
                if high & !mask != 0 {
                    continue;
                }
                let mut node = index;
                let mut product = sign * weight;
                for axis in 0..3 {
                    let bit = 1 << axis;
                    if mask & bit != 0 {
                        let fraction = index[axis] as f64 / end[axis] as f64;
                        if high & bit == 0 {
                            node[axis] = 0;
                            product *= 1. - fraction;
                        } else {
                            node[axis] = end[axis];
                            product *= fraction;
                        }
                    }
                }
                *weights.entry(self.node(node)).or_default() += product;
            }
        }
    }

    fn volume_stencils(&self) -> impl Iterator<Item = (Vec<usize>, Vec<Vec3>, Option<usize>)> + '_ {
        (0..self.cells.iter().product()).map(|cell| {
            let start = Self::unflatten(cell, self.cells).map(|i| i * self.order);
            let mut nodes = Vec::new();
            let mut derivatives = Vec::new();
            let b = self.basis(0.5);
            let d = if self.order == 1 {
                [-1., 1., 0.]
            } else {
                [-1., 0., 1.]
            };
            for i in 0..=self.order {
                for j in 0..=self.order {
                    for k in 0..=self.order {
                        nodes.push(self.node([start[0] + i, start[1] + j, start[2] + k]));
                        derivatives.push(Vec3::new(
                            d[i] * b[j] * b[k],
                            b[i] * d[j] * b[k],
                            b[i] * b[j] * d[k],
                        ));
                    }
                }
            }
            (nodes, derivatives, None)
        })
    }

    fn shell_stencils(&self) -> Vec<(Vec<usize>, Vec<Vec3>, Option<usize>)> {
        let mut faces = Vec::new();
        let b = self.basis(0.5);
        let d = if self.order == 1 {
            [-1., 1., 0.]
        } else {
            [-1., 0., 1.]
        };
        for normal in 0..3 {
            let [a, c] = [(normal + 1) % 3, (normal + 2) % 3];
            for plane in [0, self.size[normal] - 1] {
                for i in 0..self.cells[a] {
                    for j in 0..self.cells[c] {
                        let mut nodes = Vec::new();
                        let mut derivatives = Vec::new();
                        for u in 0..=self.order {
                            for v in 0..=self.order {
                                let mut index = [0; 3];
                                index[normal] = plane;
                                index[a] = i * self.order + u;
                                index[c] = j * self.order + v;
                                nodes.push(self.node(index));
                                let mut gradient = Vec3::zeros();
                                gradient[a] = d[u] * b[v];
                                gradient[c] = b[u] * d[v];
                                derivatives.push(gradient);
                            }
                        }
                        faces.push((nodes, derivatives, Some(normal)));
                    }
                }
            }
        }
        faces
    }
}

impl FlexGrid {
    pub(crate) fn visit_arena_stencils(&self, mut visit: impl FnMut(&[usize])) {
        for (nodes, _, _) in self.lattice.stencils() {
            visit(&nodes);
        }
    }

    pub(crate) fn cells(&self) -> [usize; 3] {
        self.lattice.cells
    }

    pub(crate) fn interpolation(&self) -> i32 {
        self.lattice.order as i32 * if self.lattice.shell { -1 } else { 1 }
    }

    pub(crate) fn from_nodes(
        nodes: Vec<(usize, Vec3)>,
        world: &[Vec3],
        points: &[Vec3],
        cells: [usize; 3],
        order: i32,
        material: Option<[f64; 3]>,
        bending_rigidity: f64,
        strain: bool,
        cut: Option<&CutCells>,
    ) -> Result<Self, String> {
        let lattice = lattice(cells, order, nodes.len())?;
        let origin = world[0];
        let axes = [
            [lattice.size[0] - 1, 0, 0],
            [0, lattice.size[1] - 1, 0],
            [0, 0, lattice.size[2] - 1],
        ]
        .map(|index| world[lattice.node(index)] - origin);
        let extent = Vec3::from(axes.map(|axis| axis.norm()));
        let basis = nalgebra::Matrix3::from_columns(&std::array::from_fn::<_, 3, _>(|axis| {
            axes[axis] / extent[axis]
        }));
        if extent.min() <= 1e-15
            || (basis.transpose() * basis - nalgebra::Matrix3::identity()).norm() > 1e-8
        {
            return Err(invalid("flex grid orientation"));
        }
        let local = basis.transpose();
        let reference: Vec<_> = world.iter().map(|point| local * point).collect();
        let (lo, hi) = reference
            .iter()
            .fold((reference[0], reference[0]), |(lo, hi), point| {
                (lo.inf(point), hi.sup(point))
            });
        let coordinates: Vec<_> = points
            .iter()
            .map(|point| (local * point - lo).component_div(&(hi - lo)))
            .collect();
        let vertex_cells: Vec<_> = coordinates
            .iter()
            .map(|&point| {
                let cell = lattice.cell(point);
                Some(cut.map_or(cell, |cut| cut.nearest(cell, point)))
            })
            .collect();
        let span = extent.component_div(&Vec3::from(cells.map(|n| n as f64)));
        let mut element_count = 0;
        let elements = if material.is_some() || bending_rigidity > 0. {
            let mut volume_matrix: Option<Box<[f64]>> = None;
            let stencils = lattice.stencils();
            element_count = stencils.len();
            stencils
                .into_iter()
                .enumerate()
                .filter(|&(index, _)| cut.is_none_or(|cut| cut.is_active(index)))
                .map(|(index, (nodes, derivatives, normal))| {
                    let cell_span = reference[*nodes.last().unwrap()] - reference[nodes[0]];
                    let alpha = cut.and_then(|cut| cut.alpha(index));
                    let (stiffness, strain_modes) = match (material, strain, normal) {
                        (Some(material), true, None) if alpha.is_some() => (
                            Box::default(),
                            lattice.strain_modes(cell_span, None, material, alpha),
                        ),
                        (Some(material), true, None) => {
                            let modes = volume_matrix.get_or_insert_with(|| {
                                lattice.strain_modes(cell_span, None, material, None)
                            });
                            (Box::default(), modes.clone())
                        }
                        (Some(material), true, Some(_)) => (
                            Box::default(),
                            lattice.strain_modes(cell_span, normal, material, None),
                        ),
                        (Some(material), false, None) if alpha.is_some() => (
                            lattice.stiffness(cell_span, None, material, alpha),
                            Box::default(),
                        ),
                        (Some(material), false, None) => {
                            let matrix = volume_matrix.get_or_insert_with(|| {
                                lattice.stiffness(cell_span, None, material, None)
                            });
                            (matrix.clone(), Box::default())
                        }
                        (Some(material), false, Some(_)) => (
                            lattice.stiffness(cell_span, normal, material, None),
                            Box::default(),
                        ),
                        (None, _, _) => (Box::default(), Box::default()),
                    };
                    GridElement {
                        index,
                        nodes,
                        normal,
                        stiffness,
                        strain_modes,
                        derivatives,
                    }
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let bending = if bending_rigidity > 0. {
            lattice.bending(&elements, span, bending_rigidity)
        } else {
            Vec::new()
        };
        let (vertex_weights, cell_ranges) = lattice.vertex_stencils(&coordinates, &vertex_cells);
        Ok(Self {
            rigid: nodes.iter().all(|node| node.0 == nodes[0].0),
            strain,
            nodes,
            reference,
            coordinates,
            vertex_cells,
            vertex_weights,
            cell_ranges,
            elements,
            element_count,
            bending,
            lattice,
        })
    }

    pub(crate) fn stiffness_layout(&self) -> (usize, usize) {
        let dimension = if self.lattice.shell { 2 } else { 3 };
        let dofs = 3 * (self.lattice.order + 1).pow(dimension);
        (self.element_count, dofs)
    }

    pub(crate) fn strain_element(&self, coordinates: [f64; 3]) -> Option<usize> {
        let index = |value: f64, limit: usize| {
            (value >= 0. && value < limit as f64 && value.fract() == 0.).then_some(value as usize)
        };
        let [i, j, k] = coordinates;
        let [cx, cy, cz] = self.lattice.cells;
        let element = if self.lattice.shell {
            if j != -1. || k != -1. {
                return None;
            }
            index(i, self.element_count)?
        } else {
            (index(i, cx)? * cy + index(j, cy)?) * cz + index(k, cz)?
        };
        self.elements
            .binary_search_by_key(&element, |element| element.index)
            .ok()
    }

    pub(crate) fn strain_coordinates(&self, element: usize) -> [f64; 3] {
        let index = self.elements[element].index;
        if self.lattice.shell {
            [index as f64, -1., -1.]
        } else {
            Lattice::unflatten(index, self.lattice.cells).map(|cell| cell as f64)
        }
    }

    pub(crate) fn plastic_width(&self) -> usize {
        if self.lattice.shell { 3 } else { 6 }
    }

    pub(crate) fn plastic_size(&self) -> usize {
        if self.has_stretch() {
            self.element_count * self.plastic_width()
        } else {
            0
        }
    }

    pub(crate) fn has_stretch(&self) -> bool {
        self.elements
            .first()
            .is_some_and(|element| !element.stiffness.is_empty())
    }

    pub(crate) fn contact_weights(&self, reference: Vec3) -> Vec<(usize, f64)> {
        let mut bodies = BTreeMap::new();
        for (node, weight) in self.lattice.weights(reference, None) {
            *bodies.entry(self.nodes[node].0).or_default() += weight;
        }
        bodies
            .into_iter()
            .filter(|&(_, weight)| weight != 0.)
            .collect()
    }

    pub(crate) fn first_collision_cell(&self, vertex: usize) -> [usize; 3] {
        self.cell_ranges[vertex].0
    }

    pub(crate) fn neighboring_cells(&self, first: &[usize], second: &[usize]) -> bool {
        first.iter().any(|&a| {
            second.iter().any(|&b| {
                let (a_lo, a_hi) = self.cell_ranges[a];
                let (b_lo, b_hi) = self.cell_ranges[b];
                (0..3).all(|i| b_lo[i] <= a_hi[i] + 1 && a_lo[i] <= b_hi[i] + 1)
            })
        })
    }
}

fn lattice(cells: [usize; 3], signed_order: i32, nodes: usize) -> Result<Lattice, String> {
    let order = signed_order.unsigned_abs() as usize;
    if !matches!(order, 1 | 2)
        || cells.contains(&0)
        || cells.iter().any(|&n| n > i32::MAX as usize / 2)
    {
        return Err(invalid("flex lattice size"));
    }
    let size = cells.map(|n| n * order + 1);
    if size.into_iter().try_fold(1_usize, usize::checked_mul) != Some(nodes) {
        return Err(invalid("flex lattice size"));
    }
    Ok(Lattice {
        cells,
        size,
        order,
        shell: signed_order < 0,
    })
}

pub(super) fn read(
    image: &Image<'_>,
    id: usize,
    signed_order: i32,
    strain: bool,
    vertices: Range<usize>,
    bodies: usize,
) -> Result<FlexGrid, String> {
    let bending_address = image.int("flex_bendingadr", id)?;
    if bending_address != -1 && signed_order > 0 {
        return Err(unsupported("volume grid bending"));
    }
    let cells: [usize; 3] = [0, 1, 2].map(|axis| {
        image
            .int("flex_cellnum", 3 * id + axis)
            .ok()
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(0)
    });
    let node_range = checked_range(
        image.int("flex_nodeadr", id)?,
        image.int("flex_nodenum", id)?,
        image.count("nflexnode"),
        "flex nodes",
    )?;
    let lattice = lattice(cells, signed_order, node_range.len())?;
    let centered = image.flag("flex_centered", id)?;
    let nodes = node_range
        .clone()
        .map(|node| {
            let body = image.index("flex_nodebodyid", node, bodies)?;
            let offset = if centered {
                Vec3::zeros()
            } else {
                image.doubles("flex_node", node)?.into()
            };
            Ok((body, offset))
        })
        .collect::<Result<_, String>>()?;
    let reference = node_range
        .map(|node| image.doubles("flex_node0", node).map(Vec3::from))
        .collect::<Result<_, _>>()?;
    let cell_count: usize = cells.iter().product();
    let mut coordinates = Vec::with_capacity(vertices.len());
    let mut vertex_cells = Vec::with_capacity(vertices.len());
    for vertex in vertices {
        let coordinate = Vec3::from(image.doubles("flex_vert0", vertex)?);
        let preferred = image.optional_index("flex_vertcell", vertex, cell_count)?;
        coordinates.push(coordinate);
        vertex_cells.push(preferred);
    }
    let (vertex_weights, cell_ranges) = lattice.vertex_stencils(&coordinates, &vertex_cells);
    let mut elements = Vec::new();
    let mut element_count = 0;
    let address = image.int("flex_stiffnessadr", id)?;
    if address != -1 || bending_address != -1 {
        let stencils = lattice.stencils();
        element_count = stencils.len();
        let dofs = 3 * stencils[0].0.len();
        let stride = dofs.pow(2);
        let width = if address == -1 { 0 } else { stride };
        let nvalues = i32::try_from(
            stencils
                .len()
                .checked_mul(width)
                .ok_or_else(|| invalid("interpolated flex stiffness"))?,
        )
        .map_err(|_| invalid("interpolated flex stiffness"))?;
        let range = checked_range(
            address,
            nvalues,
            image.count("nflexstiffness"),
            "interpolated flex stiffness",
        )?;
        for (index, (nodes, derivatives, normal)) in stencils.into_iter().enumerate() {
            let start = range.start + index * width;
            if !strain
                && !lattice.shell
                && width != 0
                && image.double("flex_stiffness", start)? == 0.
            {
                continue;
            }
            let read = |range: Range<usize>| {
                range
                    .map(|index| image.double("flex_stiffness", index))
                    .collect::<Result<Box<[_]>, _>>()
            };
            let (stiffness, strain_modes) = if strain && width != 0 {
                // Each record stores a mode count followed by the scaled eigenvectors.
                let count = image.double("flex_stiffness", start)?;
                if count < 0. || count >= dofs as f64 || count.fract() != 0. {
                    return Err(invalid("interpolated flex strain mode count"));
                }
                (
                    Box::default(),
                    read(start + 1..start + 1 + dofs * count as usize)?,
                )
            } else {
                (read(start..start + width)?, Box::default())
            };
            elements.push(GridElement {
                index,
                nodes,
                derivatives,
                normal,
                stiffness,
                strain_modes,
            });
        }
    }
    let bending = read_bending(image, bending_address, &lattice, element_count)?;
    Ok(FlexGrid {
        rigid: image.flag("flex_rigid", id)?,
        strain,
        nodes,
        reference,
        coordinates,
        vertex_cells,
        vertex_weights,
        cell_ranges,
        elements,
        bending,
        element_count,
        lattice,
    })
}

fn read_bending(
    image: &Image<'_>,
    address: i32,
    lattice: &Lattice,
    faces: usize,
) -> Result<Vec<GridBend>, String> {
    if address == -1 {
        return Ok(Vec::new());
    }
    let address = usize::try_from(address).map_err(|_| invalid("interpolated shell bending"))?;
    let count = image.double("flex_bending", address)?;
    if count < 0.
        || count.fract() != 0.
        || count > ((image.count("nflexbending") - address - 1) / 10) as f64
    {
        return Err(invalid("interpolated shell bend count"));
    }
    (0..count as usize)
        .map(|edge| {
            let mut record = [0.; 10];
            for (offset, value) in record.iter_mut().enumerate() {
                *value = image.double("flex_bending", address + 1 + 10 * edge + offset)?;
            }
            let [a, b, u0, v0, u1, v1, stiffness, x, y, z] = record;
            if [a, b]
                .into_iter()
                .any(|face| face < 0. || face >= faces as f64 || face.fract() != 0.)
            {
                return Err(invalid("interpolated shell bend faces"));
            }
            Ok(GridBend {
                faces: [a as usize, b as usize],
                samples: [[u0, v0], [u1, v1]],
                derivatives: [[u0, v0], [u1, v1]].map(|local| lattice.face_derivatives(local)),
                stiffness,
                reference_jump: Vec3::new(x, y, z),
            })
        })
        .collect()
}
