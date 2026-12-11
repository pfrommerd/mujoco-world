use super::{Element, Pose, Texture, Vec3, element, indices, list, particle, pin_vertices, set};
use crate::mjb::CutCells;

pub(super) fn lower(
    node: &Element,
    flex: &mut Element,
    parent: &str,
    pose: Pose,
    points: &[Vec3],
    elements: &mut [usize],
    texture: &mut Texture,
    indexed: bool,
    tetrahedral_volume: bool,
    mass: f64,
    box_size: f64,
    bodies: &mut Vec<Element>,
) -> Result<bool, String> {
    let order = if node.attr("dof") == Some("quadratic") {
        2
    } else {
        1
    };
    let cells: [usize; 3] = if node.attr("cellcount").is_some() {
        indices(node, "cellcount")?
            .try_into()
            .map_err(|_| "Flex cellcount requires three values")?
    } else {
        [1; 3]
    };
    if cells.contains(&0) || cells.iter().any(|&n| n > i32::MAX as usize / 2) {
        return Err("Invalid flex cellcount".into());
    }
    let shape = cells.map(|n| n * order + 1);
    let n = shape
        .into_iter()
        .try_fold(1_usize, usize::checked_mul)
        .filter(|&n| n <= i32::MAX as usize / 3)
        .ok_or("Interpolated flex grid is too large")?;
    let mut pins = vec![node.boolean("rigid", false)?; n];
    let dimension = flex.integer("dim", 3)? as usize;
    if !pins[0] {
        for pin in node.children.iter().filter(|child| child.tag == "pin") {
            pin_vertices(pin, &mut pins, true, dimension, shape)?;
        }
    }

    let (authored_lo, authored_hi) = points
        .iter()
        .fold((points[0], points[0]), |(lo, hi), point| {
            (lo.inf(point), hi.sup(point))
        });
    let mut points: Vec<_> = points
        .iter()
        .map(|point| pose.transform_point(&(*point).into()).coords)
        .collect();
    let (lo, hi) = points
        .iter()
        .fold((points[0], points[0]), |(lo, hi), p| (lo.inf(p), hi.sup(p)));
    if indexed {
        compact(&mut points, elements, texture);
    }
    set(flex, "body", parent);
    list(flex, "vertex", points.iter().flat_map(|p| p.iter()));
    if pins.iter().all(|&pin| pin) {
        return Ok(true);
    }
    let shell = node
        .children
        .iter()
        .find(|child| child.tag == "elasticity")
        .and_then(|child| child.attr("elastic2d"))
        .is_some_and(|mode| mode != "none");
    let rotation = pose.rotation.to_rotation_matrix();
    let rotated = rotation
        .matrix()
        .column_iter()
        .any(|column| column.abs().sum() - column.amax() > 1e-13);
    let span = hi - lo;
    if span.min() <= 1e-15 {
        return Err("Interpolated flex grid requires positive extent along every axis".into());
    }
    let cut = (!shell && (dimension == 2 || rotated || tetrahedral_volume)).then(|| {
        if dimension == 2 {
            return CutCells::from_surface(&points, elements, lo, hi, cells, order);
        }
        if tetrahedral_volume {
            return CutCells::from_tetrahedra(&points, elements, lo, hi, cells, order);
        }
        let corners = std::array::from_fn(|corner| {
            let point = Vec3::from_fn(|axis, _| {
                if corner & (1 << axis) == 0 {
                    authored_lo[axis]
                } else {
                    authored_hi[axis]
                }
            });
            pose.transform_point(&point.into()).coords
        });
        CutCells::from_box(corners, lo, hi, cells, order)
    });
    let cut_weights = cut.as_ref().map(CutCells::nodal_weights);
    flex.cut_cells = cut.map(std::rc::Rc::new);
    let [nx, ny, nz] = shape;
    let mut nodes = Vec::with_capacity(n);
    let mut indices = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let index = [i, j, k];
                let inside = (0..3).all(|axis| index[axis] > 0 && index[axis] + 1 < shape[axis]);
                let param = Vec3::from(std::array::from_fn(|axis| {
                    index[axis] as f64 / (shape[axis] - 1) as f64
                }));
                let point = lo + span.component_mul(&param);
                let pinned = pins[nodes.len()] || (shell && inside);
                let weight = if pinned {
                    0.
                } else if let Some(weights) = &cut_weights {
                    weights[nodes.len()]
                } else if shell && order == 1 {
                    1.
                } else {
                    (0..3)
                        .map(|axis| {
                            let i = index[axis];
                            let end = i == 0 || i + 1 == shape[axis];
                            match (order, end, i % order) {
                                (1, true, _) => 0.5,
                                (1, false, _) => 1.,
                                (2, _, 1) => 2. / 3.,
                                (2, true, _) => 1. / 6.,
                                _ => 1. / 3.,
                            }
                        })
                        .product()
                };
                nodes.push(point);
                indices.push(index);
                weights.push(weight);
            }
        }
    }
    let total: f64 = weights.iter().sum();
    let mut names = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(3 * n);
    let name = node.required("name")?;
    for ((point, [i, j, k]), weight) in nodes.into_iter().zip(indices).zip(weights) {
        if weight == 0. {
            names.push(parent.to_owned());
            offsets.extend_from_slice(point.as_slice());
        } else {
            let name = format!("{name}_{i}_{j}_{k}");
            let node_mass = mass * (weight / total);
            let inertia = node_mass * (2. * box_size * box_size) / 3.;
            let mut body = particle(&name, node_mass, inertia);
            list(&mut body, "pos", point.iter());
            for axis in [Vec3::x(), Vec3::y(), Vec3::z()] {
                let mut joint = element("joint");
                set(&mut joint, "type", "slide");
                list(&mut joint, "axis", axis.iter());
                body.children.push(joint);
            }
            bodies.push(body);
            names.push(name);
            offsets.extend([0.; 3]);
        }
    }
    set(flex, "node", names.join(" "));
    list(flex, "nodecoord", offsets);
    list(flex, "cellcount", cells);
    set(flex, "dof", node.required("dof")?);
    Ok(false)
}

fn compact(points: &mut Vec<Vec3>, elements: &mut [usize], texture: &mut Texture) {
    let mut used = vec![false; points.len()];
    for &index in &*elements {
        used[index] = true;
    }
    texture.retain_vertices(&used);
    let mut remap = vec![0; points.len()];
    let mut write = 0;
    for (read, used) in used.into_iter().enumerate() {
        if used {
            points[write] = points[read];
            remap[read] = write;
            write += 1;
        }
    }
    points.truncate(write);
    for index in elements {
        *index = remap[*index];
    }
}
