use super::{super::values, Element, FlexTopology, Vec3};
use crate::{
    mjb::{FlexElasticity, FlexStretch, RodBend, RodBendKind, ShellBend, StretchElement},
    mjcf::frame::Scale,
};

pub(super) fn compile(
    node: &Element,
    dimension: usize,
    scale: Scale,
    positions: &[Vec3],
    edges: &[[usize; 2]],
    elements: &[usize],
    topology: &FlexTopology,
    rigid: bool,
    radius: f64,
    has_twist: bool,
) -> Result<FlexElasticity, String> {
    node.leaf("young poisson damping thickness elastic2d yield shear section sectionsize")?;
    let young = node.number("young", 0.)?;
    let poisson = node.number("poisson", 0.)?;
    let damping = node.number("damping", 0.)?;
    let thickness = node.number("thickness", -1.)?;
    let shear = node.number("shear", 0.)?;
    let section = node.attr("section").unwrap_or("circle");
    if !matches!(section, "circle" | "box") {
        return Err(format!("Invalid flex section {section:?}"));
    }
    let section_size = node.array("sectionsize", [0.; 2])?;
    let yield_values = node
        .attr("yield")
        .map(values)
        .transpose()?
        .unwrap_or_default();
    let yield_strain = match yield_values.as_slice() {
        [] => [0.; 2],
        &[stretch] => [stretch, if dimension == 2 { stretch } else { 0. }],
        &[stretch, bend] => [stretch, bend],
        _ => return Err("Flex yield requires one or two values".into()),
    };
    if yield_strain.iter().any(|&strain| strain < 0.)
        || (dimension == 1 && yield_strain != [0.; 2])
        || (dimension != 2 && yield_strain[1] > 0.)
    {
        return Err("Invalid flex yield strain".into());
    }
    let shell_mode = node.attr("elastic2d").unwrap_or("none");
    if !matches!(shell_mode, "none" | "stretch" | "bend" | "both") {
        return Err(format!("Invalid flex elastic2d mode {shell_mode:?}"));
    }
    if young < 0. || !(0. ..0.5).contains(&poisson) || damping < 0. {
        return Err("Invalid flex Young's modulus, Poisson ratio, or Rayleigh damping".into());
    }
    if shell_mode != "none" && (dimension != 2 || thickness <= 0.) {
        return Err("Shell elasticity requires a 2D flex with positive thickness".into());
    }
    if rigid || young == 0. || (dimension == 2 && shell_mode == "none") {
        return Ok(FlexElasticity {
            yield_strain,
            ..FlexElasticity::default()
        });
    }
    let young = young * scale.force(-1);
    if dimension == 1 {
        let shear = if shear > 0. {
            shear
        } else {
            young / (2. * (1. + poisson))
        };
        let (rigidity, signed_half_size) = if section == "box" {
            let [width, height] = section_size.map(|size| size * scale.length);
            let a = width.max(height);
            let b = width.min(height);
            if b <= 0. {
                return Err("1D flex box section requires positive sectionsize".into());
            }
            let weak = 4. * a * b.powi(3) / 3.;
            let strong = 4. * b * a.powi(3) / 3.;
            let twist = a * b.powi(3) * (16. / 3. - 3.36 * (b / a) * (1. - (b / a).powi(4) / 12.));
            (
                [young * weak, young * (strong - weak), shear * twist],
                if width < height { -b } else { b },
            )
        } else {
            let inertia = std::f64::consts::FRAC_PI_4 * radius.powi(4);
            ([young * inertia, 0., 2. * shear * inertia], 0.)
        };
        return Ok(FlexElasticity {
            rod: compile_rod(
                positions,
                edges,
                rigidity,
                signed_half_size,
                (has_twist || signed_half_size != 0.).then_some(elements[0]),
            )?,
            damping,
            ..FlexElasticity::default()
        });
    }
    let thickness = thickness * scale.length;
    let bending = if matches!(shell_mode, "bend" | "both") {
        let rigidity = young * thickness.powi(3) / (12. * (1. - poisson * poisson));
        compile_bending(elements, topology, edges, positions, rigidity)?
    } else {
        Vec::new()
    };
    let stretch = if shell_mode == "bend" {
        None
    } else {
        Some(compile_stretch(
            dimension, positions, edges, elements, topology, young, poisson, thickness,
        )?)
    };
    Ok(FlexElasticity {
        shell_thickness: if !bending.is_empty() && yield_strain[1] > 0. {
            thickness
        } else {
            0.
        },
        stretch,
        bending,
        rod: Vec::new(),
        rod_chain: None,
        damping,
        yield_strain,
        plastic_address: None,
    })
}

fn compile_rod(
    points: &[Vec3],
    edges: &[[usize; 2]],
    [bending, anisotropy, torsion]: [f64; 3],
    signed_half_size: f64,
    preferred_start: Option<usize>,
) -> Result<Vec<RodBend>, String> {
    let mut neighbors = vec![Vec::new(); points.len()];
    for &[a, b] in edges {
        neighbors[a].push(b);
        neighbors[b].push(a);
    }
    let mut hinges = vec![None; points.len()];
    let mut curvatures = vec![0.; points.len()];
    for (center, adjacent) in neighbors.iter_mut().enumerate() {
        adjacent.sort_unstable();
        let &[a, b] = adjacent.as_slice() else {
            continue;
        };
        let left = points[center] - points[a];
        let right = points[b] - points[center];
        let (l0, l1) = (left.norm(), right.norm());
        let denominator = l0 * l1 + left.dot(&right);
        if l0.min(l1).min(denominator) < 1e-15 {
            return Err(format!("Degenerate 1D flex hinge at vertex {center}"));
        }
        let curvature = (2. * left.cross(&right) / denominator).norm();
        curvatures[center] = if curvature > 1e-4 { curvature } else { 0. };
        hinges[center] = Some(RodBend {
            vertices: [a, center, b],
            kind: RodBendKind::Single {
                stiffness: bending / (l0 + l1),
                anisotropy: anisotropy / (l0 + l1),
                curvature: curvatures[center],
                torsion: torsion / (l0 + l1),
                next_joint: None,
                signed_half_size,
            },
        });
    }
    if let Some(preferred_start) = preferred_start {
        if let Some(chain) = open_chain(&neighbors, edges.len(), preferred_start) {
            return Ok(chain
                .windows(3)
                .map(|vertices| {
                    let mut hinge = hinges[vertices[1]].unwrap();
                    hinge.vertices = vertices.try_into().unwrap();
                    hinge
                })
                .collect());
        }
        if signed_half_size != 0. {
            return Err("1D flex box section requires an open chain".into());
        }
    }
    let curved_edges: Vec<_> = edges
        .iter()
        .copied()
        .filter(|&[a, b]| curvatures[a] > 0. && curvatures[b] > 0.)
        .collect();
    let mut pairs = vec![0; points.len()];
    for [a, b] in &curved_edges {
        pairs[*a] += 1;
        pairs[*b] += 1;
    }
    let mut rods = Vec::new();
    for [a, b] in curved_edges {
        let other =
            |v: usize, along: usize| neighbors[v].iter().find(|&&n| n != along).copied().unwrap();
        let previous = other(a, b);
        let last = other(b, a);
        let shared = points[b] - points[a];
        let left = (points[a] - points[previous]).cross(&shared).normalize();
        let right = shared.cross(&(points[last] - points[b])).normalize();
        let tangent = shared.normalize();
        let twist = torsion / (2. * shared.norm());
        let stiffness = [a, b].map(|v| {
            let RodBendKind::Single { stiffness, .. } = hinges[v].unwrap().kind else {
                unreachable!();
            };
            stiffness / pairs[v] as f64
        });
        rods.push(RodBend {
            vertices: [previous, a, b],
            kind: RodBendKind::Pair {
                last,
                stiffness,
                curvature: [curvatures[a], curvatures[b]],
                torsion: [
                    twist * left.dot(&right),
                    twist * left.cross(&right).dot(&tangent),
                ],
            },
        });
    }
    rods.extend(hinges.into_iter().zip(pairs).filter_map(
        |(hinge, pairs)| {
            if pairs == 0 { hinge } else { None }
        },
    ));
    Ok(rods)
}

pub(super) fn open_chain(
    neighbors: &[Vec<usize>],
    edges: usize,
    preferred: usize,
) -> Option<Vec<usize>> {
    let ends: Vec<_> = neighbors
        .iter()
        .enumerate()
        .filter_map(|(i, adjacent)| (adjacent.len() == 1).then_some(i))
        .collect();
    if edges < 2 || ends.len() != 2 || neighbors.iter().any(|adjacent| adjacent.len() > 2) {
        return None;
    }
    let mut current = if ends.contains(&preferred) {
        preferred
    } else {
        ends[0]
    };
    let mut previous = None;
    let mut chain = vec![current];
    for _ in 0..edges {
        let next = *neighbors[current]
            .iter()
            .find(|&&candidate| Some(candidate) != previous)?;
        chain.push(next);
        previous = Some(current);
        current = next;
    }
    ends.contains(&current).then_some(chain)
}

fn compile_stretch(
    dimension: usize,
    positions: &[Vec3],
    edges: &[[usize; 2]],
    vertices: &[usize],
    topology: &FlexTopology,
    young: f64,
    poisson: f64,
    thickness: f64,
) -> Result<FlexStretch, String> {
    let mu = young / (2. * (1. + poisson));
    let lambda = if dimension == 2 {
        young * poisson / (1. - poisson * poisson)
    } else {
        young * poisson / ((1. + poisson) * (1. - 2. * poisson))
    };
    let edge_count = 3 * (dimension - 1);
    let mut elements = Vec::new();
    for (vertices, edge_ids) in vertices
        .chunks_exact(dimension + 1)
        .zip(topology.element_edges.chunks_exact(edge_count))
    {
        let a = positions[vertices[1]] - positions[vertices[0]];
        let b = positions[vertices[2]] - positions[vertices[0]];
        let (grad_a, grad_b, grad_c, measure) = if dimension == 2 {
            let normal = a.cross(&b);
            let product = normal.norm_squared();
            if product == 0. {
                return Err("Degenerate elastic flex triangle".into());
            }
            (
                b.cross(&normal) / product,
                normal.cross(&a) / product,
                Vec3::zeros(),
                product.sqrt() * thickness / 2.,
            )
        } else {
            let c = positions[vertices[3]] - positions[vertices[0]];
            let determinant = a.dot(&b.cross(&c));
            if determinant == 0. {
                return Err("Degenerate elastic flex tetrahedron".into());
            }
            (
                b.cross(&c) / determinant,
                c.cross(&a) / determinant,
                a.cross(&b) / determinant,
                determinant.abs() / 6.,
            )
        };
        let gradients = [-grad_a - grad_b - grad_c, grad_a, grad_b, grad_c];
        // The Green strain is linear in the changes of squared edge lengths.
        // Each basis matrix below is one edge's strain coefficient.
        let bases = edge_ids
            .iter()
            .map(|&edge| {
                let [i, j] = edges[edge].map(|vertex| {
                    let local = vertices.iter().position(|&id| id == vertex).unwrap();
                    gradients[local]
                });
                -0.5 * (i * j.transpose() + j * i.transpose())
            })
            .collect::<Vec<_>>();
        let mut element = StretchElement {
            edges: [0; 6],
            stiffness: [0.; 24],
            snh_reference: None,
        };
        element.edges[..edge_count].copy_from_slice(edge_ids);
        let mut packed = element.stiffness.iter_mut();
        for (row, a) in bases.iter().enumerate() {
            for b in &bases[row..] {
                let coefficient = measure * (mu * a.dot(b) + 0.5 * lambda * a.trace() * b.trace());
                if !coefficient.is_finite() {
                    return Err("Invalid flex stiffness metric".into());
                }
                *packed.next().unwrap() = coefficient;
            }
        }
        elements.push(element);
    }
    Ok(FlexStretch {
        elements,
        rest_lengths: edges
            .iter()
            .map(|&[a, b]| (positions[b] - positions[a]).norm())
            .collect(),
    })
}

fn compile_bending(
    vertices: &[usize],
    topology: &FlexTopology,
    edges: &[[usize; 2]],
    positions: &[Vec3],
    rigidity: f64,
) -> Result<Vec<ShellBend>, String> {
    let mut opposite_vertices = vec![[None; 2]; edges.len()];
    for (vertices, edge_ids) in vertices
        .chunks_exact(3)
        .zip(topology.element_edges.chunks_exact(3))
    {
        for (&vertex, &edge) in vertices.iter().zip(edge_ids) {
            let opposite = &mut opposite_vertices[edge];
            let slot = usize::from(opposite[0].is_some());
            opposite[slot] = Some(vertex);
        }
    }
    edges
        .iter()
        .zip(opposite_vertices)
        .map(|(&[a, b], opposite)| {
            let coefficients = match opposite {
                [Some(c), Some(d)] => {
                    bending_coefficients([a, b, c, d].map(|vertex| positions[vertex]), rigidity)?
                }
                _ => [0.; 17],
            };
            Ok(ShellBend {
                opposite,
                coefficients,
                rest_length: (positions[b] - positions[a]).norm(),
            })
        })
        .collect()
}

fn bending_coefficients([a, b, c, d]: [Vec3; 4], rigidity: f64) -> Result<[f64; 17], String> {
    let edge = b - a;
    let left = c - a;
    let right = d - a;
    let left_normal = edge.cross(&left);
    let left_area_twice = left_normal.norm();
    let right_area_twice = edge.cross(&right).norm();
    if left_area_twice == 0. || right_area_twice == 0. {
        return Err("Degenerate flex shell hinge".into());
    }
    let left_at_a = edge.dot(&left) / left_area_twice;
    let left_at_b = (-edge).dot(&(c - b)) / left_area_twice;
    let right_at_a = edge.dot(&right) / right_area_twice;
    let right_at_b = (-edge).dot(&(d - b)) / right_area_twice;
    let weights = [
        left_at_b + right_at_b,
        left_at_a + right_at_a,
        -(left_at_a + left_at_b),
        -(right_at_a + right_at_b),
    ];
    let left_tangent = left_at_b * left + left_at_a * (c - b);
    let right_tangent = right_at_b * right + right_at_a * (d - b);
    let edge_squared = edge.norm_squared();
    let stiffness = 2. * rigidity / (left_area_twice + right_area_twice);
    let curvature = -left_tangent.dot(&right_tangent) / edge_squared;
    let mut coefficients = [0.; 17];
    for (row, &weight) in weights.iter().enumerate() {
        for (col, &other) in weights.iter().enumerate() {
            coefficients[4 * row + col] = stiffness * curvature * weight * other;
        }
    }
    // This coefficient multiplies the gradient of the current signed flap volume.
    coefficients[16] =
        -left_normal.dot(&right) * (weights[2] * weights[3] / edge_squared).powi(2) * stiffness;
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err("Invalid flex shell bending coefficients".into());
    }
    Ok(coefficients)
}
