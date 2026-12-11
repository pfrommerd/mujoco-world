use super::{
    Contact, ContactInput, ContactParameters, Data, MAX_CONTACTS_PER_PAIR, Model, RodContact, Vec3,
    capsule::capsule_capsule, contact_reducible, convex::rounded_element_contact,
    flex_body_weights, reduce_contacts, simplex_vertices, simplex_weights,
};
use crate::{
    Shape,
    collision::{box_segment, collide_rod_box, legacy_ccd},
    dynamics::sensors::ContactObject,
    mjb::EdgeFlex,
};

struct Element {
    index: usize,
    rod_box: Option<crate::scene::FlexBoxData>,
    vertices: [Vec3; 4],
    bodies: [Option<usize>; 4],
    indices: [usize; 4],
    count: usize,
    min: Vec3,
    max: Vec3,
}

impl Element {
    fn vertices(&self) -> &[Vec3] {
        &self.vertices[..self.count]
    }

    fn bodies(&self) -> impl Iterator<Item = usize> + '_ {
        self.bodies[..self.count].iter().flatten().copied()
    }

    fn body_weights(&self, flex: &EdgeFlex, point: Vec3) -> Vec<(usize, f64)> {
        let weights = simplex_weights(point, self.vertices());
        flex_body_weights(flex, &self.indices[..self.count], &weights)
    }
}

impl Data {
    pub(in crate::dynamics) fn add_flex_pair_rows<const DETECT_ONLY: bool>(
        &mut self,
        model: &Model,
    ) {
        let mut contacts = Vec::new();
        let flex_data: Vec<_> = model
            .flexes
            .iter()
            .enumerate()
            .filter(|&(id, flex)| {
                flex.contact.masks != [0, 0]
                    && (self_collides(flex)
                        || model.flexes.iter().enumerate().any(|(other, candidate)| {
                            id != other && flex.contact.overlaps(candidate.contact.masks)
                        }))
            })
            .map(|(id, flex)| (id, flex, self.contact_elements(model, flex)))
            .collect();
        let trees: Vec<_> = flex_data
            .iter()
            .map(|(_, flex, elements)| {
                (model.midphase_enabled && !flex.collision_bvh.is_empty())
                    .then(|| ElementTree::new(flex, elements))
            })
            .collect();
        let mut candidates = Vec::new();

        for (i, (first_id, first, a)) in flex_data.iter().enumerate() {
            for (j, (second_id, second, b)) in flex_data.iter().enumerate().skip(i + 1) {
                if (model.ipc && first.info.dimension == 2 && second.info.dimension == 2)
                    || !first.contact.overlaps(second.contact.masks)
                    || !self.flexes_can_collide(model, [*first_id, *second_id])
                {
                    continue;
                }
                let mut parameters =
                    ContactParameters::combine(first.contact.material, second.contact.material);
                parameters.softness.margin =
                    model.contacts.overrides.margin(parameters.softness.margin);
                let radii = [first.info.radius, second.info.radius];
                let margin = parameters.softness.margin + parameters.gap;
                contacts.clear();
                let extent = |element: &Element, radius: f64| {
                    element
                        .rod_box
                        .map_or(radius, |cuboid| cuboid.geometry.half_size.xy().norm())
                };
                if let Some((first_tree, second_tree)) = trees[i].as_ref().zip(trees[j].as_ref()) {
                    tree_pair_candidates(
                        [first_tree, second_tree],
                        false,
                        [margin, margin],
                        &mut candidates,
                    );
                } else {
                    candidates = cross_collision_candidates(a, b, radii, margin, &extent);
                }
                for &[left, right] in &candidates {
                    collide_elements(model, &a[left], &b[right], radii, margin, |contact| {
                        contacts.push(([left, right], contact));
                    });
                }
                if contacts.len() > MAX_CONTACTS_PER_PAIR
                    && contact_reducible(first)
                    && contact_reducible(second)
                {
                    reduce_contacts(&mut contacts);
                }
                let passive =
                    !model.ipc && (first.uses_passive_contact() || second.uses_passive_contact());
                for &([left, right], contact) in &contacts {
                    self.add_element_contact::<DETECT_ONLY>(
                        model,
                        [&a[left], &b[right]],
                        [first, second],
                        parameters,
                        contact,
                        false,
                        passive,
                    );
                }
            }
        }

        for (i, (id, flex, elements)) in flex_data.iter().enumerate() {
            if (model.ipc && flex.info.dimension == 2)
                || !self_collides(flex)
                || !self.flexes_can_collide(model, [*id, *id])
            {
                continue;
            }
            let mut parameters =
                ContactParameters::combine(flex.contact.material, flex.contact.material);
            parameters.softness.margin = 0.;
            parameters.gap = 0.;
            let radii = [flex.info.radius; 2];
            let passive = !model.ipc && flex.uses_passive_contact();
            let mode = flex.contact.self_collision;
            let cell_midphase = mode == 4 && flex.interpolation;
            let has_tree = !flex.collision_bvh.is_empty();
            let tree_midphase = has_tree
                && (mode == 2 || (mode == 4 && flex.info.dimension == 3 && !cell_midphase));
            let mut collide = |one: &Element, two: &Element| {
                if flex.grid.as_ref().is_some_and(|grid| {
                    grid.neighboring_cells(&one.indices[..one.count], &two.indices[..two.count])
                }) {
                    return;
                }
                collide_elements(model, one, two, radii, 0., |contact| {
                    self.add_element_contact::<DETECT_ONLY>(
                        model,
                        [one, two],
                        [flex, flex],
                        parameters,
                        contact,
                        true,
                        passive,
                    );
                });
            };
            if !model.midphase_enabled || mode == 1 || (!has_tree && !cell_midphase) {
                for (i, one) in elements.iter().enumerate() {
                    for two in &elements[i + 1..] {
                        collide(one, two);
                    }
                }
            } else {
                let extent = flex
                    .rod_box_size()
                    .map_or(flex.info.radius, |[a, b]| (a * a + b * b).sqrt());
                if tree_midphase {
                    let margin = model.contacts.overrides.margin(2. * flex.contact.material.softness.margin);
                    let tree = trees[i].as_ref().unwrap();
                    tree_pair_candidates([tree, tree], true, [0., margin], &mut candidates);
                } else if let Some(grid) = flex.grid.as_ref().filter(|_| cell_midphase) {
                    cell_self_candidates(grid, elements, 2. * extent.max(flex.info.radius), &mut candidates);
                } else {
                    self_collision_candidates(elements, 2. * extent, &mut candidates);
                }
                for &[left, right] in &candidates {
                    collide(&elements[left], &elements[right]);
                }
            }
        }
    }

    fn contact_elements(&self, model: &Model, flex: &EdgeFlex) -> Vec<Element> {
        let vertices = &self.flex_positions[flex.info.vertices.clone()];
        let boxes = self.rod_boxes(model, flex);
        let count = flex.info.dimension as usize + 1;
        flex.elements
            .chunks_exact(count)
            .enumerate()
            .filter(|(id, _)| count < 4 || flex.layers[*id] < flex.contact.active_layers)
            .map(|(index, indices)| {
                let vertices = simplex_vertices(vertices, indices);
                let (min, max) = vertices[..count]
                    .iter()
                    .fold((vertices[0], vertices[0]), |(lo, hi), point| {
                        (lo.inf(point), hi.sup(point))
                    });
                let mut bodies = [None; 4];
                if flex.grid.is_none() {
                    for (body, &vertex) in bodies.iter_mut().zip(indices) {
                        *body = Some(flex.vertices[vertex].0);
                    }
                }
                let mut local = [0; 4];
                local[..count].copy_from_slice(indices);
                Element {
                    index,
                    rod_box: boxes.get(index).copied().flatten(),
                    vertices,
                    bodies,
                    indices: local,
                    count,
                    min,
                    max,
                }
            })
            .collect()
    }

    fn add_element_contact<const DETECT_ONLY: bool>(
        &mut self,
        model: &Model,
        elements: [&Element; 2],
        flexes: [&EdgeFlex; 2],
        parameters: ContactParameters,
        contact: Contact,
        self_collision: bool,
        passive_flex: bool,
    ) {
        let [first, second] = [0, 1].map(|i| elements[i].body_weights(flexes[i], contact.point));
        self.add_contact_input::<DETECT_ONLY>(
            model,
            ContactInput {
                custom_excluded: None,
                contact,
                speculative: false,
                sides: [&first, &second],
                objects: std::array::from_fn(|i| {
                    ContactObject::FlexElement(flexes[i], elements[i].index)
                }),
                parameters,
                tangent_hint: None,
                surface_velocity: (Vec3::zeros(), Vec3::zeros()),
                friction_reference: [0.; 2],
                self_collision,
                passive_flex,
                rods: std::array::from_fn(|i| {
                    flexes[i].elasticity.rod_chain.as_ref().map(|_| RodContact {
                        flex: flexes[i],
                        element: elements[i].index,
                        vertex: None,
                    })
                }),
            },
        );
    }
}

fn self_collides(flex: &EdgeFlex) -> bool {
    flex.contact.self_collision != 0
        && flex.contact.masks[0] & flex.contact.masks[1] != 0
        && !flex.is_rigid()
}

struct ElementTree<'a> {
    nodes: &'a [crate::mjb::FlexBvhNode],
    bounds: Vec<Option<(Vec3, Vec3)>>,
    element_indices: Vec<Option<usize>>,
}

impl<'a> ElementTree<'a> {
    fn new(flex: &'a EdgeFlex, elements: &[Element]) -> Self {
        use crate::mjb::FlexBvhNode::{Branch, Element as Leaf};
        let nodes = &flex.collision_bvh;
        let mut element_indices = vec![None; flex.layers.len()];
        for (index, element) in elements.iter().enumerate() {
            element_indices[element.index] = Some(index);
        }
        let radius = flex.rod_box_size().map_or(flex.info.radius, |[a, b]| {
            a.hypot(b).max(flex.info.radius)
        });
        let padding = Vec3::repeat(radius);
        let mut bounds = vec![None; nodes.len()];
        for (index, &node) in nodes.iter().enumerate().rev() {
            bounds[index] = match node {
                Leaf(element) => element_indices[element].map(|index| {
                    (elements[index].min - padding, elements[index].max + padding)
                }),
                Branch([left, right]) => match (bounds[left], bounds[right]) {
                    (Some((lo, hi)), Some((min, max))) => Some((lo.inf(&min), hi.sup(&max))),
                    (left, right) => left.or(right),
                },
            };
        }
        Self { nodes, bounds, element_indices }
    }
}

fn tree_pair_candidates(
    [first, second]: [&ElementTree<'_>; 2],
    self_collision: bool,
    [leaf_margin, branch_margin]: [f64; 2],
    candidates: &mut Vec<[usize; 2]>,
) {
    use crate::mjb::FlexBvhNode::{Branch, Element as Leaf};
    candidates.clear();
    let mut pending = vec![[0, 0]];
    while let Some([left, right]) = pending.pop() {
        let (Some((lo, hi)), Some((min, max))) = (first.bounds[left], second.bounds[right]) else {
            continue;
        };
        let nodes = (first.nodes[left], second.nodes[right]);
        let margin = if matches!(nodes, (Leaf(_), Leaf(_))) { leaf_margin } else { branch_margin };
        if (0..3).any(|axis| hi[axis] + margin < min[axis] || max[axis] + margin < lo[axis]) {
            continue;
        }
        match nodes {
            (Leaf(a), Leaf(b)) => {
                let a = first.element_indices[a].unwrap();
                let b = second.element_indices[b].unwrap();
                if !self_collision {
                    candidates.push([a, b]);
                } else if a != b {
                    candidates.push([a.min(b), a.max(b)]);
                }
            }
            (Branch([a, b]), Branch(_)) if self_collision && left == right => {
                pending.extend([[a, a], [a, b], [b, b]]);
            }
            (Branch(children), _) => pending.extend(children.map(|node| [node, right])),
            (_, Branch(children)) => pending.extend(children.map(|node| [left, node])),
        }
    }
    candidates.sort_unstable();
    candidates.dedup();
}

fn cell_self_candidates(
    grid: &crate::mjb::FlexGrid,
    elements: &[Element],
    distance: f64,
    candidates: &mut Vec<[usize; 2]>,
) {
    struct Cell {
        min: Vec3,
        max: Vec3,
        elements: Vec<usize>,
    }
    candidates.clear();
    let mut cells = std::collections::BTreeMap::new();
    for (index, element) in elements.iter().enumerate() {
        let id = grid.first_collision_cell(element.indices[0]);
        let cell = cells.entry(id).or_insert_with(|| Cell {
            min: element.min,
            max: element.max,
            elements: Vec::new(),
        });
        cell.min = cell.min.inf(&element.min);
        cell.max = cell.max.sup(&element.max);
        cell.elements.push(index);
    }
    let cells: Vec<_> = cells.into_iter().collect();
    for (i, (first_id, first)) in cells.iter().enumerate() {
        for (second_id, second) in &cells[i + 1..] {
            if (0..3).all(|axis| first_id[axis].abs_diff(second_id[axis]) <= 1)
                || (0..3).any(|axis| {
                    first.max[axis] + distance < second.min[axis]
                        || second.max[axis] + distance < first.min[axis]
                })
            {
                continue;
            }
            for &left in &first.elements {
                for &right in &second.elements {
                    if elements_in_range(&elements[left], &elements[right], distance) {
                        candidates.push([left.min(right), left.max(right)]);
                    }
                }
            }
        }
    }
    candidates.sort_unstable();
}

fn self_collision_candidates(
    elements: &[Element],
    distance: f64,
    candidates: &mut Vec<[usize; 2]>,
) {
    candidates.clear();
    if elements.len() < 2 {
        return;
    }
    let pad = distance * 0.5;
    let bounds: Vec<_> = elements
        .iter()
        .map(|element| {
            let center = 0.5 * (element.max + element.min);
            let radius = 0.5 * (element.max - element.min) + Vec3::repeat(pad);
            (center - radius, center + radius)
        })
        .collect();
    let (min, max) = bounds
        .iter()
        .fold((bounds[0].0, bounds[0].1), |(min, max), (lower, upper)| {
            (min.inf(lower), max.sup(upper))
        });
    let extent = max - min;
    let axis = if extent.x > extent.y && extent.x > extent.z {
        0
    } else if extent.y > extent.z {
        1
    } else {
        2
    };
    let mut endpoints = Vec::with_capacity(2 * elements.len());
    for (index, (lower, upper)) in bounds.iter().enumerate() {
        endpoints.push((lower[axis] as f32, false, index));
        endpoints.push((upper[axis] as f32, true, index));
    }
    // MuJoCo's SAP comparator orders every minimum before every maximum at an
    // equal primary-axis coordinate.
    endpoints.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let max_pairs = (elements.len() * (elements.len() - 1) / 2).min(1_000_000);
    let mut active = Vec::<usize>::new();
    for (_, is_max, index) in endpoints {
        if is_max {
            active.retain(|&other| other != index);
            continue;
        }
        for &other in &active {
            let secondary_overlap =
                (0..3)
                    .filter(|&dimension| dimension != axis)
                    .all(|dimension| {
                        bounds[index].0[dimension] <= bounds[other].1[dimension]
                            && bounds[other].0[dimension] <= bounds[index].1[dimension]
                    });
            if secondary_overlap {
                candidates.push([index.min(other), index.max(other)]);
                if candidates.len() == max_pairs {
                    candidates.sort_unstable();
                    return;
                }
            }
        }
        active.push(index);
    }
    candidates.sort_unstable();
}

fn elements_in_range(a: &Element, b: &Element, distance: f64) -> bool {
    (0..3)
        .all(|axis| a.max[axis] + distance >= b.min[axis] && b.max[axis] + distance >= a.min[axis])
}

// Sweep the expanded element bounds before narrowphase. Expanding each element by
// its own collision radius (and half the pair margin) is equivalent to the range
// check in `collide_elements`, while avoiding a full Cartesian product for sparse
// flex pairs.
fn cross_collision_candidates(
    a: &[Element],
    b: &[Element],
    radii: [f64; 2],
    margin: f64,
    extent: &impl Fn(&Element, f64) -> f64,
) -> Vec<[usize; 2]> {
    let axis = (0..3)
        .max_by(|&left, &right| {
            let span = |axis| {
                a.iter()
                    .chain(b)
                    .map(|element| element.max[axis])
                    .fold(f64::NEG_INFINITY, f64::max)
                    - a.iter()
                        .chain(b)
                        .map(|element| element.min[axis])
                        .fold(f64::INFINITY, f64::min)
            };
            span(left)
                .total_cmp(&span(right))
                .then_with(|| right.cmp(&left))
        })
        .unwrap_or(0);
    let pad_a = margin * 0.5;
    let pad_b = margin - pad_a;
    let expanded = |elements: &[Element], radius: f64, extra: f64| {
        elements
            .iter()
            .enumerate()
            .map(|(index, element)| {
                let pad = extent(element, radius) + extra;
                (index, element.min[axis] - pad, element.max[axis] + pad)
            })
            .collect::<Vec<_>>()
    };
    let left = expanded(a, radii[0], pad_a);
    let right = expanded(b, radii[1], pad_b);
    let mut order = (0..right.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|&i, &j| {
        left_bound(right[i])
            .total_cmp(&left_bound(right[j]))
            .then_with(|| i.cmp(&j))
    });
    let mut candidates = Vec::new();
    for (left_index, left_min, left_max) in left {
        for &right_order in &order {
            let (right_index, right_min, right_max) = right[right_order];
            if right_min > left_max {
                break;
            }
            if right_max < left_min {
                continue;
            }
            let one = &a[left_index];
            let two = &b[right_index];
            let distance = extent(one, radii[0]) + extent(two, radii[1]) + margin;
            if elements_in_range(one, two, distance) {
                candidates.push([left_index, right_index]);
            }
        }
    }
    candidates.sort_unstable();
    candidates
}

fn left_bound(value: (usize, f64, f64)) -> f64 {
    value.1
}

#[cfg(test)]
mod broadphase_tests {
    use super::*;

    #[test]
    fn cell_midphase_selects_overlapping_elements_from_non_neighboring_cells() {
        let model = Model::from_xml(
            r#"<mujoco><worldbody>
                <flexcomp name="soft" type="box" dim="3" count="7 3 3" spacing=".1 .1 .1"
                    dof="trilinear" cellcount="6 1 1"/>
            </worldbody></mujoco>"#,
            &crate::Assets::new(),
        ).unwrap();
        let grid = model.flexes[0].grid.as_ref().unwrap();
        let mut elements = [0, 1, 2, 4].map(|cell| {
            let mut item = element([0.; 3], [1.; 3]);
            item.indices[0] = (0..grid.coordinates.len())
                .find(|&vertex| grid.first_collision_cell(vertex)[0] == cell)
                .unwrap();
            item
        });
        elements[3].min = Vec3::repeat(3.);
        elements[3].max = Vec3::repeat(4.);
        let mut candidates = Vec::new();
        cell_self_candidates(grid, &elements, 0.1, &mut candidates);
        assert_eq!(candidates, [[0, 2]]);
    }

    #[cfg(feature = "native-bindings")]
    #[test]
    fn imported_self_collision_bvh_uses_compiled_leaf_elements() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        for (mode, after_edit) in [("bvh", 0), ("sap", 1), ("auto", 1), ("narrow", 1)] {
            let xml = format!(
                r#"<mujoco><worldbody>
                <flexcomp name="lines" type="direct" dim="1" radius=".02" mass=".1"
                    point="-.2 0 0 .2 0 0 0 -.2 .02 0 .2 .02 1 0 0 1.2 0 0"
                    element="0 1 2 3 4 5">
                    <contact selfcollide="{mode}"/>
                </flexcomp>
                </worldbody></mujoco>"#
            );
            let assets = crate::Assets::new();
            let mut bytes = NativeModel::from_xml(&xml, &assets).unwrap().to_hermetic_mjb().unwrap();
            let image = crate::mjb_bundle::File::read(&bytes).unwrap();
            let root = image.int("flex_bvhadr", 0).unwrap() as usize;
            let count = image.int("flex_bvhnum", 0).unwrap() as usize;
            let leaf = (root..root + count)
                .find(|&i| image.int("bvh_nodeid", i).unwrap() == 0)
                .unwrap();
            let offset = image.arrays["bvh_nodeid"].as_ptr() as usize
                - bytes.as_ptr() as usize + 4 * leaf;
            for expected in [1, after_edit] {
                let native = NativeModel::from_bytes("flex.mjb", &bytes, &assets).unwrap();
                let rust = crate::Model::from_bytes("flex.mjb", &bytes, &assets).unwrap();
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                native.forward().unwrap();
                rust.forward().unwrap();
                assert_eq!(native.ncon(), expected, "native, {mode}");
                assert_eq!(rust.ncon(), expected, "Rust, {mode}");
                bytes[offset..offset + 4].copy_from_slice(&2_i32.to_le_bytes());
            }
        }
    }

    #[cfg(feature = "native-bindings")]
    #[test]
    fn imported_flex_pair_midphase_uses_compiled_leaf_elements() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        for (flag, expected_after_edit) in [("", 0), (r#"midphase="disable""#, 1)] {
            let xml = format!(
                r#"<mujoco>
                <option><flag {flag}/></option>
                <worldbody>
                    <flexcomp name="a" type="direct" dim="1" radius=".02" mass=".1"
                        point="-.2 0 0 .2 0 0 1.2 0 0" element="0 1 1 2">
                        <contact selfcollide="none"/>
                    </flexcomp>
                    <flexcomp name="b" type="direct" dim="1" radius=".02" mass=".1"
                        point="0 -.2 .02 0 .2 .02" element="0 1">
                        <contact selfcollide="none"/>
                    </flexcomp>
                </worldbody>
                </mujoco>"#
            );
            let assets = crate::Assets::new();
            let mut bytes = NativeModel::from_xml(&xml, &assets).unwrap().to_hermetic_mjb().unwrap();
            let image = crate::mjb_bundle::File::read(&bytes).unwrap();
            let root = image.int("flex_bvhadr", 0).unwrap() as usize;
            let count = image.int("flex_bvhnum", 0).unwrap() as usize;
            let leaf = (root..root + count)
                .find(|&i| image.int("bvh_nodeid", i).unwrap() == 0)
                .unwrap();
            let offset = image.arrays["bvh_nodeid"].as_ptr() as usize
                - bytes.as_ptr() as usize + 4 * leaf;
            for expected in [1, expected_after_edit] {
                let native = NativeModel::from_bytes("flex.mjb", &bytes, &assets).unwrap();
                let rust = crate::Model::from_bytes("flex.mjb", &bytes, &assets).unwrap();
                let mut native = native.make_data().unwrap();
                let mut rust = rust.make_data().unwrap();
                native.forward().unwrap();
                rust.forward().unwrap();
                assert_eq!(native.ncon(), expected, "native, {flag}");
                assert_eq!(rust.ncon(), expected, "Rust, {flag}");
                bytes[offset..offset + 4].copy_from_slice(&1_i32.to_le_bytes());
            }
        }
    }

    fn element(min: [f64; 3], max: [f64; 3]) -> Element {
        let min = Vec3::from(min);
        let max = Vec3::from(max);
        Element {
            index: 0,
            rod_box: None,
            vertices: [min, max, Vec3::zeros(), Vec3::zeros()],
            bodies: [None; 4],
            indices: [0; 4],
            count: 2,
            min,
            max,
        }
    }

    #[test]
    #[cfg(feature = "native-bindings")]
    fn imported_rigid_flex_skips_self_collision() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let xml = r#"<mujoco>
            <worldbody>
                <body name="a" pos="-.2 0 0"><joint type="slide"/><inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
                <body name="b" pos=".2 0 0"><joint type="slide"/><inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
                <body name="c" pos="0 -.2 .02"><joint type="slide"/><inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
                <body name="d" pos="0 .2 .02"><joint type="slide"/><inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>
            </worldbody>
            <deformable>
                <flex name="lines" dim="1" body="a b c d" element="0 1 2 3" radius=".03">
                    <contact selfcollide="narrow"/>
                </flex>
            </deformable>
        </mujoco>"#;
        let assets = crate::Assets::new();
        let native = NativeModel::from_xml(xml, &assets).unwrap();
        let mut bytes = native.to_hermetic_mjb().unwrap();
        for expected in [1, 0] {
            let native = NativeModel::from_bytes("rigid.mjb", &bytes, &assets).unwrap();
            let rust = crate::Model::from_bytes("rigid.mjb", &bytes, &assets).unwrap();
            let mut native = native.make_data().unwrap();
            let mut rust = rust.make_data().unwrap();
            native.forward().unwrap();
            rust.forward().unwrap();
            assert_eq!(native.ncon(), expected);
            assert_eq!(rust.ncon(), expected);
            if expected == 1 {
                let image = crate::mjb_bundle::File::read(&bytes).unwrap();
                let offset =
                    image.arrays["flex_rigid"].as_ptr() as usize - bytes.as_ptr() as usize;
                bytes[offset] = 1;
            }
        }
    }

    #[test]
    fn cross_sweep_matches_cartesian_range_candidates_in_order() {
        let a = (0..40)
            .map(|i| {
                element(
                    [i as f64 * 3.0, (i % 5) as f64, 0.],
                    [i as f64 * 3.0 + 0.5, (i % 5) as f64 + 0.5, 0.5],
                )
            })
            .collect::<Vec<_>>();
        let b = (0..35)
            .map(|i| {
                element(
                    [i as f64 * 3.0 + 0.4, (i % 5) as f64, 0.],
                    [i as f64 * 3.0 + 0.9, (i % 5) as f64 + 0.5, 0.5],
                )
            })
            .collect::<Vec<_>>();
        let radii = [0.25, 0.4];
        let margin = 0.1;
        let extent = |_: &Element, radius| radius;
        let actual = cross_collision_candidates(&a, &b, radii, margin, &extent);
        let expected = a
            .iter()
            .enumerate()
            .flat_map(|(i, one)| {
                b.iter().enumerate().filter_map(move |(j, two)| {
                    elements_in_range(one, two, radii[0] + radii[1] + margin).then_some([i, j])
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        assert!(actual.len() < a.len() * b.len());
    }
}

fn collide_elements(
    model: &Model,
    a: &Element,
    b: &Element,
    radii: [f64; 2],
    margin: f64,
    mut add: impl FnMut(Contact),
) {
    // Elements sharing an attachment body are filtered before narrow phase.
    if a.bodies().any(|body| b.bodies().any(|other| other == body)) {
        return;
    }
    let extents = [a, b].map(|element| {
        element
            .rod_box
            .map(|cuboid| cuboid.geometry.half_size.xy().norm())
    });
    let distance = extents[0].unwrap_or(radii[0]) + extents[1].unwrap_or(radii[1]) + margin;
    if !elements_in_range(a, b, distance) {
        return;
    }
    if a.count == 2 && b.count == 2 {
        match (a.rod_box, b.rod_box) {
            (Some(one), Some(two)) => {
                collide_rod_box(
                    Shape::Box,
                    &one.geometry.pose,
                    one.geometry.half_size,
                    &two.geometry,
                    margin,
                    add,
                );
                return;
            }
            (Some(one), None) => {
                box_segment(
                    [b.vertices[1], b.vertices[0]],
                    radii[1],
                    &one.geometry.pose,
                    one.geometry.half_size,
                    margin,
                    add,
                );
                return;
            }
            (None, Some(two)) => {
                box_segment(
                    [a.vertices[1], a.vertices[0]],
                    radii[0],
                    &two.geometry.pose,
                    two.geometry.half_size,
                    margin,
                    |mut contact| {
                        contact.normal = -contact.normal;
                        add(contact);
                    },
                );
                return;
            }
            (None, None) => {}
        }
        // The analytical line contact uses the opposite endpoint order to the convex support map.
        capsule_capsule(
            [a.vertices[1], a.vertices[0]],
            [b.vertices[1], b.vertices[0]],
            radii,
            margin,
            add,
        );
    } else {
        let vertices = [a.vertices(), b.vertices()];
        let contact = if model.nativeccd_enabled {
            rounded_element_contact(vertices, radii, margin)
        } else {
            let centers = [a, b].map(|element| (element.min + element.max) * 0.5);
            legacy_ccd::element_pair_contact(model, vertices, centers, radii, margin)
        };
        if let Some(contact) = contact {
            add(contact);
        }
    }
}
