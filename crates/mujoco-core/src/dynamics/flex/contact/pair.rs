use super::{
    Contact, ContactInput, ContactParameters, Data, MAX_CONTACTS_PER_PAIR, Model, RodContact, Vec3,
    capsule::capsule_capsule, contact_reducible, convex::rounded_element_contact,
    flex_body_weights, reduce_contacts, simplex_vertices, simplex_weights,
};
use crate::{
    FlexBox, Shape,
    collision::{box_segment, collide_rod_box, legacy_ccd},
    dynamics::sensors::ContactObject,
    mjb::EdgeFlex,
};

struct Element {
    index: usize,
    rod_box: Option<FlexBox>,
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
    pub(in crate::dynamics) fn add_flex_pair_rows(&mut self, model: &Model) {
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

        for (i, (first_id, first, a)) in flex_data.iter().enumerate() {
            for (second_id, second, b) in &flex_data[i + 1..] {
                if (model.ipc && first.info.dimension == 2 && second.info.dimension == 2)
                    || !first.contact.overlaps(second.contact.masks)
                    || !self.flexes_can_collide([*first_id, *second_id])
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
                for (left, one) in a.iter().enumerate() {
                    for (right, two) in b.iter().enumerate() {
                        collide_elements(model, one, two, radii, margin, |contact| {
                            contacts.push(([left, right], contact));
                        });
                    }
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
                    self.add_element_contact(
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

        let mut candidates = Vec::new();
        for (id, flex, elements) in &flex_data {
            if (model.ipc && flex.info.dimension == 2)
                || !self_collides(flex)
                || !self.flexes_can_collide([*id, *id])
            {
                continue;
            }
            let mut parameters =
                ContactParameters::combine(flex.contact.material, flex.contact.material);
            parameters.softness.margin = 0.;
            parameters.gap = 0.;
            let radii = [flex.info.radius; 2];
            let passive = !model.ipc && flex.uses_passive_contact();
            let mut collide = |one: &Element, two: &Element| {
                if flex.grid.as_ref().is_some_and(|grid| {
                    grid.neighboring_cells(&one.indices[..one.count], &two.indices[..two.count])
                }) {
                    return;
                }
                collide_elements(model, one, two, radii, 0., |contact| {
                    self.add_element_contact(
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
            if !model.midphase_enabled || flex.contact.self_collision == 1 {
                for (i, one) in elements.iter().enumerate() {
                    for two in &elements[i + 1..] {
                        collide(one, two);
                    }
                }
            } else {
                let extent = flex
                    .rod_box_size()
                    .map_or(flex.info.radius, |[a, b]| a.hypot(b));
                self_collision_candidates(elements, 2. * extent, &mut candidates);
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

    fn add_element_contact(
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
        self.add_contact_input(
            model,
            ContactInput {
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

fn self_collision_candidates(
    elements: &[Element],
    distance: f64,
    candidates: &mut Vec<[usize; 2]>,
) {
    candidates.clear();
    if elements.len() < 2 {
        return;
    }
    let (min, max) = elements
        .iter()
        .fold((elements[0].min, elements[0].max), |(min, max), element| {
            (min.inf(&element.min), max.sup(&element.max))
        });
    let extent = max - min;
    let axis = extent.iamax();
    let mut sorted: Vec<_> = (0..elements.len()).collect();
    sorted.sort_unstable_by(|&a, &b| elements[a].min[axis].total_cmp(&elements[b].min[axis]));
    for (i, &a) in sorted.iter().enumerate() {
        let limit = elements[a].max[axis] + distance;
        for &b in &sorted[i + 1..] {
            if elements[b].min[axis] > limit {
                break;
            }
            if elements_in_range(&elements[a], &elements[b], distance) {
                candidates.push([a.min(b), a.max(b)]);
            }
        }
    }
    candidates.sort_unstable();
}

fn elements_in_range(a: &Element, b: &Element, distance: f64) -> bool {
    (0..3)
        .all(|axis| a.max[axis] + distance >= b.min[axis] && b.max[axis] + distance >= a.min[axis])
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
    let extents = [a, b].map(|element| element.rod_box.map(|cuboid| cuboid.half_size.xy().norm()));
    let distance = extents[0].unwrap_or(radii[0]) + extents[1].unwrap_or(radii[1]) + margin;
    if !elements_in_range(a, b, distance) {
        return;
    }
    if a.count == 2 && b.count == 2 {
        match (a.rod_box, b.rod_box) {
            (Some(one), Some(two)) => {
                collide_rod_box(Shape::Box, &one.pose, one.half_size, &two, margin, add);
                return;
            }
            (Some(one), None) => {
                box_segment(
                    [b.vertices[1], b.vertices[0]],
                    radii[1],
                    &one.pose,
                    one.half_size,
                    margin,
                    add,
                );
                return;
            }
            (None, Some(two)) => {
                box_segment(
                    [a.vertices[1], a.vertices[0]],
                    radii[0],
                    &two.pose,
                    two.half_size,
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
