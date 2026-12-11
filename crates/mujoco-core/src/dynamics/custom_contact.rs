use super::{
    Contact, ContactInput, ContactParameters, Data, Model, RodContact, Softness, Vec3,
    sensors::ContactObject,
};
use crate::{ContactSide, ContactSpec};

// MuJoCo 4.0.1's double-precision mjContact occupies 608 arena bytes.
pub(super) const CONTACT_ARENA_BYTES: usize = 608;

#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
const _: () = assert!(CONTACT_ARENA_BYTES == std::mem::size_of::<crate::native_ffi::mjContact>());

impl Data {
    pub(super) fn contact_element_weights(
        &self,
        flex: &crate::mjb::EdgeFlex,
        element: usize,
        point: Vec3,
        excluded_vertex: Option<usize>,
    ) -> Vec<(usize, f64)> {
        use super::flex::contact::{flex_body_weights, simplex_vertices, simplex_weights};
        let stride = flex.info.dimension as usize + 1;
        let mut vertices = [0; 4];
        let mut count = 0;
        for &vertex in &flex.elements[element * stride..(element + 1) * stride] {
            if Some(vertex) != excluded_vertex {
                vertices[count] = vertex;
                count += 1;
            }
        }
        let vertices = &vertices[..count];
        let simplex = simplex_vertices(&self.flex_positions[flex.info.vertices.clone()], vertices);
        let weights = simplex_weights(point, &simplex[..count]);
        flex_body_weights(flex, vertices, &weights)
    }

    pub(super) fn arena_contact_capacity(model: &Model) -> Option<usize> {
        model.arena_memory.map(|bytes| bytes / CONTACT_ARENA_BYTES)
    }

    pub(crate) fn add_contact(
        &mut self,
        model: &Model,
        spec: ContactSpec,
    ) -> Result<usize, String> {
        let asleep = |body| {
            !spec.excluded
                && self.sleep.as_ref().is_some_and(|sleep| sleep.body_asleep(model, body))
        };
        for side in spec.sides {
            let valid = match side {
                ContactSide::Geom(id) => model.geoms.get(id).is_some_and(|g| !asleep(g.body)),
                ContactSide::FlexVertex { flex, vertex } => {
                    model.flexes.get(flex).is_some_and(|f| {
                        vertex < f.info.vertices.len()
                            && !f.grid.as_ref().map_or_else(
                                || asleep(f.vertices[vertex].0),
                                |grid| grid.nodes.iter().any(|&(body, _)| asleep(body)),
                            )
                    })
                }
                ContactSide::FlexElement { flex, element } => {
                    model.flexes.get(flex).is_some_and(|f| {
                        let stride = f.info.dimension as usize + 1;
                        element < f.elements.len() / stride
                            && !f.grid.as_ref().map_or_else(
                                || f.elements[element * stride..(element + 1) * stride]
                                    .iter()
                                    .any(|&v| asleep(f.vertices[v].0)),
                                |grid| grid.nodes.iter().any(|&(body, _)| asleep(body)),
                            )
                    })
                }
            };
            if !valid {
                return Err("Invalid or sleeping contact side".into());
            }
        }
        let loads = std::mem::take(&mut self.contact_loads);
        self.clear_constraint_rows();
        self.contact_loads = loads;
        self.clear_contact_constraint_rows();
        let id = self.contact_loads.len();
        if Self::arena_contact_capacity(model).is_some_and(|capacity| id >= capacity) {
            self.record_warning(crate::WarningKind::ContactFull, id as i32);
            return Err("Contact buffer full".into());
        }
        self.custom_contacts.push(spec);
        self.visit_custom_contact::<true>(model, spec);
        Ok(id)
    }

    pub(super) fn visit_custom_contact<const DETECT_ONLY: bool>(
        &mut self,
        model: &Model,
        spec: ContactSpec,
    ) {
        use super::flex::contact::flex_body_weights;
        let point = Vec3::from(spec.position);
        let [normal, tangent, bitangent] = spec.frame.map(Vec3::from);
        let [(a, wa, ra), (b, wb, rb)] = [0, 1].map(|i| match spec.sides[i] {
            ContactSide::Geom(id) => (
                ContactObject::Geom(id),
                vec![(model.geoms[id].body, 1.)],
                None,
            ),
            ContactSide::FlexVertex { flex, vertex } => {
                let f = &model.flexes[flex];
                let rod = f
                    .elasticity
                    .rod_chain
                    .as_ref()
                    .and_then(|c| c.vertex_elements[vertex])
                    .map(|element| RodContact {
                        flex: f,
                        element,
                        vertex: Some(vertex),
                    });
                (
                    ContactObject::FlexVertex(f, vertex),
                    flex_body_weights(f, &[vertex], &[1.]),
                    rod,
                )
            }
            ContactSide::FlexElement { flex, element } => {
                let f = &model.flexes[flex];
                let rod = f.elasticity.rod_chain.as_ref().map(|_| RodContact {
                    flex: f,
                    element,
                    vertex: None,
                });
                (
                    ContactObject::FlexElement(f, element),
                    self.contact_element_weights(
                        f,
                        element,
                        point,
                        spec.sides[1 - i].vertex_in_flex(flex),
                    ),
                    rod,
                )
            }
        });
        let [u, v, w] = spec.surface_velocity;
        let passive_flex = !model.ipc
            && [a, b].iter().any(|obj| match obj {
                ContactObject::Geom(_) => false,
                ContactObject::FlexElement(f, _) | ContactObject::FlexVertex(f, _) => {
                    f.uses_passive_contact()
                }
            })
            && [a, b].iter().all(|obj| match obj {
                ContactObject::Geom(id) => model.bodies[model.geoms[*id].body].weld == 0,
                _ => true,
            });
        self.add_contact_input::<DETECT_ONLY>(
            model,
            ContactInput {
                custom_excluded: Some(spec.excluded),
                contact: Contact {
                    point,
                    normal,
                    distance: spec.distance,
                },
                speculative: true,
                sides: [&wa, &wb],
                objects: [a, b],
                parameters: ContactParameters {
                    dimension: spec.dimension as u32,
                    softness: Softness {
                        reference: spec.solref,
                        impedance: spec.solimp,
                        margin: spec.include_margin,
                    },
                    friction: spec.friction,
                    gap: 0.,
                    adhesion: spec.adhesion,
                },
                tangent_hint: Some(tangent),
                surface_velocity: (u * tangent + v * bitangent, w * normal),
                friction_reference: spec.solreffriction,
                self_collision: false,
                passive_flex,
                rods: [ra, rb],
            },
        );
    }
}
