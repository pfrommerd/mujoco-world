//! Discrete elastic rod chains with material frames and torsional degrees of freedom.

use std::f64::consts::TAU;

use nalgebra::{Matrix3, Translation3, UnitQuaternion, Vector2};

use super::{Data, Model, Vec3, rod::binormal};
use crate::mjb::{EdgeFlex, RodBend, RodBendKind, RodChain, RodReference};
use crate::mjcf::Pose;
use crate::{collision::Contact, dynamics::RodContact};

const EPSILON: f64 = 1e-15;

#[derive(Clone, Copy)]
struct Frame {
    tangent: Vec3,
    normal: Vec3,
}

impl Frame {
    fn from_tangent(tangent: Vec3) -> Self {
        let seed = if tangent.y.abs() < 0.5 {
            Vec3::y()
        } else {
            Vec3::z()
        };
        Self {
            tangent,
            normal: (seed - tangent.dot(&seed) * tangent).normalize(),
        }
    }

    fn transport(self, tangent: Vec3) -> Option<Self> {
        let denominator = 1. + self.tangent.dot(&tangent);
        if denominator < EPSILON {
            return None;
        }
        let normal =
            self.normal - (self.normal.dot(&tangent) / denominator) * (self.tangent + tangent);
        Some(Self {
            tangent,
            normal: normal.normalize(),
        })
    }

    fn binormal(self) -> Vec3 {
        self.tangent.cross(&self.normal)
    }
}

struct Edge {
    frame: Frame,
    previous_tangent: Vec3,
    anchored: bool,
    length: f64,
}

struct Frames {
    edges: Vec<Edge>,
    twist: Vec<f64>,
    end_bodies: [usize; 2],
}

pub(super) struct ChainHinge {
    pub vertices: [usize; 3],
    pub jacobian: [Matrix3<f64>; 3],
    pub stiffness: Matrix3<f64>,
    pub damping: Matrix3<f64>,
    pub twist_row: [Vec3; 3],
    pub twist_stiffness: f64,
    pub angle_stiffness: [f64; 2],
    gradient: Vec3,
    angle_gradient: [f64; 2],
    twist_force: f64,
}

impl Data {
    pub(in crate::dynamics) fn adjust_rod_contact(
        &mut self,
        model: &Model,
        rod: RodContact<'_>,
        contact: Contact,
        sign: f64,
    ) {
        let Some(chain) = &rod.flex.elasticity.rod_chain else {
            return;
        };
        let Some((edge, orientation)) = chain.elements[rod.element] else {
            return;
        };
        let vertices = &rod.flex.elements[2 * rod.element..2 * rod.element + 2];
        let points = &self.flex_positions[rod.flex.info.vertices.clone()];
        let [a, b] = [points[vertices[0]], points[vertices[1]]];
        let segment = b - a;
        let length = segment.norm();
        if length < EPSILON {
            return;
        }
        let tangent = segment / length;
        let (weight, arm) = if let Some(vertex) = rod.vertex {
            let second = vertex == vertices[1];
            let endpoint = if second { b } else { a };
            (
                if second { 1. } else { 0. },
                contact.point - endpoint + sign * 0.5 * contact.distance * contact.normal,
            )
        } else {
            let weight = ((contact.point - a).dot(&tangent) / length).clamp(0., 1.);
            (weight, contact.point - (a + weight * segment))
        };
        let axial = arm.dot(&tangent);
        let roll = tangent.cross(&(arm - axial * tangent));
        if let Some(joint) = chain.joints[edge] {
            let field = &mut self.field[model.joints[joint].dof];
            field.0 += sign * orientation * roll;
            field.1 += sign * orientation * tangent;
        }
        let bodies = [
            rod.flex.vertices[vertices[0]].0,
            rod.flex.vertices[vertices[1]].0,
        ];
        if bodies[0] == bodies[1] {
            return;
        }
        let start = rod.flex.elasticity.plastic_address.unwrap() + 6 * edge;
        let previous = Vec3::from_column_slice(&self.plastic[start..start + 3]);
        let normal = Vec3::from_column_slice(&self.plastic[start + 3..start + 6]);
        let chain_tangent = orientation * tangent;
        let denominator = length * (1. + previous.dot(&chain_tangent));
        let ref_twist = if denominator >= EPSILON
            && previous.norm_squared() > 0.25
            && normal.norm_squared() > 0.25
        {
            -previous.cross(&chain_tangent) / denominator
        } else {
            Vec3::zeros()
        };
        for (endpoint, point) in [a, b].into_iter().enumerate() {
            let weight = if endpoint == 0 { 1. - weight } else { weight };
            let shift = if endpoint == 0 { -sign } else { sign };
            let remaining = contact.point - point;
            for &dof in &model.bodies[bodies[endpoint]].ancestors {
                let (linear, angular) = self.jacobian_column(dof, point);
                let rotation = shift * ref_twist.dot(&linear);
                let field = &mut self.field[dof];
                field.0 -= sign * weight * angular.cross(&remaining);
                field.0 += (shift / length) * (axial * linear - arm.dot(&linear) * tangent)
                    + rotation * roll;
                field.1 -= sign * weight * angular;
                field.1 += (shift / length) * tangent.cross(&linear) + rotation * tangent;
            }
        }
    }

    pub(crate) fn initialize_rod_references(model: &mut Model) {
        if !model
            .flexes
            .iter()
            .any(|flex| flex.elasticity.rod_chain.is_some())
        {
            return;
        }
        let poses = model.reference_body_poses();
        for flex in &mut model.flexes {
            if let Some(chain) = &mut flex.elasticity.rod_chain {
                chain.reference =
                    rod_reference(&poses, &flex.vertices, &flex.elasticity.rod, chain);
            }
        }
    }

    fn rod_edge(
        &self,
        chain: &RodChain,
        state: &[f64],
        i: usize,
        segment: Vec3,
        previous: Option<Frame>,
    ) -> Option<Edge> {
        let reference = chain.reference.as_ref()?;
        let end_bodies = reference.bodies;
        let [tangent, normal] = reference.world_root;
        let root = Frame { tangent, normal };
        let last = chain.joints.len();
        let length = segment.norm();
        if length < EPSILON {
            return None;
        }
        let tangent = segment / length;
        let end = if i == 0 && chain.clamped[0] {
            Some(0)
        } else if i + 1 == last && chain.clamped[1] {
            Some(1)
        } else {
            None
        };
        let (frame, previous_tangent, anchored) = if let Some(end) = end {
            let rotation = self.body_poses[end_bodies[end]].rotation;
            let [tangent_local, normal_local] = reference.local_ends[end];
            let anchor = Frame {
                tangent: rotation * tangent_local,
                normal: rotation * normal_local,
            };
            (anchor.transport(tangent)?, anchor.tangent, true)
        } else {
            let prior = Frame {
                tangent: Vec3::from_column_slice(&state[6 * i..6 * i + 3]),
                normal: Vec3::from_column_slice(&state[6 * i + 3..6 * i + 6]),
            };
            let prev = (prior.tangent.norm_squared() > 0.25 && prior.normal.norm_squared() > 0.25)
                .then(|| prior.transport(tangent))
                .flatten();
            if let Some(frame) = prev {
                (frame, prior.tangent, true)
            } else {
                let from = if i == 0 { root } else { previous? };
                let frame = from
                    .transport(tangent)
                    .unwrap_or_else(|| Frame::from_tangent(tangent));
                (frame, tangent, false)
            }
        };
        Some(Edge {
            frame,
            previous_tangent,
            anchored,
            length,
        })
    }

    pub(crate) fn rod_boxes(&self, model: &Model, flex: &EdgeFlex) -> Vec<Option<crate::FlexBox>> {
        let Some(chain) = &flex.elasticity.rod_chain else {
            return Vec::new();
        };
        let Some([major, minor]) = flex.rod_box_size() else {
            return Vec::new();
        };
        let start = flex.elasticity.plastic_address.unwrap();
        let state = &self.plastic[start..start + chain.state_size()];
        let points = &self.flex_positions[flex.info.vertices.clone()];
        let mut previous = None;
        let edges: Vec<_> = chain
            .vertices
            .windows(2)
            .enumerate()
            .map(|(i, vertices)| {
                let a = points[vertices[0]];
                let b = points[vertices[1]];
                let edge = self.rod_edge(chain, state, i, b - a, previous);
                previous = edge.as_ref().map(|edge| edge.frame);
                edge.map(|edge| ((a + b) * 0.5, edge))
            })
            .collect();
        chain
            .elements
            .iter()
            .map(|&element| {
                let (index, sign) = element?;
                let (center, edge) = edges[index].as_ref()?;
                let frame = edge.frame;
                let angle = chain.joints[index].map_or(0., |joint| {
                    let position = model.joints[joint].qpos;
                    self.qpos[position] - model.qpos0[position]
                });
                let (sine, cosine) = angle.sin_cos();
                let normal = frame.normal;
                let binormal = frame.binormal();
                let rotation = Matrix3::from_columns(&[
                    cosine * normal + sine * binormal,
                    sign * (-sine * normal + cosine * binormal),
                    sign * frame.tangent,
                ]);
                Some(crate::FlexBox {
                    pose: Pose::from_parts(
                        Translation3::from(*center),
                        UnitQuaternion::from_matrix(&rotation),
                    ),
                    half_size: Vec3::new(major, minor, edge.length * 0.5),
                })
            })
            .collect()
    }

    fn rod_frames(&self, flex: &EdgeFlex, chain: &RodChain) -> Option<Frames> {
        let end_bodies = chain.reference.as_ref()?.bodies;
        let last = chain.joints.len();
        let state_start = flex.elasticity.plastic_address?;
        let state = &self.plastic[state_start..state_start + chain.state_size()];
        let points = &self.flex_positions[flex.info.vertices.clone()];
        let mut edges = Vec::<Edge>::with_capacity(last);
        for (i, vertices) in chain.vertices.windows(2).enumerate() {
            let segment = points[vertices[1]] - points[vertices[0]];
            edges.push(self.rod_edge(
                chain,
                state,
                i,
                segment,
                edges.last().map(|edge| edge.frame),
            )?);
        }
        let mut twist = Vec::with_capacity(last - 1);
        for (i, adjacent) in edges.windows(2).enumerate() {
            let from = adjacent[0].frame.transport(adjacent[1].frame.tangent)?;
            let target = adjacent[1].frame.normal;
            let mut angle = target.dot(&from.binormal()).atan2(target.dot(&from.normal));
            if adjacent[0].anchored && adjacent[1].anchored {
                angle -= TAU * ((angle - state[6 * last + i]) / TAU).round();
            }
            twist.push(angle);
        }
        Some(Frames {
            edges,
            twist,
            end_bodies,
        })
    }

    fn chain_hinges(
        &self,
        model: &Model,
        flex: &EdgeFlex,
        chain: &RodChain,
        frames: &Frames,
    ) -> Option<Vec<ChainHinge>> {
        let reference = chain.reference.as_ref()?;
        let angles: Vec<_> = chain
            .joints
            .iter()
            .map(|&id| {
                id.map_or(0., |id| {
                    let position = model.joints[id].qpos;
                    self.qpos[position] - model.qpos0[position]
                })
            })
            .collect();
        let points = &self.flex_positions[flex.info.vertices.clone()];
        flex.elasticity
            .rod
            .iter()
            .enumerate()
            .map(|(i, hinge)| {
                let RodBendKind::Single {
                    stiffness,
                    anisotropy,
                    torsion,
                    ..
                } = hinge.kind
                else {
                    return None;
                };
                let [k1, k2] = [stiffness, stiffness + anisotropy];
                let (kb, jacobian) = binormal(hinge.vertices.map(|v| points[v]))?;
                let mut term = ChainHinge {
                    vertices: hinge.vertices,
                    jacobian,
                    stiffness: Matrix3::zeros(),
                    damping: Matrix3::zeros(),
                    gradient: Vec3::zeros(),
                    angle_gradient: [0.; 2],
                    angle_stiffness: [0.; 2],
                    twist_stiffness: 2. * torsion,
                    twist_force: 2. * torsion * (angles[i + 1] - angles[i] + frames.twist[i]),
                    twist_row: [Vec3::zeros(); 3],
                };
                let [left, right] = [
                    kb / (2. * frames.edges[i].length),
                    kb / (2. * frames.edges[i + 1].length),
                ];
                term.twist_row = [-left, left - right, right];
                for side in 0..2 {
                    let frame = frames.edges[i + side].frame;
                    let (sine, cosine) = angles[i + side].sin_cos();
                    let normal = cosine * frame.normal + sine * frame.binormal();
                    let binormal = -sine * frame.normal + cosine * frame.binormal();
                    let w = Vector2::new(kb.dot(&normal), kb.dot(&binormal));
                    let delta = w - reference.curvature[i];
                    let n = normal * normal.transpose();
                    let b = binormal * binormal.transpose();
                    term.gradient += k1 * delta.x * normal + k2 * delta.y * binormal;
                    term.stiffness += k1 * n + k2 * b;
                    term.damping += (k1 * k2).sqrt() * n + k2 * b;
                    term.angle_gradient[side] = k1 * delta.x * w.y - k2 * delta.y * w.x;
                    term.angle_stiffness[side] = (k1 * (w.y * w.y - delta.x * w.x)
                        + k2 * (w.x * w.x - delta.y * w.y))
                        .max(0.);
                }
                if let Some(direction) = unit(kb) {
                    term.damping = direction.dot(&(term.damping * direction))
                        * direction
                        * direction.transpose();
                }
                Some(term)
            })
            .collect()
    }

    pub(super) fn rod_chain_hinges(
        &self,
        model: &Model,
        flex: &EdgeFlex,
        chain: &RodChain,
    ) -> Option<Vec<ChainHinge>> {
        let frames = self.rod_frames(flex, chain)?;
        self.chain_hinges(model, flex, chain, &frames)
    }

    pub(super) fn flex_rod_chain(&mut self, model: &Model, flex: &EdgeFlex, damping: f64) -> bool {
        let chain = flex.elasticity.rod_chain.as_ref().unwrap();
        let Some(frames) = self.rod_frames(flex, chain) else {
            return false;
        };
        let Some(hinges) = self.chain_hinges(model, flex, chain, &frames) else {
            return false;
        };
        let mut angle_gradient = vec![0.; chain.joints.len()];
        for (i, term) in hinges.iter().enumerate() {
            if model.springs_enabled {
                angle_gradient[i] += term.angle_gradient[0] - term.twist_force;
                angle_gradient[i + 1] += term.angle_gradient[1] + term.twist_force;
                for j in 0..3 {
                    let force = -term.jacobian[j].transpose() * term.gradient
                        - term.twist_force * term.twist_row[j];
                    self.add_flex_vertex_force(model, flex, term.vertices[j], force);
                }
            }
            if damping == 0. {
                continue;
            }
            let velocities = term.vertices.map(|v| {
                let position = self.flex_positions[flex.info.vertices.start + v];
                self.flex_vertex_velocity(model, flex, v, position, &self.qvel)
            });
            let bend_rate: Vec3 = (0..3).map(|j| term.jacobian[j] * velocities[j]).sum();
            let drag = damping * term.damping * bend_rate;
            for j in 0..3 {
                self.add_flex_vertex_force(
                    model,
                    flex,
                    term.vertices[j],
                    -term.jacobian[j].transpose() * drag,
                );
            }
            if term.twist_stiffness > 0.
                && (chain.joints[i].is_some() || chain.joints[i + 1].is_some())
            {
                let mut twist_rate: f64 =
                    (0..3).map(|j| term.twist_row[j].dot(&velocities[j])).sum();
                for (side, sign) in [(0, -1.), (1, 1.)] {
                    let e = i + side;
                    if let Some(joint) = chain.joints[e] {
                        twist_rate += sign * self.qvel[model.joints[joint].dof];
                    } else if let Some(body) = clamped_body(chain, &frames, e) {
                        twist_rate += sign
                            * self.motion[body]
                                .angular
                                .dot(&frames.edges[e].frame.tangent);
                    }
                }
                let torque = damping * term.twist_stiffness * twist_rate;
                for j in 0..3 {
                    self.add_flex_vertex_force(
                        model,
                        flex,
                        term.vertices[j],
                        -torque * term.twist_row[j],
                    );
                }
                for (side, sign) in [(0, 1.), (1, -1.)] {
                    let e = i + side;
                    if let Some(joint) = chain.joints[e] {
                        self.passive[model.joints[joint].dof] += sign * torque;
                    } else if let Some(body) = clamped_body(chain, &frames, e) {
                        self.add_rod_torque(
                            model,
                            body,
                            sign * torque * frames.edges[e].frame.tangent,
                        );
                    }
                }
            }
        }
        if model.springs_enabled {
            for (e, (edge, gradient)) in frames.edges.iter().zip(angle_gradient).enumerate() {
                let denominator = 1. + edge.previous_tangent.dot(&edge.frame.tangent);
                if denominator >= EPSILON {
                    let direction = edge.previous_tangent.cross(&edge.frame.tangent);
                    let force = -gradient / (edge.length * denominator) * direction;
                    self.add_flex_vertex_force(model, flex, chain.vertices[e], force);
                    self.add_flex_vertex_force(model, flex, chain.vertices[e + 1], -force);
                }
                if let Some(joint) = chain.joints[e] {
                    self.passive[model.joints[joint].dof] -= gradient;
                } else if let Some(body) = clamped_body(chain, &frames, e) {
                    let axis = edge.previous_tangent + edge.frame.tangent;
                    self.add_rod_torque(model, body, (-gradient / denominator) * axis);
                }
            }
        }
        true
    }

    fn add_rod_torque(&mut self, model: &Model, body: usize, torque: Vec3) {
        for &dof in &model.bodies[body].ancestors {
            self.passive[dof] += self.jacobian_column(dof, Vec3::zeros()).1.dot(&torque);
        }
    }

    pub(in crate::dynamics) fn advance_rod_frames(&mut self, model: &Model) {
        for flex in &model.flexes {
            let Some(chain) = &flex.elasticity.rod_chain else {
                continue;
            };
            let Some(frames) = self.rod_frames(flex, chain) else {
                continue;
            };
            let start = flex.elasticity.plastic_address.unwrap();
            let state = &mut self.plastic[start..start + chain.state_size()];
            for (i, edge) in frames.edges.iter().enumerate() {
                state[6 * i..6 * i + 3].copy_from_slice(edge.frame.tangent.as_slice());
                state[6 * i + 3..6 * i + 6].copy_from_slice(edge.frame.normal.as_slice());
            }
            state[6 * chain.joints.len()..].copy_from_slice(&frames.twist);
        }
    }
}

fn rod_reference(
    rest_poses: &[Pose],
    attachments: &[(usize, Vec3)],
    hinges: &[RodBend],
    chain: &RodChain,
) -> Option<RodReference> {
    let rest_points: Vec<_> = chain
        .vertices
        .iter()
        .map(|&vertex| {
            let (body, offset) = attachments[vertex];
            rest_poses[body].transform_point(&offset.into()).coords
        })
        .collect();
    let last = chain.vertices.len() - 1;
    let end_bodies = [
        attachments[chain.vertices[0]].0,
        attachments[chain.vertices[last]].0,
    ];
    let root_rotation = rest_poses[end_bodies[0]].rotation;
    let local_tangent = root_rotation.inverse() * unit(rest_points[1] - rest_points[0])?;
    let mut root = Frame::from_tangent(local_tangent);
    if chain.quarter_turn {
        root.normal = root.binormal();
    }
    root = Frame {
        tangent: root_rotation * root.tangent,
        normal: root_rotation * root.normal,
    };
    let mut reference_curvature = Vec::with_capacity(last - 1);
    let mut rest = root;
    for (i, points) in rest_points.windows(3).enumerate() {
        let [a, b, c] = points.try_into().unwrap();
        let curved =
            matches!(hinges[i].kind, RodBendKind::Single { curvature, .. } if curvature > 0.);
        let curvature = if curved {
            let (kb, _) = binormal([a, b, c])?;
            Vector2::new(kb.dot(&rest.normal), kb.dot(&rest.binormal()))
        } else {
            Vector2::zeros()
        };
        reference_curvature.push(curvature);
        rest = rest.transport(unit(c - b)?)?;
    }
    let end_frames = [root, rest];
    let local_ends = std::array::from_fn(|i| {
        let to_local = rest_poses[end_bodies[i]].rotation.inverse();
        [
            to_local * end_frames[i].tangent,
            to_local * end_frames[i].normal,
        ]
    });
    Some(RodReference {
        bodies: end_bodies,
        world_root: [root.tangent, root.normal],
        local_ends,
        curvature: reference_curvature,
    })
}

fn clamped_body(chain: &RodChain, frames: &Frames, edge: usize) -> Option<usize> {
    if chain.clamped[0] && edge == 0 {
        Some(frames.end_bodies[0])
    } else if chain.clamped[1] && edge + 1 == chain.joints.len() {
        Some(frames.end_bodies[1])
    } else {
        None
    }
}

fn unit(vector: Vec3) -> Option<Vec3> {
    let length = vector.norm();
    (length >= EPSILON).then(|| vector / length)
}
