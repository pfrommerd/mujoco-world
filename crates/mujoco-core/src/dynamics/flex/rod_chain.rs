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
        // Match mju_makeFrame: choose the seed from the normalized x axis,
        // subtract its projection, then normalize the resulting y axis.
        let seed = if tangent[1] < 0.5 && tangent[1] > -0.5 {
            [0., 1., 0.]
        } else {
            [0., 0., 1.]
        };
        let dot = (tangent[0] * seed[0] + tangent[1] * seed[1]) + tangent[2] * seed[2];
        let mut normal = [0.; 3];
        for i in 0..3 {
            let projected = tangent[i] * dot;
            normal[i] = seed[i] - projected;
        }
        let norm = ((normal[0] * normal[0] + normal[1] * normal[1]) + normal[2] * normal[2]).sqrt();
        let inverse_norm = 1. / norm;
        for component in &mut normal {
            *component *= inverse_norm;
        }
        Self {
            tangent,
            normal: Vec3::from(normal),
        }
    }

    fn transport(self, tangent: Vec3) -> Option<Self> {
        let dot = (self.tangent[0] * tangent[0] + self.tangent[1] * tangent[1])
            + self.tangent[2] * tangent[2];
        let denominator = 1. + dot;
        if denominator < EPSILON {
            return None;
        }
        let projection = (tangent[0] * self.normal[0] + tangent[1] * self.normal[1])
            + tangent[2] * self.normal[2];
        let scale = projection / denominator;
        let mut normal = [0.; 3];
        for i in 0..3 {
            let sum = self.tangent[i] + tangent[i];
            let scaled = -scale * sum;
            normal[i] = self.normal[i] + scaled;
        }
        let norm = ((normal[0] * normal[0] + normal[1] * normal[1]) + normal[2] * normal[2]).sqrt();
        if norm < EPSILON {
            return None;
        }
        let inverse_norm = 1. / norm;
        for component in &mut normal {
            *component *= inverse_norm;
        }
        let normal = Vec3::from(normal);
        Some(Self { tangent, normal })
    }

    fn binormal(self) -> Vec3 {
        Vec3::new(
            self.tangent[1] * self.normal[2] - self.tangent[2] * self.normal[1],
            self.tangent[2] * self.normal[0] - self.tangent[0] * self.normal[2],
            self.tangent[0] * self.normal[1] - self.tangent[1] * self.normal[0],
        )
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
    /// Physical coefficient `kt`; the passive-force path uses `2*kt`, while
    /// the effective metric evaluates `scale*2*kt` in that order.
    pub twist_torsion: f64,
    pub twist_stiffness: f64,
    pub angle_stiffness: [f64; 2],
    gradient: Vec3,
    angle_gradient: [f64; 2],
    twist_force: f64,
}

impl Data {
    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn rod_chain_angles_trace(&self, model: &Model, flex_id: usize) -> Vec<f64> {
        let Some(chain) = &model.flexes[flex_id].elasticity.rod_chain else {
            return Vec::new();
        };
        chain
            .joints
            .iter()
            .map(|joint| {
                joint.map_or(0., |joint| {
                    let qpos = model.joints[joint].qpos;
                    self.qpos[qpos] - model.qpos0[qpos]
                })
            })
            .collect()
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn rod_chain_weights_trace(&self, model: &Model, flex_id: usize) -> Vec<f64> {
        let flex = &model.flexes[flex_id];
        let Some(chain) = &flex.elasticity.rod_chain else {
            return Vec::new();
        };
        let Some(hinges) = self.rod_chain_hinges(model, flex, chain) else {
            return Vec::new();
        };
        let mut stiffness = Vec::with_capacity(9 * hinges.len());
        let mut damping = Vec::with_capacity(9 * hinges.len());
        for hinge in &hinges {
            for row in 0..3 {
                for column in 0..3 {
                    stiffness.push(hinge.stiffness[(row, column)]);
                    damping.push(hinge.damping[(row, column)]);
                }
            }
        }
        // mj_rodChain returns all Wk matrices followed by all Wd matrices.
        stiffness.extend(damping);
        stiffness
    }

    #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
    pub(crate) fn rod_chain_frame_trace(&self, model: &Model, flex_id: usize) -> Vec<f64> {
        let flex = &model.flexes[flex_id];
        let Some(chain) = &flex.elasticity.rod_chain else {
            return Vec::new();
        };
        let Some(frames) = self.rod_frames(model, flex, chain) else {
            return Vec::new();
        };
        frames
            .edges
            .iter()
            .flat_map(|edge| {
                edge.frame
                    .tangent
                    .iter()
                    .chain(edge.frame.normal.iter())
                    .copied()
            })
            .chain(frames.twist.iter().copied())
            .collect()
    }

    pub(in crate::dynamics) fn adjust_rod_contact(
        &self,
        model: &Model,
        rod: RodContact<'_>,
        contact: Contact,
        sign: f64,
        plane: bool,
        columns: &mut [(Vec3, Vec3)],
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
        let length =
            ((segment[0] * segment[0] + segment[1] * segment[1]) + segment[2] * segment[2]).sqrt();
        if length < EPSILON {
            return;
        }
        let inverse_length = 1. / length;
        let tangent = Vec3::new(
            segment[0] * inverse_length,
            segment[1] * inverse_length,
            segment[2] * inverse_length,
        );
        let (weight, arm) = if let Some(vertex) = rod.vertex {
            let second = vertex == vertices[1];
            let endpoint = if second { b } else { a };
            let mut arm = contact.point - endpoint;
            if plane {
                arm += sign * 0.5 * contact.distance * contact.normal;
            }
            (if second { 1. } else { 0. }, arm)
        } else {
            let weight = ((contact.point - a).dot(&tangent) / length).clamp(0., 1.);
            (weight, contact.point - (a + weight * segment))
        };
        let axial = arm.dot(&tangent);
        let roll = tangent.cross(&(arm - axial * tangent));
        if let Some(joint) = chain.joints[edge] {
            let field = &mut columns[model.joints[joint].dof];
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
                let field = &mut columns[dof];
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
        model: &Model,
        flex: &EdgeFlex,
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
        let length =
            ((segment[0] * segment[0] + segment[1] * segment[1]) + segment[2] * segment[2]).sqrt();
        if length < EPSILON {
            return None;
        }
        let inverse_length = 1. / length;
        let tangent = Vec3::new(
            segment[0] * inverse_length,
            segment[1] * inverse_length,
            segment[2] * inverse_length,
        );
        let end = if i == 0 && chain.clamped[0] {
            Some(0)
        } else if i + 1 == last && chain.clamped[1] {
            Some(1)
        } else {
            None
        };
        let (frame, previous_tangent, anchored) = if let Some(end) = end {
            let anchor = if end == 0 {
                // mj_rodChain rebuilds the root director from qpos0 and the
                // current root body transform on every call (rodRootDirector).
                self.rod_root_frame(model, flex, chain)?
            } else {
                let rotation = self.body_poses[end_bodies[end]].rotation;
                let [tangent_local, normal_local] = reference.local_ends[end];
                Frame {
                    tangent: rotation * tangent_local,
                    normal: rotation * normal_local,
                }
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

    fn rod_root_frame(&self, model: &Model, flex: &EdgeFlex, chain: &RodChain) -> Option<Frame> {
        let root_body = flex.vertices[chain.vertices[0]].0;
        let rest_poses = model.reference_body_poses();
        let [first, second] = [chain.vertices[0], chain.vertices[1]];
        let point0 = {
            let (body, offset) = flex.vertices[first];
            rest_poses[body].transform_point(&offset.into()).coords
        };
        let point1 = {
            let (body, offset) = flex.vertices[second];
            rest_poses[body].transform_point(&offset.into()).coords
        };
        let rest_rotation = rest_poses[root_body].rotation;
        let local_tangent = unit(rest_rotation.inverse() * (point1 - point0))?;
        // rodRootDirector normalizes frame_loc, then mju_makeFrame normalizes
        // its x axis once more before choosing the section director.
        let root = Frame::from_tangent(local_tangent.normalize());
        let psi0 = if chain.quarter_turn {
            std::f64::consts::FRAC_PI_2
        } else {
            0.
        };
        let sine = psi0.sin();
        let cosine = psi0.cos();
        let local_normal = cosine * root.normal + sine * root.binormal();
        let current_rotation = self.body_poses[root_body].rotation;
        Some(Frame {
            tangent: current_rotation * root.tangent,
            normal: current_rotation * local_normal,
        })
    }

    pub(crate) fn rod_boxes(
        &self,
        model: &Model,
        flex: &EdgeFlex,
    ) -> Vec<Option<crate::scene::FlexBoxData>> {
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
                let edge = self.rod_edge(model, flex, chain, state, i, b - a, previous);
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
                Some(crate::scene::FlexBoxData {
                    geometry: crate::FlexBox {
                        pose: Pose::from_parts(
                            Translation3::from(*center),
                            UnitQuaternion::from_matrix(&rotation),
                        ),
                        half_size: Vec3::new(major, minor, edge.length * 0.5),
                    },
                    rotation_matrix: rotation,
                })
            })
            .collect()
    }

    fn rod_frames(&self, model: &Model, flex: &EdgeFlex, chain: &RodChain) -> Option<Frames> {
        let end_bodies = chain.reference.as_ref()?.bodies;
        let last = chain.joints.len();
        let state_start = flex.elasticity.plastic_address?;
        let state = &self.plastic[state_start..state_start + chain.state_size()];
        let points = &self.flex_positions[flex.info.vertices.clone()];
        let mut edges = Vec::<Edge>::with_capacity(last);
        for (i, vertices) in chain.vertices.windows(2).enumerate() {
            let segment = points[vertices[1]] - points[vertices[0]];
            edges.push(self.rod_edge(
                model,
                flex,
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
                    twist_torsion: torsion,
                    twist_stiffness: 2. * torsion,
                    twist_force: 2. * torsion * (angles[i + 1] - angles[i] + frames.twist[i]),
                    twist_row: [Vec3::zeros(); 3],
                };
                let [inverse_left, inverse_right] = [
                    0.5 / frames.edges[i].length,
                    0.5 / frames.edges[i + 1].length,
                ];
                // Match rodHingeTorsionRow's component expressions. Forming
                // kb * (inv_left - inv_right) directly can differ by an ULP
                // from subtracting the already scaled endpoint rows.
                term.twist_row = std::array::from_fn(|vertex| {
                    Vec3::from_fn(|component, _| match vertex {
                        0 => -kb[component] * inverse_left,
                        1 => kb[component] * (inverse_left - inverse_right),
                        _ => kb[component] * inverse_right,
                    })
                });
                for side in 0..2 {
                    let frame = frames.edges[i + side].frame;
                    let sine = angles[i + side].sin();
                    let cosine = angles[i + side].cos();
                    let frame_binormal = frame.binormal();
                    let mut normal = Vec3::zeros();
                    let mut binormal = Vec3::zeros();
                    for component in 0..3 {
                        normal[component] =
                            cosine * frame.normal[component] + sine * frame_binormal[component];
                        binormal[component] =
                            -sine * frame.normal[component] + cosine * frame_binormal[component];
                    }
                    let w = Vector2::new(kb.dot(&normal), kb.dot(&binormal));
                    let delta = w - reference.curvature[i];
                    term.gradient += k1 * delta.x * normal + k2 * delta.y * binormal;
                    let kd1 = (k1 * k2).sqrt();
                    for row in 0..3 {
                        for column in 0..3 {
                            term.stiffness[(row, column)] += k1 * normal[row] * normal[column]
                                + k2 * binormal[row] * binormal[column];
                            term.damping[(row, column)] += kd1 * normal[row] * normal[column]
                                + k2 * binormal[row] * binormal[column];
                        }
                    }
                    term.angle_gradient[side] = k1 * delta.x * w.y - k2 * delta.y * w.x;
                    term.angle_stiffness[side] = (k1 * (w.y * w.y - delta.x * w.x)
                        + k2 * (w.x * w.x - delta.y * w.y))
                        .max(0.);
                }
                let bend_norm = (kb.x * kb.x + kb.y * kb.y + kb.z * kb.z).sqrt();
                if bend_norm >= EPSILON {
                    let inverse_norm = 1. / bend_norm;
                    let direction = Vec3::new(
                        kb.x * inverse_norm,
                        kb.y * inverse_norm,
                        kb.z * inverse_norm,
                    );
                    let mut weighted_direction = Vec3::zeros();
                    for row in 0..3 {
                        weighted_direction[row] = (term.damping[(row, 0)] * direction[0]
                            + term.damping[(row, 1)] * direction[1])
                            + term.damping[(row, 2)] * direction[2];
                    }
                    let effective = (direction[0] * weighted_direction[0]
                        + direction[1] * weighted_direction[1])
                        + direction[2] * weighted_direction[2];
                    for row in 0..3 {
                        for column in 0..3 {
                            term.damping[(row, column)] =
                                effective * direction[row] * direction[column];
                        }
                    }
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
        let frames = self.rod_frames(model, flex, chain)?;
        self.chain_hinges(model, flex, chain, &frames)
    }

    pub(super) fn flex_rod_chain(&mut self, model: &Model, flex: &EdgeFlex, damping: f64) -> bool {
        let chain = flex.elasticity.rod_chain.as_ref().unwrap();
        let Some(frames) = self.rod_frames(model, flex, chain) else {
            return false;
        };
        let Some(hinges) = self.chain_hinges(model, flex, chain, &frames) else {
            return false;
        };
        let mut spring_vertex_force = vec![Vec3::zeros(); chain.vertices.len()];
        let mut damper_vertex_force = vec![Vec3::zeros(); chain.vertices.len()];
        let mut spring_joint_force = vec![0.; model.dofs.len()];
        let mut damper_joint_force = vec![0.; model.dofs.len()];
        let mut angle_gradient = vec![0.; chain.joints.len()];
        for (i, term) in hinges.iter().enumerate() {
            if model.springs_enabled {
                angle_gradient[i] += term.angle_gradient[0] - term.twist_force;
                angle_gradient[i + 1] += term.angle_gradient[1] + term.twist_force;
                for j in 0..3 {
                    let force = -term.jacobian[j].transpose() * term.gradient
                        - term.twist_force * term.twist_row[j];
                    spring_vertex_force[term.vertices[j]] += force;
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
            let drag = term.damping * bend_rate;
            for j in 0..3 {
                damper_vertex_force[term.vertices[j]] += -term.jacobian[j].transpose() * drag;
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
                let unscaled_torque = term.twist_stiffness * twist_rate;
                for j in 0..3 {
                    damper_vertex_force[term.vertices[j]] += -unscaled_torque * term.twist_row[j];
                }
                for (side, sign) in [(0, 1.), (1, -1.)] {
                    let e = i + side;
                    if let Some(joint) = chain.joints[e] {
                        damper_joint_force[model.joints[joint].dof] += sign * torque;
                    } else if let Some(body) = clamped_body(chain, &frames, e) {
                        self.add_rod_torque_to(
                            model,
                            body,
                            sign * torque * frames.edges[e].frame.tangent,
                            &mut damper_joint_force,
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
                    spring_vertex_force[chain.vertices[e]] += force;
                    spring_vertex_force[chain.vertices[e + 1]] -= force;
                }
                if let Some(joint) = chain.joints[e] {
                    spring_joint_force[model.joints[joint].dof] -= gradient;
                } else if let Some(body) = clamped_body(chain, &frames, e) {
                    let axis = edge.previous_tangent + edge.frame.tangent;
                    self.add_rod_torque_to(
                        model,
                        body,
                        (-gradient / denominator) * axis,
                        &mut spring_joint_force,
                    );
                }
            }
        }
        // MuJoCo accumulates per-flex spring and damper forces in vertex space,
        // scatters each class once, then adds qfrc_spring and qfrc_damper. Keep
        // that grouping instead of scattering each hinge independently.
        for (vertex, force) in spring_vertex_force.into_iter().enumerate() {
            for &dof in &model.bodies[flex.vertices[vertex].0].ancestors {
                let (linear, _) = self
                    .jacobian_column(dof, self.flex_positions[flex.info.vertices.start + vertex]);
                spring_joint_force[dof] +=
                    (linear[0] * force[0] + linear[1] * force[1]) + linear[2] * force[2];
            }
        }
        for (vertex, force) in damper_vertex_force.into_iter().enumerate() {
            for &dof in &model.bodies[flex.vertices[vertex].0].ancestors {
                let (linear, _) = self
                    .jacobian_column(dof, self.flex_positions[flex.info.vertices.start + vertex]);
                damper_joint_force[dof] += damping
                    * ((linear[0] * force[0] + linear[1] * force[1]) + linear[2] * force[2]);
            }
        }
        #[cfg(all(test, feature = "rust-engine", feature = "native-bindings"))]
        {
            for dof in 0..model.dofs.len() {
                self.rod_chain_spring_trace[dof] += spring_joint_force[dof];
                self.rod_chain_damper_trace[dof] += damper_joint_force[dof];
            }
        }
        for dof in 0..model.nv {
            self.spring_force[dof] += spring_joint_force[dof];
            self.damper_force[dof] += damper_joint_force[dof];
        }
        for (passive, force) in self.passive.iter_mut().zip(spring_joint_force) {
            *passive += force;
        }
        for (passive, force) in self.passive.iter_mut().zip(damper_joint_force) {
            *passive += force;
        }
        true
    }

    fn add_rod_torque_to(&self, model: &Model, body: usize, torque: Vec3, target: &mut [f64]) {
        for &dof in &model.bodies[body].ancestors {
            target[dof] += self.jacobian_column(dof, Vec3::zeros()).1.dot(&torque);
        }
    }

    pub(in crate::dynamics) fn advance_rod_frames(&mut self, model: &Model) {
        for (id, flex) in model.flexes.iter().enumerate() {
            let Some(chain) = &flex.elasticity.rod_chain else {
                continue;
            };
            if !self.updates_flex_plasticity(id) {
                continue;
            }
            let Some(frames) = self.rod_frames(model, flex, chain) else {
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
