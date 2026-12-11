pub(super) mod contact;
mod grid;
mod implicit;
mod plasticity;
mod rod;
mod rod_chain;
mod snh;

use super::{ConstraintKind, Data, Model, Softness, Vec3, dot};
use crate::mjb::{EdgeFlex, FlexEdge, FlexStretch};
use crate::mjcf::EqualityKind;

impl Data {
    pub(crate) fn initialize_flex_weights(model: &mut Model) -> Result<(), String> {
        let needs_weights = |id: usize, flex: &EdgeFlex| {
            !flex.active_edges.is_empty()
                && (flex.stiffness != 0. || flex.damping != 0. || model.has_flex_equality(id))
        };
        if !model
            .flexes
            .iter()
            .enumerate()
            .any(|(id, flex)| needs_weights(id, flex))
        {
            return Ok(());
        }
        let mut data = Self::new(model);
        data.inertia_and_bias(model);
        data.tendon_passive(model);
        data.factor.copy_from(&data.mass);
        data.inertia_factor
            .factor_mass(&mut data.factor, &data.mass, false)?;
        let mut weights = Vec::new();
        for (id, flex) in model.flexes.iter().enumerate() {
            if !needs_weights(id, flex) {
                continue;
            }
            for (index, edge) in flex.active_edges.iter().enumerate() {
                let bodies = edge
                    .endpoints
                    .map(|vertex| &model.bodies[flex.vertices[vertex].0]);
                let weight = if bodies.iter().all(|body| body.simple == 2) {
                    (1. / bodies[0].inertia.mass + 1. / bodies[1].inertia.mass) / 2.
                } else {
                    data.flex_edge_row(model, flex, edge);
                    data.candidate.copy_from_slice(&data.joint_row);
                    data.inertia_factor.solve(&data.factor, &mut data.candidate);
                    dot(&data.joint_row, &data.candidate)
                };
                weights.push((id, index, weight));
            }
        }
        for (id, index, weight) in weights {
            model.flexes[id].active_edges[index].inverse_weight = weight;
        }
        Ok(())
    }

    pub(super) fn flex_kinematics(&mut self, model: &Model) {
        self.flex_positions.clear();
        for flex in &model.flexes {
            if let Some(grid) = &flex.grid {
                let nodes = grid::positions(grid, &self.body_poses);
                self.flex_positions
                    .extend(grid.vertex_weights.iter().map(|weights| {
                        weights
                            .iter()
                            .map(|&(node, weight)| weight * nodes[node])
                            .sum::<Vec3>()
                    }));
            } else {
                self.flex_positions
                    .extend(flex.vertices.iter().map(|&(body, offset)| {
                        self.body_poses[body].transform_point(&offset.into()).coords
                    }));
            }
        }
    }

    pub(super) fn flex_passive(&mut self, model: &Model) {
        if !model.springs_enabled && !model.dampers_enabled {
            return;
        }
        for (flex_id, flex) in model.flexes.iter().enumerate() {
            if flex.is_rigid() {
                continue;
            }
            let rayleigh = if model.dampers_enabled {
                flex.elasticity.damping
            } else {
                0.
            };
            if let Some(grid) = &flex.grid {
                self.grid_passive(
                    model,
                    flex_id,
                    grid,
                    rayleigh,
                    flex.elasticity.plastic_address,
                );
                continue;
            }
            if model.springs_enabled || rayleigh != 0. {
                if let Some(stretch) = &flex.elasticity.stretch {
                    self.flex_stretch(model, flex, stretch, rayleigh);
                }
                self.flex_bending(model, flex, rayleigh);
                self.flex_rods(model, flex, rayleigh);
            }
            let stiffness = if model.springs_enabled {
                flex.stiffness
            } else {
                0.
            };
            let damping = if model.dampers_enabled {
                flex.damping
            } else {
                0.
            };
            if stiffness == 0. && damping == 0. {
                continue;
            }
            let mut spring = vec![0.; self.passive.len()];
            let mut damper = vec![0.; self.passive.len()];
            for edge in &flex.active_edges {
                self.flex_edge_row(model, flex, edge);
                let speed = dot(&self.joint_row, &self.qvel);
                let points = edge
                    .endpoints
                    .map(|id| self.flex_positions[flex.info.vertices.start + id]);
                let length = (points[1] - points[0]).norm();
                let spring_force = stiffness * (edge.rest_length - length);
                let damper_force = -damping * speed;
                for dof in 0..self.joint_row.len() {
                    spring[dof] += self.joint_row[dof] * spring_force;
                    damper[dof] += self.joint_row[dof] * damper_force;
                }
            }
            // MuJoCo accumulates spring and damper forces independently before
            // adding them to qfrc_passive.
            for dof in 0..self.passive.len() {
                self.spring_force[dof] += spring[dof];
                self.damper_force[dof] += damper[dof];
                self.passive[dof] += spring[dof];
                self.passive[dof] += damper[dof];
            }
        }
    }

    fn flex_stretch(
        &mut self,
        model: &Model,
        flex: &EdgeFlex,
        stretch: &FlexStretch,
        rayleigh: f64,
    ) {
        let edge_count = 3 * (flex.info.dimension as usize - 1);
        let damping = rayleigh / model.timestep;
        let plastic_start = flex
            .elasticity
            .plastic_address
            .filter(|_| flex.plastic_stretch_size() > 0);
        let mut spring_forces = vec![Vec3::zeros(); flex.vertices.len()];
        let mut damping_forces = vec![Vec3::zeros(); flex.vertices.len()];
        for (index, element) in stretch.elements.iter().enumerate() {
            if let Some(reference) = &element.snh_reference {
                let vertices: [usize; 4] =
                    flex.elements[4 * index..4 * index + 4].try_into().unwrap();
                let points =
                    vertices.map(|vertex| self.flex_positions[flex.info.vertices.start + vertex]);
                let plastic = plastic_start.map(|start| &self.plastic[start + 6 * index..][..6]);
                let (current, elongation) =
                    snh::geometry(points, element, &stretch.rest_lengths, plastic);
                let damping = (rayleigh != 0.).then(|| {
                    let velocities = std::array::from_fn(|i| {
                        self.flex_vertex_velocity(model, flex, vertices[i], points[i], &self.qvel)
                    });
                    (rayleigh, velocities)
                });
                let (forces, dampers) = snh::forces(
                    &element.stiffness,
                    reference,
                    &current,
                    &elongation,
                    model.springs_enabled,
                    damping,
                );
                for ((vertex, force), damper) in vertices.into_iter().zip(forces).zip(dampers) {
                    self.add_flex_vertex_force(model, flex, vertex, force, damper);
                }
                continue;
            }
            let mut spring_elongation = [0.; 6];
            let mut damping_elongation = [0.; 6];
            let mut segments = [Vec3::zeros(); 6];
            for (local, &edge) in element.edges[..edge_count].iter().enumerate() {
                let [a, b] = flex.info.edges[edge];
                let [pa, pb] = [a, b].map(|id| self.flex_positions[flex.info.vertices.start + id]);
                let segment = pb - pa;
                let length = segment.norm();
                if model.springs_enabled {
                    let rest = stretch.rest_lengths[edge];
                    let plastic = plastic_start
                        .map_or(0., |start| self.plastic[start + index * edge_count + local]);
                    spring_elongation[local] = length * length - rest * rest - plastic;
                }
                segments[local] = segment;
                if damping != 0. {
                    let [va, vb] = [(a, pa), (b, pb)].map(|(vertex, point)| {
                        self.flex_vertex_velocity(model, flex, vertex, point, &self.qvel)
                    });
                    // Rayleigh damping uses the difference of squared current and
                    // backward-extrapolated edge lengths.
                    let delta = segment.dot(&(vb - va)) * model.timestep / length.max(1e-15);
                    damping_elongation[local] = damping * delta * (2. * length - delta);
                }
            }
            // MuJoCo evaluates spring and Rayleigh damping through separate
            // stiffness products. Preserve its dense row and accumulation order.
            let tension = |elongation: &[f64; 6]| {
                let mut metric = [[0.; 6]; 6];
                let mut coefficients = element.stiffness.iter();
                for row in 0..edge_count {
                    for col in row..edge_count {
                        let coefficient = *coefficients.next().unwrap();
                        metric[row][col] = coefficient;
                        metric[col][row] = coefficient;
                    }
                }
                let mut result = [0.; 6];
                for row in 0..edge_count {
                    for col in 0..edge_count {
                        result[row] += metric[row][col] * elongation[col];
                    }
                }
                result
            };
            let spring_tension = tension(&spring_elongation);
            let damping_tension = tension(&damping_elongation);
            for (local, &edge) in element.edges[..edge_count].iter().enumerate() {
                let spring_force = spring_tension[local] * segments[local];
                let damping_force = damping_tension[local] * segments[local];
                let [a, b] = flex.info.edges[edge];
                for (vertex, sign) in [(a, 1.), (b, -1.)] {
                    spring_forces[vertex] += sign * spring_force;
                    damping_forces[vertex] += sign * damping_force;
                }
            }
        }
        for (vertex, force) in spring_forces.into_iter().enumerate() {
            self.add_flex_vertex_force(model, flex, vertex, force, Vec3::zeros());
        }
        for (vertex, force) in damping_forces.into_iter().enumerate() {
            self.add_flex_vertex_force(model, flex, vertex, force, force);
        }
    }

    fn flex_bending(&mut self, model: &Model, flex: &EdgeFlex, damping: f64) {
        let plastic_start = flex
            .elasticity
            .plastic_address
            .filter(|_| flex.plastic_bending_size() > 0)
            .map(|address| address + flex.plastic_stretch_size());
        for (edge, (&[a, b], hinge)) in flex
            .info
            .edges
            .iter()
            .zip(&flex.elasticity.bending)
            .enumerate()
        {
            let [Some(c), Some(d)] = hinge.opposite else {
                continue;
            };
            let vertices = [a, b, c, d];
            let positions =
                vertices.map(|vertex| self.flex_positions[flex.info.vertices.start + vertex]);
            let (mut state, volume_force) = if model.springs_enabled {
                let [x, y, z] = [1, 2, 3].map(|v| positions[v] - positions[0]);
                let [db, dc, dd] = [y.cross(&z), z.cross(&x), x.cross(&y)];
                let reference = hinge.coefficients[16]
                    + plastic_start.map_or(0., |start| self.plastic[start + edge]);
                let volume_force =
                    [-db - dc - dd, db, dc, dd].map(|gradient| -reference * gradient);
                (positions, volume_force)
            } else {
                ([Vec3::zeros(); 4], [Vec3::zeros(); 4])
            };
            let mut rates = [Vec3::zeros(); 4];
            if damping != 0. {
                for (((state, position), vertex), rate) in state
                    .iter_mut()
                    .zip(positions)
                    .zip(vertices)
                    .zip(&mut rates)
                {
                    *rate = damping
                        * self.flex_vertex_velocity(model, flex, vertex, position, &self.qvel);
                    *state += *rate;
                }
            }
            for (row, vertex) in vertices.into_iter().enumerate() {
                let plate_force = state
                    .iter()
                    .zip(&hinge.coefficients[4 * row..4 * row + 4])
                    .map(|(position, weight)| position * *weight)
                    .sum::<Vec3>();
                let force = volume_force[row] - plate_force;
                let damper = -rates
                    .iter()
                    .zip(&hinge.coefficients[4 * row..4 * row + 4])
                    .map(|(rate, weight)| rate * *weight)
                    .sum::<Vec3>();
                self.add_flex_vertex_force(model, flex, vertex, force, damper);
            }
        }
    }

    fn flex_vertex_velocity(
        &self,
        model: &Model,
        flex: &EdgeFlex,
        vertex: usize,
        point: Vec3,
        velocity: &[f64],
    ) -> Vec3 {
        model.bodies[flex.vertices[vertex].0]
            .ancestors
            .iter()
            .map(|&dof| self.jacobian_column(dof, point).0 * velocity[dof])
            .sum()
    }

    fn add_flex_vertex_force(
        &mut self,
        model: &Model,
        flex: &EdgeFlex,
        vertex: usize,
        force: Vec3,
        damper: Vec3,
    ) {
        let point = self.flex_positions[flex.info.vertices.start + vertex];
        for &dof in &model.bodies[flex.vertices[vertex].0].ancestors {
            let (linear, _) = self.jacobian_column(dof, point);
            // Retain the original combined reduction for the dynamics solve.
            self.passive[dof] += linear.dot(&force);
            self.damper_force[dof] += linear.dot(&damper);
            self.spring_force[dof] += linear.dot(&(force - damper));
        }
    }

    pub(super) fn add_flex_equality(&mut self, model: &Model, id: usize, softness: Softness) {
        let flex = &model.flexes[id];
        for edge in &flex.active_edges {
            let error = self.flex_edge_row(model, flex, edge);
            let mut columns = Vec::new();
            if !super::uses_dense_jacobian(model) {
                // Both point Jacobians contribute their full body chains, even
                // when a column projects to zero along the current edge.
                columns.extend(edge.endpoints.iter().flat_map(|&vertex| {
                    let body = flex.vertices[vertex].0;
                    model.bodies[model.bodies[body].weld].ancestors.iter().copied()
                }));
                columns.sort_unstable();
                columns.dedup();
            }
            let position = error - softness.margin;
            self.add_position_row_with_columns(
                softness,
                position,
                model,
                ConstraintKind::Equality,
                Some(edge.inverse_weight),
                Self::position_impedance(softness, position),
                0.,
                columns,
            );
        }
    }

    fn flex_edge_row(&mut self, model: &Model, flex: &EdgeFlex, edge: &FlexEdge) -> f64 {
        let points = edge
            .endpoints
            .map(|id| self.flex_positions[flex.info.vertices.start + id]);
        let bodies = edge.endpoints.map(|id| flex.vertices[id].0);
        let segment = points[1] - points[0];
        let length = segment.norm();
        let direction = if length >= 1e-15 {
            segment / length
        } else {
            Vec3::x()
        };

        self.joint_row.fill(0.);
        for ((body, point), sign) in bodies.into_iter().zip(points).zip([-1., 1.]) {
            for &dof in &model.bodies[body].ancestors {
                let (linear, _) = self.jacobian_column(dof, point);
                self.joint_row[dof] += sign * linear.dot(&direction);
            }
        }
        length - edge.rest_length
    }
}

impl Model {
    pub(crate) fn has_flex_equality(&self, id: usize) -> bool {
        self.equalities
            .iter()
            .any(|equality| matches!(equality.kind, EqualityKind::FlexEdges(flex) if flex == id))
    }
}

#[cfg(all(test, feature = "native-bindings"))]
#[test]
fn imported_rigid_flex_skips_passive_elasticity() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::backends::native::Model as NativeModel;
    let xml = r#"<mujoco>
        <option gravity="0 0 0"><flag contact="disable"/></option>
        <worldbody>
            <body name="middle" pos="1 0 0">
                <joint type="slide" axis="0 1 0"/>
                <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
            </body>
        </worldbody>
        <deformable>
            <flex name="rod" dim="1" body="world middle world"
                  vertex="0 0 0  0 0 0  2 0 0" element="0 1 1 2" radius=".05">
                <elasticity young="37000" poisson=".27" section="circle"/>
            </flex>
        </deformable>
    </mujoco>"#;
    let assets = crate::Assets::new();
    let mut bytes = NativeModel::from_xml(xml, &assets)
        .unwrap()
        .to_hermetic_mjb()
        .unwrap();
    for rigid in [false, true] {
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let offset = image.arrays["flex_rigid"].as_ptr() as usize - bytes.as_ptr() as usize;
        bytes[offset] = u8::from(rigid);
        let native = NativeModel::from_bytes("elastic.mjb", &bytes, &assets).unwrap();
        let rust = crate::Model::from_bytes("elastic.mjb", &bytes, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.qpos_mut()[0] = 0.1;
        rust.qpos_mut()[0] = 0.1;
        native.forward().unwrap();
        rust.forward().unwrap();
        let reference = native.qfrc_spring()[0];
        assert_eq!(reference == 0., rigid);
        assert!((rust.qfrc_spring()[0] - reference).abs() < 1e-9);
    }
}
