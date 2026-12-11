//! Touch sites sum the positive normal forces of contacts that project onto the site.

use super::{Data, Model, Vec3, rangefinder::primitive_site_hit, wrench::Wrench};
use crate::{collision::Contact, mjb::EdgeFlex};

#[derive(Clone, Copy)]
pub(in crate::dynamics) enum ContactObject<'a> {
    Geom(usize),
    FlexVertex(&'a EdgeFlex, usize),
    FlexElement(&'a EdgeFlex, usize),
}

impl ContactObject<'_> {
    pub(in crate::dynamics) fn body(self, model: &Model) -> usize {
        let (flex, element) = match self {
            Self::Geom(geom) => return model.geoms[geom].body,
            Self::FlexVertex(flex, vertex) => {
                if flex.grid.is_none() {
                    return flex.vertices[vertex].0;
                }
                (flex, None)
            }
            Self::FlexElement(flex, element) => (flex, Some(element)),
        };

        // Interpolated flexes use their node bodies. A regular element uses its
        // first vertex attached to a dynamic tree, or its first vertex otherwise.
        if let Some(grid) = &flex.grid {
            let bodies = grid.nodes.iter().map(|&(body, _)| body);
            return first_dynamic_body(model, bodies);
        }
        let element = element.expect("non-interpolated vertex handled above");
        let stride = flex.info.dimension as usize + 1;
        let bodies = flex.elements[element * stride..(element + 1) * stride]
            .iter()
            .map(|&vertex| flex.vertices[vertex].0);
        first_dynamic_body(model, bodies)
    }
}

fn first_dynamic_body(model: &Model, mut bodies: impl Iterator<Item = usize>) -> usize {
    let first = bodies.next().expect("flex contact has a body");
    std::iter::once(first)
        .chain(bodies)
        .find(|&body| !model.bodies[body].ancestors.is_empty())
        .unwrap_or(first)
}

#[derive(Clone)]
pub(in crate::dynamics) struct ContactLoad {
    pub(in crate::dynamics) snapshot: crate::dynamics::ContactSnapshot,
    pub(super) contact: Contact,
    pub(in crate::dynamics) bodies: [usize; 2],
    pub(super) geoms: [Option<usize>; 2],
    pub(super) canonical_flip: bool,
    sides: [crate::ContactSide; 2],
    parameters: crate::mjcf::ContactParameters,
    friction_reference: [f64; 2],
    surface_velocity: [f64; 3],
    pub(in crate::dynamics) excluded: bool,
    pub(super) tangent: Vec3,
    pub(in crate::dynamics) sensor_uses_body_velocities: bool,
    first_row: usize,
    rows: usize,
    adhesion: f64,
    friction: Option<ContactFriction>,
}

#[derive(Clone, Copy)]
pub(in crate::dynamics) struct ContactFriction {
    pub coefficients: [f64; 5],
    pub pyramid: bool,
}

pub(in crate::dynamics) fn contact_tangents(
    mut normal: Vec3,
    hint: Option<Vec3>,
    normal_is_frame_normalized: bool,
) -> (Vec3, Vec3) {
    // Port the tangent and bitangent construction from mju_makeFrame,
    // preserving its scalar operation order and reciprocal-then-scale
    // normalization. The caller retains the original contact normal for its
    // normal constraint row.
    if !normal_is_frame_normalized {
        let normal_norm =
            (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if normal_norm < 0.5 {
            return (Vec3::y(), Vec3::z());
        }
        let normal_inverse = 1. / normal_norm;
        for component in 0..3 {
            normal[component] *= normal_inverse;
        }
    }
    let mut tangent = hint
        .filter(|vector| {
            vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2] >= 0.25
        })
        .unwrap_or_else(|| {
            if normal.y.abs() < 0.5 {
                Vec3::y()
            } else {
                Vec3::z()
            }
        });
    let projection = normal[0] * tangent[0] + normal[1] * tangent[1] + normal[2] * tangent[2];
    for component in 0..3 {
        tangent[component] -= projection * normal[component];
    }
    let norm = (tangent[0] * tangent[0] + tangent[1] * tangent[1] + tangent[2] * tangent[2]).sqrt();
    if norm < 1e-15 {
        tangent = Vec3::x();
    } else {
        let inverse = 1. / norm;
        for component in 0..3 {
            tangent[component] *= inverse;
        }
    }
    let bitangent = Vec3::new(
        normal[1] * tangent[2] - normal[2] * tangent[1],
        normal[2] * tangent[0] - normal[0] * tangent[2],
        normal[0] * tangent[1] - normal[1] * tangent[0],
    );
    (tangent, bitangent)
}

impl ContactLoad {
    fn normal_force(&self, rows: &[f64]) -> f64 {
        if rows.is_empty() {
            return 0.;
        }
        let normal = if self.friction.is_some_and(|frame| frame.pyramid) {
            rows.iter().sum()
        } else {
            rows[0]
        };
        normal - self.adhesion
    }

    pub(super) fn local_load(&self, solved: &[f64]) -> [Vec3; 2] {
        let Some(rows) = solved.get(self.first_row..self.first_row + self.rows) else {
            return [Vec3::zeros(); 2];
        };
        let mut force = Vec3::new(self.normal_force(rows), 0., 0.);
        let mut torque = Vec3::zeros();
        if let Some(frame) = self.friction {
            let dimension = if frame.pyramid {
                rows.len() / 2
            } else {
                rows.len() - 1
            };
            for i in 0..dimension {
                let scalar = if frame.pyramid {
                    (rows[2 * i] - rows[2 * i + 1]) * frame.coefficients[i]
                } else {
                    rows[1 + i]
                };
                if i < 2 {
                    force[1 + i] = scalar;
                } else {
                    torque[i - 2] = scalar;
                }
            }
        }
        [force, torque]
    }

    pub(super) fn add_rigid_wrenches(&self, solved: &[f64], bodies: &mut [Wrench]) {
        if self.rows == 0 || self.geoms.iter().any(Option::is_none) {
            return;
        }
        let [force, torque] = self.local_load(solved).map(|local| {
            self.contact.normal * local.x
                + self.tangent * local.y
                + self.contact.normal.cross(&self.tangent) * local.z
        });
        for (id, sign) in self.bodies.into_iter().zip([-1., 1.]) {
            bodies[id].add_at(self.contact.point, sign * force, sign * torque);
        }
    }
}

impl Data {
    pub(in crate::dynamics) fn clear_contact_constraint_rows(&mut self) {
        self.truncate_contact_constraint_rows(0);
    }

    pub(in crate::dynamics) fn truncate_contact_constraint_rows(&mut self, rows: usize) {
        for record in &mut self.contact_loads {
            if record.first_row + record.rows > rows {
                record.first_row = 0;
                record.rows = 0;
                record.friction = None;
            }
        }
    }

    pub(in crate::dynamics) fn begin_contact_load(
        &mut self,
        model: &Model,
        input: &crate::dynamics::ContactInput<'_>,
        tangent: Vec3,
    ) -> usize {
        use ContactObject::*;
        let contact = input.contact;
        let objects = input.objects;
        let contacts = &mut self.contact_loads;
        let geoms = objects.map(|object| match object {
            Geom(id) => Some(id),
            _ => None,
        });
        let canonical_flip = input.custom_excluded.is_none()
            && match geoms {
                [Some(a), Some(b)] => model.geoms[a].mujoco_type() > model.geoms[b].mujoco_type(),
                _ => false,
            };
        let flex_id = |flex: &EdgeFlex| {
            model
                .flexes
                .partition_point(|f| f.info.vertices.start < flex.info.vertices.start)
        };
        let mut sides = objects.map(|object| match object {
            Geom(id) => crate::ContactSide::Geom(id),
            FlexVertex(f, vertex) => crate::ContactSide::FlexVertex {
                flex: flex_id(f),
                vertex,
            },
            FlexElement(f, element) => crate::ContactSide::FlexElement {
                flex: flex_id(f),
                element,
            },
        });
        let snapshot = crate::dynamics::ContactSnapshot {
            custom_excluded: input.custom_excluded,
            contact,
            speculative: input.speculative,
            sides,
            parameters: input.parameters,
            tangent_hint: input.tangent_hint,
            surface_velocity: input.surface_velocity,
            friction_reference: input.friction_reference,
            self_collision: input.self_collision,
            passive_flex: input.passive_flex,
            rods: input.rods.map(|rod| rod.map(|rod| (rod.element, rod.vertex))),
        };
        let (linear, angular) = input.surface_velocity;
        let mut surface_velocity = [
            linear.dot(&tangent),
            linear.dot(&contact.normal.cross(&tangent)),
            angular.dot(&contact.normal),
        ];
        if canonical_flip {
            sides.swap(0, 1);
            surface_velocity[0] = -surface_velocity[0];
        }
        let mut parameters = input.parameters;
        let in_gap = !input.speculative && contact.distance >= parameters.softness.margin;
        if in_gap && parameters.adhesion != 0. {
            parameters.dimension = 1;
        }
        let index = contacts.len();
        contacts.push(ContactLoad {
            snapshot,
            sides,
            parameters,
            surface_velocity,
            friction_reference: input.friction_reference,
            excluded: input
                .custom_excluded
                .unwrap_or(in_gap && parameters.adhesion == 0.),
            contact,
            bodies: objects.map(|object| object.body(model)),
            geoms,
            canonical_flip,
            tangent,
            sensor_uses_body_velocities: objects.iter().all(|object| match object {
                Geom(_) => true,
                FlexVertex(flex, _) => flex.grid.is_none(),
                FlexElement(..) => false,
            }),
            first_row: 0,
            rows: 0,
            adhesion: 0.,
            friction: None,
        });
        index
    }

    pub(in crate::dynamics) fn finish_contact_load(
        &mut self,
        index: usize,
        first_row: usize,
        adhesion: f64,
        friction: Option<ContactFriction>,
    ) {
        let record = &mut self.contact_loads[index];
        record.first_row = first_row;
        record.rows = self.constraints.len() - first_row;
        record.adhesion = adhesion;
        record.friction = friction;
        use crate::ConstraintSource::*;
        let source = match friction {
            Some(f) if f.pyramid => PyramidalContact(index),
            Some(_) => EllipticContact(index),
            None => FrictionlessContact(index),
        };
        self.mark_rows(first_row, source);
    }

    pub(super) fn sample_touch_grid(
        &self,
        model: &Model,
        site_id: usize,
        grid: &crate::mjcf::touch_grid::TouchGrid,
        output: &mut [f64],
    ) {
        output.fill(0.);
        let pose = &self.site_poses[site_id];
        let weld = model.bodies[model.sites[site_id].body].weld;
        let frame = grid.size[0] * grid.size[1];
        for record in &self.contact_loads {
            if record.rows == 0 || record.geoms.iter().any(Option::is_none) {
                continue;
            }
            let [first, second] = record.bodies.map(|body| model.bodies[body].weld);
            let sign = if first == weld {
                -1.
            } else if second == weld {
                1.
            } else {
                continue;
            };
            let offset = pose
                .rotation
                .inverse_transform_vector(&(record.contact.point - pose.translation.vector));
            let Some(pixel) = grid.pixel(offset.into()) else {
                continue;
            };
            let [force, torque] = record.local_load(&self.dual_force).map(|v| {
                let world = record.contact.normal * v.x
                    + record.tangent * v.y
                    + record.contact.normal.cross(&record.tangent) * v.z;
                pose.rotation.inverse_transform_vector(&world)
            });
            let values = [force.z, force.x, force.y, torque.z, torque.x, torque.y];
            for channel in 0..grid.channels {
                output[channel * frame + pixel] += sign * values[channel];
            }
        }
    }

    pub(super) fn sample_touch(&self, model: &Model, site_id: usize) -> Result<f64, String> {
        let site = &model.sites[site_id];
        let pose = &self.site_poses[site_id];
        let mut force = 0.;
        for record in &self.contact_loads {
            let [first, second] = record.bodies;
            if site.body != first && site.body != second {
                continue;
            }
            let rows = record.first_row..record.first_row + record.rows;
            let normal_force = record.normal_force(&self.dual_force[rows]);
            if normal_force <= 0. {
                continue;
            }
            let sign = if site.body == second { -1. } else { 1. };
            let direction = (normal_force * record.contact.normal)
                .try_normalize(1e-15)
                .unwrap_or_else(Vec3::x)
                * sign;
            if primitive_site_hit(site, pose, record.contact.point, direction)? {
                force += normal_force;
            }
        }
        Ok(force)
    }
}

#[cfg(test)]
#[test]
fn mesh_touch_site_reports_an_error_only_when_sampling_a_contact() {
    use crate::{Assets, Model};

    let xml = r#"<mujoco>
        <asset><mesh name="tetra" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/></asset>
        <worldbody>
            <geom type="plane" size="0 0 .1"/>
            <body pos="0 0 1">
                <joint type="slide" axis="0 0 1"/>
                <geom size=".1" mass="1"/>
                <site name="mesh_zone" type="mesh" mesh="tetra"/>
            </body>
        </worldbody>
        <sensor><touch site="mesh_zone"/></sensor>
    </mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut data = model.make_data().unwrap();
    data.forward().unwrap();
    assert_eq!(data.sensordata(), [0.]);
    data.qpos_mut()[0] = -0.94;
    let error = data.forward().unwrap_err();
    assert!(error.contains("mesh_zone"));
    assert_eq!(data.sensordata().len(), 1);
    data.qpos_mut()[0] = 0.;
    data.forward().unwrap();
    assert_eq!(data.sensordata(), [0.]);
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, native::Library};

    #[test]
    fn interpolated_plane_contact_reduction_matches_native() {
        use std::fmt::Write as _;

        let Ok(library) = Library::open_installed() else {
            return;
        };
        let entry = "interpolated_plane.xml";
        let mut points = String::new();
        let mut triangles = String::new();
        // Offset the lattice vertices so rounding cannot break distance ties.
        for x in 0..9 {
            for y in 0..9 {
                let id = 9 * x + y;
                let px = f64::from(x) * 0.02 + f64::from(17 * id % 13) * 0.00007;
                let py = f64::from(y) * 0.02 + f64::from(29 * id % 23) * 0.00007;
                let pz = f64::from(11 * id % 31) * 0.00002;
                write!(points, "{px} {py} {pz} ").unwrap();
                if x < 8 && y < 8 {
                    write!(
                        triangles,
                        "{id} {} {} {id} {} {} ",
                        id + 9,
                        id + 10,
                        id + 10,
                        id + 1
                    )
                    .unwrap();
                }
            }
        }
        let xml = format!(
            r#"<mujoco>
                <option integrator="discrete"/>
                <worldbody>
                    <geom type="plane" size="0 0 1"/>
                    <flexcomp name="surface" type="direct" dim="2" point="{points}"
                              element="{triangles}" dof="trilinear" cellcount="2 2 1"
                              radius=".001" mass=".05">
                        <elasticity young="1000" poisson=".1" damping=".01" elastic2d="none"/>
                        <contact selfcollide="none"/>
                    </flexcomp>
                </worldbody>
            </mujoco>"#
        );
        let xml = xml.as_bytes();
        let assets = Assets::new();
        let native = library.load_bundle(entry, xml, &assets).unwrap();
        let mut reference = native.make_data().unwrap();
        reference.forward();
        let expected: Vec<_> = reference.contact_positions().collect();
        assert_eq!(expected.len(), 50);
        let rust = crate::mjcf::Model::from_bytes(entry, xml, &assets).unwrap();
        let imported = crate::mjcf::Model::from_bytes(
            "interpolated_plane.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &assets,
        )
        .unwrap();
        for (path, model) in [("XML", &rust), ("MJB", &imported)] {
            let mut data = super::Data::new(model);
            data.forward(model).unwrap();
            let contacts = data.contact_loads;
            assert_eq!(contacts.len(), expected.len());
            for (id, (actual, expected)) in contacts.iter().zip(&expected).enumerate() {
                assert!(
                    (actual.contact.point - super::Vec3::from(*expected)).norm() < 1e-12,
                    "{path}, contact {id}: {:?} vs {expected:?}",
                    actual.contact.point,
                );
            }
        }
    }

    fn compare_touch(xml: &str, velocity: &[f64], frames: usize) -> Vec<f64> {
        let assets = Assets::new();
        let library = Library::open_installed().unwrap();
        let native = library
            .load_bundle("touch.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let imported =
            Model::from_bytes("touch.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let mut source = rust.make_data().unwrap();
        let mut reloaded = imported.make_data().unwrap();
        let mut compiled = exported.make_data().unwrap();
        let mut baseline = native.make_data().unwrap();
        for values in [
            source.qvel_mut(),
            reloaded.qvel_mut(),
            compiled.qvel_mut(),
            baseline.qvel_mut(),
        ] {
            values.copy_from_slice(velocity);
        }

        let mut initial = Vec::new();
        for step in 0..frames {
            baseline.forward();
            compiled.forward();
            source.forward().unwrap();
            reloaded.forward().unwrap();
            let expected = baseline.sensordata();
            if step == 0 {
                initial.extend_from_slice(expected);
            }
            for (backend, actual) in [
                ("Rust XML", source.sensordata()),
                ("Rust MJB", reloaded.sensordata()),
                ("native MJB", compiled.sensordata()),
            ] {
                assert_eq!(actual.len(), expected.len());
                for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() <= 2e-6 * (1. + expected.abs()),
                        "{backend}, step {step}, sensor {i}: {actual} vs {expected}"
                    );
                }
            }
            baseline.step();
            compiled.step();
            source.step().unwrap();
            reloaded.step().unwrap();
        }
        initial
    }

    #[test]
    fn rigid_touch_matches_native_contact_forces_across_solvers_and_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let template = r#"<mujoco>
            <option OPTIONS timestep=".003" tolerance="1e-13"/>
            <worldbody>
                <geom name="floor" type="plane" size="0 0 .1"/>
                <site name="floor" type="box" size=".3 .3 .07" pos="0 0 .03"/>
                <body pos="0 0 .09">
                    <freejoint/><geom name="ball" size=".1" mass="1"/>
                    <site name="inside" pos="0 0 -.095" size=".025"/>
                    <site name="along_normal" type="ellipsoid" pos="0 0 -.15" size=".04 .04 .015"/>
                    <site name="wrong_direction" type="capsule" pos="0 0 .08" size=".03 .02"/>
                    <site name="off_axis" type="cylinder" pos=".15 0 -.15" size=".02 .02"/>
                    <frame scale="2">
                        <site name="scaled" pos="0 0 -.0475" size=".02"/>
                    </frame>
                    <body>
                        <site name="same_weld" pos="0 0 -.095" size=".03"/>
                    </body>
                </body>
            </worldbody>
            <contact>
                <pair geom1="floor" geom2="ball" condim="DIM" adhesion="2.2"
                    friction=".53 .67 .027 .003 .006"/>
            </contact>
            <sensor>
                <touch name="force" site="inside"/>
                <touch site="along_normal"/>
                <touch site="wrong_direction"/>
                <touch site="off_axis"/>
                <touch site="floor"/>
                <touch site="same_weld"/>
                <touch site="scaled" cutoff=".1"/>
                <touch site="inside" nsample="5" interp="linear" delay=".0045" interval=".006"/>
            </sensor>
        </mujoco>"#;
        for (options, dimension) in [
            (r#"solver="Newton" cone="pyramidal""#, "1"),
            (r#"solver="Newton" cone="pyramidal""#, "3"),
            (r#"solver="CG" cone="elliptic""#, "4"),
            (r#"solver="PGS" cone="pyramidal" iterations="100""#, "6"),
            (
                r#"solver="Newton" cone="elliptic" noslip_iterations="6""#,
                "6",
            ),
            (
                r#"solver="Newton" cone="elliptic" integrator="discrete""#,
                "3",
            ),
        ] {
            let xml = template
                .replace("OPTIONS", options)
                .replace("DIM", dimension);
            let force = compare_touch(&xml, &[0.06, -0.03, -0.075, 0.12, -0.08, 0.25], 7);
            assert!(force[0] > 2.);
            assert_eq!(force[0], force[1]);
            assert_eq!(force[2..4], [0., 0.]);
            assert_eq!(force[4], force[0]);
            assert_eq!(force[5], 0.);
            assert_eq!(force[6], 1.6);
            assert_eq!(force[7], 0.);
        }
    }

    #[test]
    fn flex_vertex_touch_matches_native_on_both_contact_sides() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 -4"/>
            <worldbody>
                <geom type="plane" size="0 0 .1"/>
                <site name="floor" size="1" pos="0 0 .04"/>
                <body name="a" pos="-.1 0 .023">
                    <joint type="slide" axis="0 0 1"/>
                    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
                    <site name="a" size=".06"/>
                </body>
                <body name="b" pos=".15 0 .029">
                    <joint type="slide" axis="0 0 1"/>
                    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
                    <site name="b" size=".06"/>
                </body>
            </worldbody>
            <deformable><flex name="line" dim="1" body="a b" element="0 1" radius=".035">
                <contact condim="1"/>
            </flex></deformable>
            <sensor><touch site="a"/><touch site="b"/><touch site="floor"/></sensor>
        </mujoco>"#;
        let force = compare_touch(xml, &[0., -0.05], 6);
        assert!(force[0] > 2. && force[1] > 2.);
        assert!((force[0] + force[1] - force[2]).abs() < 1e-12);
    }

    #[test]
    fn flex_element_touch_matches_native_body_attribution() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 -4"/>
            <worldbody>
                <geom type="sphere" size=".038" pos=".027 0 .035"/>
                <site name="world_site" size=".1" pos=".027 0 .035"/>
                <body name="pin" pos="-.15 0 .088">
                    <site name="pin_site" size=".1" pos=".177 0 -.02"/>
                </body>
                <body name="tip" pos=".15 0 .088">
                    <joint type="slide" axis="0 0 1"/>
                    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
                    <site name="tip_site" size=".1" pos="-.123 0 -.02"/>
                </body>
            </worldbody>
            <deformable><flex name="line" dim="1" body="pin tip" element="0 1" radius=".035">
                <contact condim="1"/>
            </flex></deformable>
            <sensor><touch site="pin_site"/><touch site="tip_site"/><touch site="world_site"/></sensor>
        </mujoco>"#;
        let force = compare_touch(xml, &[0.], 6);
        assert_eq!(force[0], 0.);
        assert!(force[1] > 2.);
        assert_eq!(force[1], force[2]);
    }

    #[test]
    fn touch_ignores_tensile_adhesion() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 2"/>
            <worldbody>
                <geom name="floor" type="plane" size="0 0 .1"/>
                <site name="ground" pos="0 0 .01" size=".03"/>
                <body pos="0 0 .1001">
                    <joint type="slide" axis="0 0 1"/>
                    <geom name="ball" size=".1" mass="1"/>
                    <site name="zone" pos="0 0 -.1" size=".02"/>
                </body>
            </worldbody>
            <contact><pair geom1="floor" geom2="ball" condim="3" gap=".02" adhesion="4"/></contact>
            <sensor><touch site="zone"/><touch site="ground"/></sensor>
        </mujoco>"#;
        assert_eq!(compare_touch(xml, &[0.], 4), [0., 0.]);
    }
}

impl Data {
    // Tasks consume the same ordered rigid contacts as mjData.contact.
    // The exclusion flag can change when constraints are assembled.
    pub(crate) fn contact_records(&self) -> Vec<crate::view::ContactRecord> {
        self.contact_loads
            .iter()
            .filter_map(|load| {
                let [Some(a), Some(b)] = load.geoms else {
                    return None;
                };
                Some(crate::view::ContactRecord {
                    geoms: if load.canonical_flip { [b, a] } else { [a, b] },
                    dist: load.contact.distance,
                    exclude: load.excluded,
                })
            })
            .collect()
    }

    pub(crate) fn ncon(&self) -> usize {
        self.contact_loads.len()
    }

    pub(crate) fn contact(&self, id: usize) -> Option<crate::ContactInfo> {
        let record = self.contact_loads.get(id)?;
        let mut geoms = record.geoms;
        let mut normal = record.contact.normal;
        if record.canonical_flip {
            geoms.swap(0, 1);
            normal = -normal;
        }
        Some(crate::ContactInfo {
            geoms,
            distance: record.contact.distance,
            position: record.contact.point.into(),
            frame: [
                normal.into(),
                record.tangent.into(),
                normal.cross(&record.tangent).into(),
            ],
        })
    }

    pub(crate) fn contact_spec(&self, id: usize) -> Option<crate::ContactSpec> {
        let load = self.contact_loads.get(id)?;
        let geometry = self.contact(id)?;
        let p = load.parameters;
        Some(crate::ContactSpec {
            sides: load.sides,
            position: geometry.position,
            frame: geometry.frame,
            distance: geometry.distance,
            include_margin: p.softness.margin,
            dimension: p.dimension as usize,
            friction: p.friction,
            solref: p.softness.reference,
            solreffriction: load.friction_reference,
            solimp: p.softness.impedance,
            adhesion: p.adhesion,
            surface_velocity: load.surface_velocity,
            excluded: load.excluded,
        })
    }

    pub(crate) fn contact_row_range(&self, id: usize) -> Option<std::ops::Range<usize>> {
        let load = self.contact_loads.get(id)?;
        let end = load.first_row + load.rows;
        (!load.excluded && load.rows != 0 && end <= self.constraints.len())
            .then_some(load.first_row..end)
    }

    pub(crate) fn contact_force(&self, id: usize) -> [f64; 6] {
        if self.contact_row_range(id).is_none() {
            return [0.; 6];
        }
        let record = &self.contact_loads[id];
        let [mut force, mut torque] = record.local_load(&self.dual_force);
        if record.canonical_flip {
            force.y = -force.y;
            torque.y = -torque.y;
        }
        [force.x, force.y, force.z, torque.x, torque.y, torque.z]
    }
}
