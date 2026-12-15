//! Contact selection and reduction in the MuJoCo sensor format.

use super::{ContactLoad, Data, Model, Sensor, Vec3};
use crate::{
    Shape,
    sensor::{ContactField, Object, ObjectType},
};

struct Match<'a> {
    id: usize,
    record: &'a ContactLoad,
    flip: bool,
    force: Vec3,
    torque: Vec3,
    velocity: (Vec3, Vec3),
}

#[derive(Default)]
struct Sample {
    distance: f64,
    position: Vec3,
    normal: Vec3,
    tangent: Vec3,
    force: Vec3,
    torque: Vec3,
    linear: Vec3,
    angular: Vec3,
}

impl Sample {
    fn write(&self, mut output: &mut [f64], fields: i32, found: usize) {
        for field in ContactField::selected(fields) {
            let (slot, rest) = output.split_at_mut(field.width());
            match field {
                ContactField::Found => slot[0] = found as f64,
                ContactField::Distance => slot[0] = self.distance,
                ContactField::Position => slot.copy_from_slice(self.position.as_slice()),
                ContactField::Normal => slot.copy_from_slice(self.normal.as_slice()),
                ContactField::Tangent => slot.copy_from_slice(self.tangent.as_slice()),
                ContactField::Force => slot.copy_from_slice(self.force.as_slice()),
                ContactField::Torque => slot.copy_from_slice(self.torque.as_slice()),
                ContactField::LinearVelocity => slot.copy_from_slice(self.linear.as_slice()),
                ContactField::AngularVelocity => slot.copy_from_slice(self.angular.as_slice()),
            }
            output = rest;
        }
    }
}

impl Match<'_> {
    fn sample(&self) -> Sample {
        let record = self.record;
        let normal = record.contact.normal;
        let binormal = normal.cross(&record.tangent);
        let project = |vector: Vec3| {
            Vec3::new(
                normal.dot(&vector),
                record.tangent.dot(&vector),
                binormal.dot(&vector),
            )
        };
        let orient = |mut local: Vec3| {
            if record.canonical_flip {
                local.y = -local.y;
            }
            if self.flip {
                local.z = -local.z;
            }
            local
        };
        let normal_sign = sign(record.canonical_flip ^ self.flip);
        Sample {
            distance: record.contact.distance,
            position: record.contact.point,
            normal: normal * normal_sign,
            tangent: record.tangent * sign(self.flip),
            force: orient(self.force),
            torque: orient(self.torque),
            linear: orient(project(self.velocity.0)),
            angular: orient(project(self.velocity.1)),
        }
    }
}

fn sign(flip: bool) -> f64 {
    if flip { -1. } else { 1. }
}

fn net_sample(matches: &[Match<'_>]) -> Sample {
    let (point, weight) = matches
        .iter()
        .fold((Vec3::zeros(), 0.), |(point, total), entry| {
            let weight = entry.force.norm();
            (point + entry.record.contact.point * weight, total + weight)
        });
    let center = point / weight.max(1e-15);
    let mut sample = Sample {
        position: center,
        normal: Vec3::x(),
        tangent: Vec3::y(),
        ..Sample::default()
    };
    for entry in matches {
        let record = entry.record;
        let normal = record.contact.normal;
        let binormal = normal.cross(&record.tangent);
        let sign = sign(record.canonical_flip ^ entry.flip);
        let to_world =
            |local: Vec3| sign * (local.x * normal + local.y * record.tangent + local.z * binormal);
        let force = to_world(entry.force);
        sample.force += force;
        sample.torque += to_world(entry.torque) + (record.contact.point - center).cross(&force);
    }
    sample
}

impl Data {
    pub(super) fn sample_contact(&self, model: &Model, sensor: &Sensor, output: &mut [f64]) {
        let [fields, reduction, slots] = sensor.int_parameters;
        let mut contacts: Vec<_> = self
            .contact_loads
            .iter()
            .enumerate()
            .filter_map(|(id, record)| {
                let flip = self.match_contact(model, record, sensor.object, sensor.reference)?;
                let [force, torque] = record.local_load(&self.dual_force);
                let velocity = if fields & ContactField::VELOCITY == 0 {
                    (Vec3::zeros(), Vec3::zeros())
                } else if record.sensor_uses_body_velocities {
                    let [(a_angular, a_linear), (b_angular, b_linear)] = record
                        .bodies
                        .map(|body| self.cached_velocity_at(model, body, record.contact.point));
                    (b_linear - a_linear, b_angular - a_angular)
                } else {
                    let snapshot = &record.snapshot;
                    let geometry = snapshot.geometry(self, model);
                    let mut columns = vec![(Vec3::zeros(), Vec3::zeros()); model.nv];
                    self.contact_motion_columns(
                        model,
                        snapshot.contact,
                        [&geometry.weights[0], &geometry.weights[1]],
                        geometry.objects,
                        geometry.rods,
                        &mut columns,
                        true,
                    );
                    columns.into_iter().zip(&self.qvel).fold(
                        (Vec3::zeros(), Vec3::zeros()),
                        |(linear, angular), ((v, w), &speed)| {
                            (linear + speed * v, angular + speed * w)
                        },
                    )
                };
                Some(Match {
                    id,
                    record,
                    flip,
                    force,
                    torque,
                    velocity,
                })
            })
            .collect();
        output.fill(0.);
        if contacts.is_empty() {
            return;
        }
        let found = contacts.len();
        let slot_width = sensor.dimension() / slots as usize;
        contacts.sort_by(|a, b| {
            let criterion = match reduction {
                1 => a
                    .record
                    .contact
                    .distance
                    .total_cmp(&b.record.contact.distance),
                2 => b.force.norm_squared().total_cmp(&a.force.norm_squared()),
                _ => std::cmp::Ordering::Equal,
            };
            criterion.then(a.id.cmp(&b.id))
        });
        if reduction == 3 {
            net_sample(&contacts).write(&mut output[..slot_width], fields, found);
        } else {
            for (entry, slot) in contacts.iter().zip(output.chunks_exact_mut(slot_width)) {
                entry.sample().write(slot, fields, found);
            }
        }
    }

    fn match_contact(
        &self,
        model: &Model,
        contact: &ContactLoad,
        first: Object,
        second: Option<Object>,
    ) -> Option<bool> {
        if first.kind == ObjectType::Site
            && !self.inside_site(model, first.id, contact.contact.point)
        {
            return None;
        }
        let check = |filter: Object, side: usize| {
            let side = side ^ usize::from(contact.canonical_flip);
            let body = contact.bodies[side];
            match filter.kind {
                ObjectType::Site | ObjectType::Unknown => true,
                ObjectType::Body | ObjectType::XBody => filter.matches_body(model, body),
                ObjectType::Geom => contact.geoms[side] == Some(filter.id),
                _ => false,
            }
        };
        let first = (first.kind != ObjectType::Unknown).then_some(first);
        match (first, second) {
            (None, None) => Some(false),
            (Some(first), None) if check(first, 0) => Some(false),
            (Some(first), None) if check(first, 1) => Some(true),
            (None, Some(second)) if check(second, 1) => Some(false),
            (None, Some(second)) if check(second, 0) => Some(true),
            (Some(first), Some(second)) if check(first, 0) && check(second, 1) => Some(false),
            (Some(first), Some(second)) if check(first, 1) && check(second, 0) => Some(true),
            _ => None,
        }
    }

    pub(crate) fn inside_site(&self, model: &Model, site: usize, point: Vec3) -> bool {
        let pose = &self.site_poses[site];
        let site = &model.sites[site];
        let size = site.size;
        let offset = point - pose.translation.vector;
        if site.shape == Shape::Sphere {
            // Sphere membership is independent of the site's orientation.
            return offset.x * offset.x + offset.y * offset.y + offset.z * offset.z
                < size.x * size.x;
        }
        let rotation = crate::collision::geometry_query::rotation_matrix(pose);
        let local = rotation.transpose() * offset;
        match site.shape {
            Shape::Ellipsoid => {
                local.x * local.x / (size.x * size.x)
                    + local.y * local.y / (size.y * size.y)
                    + local.z * local.z / (size.z * size.z)
                    < 1.
            }
            Shape::Capsule => {
                let z = local.z - local.z.clamp(-size.y, size.y);
                local.xy().norm_squared() + z * z < size.x.powi(2)
            }
            Shape::Cylinder => local.z.abs() < size.y && local.xy().norm_squared() < size.x.powi(2),
            Shape::Box => local
                .abs()
                .iter()
                .zip(size.iter())
                .all(|(x, extent)| x < extent),
            Shape::Plane => local.z < 0.,
            Shape::Mesh(id) => {
                let frame = &model.mesh_frames[id];
                let rotation = crate::collision::geometry_query::rotation_matrix(&frame.pose);
                let canonical = rotation.transpose() * (local - frame.pose.translation.vector);
                canonical
                    .abs()
                    .iter()
                    .zip(size.iter())
                    .all(|(x, extent)| x <= extent)
                    && !frame.polygons.is_empty()
                    && frame.polygons.iter().all(|polygon| {
                        let vertex = model.meshes[id].vertices[polygon.vertices[0]];
                        polygon.normal.dot(&canonical) <= polygon.normal.dot(&vertex)
                    })
            }
            Shape::HeightField(_) => false,
            Shape::Sphere => unreachable!("sphere membership handled in world coordinates"),
        }
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, State, native::Library};

    fn compare_contacts(xml: &str, velocity: &[f64], steps: usize) -> Vec<f64> {
        let assets = Assets::new();
        let library = Library::open_installed().unwrap();
        let native = library
            .load_bundle("contact.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let imported =
            Model::from_bytes("contact.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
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
        for step in 0..steps {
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
                    let sensor = rust
                        .sensors()
                        .iter()
                        .find(|sensor| i >= sensor.address && i < sensor.address + sensor.dimension)
                        .unwrap();
                    assert!(
                        (actual - expected).abs() <= 3e-6 * (1. + expected.abs()),
                        "{backend}, step {step}, {}[{}]: {actual} vs {expected}",
                        sensor.name,
                        i - sensor.address,
                    );
                }
            }
            baseline.step();
            compiled.step();
            source.step().unwrap();
            reloaded.step().unwrap();
            let wanted = baseline.state(State::History);
            for received in [
                source.state(State::History),
                reloaded.state(State::History),
                compiled.state(State::History),
            ] {
                assert_eq!(received.len(), wanted.len());
                for (received, &wanted) in received.iter().zip(&wanted) {
                    assert!((received - wanted).abs() <= 3e-6 * (1. + wanted.abs()));
                }
            }
        }
        initial
    }

    #[test]
    fn contact_sensor_matches_native_filters_order_frames_and_wrenches() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option cone="CONE" timestep=".002" tolerance="1e-13"/>
            <worldbody>
                <geom type="plane" size="0 0 .1" name="floor"/>
                <site name="window" type="box" pos="-.18 0 0" size=".12 .11 .12"/>
                <body name="group">
                    <body name="a" pos="-.18 0 .091">
                        <joint type="slide" axis="0 0 1"/>
                        <joint type="slide" axis="1 0 0"/>
                        <joint type="hinge" axis="0 1 0"/>
                        <geom name="left" type="sphere" size=".1" mass="1"/>
                    </body>
                    <body name="b" pos=".24 0 .075">
                        <joint type="slide" axis="0 0 1"/>
                        <joint type="slide" axis="0 1 0"/>
                        <joint type="hinge" axis="0 0 1"/>
                        <geom name="right" type="sphere" size=".1" mass="1.2"/>
                    </body>
                </body>
                <body name="above" pos=".6 0 .135">
                    <joint type="slide" axis="0 0 1"/>
                    <geom name="hover" type="sphere" size=".1" mass=".5"/>
                </body>
            </worldbody>
            <contact>
                <pair geom1="right" geom2="floor" condim="6" friction=".6 .6 .04 .005 .005"/>
                <pair geom1="hover" geom2="floor" gap=".05"/>
            </contact>
            <sensor>
                <contact name="default"/>
                <contact name="unsorted" num="4" data="found dist pos normal tangent"/>
                <contact name="deepest" num="2" reduce="mindist" data="found dist pos normal"/>
                <contact name="strongest" num="2" reduce="maxforce" data="found force torque pos normal"/>
                <contact name="net" num="2" reduce="netforce" data="found force torque dist pos normal tangent"/>
                <contact name="left_reversed" geom1="left" geom2="floor" cutoff=".01"
                    data="force torque dist pos normal tangent linvel angvel"/>
                <contact name="left_normal" body2="a" data="normal linvel angvel"/>
                <contact name="inside" site="window" geom2="floor" num="2" data="found normal tangent"/>
                <contact name="group" subtree1="group" body2="world" num="3" data="found dist normal"/>
                <contact name="hovering" body1="above" data="found force dist"/>
                <contact name="missing" geom1="left" geom2="right" num="2" data="found dist"/>
                <contact name="delayed" subtree2="group" reduce="maxforce" num="2" data="found force pos"
                    nsample="4" interp="linear" delay=".003"/>
            </sensor>
        </mujoco>"#;
        for cone in ["elliptic", "pyramidal"] {
            let values = compare_contacts(
                &xml.replace("CONE", cone),
                &[-0.03, 0.08, 0.13, -0.11, 0.12, -0.19, 0.],
                7,
            );
            assert_eq!(values[0], 3.);
        }
    }

    #[test]
    fn contact_sensor_keeps_unconstrained_explicit_pairs_without_dofs() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <worldbody>
                <body pos="0 0 .15"><geom type="sphere" name="ball" size=".1"/></body>
                <body><geom type="plane" name="floor" size="0 0 .1"/></body>
            </worldbody>
            <contact><pair geom1="ball" geom2="floor" gap=".2"/></contact>
            <sensor><contact name="contact" data="found force dist normal tangent linvel angvel"/></sensor>
        </mujoco>"#;
        let values = compare_contacts(xml, &[], 3);
        assert_eq!(values[0], 1.);
        assert_eq!(values[1..4], [0.; 3]);
        assert!((values[4] - 0.05).abs() < 1e-12);
        assert_eq!(values[5..11], [0., 0., 1., 0., 1., 0.]);
    }

    #[test]
    fn contact_sensor_clears_slots_as_contacts_disappear() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <worldbody>
                <geom type="plane" size="0 0 .1"/>
                <body pos="-.2 0 .09">
                    <joint type="slide" axis="0 0 1"/>
                    <geom size=".1" mass="1"/>
                </body>
                <body pos=".2 0 .08">
                    <joint type="slide" axis="0 0 1"/>
                    <geom size=".1" mass="1"/>
                </body>
            </worldbody>
            <sensor>
                <contact num="2" data="found dist"/>
                <contact num="2" reduce="mindist" data="found dist"/>
                <contact num="2" reduce="maxforce" data="found force"/>
                <contact reduce="netforce" data="found normal"/>
            </sensor>
        </mujoco>"#;
        let assets = Assets::new();
        let mut rust = Model::from_xml(xml, &assets).unwrap().make_data().unwrap();
        let mut native = crate::backends::native::Model::from_xml(xml, &assets)
            .unwrap()
            .make_data()
            .unwrap();

        for (positions, count) in [
            ([0., 0.], 2.),
            ([0.2, 0.], 1.),
            ([0.2, 0.2], 0.),
            ([0., 0.], 2.),
        ] {
            rust.qpos_mut().copy_from_slice(&positions);
            native.qpos_mut().copy_from_slice(&positions);
            rust.forward().unwrap();
            native.forward().unwrap();
            for (actual, expected) in rust.sensordata().iter().zip(native.sensordata()) {
                assert!(
                    (actual - expected).abs() < 1e-8,
                    "{positions:?}: {actual} vs {expected}"
                );
            }
            let values = rust.sensordata();
            for first in [0, 4, 8, 16] {
                assert_eq!(values[first], count);
            }
            if count <= 1. {
                assert_eq!(values[2..4], [0.; 2]);
                assert_eq!(values[6..8], [0.; 2]);
                assert_eq!(values[12..16], [0.; 4]);
            }
            if count == 0. {
                assert_eq!(values, &[0.; 20]);
            }
        }
    }

    #[test]
    fn contact_sensor_separates_surface_motion_from_body_motion() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option cone="elliptic" timestep=".001" tolerance="1e-13"/>
            <worldbody>
                <geom type="plane" name="belt" size="0 0 .1" surfacevel=".7 .2 0 0 0 .9"/>
                <body pos=".2 .1 .096">
                    <freejoint/>
                    <geom name="ball" size=".1" mass="1"/>
                </body>
            </worldbody>
            <contact><pair geom1="belt" geom2="ball" condim="6"/></contact>
            <sensor>
                <contact name="belt" geom1="belt" geom2="ball" data="found force torque linvel angvel"/>
                <contact name="ball" geom1="ball" geom2="belt" data="found force torque linvel angvel"/>
            </sensor>
        </mujoco>"#;
        let values = compare_contacts(xml, &[0.; 6], 4);
        for sample in values.chunks_exact(13) {
            assert_eq!(sample[0], 1.);
            assert!(sample[2].abs() + sample[3].abs() > 0.);
            assert_eq!(sample[7..13], [0.; 6]);
        }
    }

    #[test]
    fn contact_sensor_reports_relative_velocity_at_flex_elements() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity="0 0 -4"/>
            <worldbody>
                <geom name="round" type="sphere" size=".038" pos=".027 0 .035"/>
                <body name="pin" pos="-.15 0 .088"/>
                <body name="tip" pos=".15 0 .088">
                    <joint type="slide" axis="0 0 1"/>
                    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
                </body>
            </worldbody>
            <deformable><flex name="line" dim="1" body="pin tip" element="0 1" radius=".035">
                <contact condim="1"/>
            </flex></deformable>
            <sensor>
                <contact name="flex" body1="tip" geom2="round" data="found force dist linvel angvel"/>
            </sensor>
        </mujoco>"#;
        let values = compare_contacts(xml, &[0.085], 4);
        assert_eq!(values[0], 1.);
        assert!(values[1] > 0.);
        assert!(values[5] > 0.);
    }

    #[test]
    fn contact_sensor_matches_convex_mesh_site_filters_through_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <asset>
                <mesh name="outer" vertex="-.12 -.11 -.09  .5 -.11 -.09  -.12 .5 -.09  -.12 -.11 .5"/>
                <mesh name="offset" vertex="-.11 -.12 -.10  .5 -.12 -.10  -.11 .5 -.10  -.11 -.12 .5"/>
            </asset>
            <worldbody>
                <geom name="floor" type="plane" size="0 0 .1"/>
                <site name="inside" type="mesh" mesh="outer" euler="0 0 8"/>
                <site name="outside" type="mesh" mesh="offset" pos="-.22 0 0"/>
                <body name="moving" pos=".10 .13 .09">
                    <joint type="slide" axis="0 0 1"/>
                    <geom type="sphere" size=".1" mass="1"/>
                </body>
            </worldbody>
            <sensor>
                <contact name="inside" site="inside" geom2="floor" data="found force"/>
                <contact name="outside" site="outside" geom2="floor" data="found force"/>
            </sensor>
        </mujoco>"#;
        let values = compare_contacts(xml, &[0.], 5);
        assert_eq!(values[0], 1.);
        assert!(values[1] > 1.);
        assert_eq!(values[4..8], [0.; 4]);
    }
}
