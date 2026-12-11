use super::{
    Contact, ContactPair, Data, Integrator, Model, Pose, Shape, Softness, UnitQuaternion, Vec3,
    body_signature,
};
use crate::{
    collision::{
        convex_manifold::box_face_vertices,
        geometry_query::{Witness, geom_witness_at},
    },
    mjcf::ContactParameters,
};

#[derive(Default)]
struct Sweep {
    translation: Vec3,
    rotation: Vec3,
    angular_distance: f64,
}

impl Sweep {
    fn distance(&self) -> f64 {
        self.translation.norm() + self.angular_distance
    }

    fn pose(&self, mut pose: Pose, fraction: f64) -> Pose {
        pose.translation.vector += fraction * self.translation;
        pose.rotation = UnitQuaternion::from_scaled_axis(fraction * self.rotation) * pose.rotation;
        pose
    }
}

impl Data {
    pub(super) fn speculative_contacts(
        &mut self,
        model: &Model,
        ids: [usize; 2],
        explicit: Option<usize>,
        start: usize,
    ) {
        let [a, b] = ids;
        let [first, second] = ids.map(|id| &model.geoms[id]);
        if [first.shape, second.shape]
            .iter()
            .any(|shape| matches!(shape, Shape::HeightField(_)))
            || first.shape == Shape::Plane && second.shape == Shape::Plane
        {
            return;
        }
        let softness = if model.contacts.overrides.enabled {
            model.contacts.overrides.softness
        } else {
            explicit.map_or_else(
                || ContactParameters::from_geoms(first, second).softness,
                |id| model.contacts.explicit[id].parameters.softness,
            )
        };
        let margin = softness.margin;
        if self.contacts[start..]
            .iter()
            .any(|pair| pair.contact.distance < margin)
        {
            return;
        }
        let min_size = ids
            .into_iter()
            .filter_map(|id| {
                let geom = &model.geoms[id];
                Some(match geom.shape {
                    Shape::Plane => return None,
                    Shape::Sphere | Shape::Capsule => geom.size.x,
                    Shape::Cylinder => geom.size.x.min(geom.size.y),
                    Shape::Mesh(mesh) => {
                        let frame = &model.mesh_frames[mesh];
                        (frame.max - frame.min).min() * 0.5
                    }
                    _ => geom.size.min(),
                })
            })
            .fold(f64::INFINITY, f64::min);
        let initial = ids.map(|id| self.geom_poses[id]);
        let sweeps = ids.map(|id| self.geom_sweep(model, id));
        let [s1, s2] = sweeps.each_ref().map(Sweep::distance);
        let sweep = s1 + s2;
        if s1.max(s2) < min_size || sweep < 1e-15 {
            return;
        }
        let Some(impact) = advance(model, ids, initial, &sweeps, margin) else {
            return;
        };
        let distance = virtual_distance(model, softness, impact.time, impact.closing);
        let mut points = Vec::new();
        if (model.multiccd_enabled || first.shape == Shape::Plane || second.shape == Shape::Plane)
            && first.shape != Shape::Sphere
            && second.shape != Shape::Sphere
        {
            let pad = 2. * impact.witness.distance.max(0.)
                + (1. - impact.time) * impact.closing
                + model.ccd_tolerance;
            match (first.shape, second.shape) {
                (Shape::Plane, Shape::Box) => {
                    plane_box_points(impact.poses, second.size, 0, pad, &mut points)
                }
                (Shape::Box, Shape::Plane) => {
                    plane_box_points(impact.poses, first.size, 1, pad, &mut points)
                }
                _ => Self::discrete_contacts(model, ids, impact.poses, pad, |contact| {
                    let offset = contact.normal * (0.5 * contact.distance);
                    if points.len() < 4 {
                        points.push([contact.point - offset, contact.point + offset]);
                    }
                }),
            }
        }
        if points.is_empty() {
            points.push(impact.witness.points);
        }
        let mut contacts = Vec::new();
        for at_impact in points {
            let at_start: [Vec3; 2] = std::array::from_fn(|i| {
                let local = impact.poses[i].inverse_transform_point(&at_impact[i].into());
                initial[i].transform_point(&local).coords
            });
            let faster = usize::from(s2 > s1);
            if self.segment_occluded(model, ids, [at_start[0], at_impact[0]])
                || self.segment_occluded(model, [b, a], [at_start[1], at_impact[1]])
                || self.segment_occluded(
                    model,
                    [ids[faster], ids[1 - faster]],
                    [at_impact[faster], at_impact[1 - faster]],
                )
            {
                continue;
            }
            contacts.push(ContactPair {
                a,
                b,
                explicit,
                speculative: true,
                contact: Contact {
                    point: (s1 / sweep) * at_start[0] + (s2 / sweep) * at_start[1],
                    normal: impact.normal,
                    distance,
                },
            });
        }
        if !contacts.is_empty() {
            self.contacts.truncate(start);
            self.contacts.extend(contacts);
        }
    }

    fn geom_sweep(&self, model: &Model, id: usize) -> Sweep {
        let geom = &model.geoms[id];
        if model.bodies[geom.body].weld == 0 {
            return Sweep::default();
        }
        let offset =
            self.geom_poses[id].translation.vector - self.body_poses[geom.body].translation.vector;
        let motion = self.motion[geom.body].translated(offset);
        let rotation = if geom.shape == Shape::Sphere {
            Vec3::zeros()
        } else {
            motion.angular * model.timestep
        };
        Sweep {
            translation: motion.velocity * model.timestep,
            rotation,
            angular_distance: rotation.norm() * model.geom_radius(geom),
        }
    }

    fn segment_occluded(&self, model: &Model, [a, b]: [usize; 2], [head, tail]: [Vec3; 2]) -> bool {
        if (tail - head).norm_squared() < 1e-30 {
            return false;
        }
        let g = &model.geoms[a];
        let weld = |id: usize| model.bodies[model.geoms[id].body].weld;
        let parent = |w: usize| model.bodies[model.bodies[w].parent].weld;
        let (wa, wb) = (weld(a), weld(b));
        model.geoms.iter().enumerate().any(|(i, other)| {
            let w = weld(i);
            if i == a
                || i == b
                || w == wa
                || w == wb && wb != 0
                || matches!(other.shape, Shape::HeightField(_))
            {
                return false;
            }
            let explicit = model
                .contacts
                .explicit
                .iter()
                .find(|pair| pair.geoms == [a, i] || pair.geoms == [i, a]);
            if explicit.is_none()
                && (g.contype & other.conaffinity == 0 && other.contype & g.conaffinity == 0
                    || model.contacts.filter_parent
                        && wa != 0
                        && w != 0
                        && (parent(wa) == w || parent(w) == wa)
                    || model
                        .contacts
                        .excludes
                        .binary_search_by_key(&body_signature(g.body, other.body), |exclude| {
                            exclude.signature
                        })
                        .is_ok())
            {
                return false;
            }
            if !super::sensors::segment_hits_geom(model, i, &self.geom_poses[i], head, tail) {
                return false;
            }
            let margin = model.contacts.overrides.margin(
                explicit.map_or(g.softness.margin + other.softness.margin, |pair| {
                    pair.parameters.softness.margin
                }),
            );
            geom_witness_at(
                model,
                [a, i],
                [self.geom_poses[a], self.geom_poses[i]],
                margin + model.ccd_tolerance,
            )
            .is_none()
        })
    }
}

fn plane_box_points(
    poses: [Pose; 2],
    size: Vec3,
    plane: usize,
    pad: f64,
    points: &mut Vec<[Vec3; 2]>,
) {
    let [p, q] = [poses[plane], poses[1 - plane]];
    let normal = p.rotation * Vec3::z();
    let local = q.rotation.inverse_transform_vector(&-normal);
    let axis = local.iamax();
    for corner in box_face_vertices(size, axis, local[axis].signum()) {
        let vertex = q.translation.vector + q.rotation * corner;
        let distance = normal.dot(&(vertex - p.translation.vector));
        if distance <= pad {
            let on_plane = vertex - normal * distance;
            points.push(if plane == 0 {
                [on_plane, vertex]
            } else {
                [vertex, on_plane]
            });
        }
    }
}

struct Impact {
    time: f64,
    closing: f64,
    poses: [Pose; 2],
    witness: Witness,
    normal: Vec3,
}

fn advance(
    model: &Model,
    ids: [usize; 2],
    initial: [Pose; 2],
    sweeps: &[Sweep; 2],
    margin: f64,
) -> Option<Impact> {
    let [a, b] = sweeps;
    let sweep = a.distance() + b.distance();
    let rotation = a.angular_distance + b.angular_distance;
    let translation = a.translation - b.translation;
    let mut poses = initial;
    let cutoff = sweep + margin;
    let mut witness = geom_witness_at(model, ids, poses, cutoff + model.ccd_tolerance)?;
    let initial_distance = witness.distance;
    if initial_distance <= margin || initial_distance > cutoff {
        return None;
    }
    let clearance = initial_distance - margin;
    let target = margin + 0.02 * clearance;
    let tolerance = model.ccd_tolerance.max(0.01 * clearance);
    let mut time = 0.;
    let mut normal = (witness.points[1] - witness.points[0]).try_normalize(1e-15)?;
    for _ in 0..16 {
        if witness.distance - target <= tolerance {
            break;
        }
        let directed = normal.dot(&translation) + rotation;
        if directed <= 1e-15 {
            return None;
        }
        time += (witness.distance - target) / directed;
        if time >= 1. {
            return None;
        }
        poses = std::array::from_fn(|i| sweeps[i].pose(initial[i], time));
        witness = geom_witness_at(model, ids, poses, cutoff + model.ccd_tolerance)?;
        if witness.distance - margin > (1. - time) * sweep {
            return None;
        }
        let delta = witness.points[1] - witness.points[0];
        if let Some(direction) = delta.try_normalize(1e-15) {
            normal = if witness.distance < 0. {
                -direction
            } else {
                direction
            };
        }
    }
    let delta = std::array::from_fn::<_, 2, _>(|i| {
        sweeps[i]
            .rotation
            .cross(&(witness.points[i] - poses[i].translation.vector))
    });
    let speed = normal.dot(&(translation + delta[0] - delta[1]));
    let closing = speed.max((initial_distance - witness.distance) / time.max(1e-15));
    if witness.distance - target > tolerance {
        if speed <= 1e-15 || witness.distance - margin > (1. - time) * speed {
            return None;
        }
        time += (witness.distance - target) / speed;
    }
    (closing > 0.).then_some(Impact {
        time,
        closing,
        poses,
        witness,
        normal,
    })
}

fn virtual_distance(model: &Model, softness: Softness, time: f64, closing: f64) -> f64 {
    let [reference, ratio] = softness.reference;
    let dt = model.timestep;
    let metric = model.integrator == Integrator::Discrete;
    let mut penetration = softness.impedance[2].max(1e-4);
    let (mut stiffness, mut damping) = if reference > 0. {
        let tau = if model.reference_safety && !metric {
            reference.max(2. * dt)
        } else {
            reference.max(1e-15)
        };
        (
            dt * dt / (tau * tau * ratio.max(1e-15).powi(2)).max(1e-15),
            2. * dt / tau,
        )
    } else {
        (-reference * dt * dt, -ratio * dt)
    };
    let impedance = softness.impedance[1].clamp(0.0001, 0.9999);
    if metric && model.reference_safety && reference > 0. && stiffness > impedance {
        let excess = stiffness / impedance;
        stiffness = impedance;
        damping = (damping / excess.sqrt()).min(
            impedance * (0.9999 * (1. - impedance) / (impedance * 0.0001).max(1e-15) - 2.).max(0.),
        );
    }
    if stiffness > 1e-15 {
        let remaining = 1.
            - time
            - if metric {
                time * (damping + stiffness)
            } else {
                damping
            };
        penetration = remaining * closing / stiffness;
    }
    softness.margin - penetration
}

#[cfg(all(test, feature = "native-bindings"))]
mod tests {
    use crate::{Assets, Model, native::Library};

    #[test]
    fn urdf_speculative_contact_stops_at_the_first_barrier() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for enabled in [true, false] {
            let flag = if enabled { "enable" } else { "disable" };
            let urdf = format!(
                r#"<robot name="projectile">
                <mujoco><option timestep=".01" gravity="0 0 0" tolerance="1e-13">
                    <flag speculative="{flag}"/>
                </option></mujoco>
                <link name="world">
                    <collision name="front"><geometry><box size=".02 .36 .42"/></geometry></collision>
                    <collision name="back"><origin xyz="-.09 0 0"/><geometry><box size=".02 .36 .42"/></geometry></collision>
                </link>
                <link name="moving">
                    <inertial><mass value="1.2"/>
                        <inertia ixx=".002" iyy=".002" izz=".002" ixy="0" ixz="0" iyz="0"/>
                    </inertial>
                    <collision name="projectile"><geometry><sphere radius=".04"/></geometry></collision>
                </link>
                <joint name="free" type="floating">
                    <parent link="world"/><child link="moving"/><origin xyz=".15 .02 .03"/>
                </joint>
            </robot>"#
            );
            let model = Model::from_bytes("barriers.urdf", urdf.as_bytes(), &assets).unwrap();
            let reference = library
                .load_bundle("barriers.urdf", urdf.as_bytes(), &assets)
                .unwrap();
            let imported = Model::from_bytes(
                "barriers.mjb",
                &reference.to_hermetic_mjb().unwrap(),
                &assets,
            )
            .unwrap();
            let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
            let mut native = reference.make_data().unwrap();
            let mut reloaded = exported.make_data().unwrap();
            native.qvel_mut()[0] = -30.;
            reloaded.qvel_mut()[0] = -30.;
            native.step();
            reloaded.step();
            assert_eq!(
                native.qpos()[0] > 0.,
                enabled,
                "native {flag}: {:?}",
                native.qpos()
            );
            for model in [&model, &imported] {
                let mut data = model.make_data().unwrap();
                data.qvel_mut()[0] = -30.;
                data.step().unwrap();
                for expected in [native.qpos(), reloaded.qpos()] {
                    for (actual, expected) in data.qpos().iter().zip(expected) {
                        assert!(
                            (actual - expected).abs() < 1e-8,
                            "{flag}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fast_primitive_sweeps_match_native_and_hermetic_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for (fixed, moving, position, velocity, count) in [
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="sphere" size=".04""#,
                "0 0 .12",
                [0.3, -0.1, -16., 0., 0., 0.],
                1.,
            ),
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="sphere" size=".04""#,
                "0 0 .12",
                [0., 0., -8.1, 0., 0., 0.],
                1.,
            ),
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="sphere" size=".04""#,
                "0 0 .12",
                [0., 0., -3., 0., 0., 0.],
                0.,
            ),
            (
                r#"type="box" size=".015 .18 .22""#,
                r#"type="sphere" size=".04""#,
                ".15 .02 .03",
                [-18., 0.3, -0.1, 0.1, 0., 0.],
                1.,
            ),
            (
                r#"type="sphere" size=".065""#,
                r#"type="sphere" size=".04""#,
                ".21 .02 .03",
                [-18., 0., 0., 0., 0., 0.],
                1.,
            ),
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="box" size=".04 .05 .03""#,
                "0 0 .12",
                [0., 0., -16., 0., 0., 0.],
                4.,
            ),
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="box" size=".04 .14 .03""#,
                "0 0 .085",
                [0., 0., 0., 90., 0., 0.],
                2.,
            ),
        ] {
            for integrator in ["Euler", "discrete"] {
                let xml = format!(
                    r#"<mujoco>
                    <option timestep=".01" gravity="0 0 0" tolerance="1e-13" integrator="{integrator}">
                        <flag speculative="enable"/>
                    </option>
                    <worldbody>
                        <geom name="fixed" {fixed} solref=".028 .9"/>
                        <body pos="{position}"><freejoint/><geom name="moving" {moving} mass="1.2"/></body>
                    </worldbody>
                    <sensor><contact geom1="fixed" geom2="moving" num="4" data="found dist pos normal"/></sensor>
                </mujoco>"#
                );
                let reference = library
                    .load_bundle("sweep.xml", xml.as_bytes(), &assets)
                    .unwrap();
                let model = Model::from_xml(&xml, &assets).unwrap();
                let imported =
                    Model::from_bytes("sweep.mjb", &reference.to_hermetic_mjb().unwrap(), &assets)
                        .unwrap();
                let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
                let mut native = reference.make_data().unwrap();
                let mut native_from_rust = exported.make_data().unwrap();
                native.qvel_mut().copy_from_slice(&velocity);
                native_from_rust.qvel_mut().copy_from_slice(&velocity);
                native.forward();
                native_from_rust.forward();
                let label = format!("{integrator}, {fixed}/{moving}, {velocity:?}");
                assert_eq!(native.sensordata()[0], count, "{label}");
                for (model, reference) in [(&model, &native_from_rust), (&imported, &native)] {
                    let mut data = model.make_data().unwrap();
                    data.qvel_mut().copy_from_slice(&velocity);
                    data.forward().unwrap();
                    assert_eq!(data.sensordata()[0], count, "{label}");
                    let mut contacts: Vec<_> = reference.sensordata().chunks_exact(8).collect();
                    for actual in data.sensordata().chunks_exact(8) {
                        let matched = contacts.iter().position(|expected| {
                            actual
                                .iter()
                                .zip(*expected)
                                .all(|(a, b)| (a - b).abs() < 1e-7)
                        });
                        assert!(matched.is_some(), "{label}: {actual:?} vs {contacts:?}");
                        contacts.swap_remove(matched.unwrap());
                    }
                    for (actual, expected) in data.qacc().iter().zip(reference.qacc()) {
                        assert!(
                            (actual - expected).abs() < 1e-4,
                            "{label}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}
