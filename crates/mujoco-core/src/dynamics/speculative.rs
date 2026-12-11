use super::{
    Contact, ContactPair, Data, Integrator, Model, Pose, Shape, Softness, UnitQuaternion, Vec3,
    body_signature,
};
use crate::{
    collision::{
        convex_manifold::{
            box_face_vertices, convex_sweep_points, manifold_corners, plane_capsule_vertices,
            plane_cylinder_vertices, plane_mesh_vertices,
        },
        geometry_query::{Witness, geoms_within_margin},
        native_ccd::sweep_witness,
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
        if !supports_sweep(first)
            || !supports_sweep(second)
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
            .filter_map(|id| geom_half_thickness(model, id))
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
                (Shape::Plane, _) | (_, Shape::Plane) => {
                    let plane = usize::from(second.shape == Shape::Plane);
                    plane_points(model, ids[1 - plane], &impact, plane, pad, &mut points);
                }
                _ => {
                    points = convex_sweep_points(
                        model,
                        ids,
                        impact.poses,
                        impact.support,
                        impact.witness.points,
                        impact.normal,
                        pad,
                    );
                }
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
            // Use the faster geom for collision filtering while keeping the
            // witness segment directed from the first geom to the second.
            let faster = usize::from(s2 > s1);
            if self.segment_occluded(model, ids, [at_start[0], at_impact[0]])
                || self.segment_occluded(model, [b, a], [at_start[1], at_impact[1]])
                || self.segment_occluded(model, [ids[faster], ids[1 - faster]], at_impact)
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

    pub(super) fn body_sweep_bounds(&self, model: &Model) -> Vec<(f64, f64)> {
        let mut bounds = vec![(f64::INFINITY, 0_f64); model.bodies.len()];
        for (id, geom) in model.geoms.iter().enumerate() {
            if let Some(half_thickness) = geom_half_thickness(model, id) {
                let (min, max) = &mut bounds[geom.body];
                *min = min.min(half_thickness);
                *max = max.max(self.geom_sweep(model, id).distance());
            }
        }
        bounds
    }

    pub(super) fn broadphase_geom_sweeps(&self, model: &Model) -> Vec<(Vec3, f64)> {
        if !model.speculative_enabled || !model.nativeccd_enabled {
            return vec![(Vec3::zeros(), 0.); model.geoms.len()];
        }
        (0..model.geoms.len())
            .map(|id| {
                let sweep = self.geom_sweep(model, id);
                (sweep.translation, sweep.angular_distance)
            })
            .collect()
    }

    fn geom_sweep(&self, model: &Model, id: usize) -> Sweep {
        let geom = &model.geoms[id];
        if model.bodies[geom.body].weld == 0 || geom.shape == Shape::Plane || !supports_sweep(geom)
        {
            return Sweep::default();
        }
        // Position-only calls preserve velocity-stage outputs. Build the
        // sweep from the current qvel and kinematic Jacobian instead.
        let point = self.geom_poses[id].translation.vector;
        let mut velocity = Vec3::zeros();
        let mut angular = Vec3::zeros();
        let mut body = model.bodies[geom.body].weld;
        while body != 0 {
            for joint in model.bodies[body].joints.clone() {
                for dof in model.joints[joint].dofs() {
                    let speed = self.qvel[dof];
                    if speed != 0. {
                        let (linear_axis, angular_axis) = self.jacobian_column(dof, point);
                        velocity += linear_axis * speed;
                        angular += angular_axis * speed;
                    }
                }
            }
            body = model.bodies[body].parent;
        }
        let rotation = if geom.shape == Shape::Sphere {
            Vec3::zeros()
        } else {
            angular * model.timestep
        };
        Sweep {
            translation: velocity * model.timestep,
            rotation,
            angular_distance: rotation.norm() * model.geom_bounds(id).1,
        }
    }

    fn segment_occluded(&self, model: &Model, [a, b]: [usize; 2], [head, tail]: [Vec3; 2]) -> bool {
        let length_squared = (tail - head).norm_squared();
        if length_squared < 1e-30 {
            return false;
        }
        let midpoint = (head + tail) * 0.5;
        let half_length = 0.5 * length_squared.sqrt();
        let g = &model.geoms[a];
        let weld = |id: usize| model.bodies[model.geoms[id].body].weld;
        let parent = |w: usize| model.bodies[model.bodies[w].parent].weld;
        let (wa, wb) = (weld(a), weld(b));
        model.geoms.iter().enumerate().any(|(i, other)| {
            let w = weld(i);
            if i == a || i == b || w == wa || w == wb && wb != 0 || !supports_sweep(other) {
                return false;
            }
            let radius = model.geom_bounds(i).1;
            if radius > 0.
                && (self.geom_poses[i].translation.vector - midpoint).norm_squared()
                    > (radius + half_length).powi(2)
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
            !geoms_within_margin(
                model,
                [a, i],
                [self.geom_poses[a], self.geom_poses[i]],
                margin + model.ccd_tolerance,
            )
        })
    }
}

fn supports_sweep(geom: &crate::mjcf::Geom) -> bool {
    geom.sdf.is_none() && !matches!(geom.shape, Shape::HeightField(_))
}

fn geom_half_thickness(model: &Model, id: usize) -> Option<f64> {
    let geom = &model.geoms[id];
    if geom.shape == Shape::Plane || !supports_sweep(geom) {
        return None;
    }
    let ([_, _, _, x, y, z], _) = model.geom_bounds(id);
    Some(x.min(y).min(z))
}

fn plane_points(
    model: &Model,
    geom: usize,
    impact: &Impact,
    plane: usize,
    pad: f64,
    points: &mut Vec<[Vec3; 2]>,
) {
    let [p, q] = [impact.poses[plane], impact.poses[1 - plane]];
    let normal = p.rotation * Vec3::z();
    let geom = &model.geoms[geom];
    let mut vertices = match geom.shape {
        Shape::Capsule => plane_capsule_vertices(
            q,
            geom.size.y,
            normal,
            impact.witness.points[1 - plane],
            pad,
        ),
        Shape::Cylinder => plane_cylinder_vertices(q, geom.size, normal),
        Shape::Mesh(mesh) => plane_mesh_vertices(model, mesh, q, normal),
        Shape::Box => {
            let local = q.rotation.inverse_transform_vector(&-normal);
            let axis = local.iamax();
            box_face_vertices(geom.size, axis, local[axis].signum())
                .map(|vertex| q.transform_point(&vertex.into()).coords)
                .to_vec()
        }
        _ => return,
    };
    let signed_distance = |vertex: Vec3| normal.dot(&(vertex - p.translation.vector));
    vertices.retain(|vertex| signed_distance(*vertex) <= pad);
    let (corners, count) = manifold_corners(&vertices);
    for i in corners.into_iter().take(count) {
        let vertex = vertices[i];
        let distance = signed_distance(vertex);
        let on_plane = vertex - normal * distance;
        points.push(if plane == 0 {
            [on_plane, vertex]
        } else {
            [vertex, on_plane]
        });
    }
}

struct Impact {
    time: f64,
    closing: f64,
    poses: [Pose; 2],
    witness: Witness,
    normal: Vec3,
    support: [[Option<usize>; 3]; 2],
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
    let (mut witness, mut normal, mut support) = sweep_witness(model, ids, poses, cutoff, None)?;
    let initial_distance = witness.distance;
    if initial_distance <= margin || initial_distance > cutoff {
        return None;
    }
    let clearance = initial_distance - margin;
    let target = margin + 0.02 * clearance;
    let tolerance = model.ccd_tolerance.max(0.01 * clearance);
    let mut time = 0.;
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
        let next = std::array::from_fn(|i| sweeps[i].pose(initial[i], time));
        (witness, normal, support) =
            sweep_witness(model, ids, next, cutoff, Some((poses, &witness, normal)))?;
        poses = next;
        if witness.distance - margin > (1. - time) * sweep {
            return None;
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
        support,
    })
}

fn virtual_distance(model: &Model, softness: Softness, time: f64, closing: f64) -> f64 {
    let [reference, ratio] = softness.effective_reference();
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
    fn mixed_reference_uses_default_speculative_stiffness() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = Assets::new();
        let library = Library::open_installed().unwrap();
        for (integrator, source_parameters, option_parameters, override_flag) in [
            ("Euler", "", r#"o_margin=".01" o_solref=".08 -2""#, "enable"),
            (
                "discrete",
                "",
                r#"o_margin=".01" o_solref=".08 -2""#,
                "enable",
            ),
            (
                "Euler",
                r#"margin=".005" solref=".08 -2" solimp=".9 .95 -.001 .5 .5""#,
                "",
                "disable",
            ),
            (
                "discrete",
                r#"margin=".005" solref=".08 -2" solimp=".9 .95 -.001 .5 .5""#,
                "",
                "disable",
            ),
        ] {
            let xml = format!(
                r#"<mujoco>
                <option timestep=".01" integrator="{integrator}" gravity="0 0 0" {option_parameters}>
                    <flag override="{override_flag}" speculative="enable"/>
                </option>
                <default><geom {source_parameters}/></default>
                <worldbody>
                    <geom name="floor" type="plane" size="1 1 .01"/>
                    <body pos="0 0 .12">
                        <freejoint/><geom name="ball" size=".04"/>
                    </body>
                </worldbody>
                <sensor><contact geom1="floor" geom2="ball" data="found dist"/></sensor>
            </mujoco>"#
            );
            let native = library
                .load_bundle("reference.xml", xml.as_bytes(), &assets)
                .unwrap();
            let source = Model::from_xml(&xml, &assets).unwrap();
            let imported =
                Model::from_bytes("override.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            let mut expected = native.make_data().unwrap();
            expected.qvel_mut()[2] = -16.;
            expected.forward();
            assert_eq!(expected.sensordata()[0], 1., "{integrator}");
            for model in [&source, &imported] {
                let mut actual = model.make_data().unwrap();
                actual.qvel_mut()[2] = -16.;
                actual.forward().unwrap();
                assert_eq!(actual.sensordata()[0], 1., "{integrator}");
                assert!(
                    (actual.sensordata()[1] - expected.sensordata()[1]).abs() < 1e-10,
                    "{integrator}: {:?} vs {:?}",
                    actual.sensordata(),
                    expected.sensordata()
                );
            }
        }
    }

    #[test]
    fn imported_geom_bounds_control_speculative_sweep_threshold() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let xml = r#"<mujoco>
            <option timestep=".01" gravity="0 0 0"><flag speculative="enable"/></option>
            <worldbody>
                <body><geom size=".04"/></body>
                <body pos=".13 0 0"><freejoint/><geom size=".04"/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let native = NativeModel::from_xml(xml, &assets).unwrap();
        let mut bytes = native.to_hermetic_mjb().unwrap();
        for expected in [1, 0] {
            let imported = Model::from_bytes("bounds.mjb", &bytes, &assets).unwrap();
            let native_imported = NativeModel::from_bytes("bounds.mjb", &bytes, &assets).unwrap();
            let mut rust = imported.make_data().unwrap();
            let mut native = native_imported.make_data().unwrap();
            rust.qvel_mut()[0] = -8.;
            native.qvel_mut()[0] = -8.;
            rust.forward().unwrap();
            native.forward().unwrap();
            assert_eq!(native.ncon(), expected);
            assert_eq!(rust.ncon(), expected);
            if expected == 1 {
                // Enlarge the conservative bounds without changing the sphere shapes.
                let image = crate::mjb_bundle::File::read(&bytes).unwrap();
                let aabb = image.arrays["geom_aabb"].as_ptr() as usize - bytes.as_ptr() as usize;
                let radius =
                    image.arrays["geom_rbound"].as_ptr() as usize - bytes.as_ptr() as usize;
                for geom in 0..2 {
                    for axis in 3..6 {
                        let offset = aabb + 8 * (6 * geom + axis);
                        bytes[offset..offset + 8].copy_from_slice(&0.2_f64.to_le_bytes());
                    }
                    let offset = radius + 8 * geom;
                    bytes[offset..offset + 8].copy_from_slice(&0.35_f64.to_le_bytes());
                }
            }
        }
    }

    #[test]
    fn imported_geom_radius_controls_speculative_occlusion() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let xml = r#"<mujoco>
            <option timestep=".01" gravity="0 0 0"><flag speculative="enable"/></option>
            <worldbody>
                <geom name="near" type="box" pos=".25 .45 0" size=".015 .5 .2"/>
                <geom name="far" type="box" size=".015 .2 .2"/>
                <body pos=".6 0 0"><freejoint/><geom size=".04"/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let source = NativeModel::from_xml(xml, &assets).unwrap();
        let mut bytes = source.to_hermetic_mjb().unwrap();
        let near = source.geom_id("near").unwrap();
        let far = source.geom_id("far").unwrap();
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let offset = image.arrays["geom_rbound"].as_ptr() as usize - bytes.as_ptr() as usize;
        for expected in [false, true] {
            let rust_model = Model::from_bytes("occlusion.mjb", &bytes, &assets).unwrap();
            let native_model = NativeModel::from_bytes("occlusion.mjb", &bytes, &assets).unwrap();
            let mut rust = rust_model.make_data().unwrap();
            let mut native = native_model.make_data().unwrap();
            rust.qvel_mut()[0] = -95.;
            native.qvel_mut()[0] = -95.;
            rust.forward().unwrap();
            native.forward().unwrap();
            let rust_far =
                (0..rust.ncon()).any(|i| rust.contact(i).unwrap().geoms.contains(&Some(far)));
            let native_far =
                (0..native.ncon()).any(|i| native.contact(i).unwrap().geoms.contains(&Some(far)));
            assert_eq!(native_far, expected);
            assert_eq!(rust_far, expected);
            // Preserve the box shape while changing the compiled occlusion bound.
            bytes[offset + 8 * near..offset + 8 * (near + 1)]
                .copy_from_slice(&0.001_f64.to_le_bytes());
        }
    }

    #[test]
    fn swept_sphere_reaches_wall_on_separate_body() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::backends::native::Model as NativeModel;
        let xml = r#"<mujoco>
            <option timestep=".01" gravity="0 0 0"><flag speculative="enable"/></option>
            <worldbody>
                <body name="fixed"><geom type="box" size=".015 .18 .22"/></body>
                <body pos=".45 0 0"><freejoint/><geom type="sphere" size=".04"/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let native = NativeModel::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let imported =
            Model::from_bytes("wall.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let mut reference = native.make_data().unwrap();
        reference.qvel_mut()[0] = -50.;
        reference.step().unwrap();
        assert_eq!(reference.ncon(), 1);
        assert!(reference.qpos()[0] > 0.04);
        for model in [&rust, &imported] {
            let mut data = model.make_data().unwrap();
            data.qvel_mut()[0] = -50.;
            data.step().unwrap();
            assert_eq!(data.ncon(), 1);
            assert!((data.qpos()[0] - reference.qpos()[0]).abs() < 1e-8);
        }
    }

    #[test]
    fn speculative_sweeps_skip_signed_distance_fields() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        use crate::{State, backends::native::Model as NativeModel};
        let xml = r#"<mujoco>
            <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
            <asset><mesh name="ring"><plugin instance="ring"/></mesh></asset>
            <option timestep=".01" gravity="0 0 0"><flag speculative="enable"/></option>
            <worldbody>
                <geom name="field" type="sdf" mesh="ring"><plugin instance="ring"/></geom>
                <geom name="wall" type="box" size=".015 .2 .2"/>
                <body pos=".65 0 0"><freejoint/><geom type="sphere" size=".06"/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let native = NativeModel::from_xml(xml, &assets).unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let imported =
            Model::from_bytes("ring.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let mut reference = native.make_data().unwrap();
        // The SDF must neither create a speculative contact nor occlude the
        // wall. An overlapping sphere still makes ordinary contacts with it.
        for (x, speed, geom) in [(0.65, -70., "wall"), (0.22, 0., "field")] {
            let position = [x, 0., 0., 1., 0., 0., 0.];
            let velocity = [speed, 0., 0., 0., 0., 0.];
            reference.set_state(State::Position, &position).unwrap();
            reference.set_state(State::Velocity, &velocity).unwrap();
            reference.forward().unwrap();
            assert!(reference.ncon() > 0);
            let native_id = native.geom_id(geom).unwrap();
            for id in 0..reference.ncon() {
                assert!(
                    reference
                        .contact(id)
                        .unwrap()
                        .geoms
                        .contains(&Some(native_id))
                );
            }
            for model in [&rust, &imported] {
                let mut data = model.make_data().unwrap();
                data.set_state(State::Position, &position).unwrap();
                data.set_state(State::Velocity, &velocity).unwrap();
                data.forward().unwrap();
                assert!(data.ncon() > 0);
                let geom_id = model.geom_id(geom).unwrap();
                for id in 0..data.ncon() {
                    assert!(data.contact(id).unwrap().geoms.contains(&Some(geom_id)));
                }
            }
        }
    }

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
            (
                r#"type="box" size=".05 .05 .02""#,
                r#"type="mesh" mesh="cube" euler="0 0 30""#,
                "0 0 .13",
                [0., 0., -16., 0., 0., 0.],
                4.,
            ),
            (
                r#"type="mesh" mesh="cube""#,
                r#"type="mesh" mesh="cube" euler="40 0 0""#,
                "0 0 .14",
                [0., 0., -16., 0., 0., 0.],
                2.,
            ),
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="cylinder" size=".04 .03" quat=".7071067811865476 0 .7071067811865476 0""#,
                "0 0 .12",
                [0., 0., -16., 0., 0., 0.],
                2.,
            ),
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="capsule" size=".04 .03" euler="0 85 0""#,
                "0 0 .12",
                [0., 0., -16., 0., 0., 0.],
                2.,
            ),
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="cylinder" size=".04 .03""#,
                "0 0 .12",
                [0., 0., -16., 0., 0., 0.],
                4.,
            ),
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="capsule" size=".04 .03""#,
                "0 0 .12",
                [0., 0., -16., 0., 0., 0.],
                1.,
            ),
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="capsule" size=".04 .03" quat=".7071067811865476 0 .7071067811865476 0""#,
                "0 0 .12",
                [0., 0., -16., 0., 0., 0.],
                2.,
            ),
            (
                r#"type="plane" size="1 1 .01""#,
                r#"type="mesh" mesh="cube" euler="0 40 0""#,
                "0 0 .12",
                [0., 0., -16., 0., 0., 0.],
                4.,
            ),
            (
                r#"type="box" size=".05 .05 .02""#,
                r#"type="box" size=".05 .05 .025" euler="0 0 30""#,
                "0 0 .13",
                [0., 0., -16., 0., 0., 0.],
                4.,
            ),
            (
                r#"type="box" size=".05 .05 .02""#,
                r#"type="box" size=".05 .05 .025" euler="40 0 0""#,
                "0 0 .13",
                [0., 0., -16., 0., 0., 0.],
                2.,
            ),
            (
                r#"type="box" size=".07 .07 .02""#,
                r#"type="cylinder" size=".04 .03""#,
                "0 0 .13",
                [0., 0., -16., 0., 0., 0.],
                4.,
            ),
            (
                r#"type="box" size=".07 .07 .02""#,
                r#"type="cylinder" size=".04 .03" euler="0 90 0""#,
                "0 0 .13",
                [0., 0., -16., 0., 0., 0.],
                2.,
            ),
            (
                r#"type="box" size=".07 .07 .02""#,
                r#"type="capsule" size=".04 .03" euler="0 90 0""#,
                "0 0 .13",
                [0., 0., -16., 0., 0., 0.],
                2.,
            ),
        ] {
            for integrator in ["Euler", "discrete"] {
                let xml = format!(
                    r#"<mujoco>
                    <option timestep=".01" gravity="0 0 0" tolerance="1e-13" integrator="{integrator}">
                        <flag speculative="enable"/>
                    </option>
                    <asset><mesh name="cube" vertex="
                        -.04 -.04 -.04  .04 -.04 -.04  .04 .04 -.04  -.04 .04 -.04
                        -.04 -.04  .04  .04 -.04  .04  .04 .04  .04  -.04 .04  .04"/></asset>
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
