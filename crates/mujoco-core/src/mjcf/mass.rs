use nalgebra::{Matrix3, Quaternion, Translation3, UnitQuaternion};

use super::frame::Scale;
use super::{Body, Compiler, Element, Inertia, JointKind, Pose, Shape, Vec3, write_free_pose};

pub(super) const MIN_INERTIA: f64 = 1e-15;
pub(super) const MIN_GEOM_MASS: f64 = 1e-14;

pub(super) fn primitive_shell_inertia(
    shape: Shape,
    [x, y, z]: [f64; 3],
    density: f64,
    mass: Option<f64>,
) -> Inertia {
    use std::f64::consts::PI;

    let (mass, moments) = match shape {
        Shape::Sphere => {
            let mass = mass.unwrap_or(density * 4. * PI * x * x);
            (mass, Vec3::repeat(2. * mass * x * x / 3.))
        }
        Shape::Capsule | Shape::Cylinder => {
            let radius_squared = x * x;
            let height = 2. * y;
            let side_area = 2. * PI * x * height;
            let capsule = shape == Shape::Capsule;
            let end_area = if capsule { 4. } else { 2. } * PI * radius_squared;
            let area = side_area + end_area;
            let mass = mass.unwrap_or(density * area);
            let ends = mass * end_area / area;
            let side = mass - ends;
            let cylinder_radial = side * (6. * radius_squared + height * height) / 12.;
            let cylinder_axial = side * radius_squared;
            let (end_radial, end_axial) = if capsule {
                let centered = 2. * ends * radius_squared / 3.;
                let hemisphere_center = x / 2.;
                let shifted = y + hemisphere_center;
                (
                    centered + ends * (shifted * shifted - hemisphere_center * hemisphere_center),
                    centered,
                )
            } else {
                (
                    ends * (radius_squared / 4. + y * y),
                    ends * radius_squared / 2.,
                )
            };
            let radial = cylinder_radial + end_radial;
            (mass, Vec3::new(radial, radial, cylinder_axial + end_axial))
        }
        Shape::Ellipsoid => {
            // Use MuJoCo's Thomsen area approximation and its expanded-volume
            // approximation for the shell moments, in the compiled units.
            let p = 1.6075;
            let area =
                4. * PI * (((x * y).powf(p) + (y * z).powf(p) + (z * x).powf(p)) / 3.).powf(1. / p);
            let mass = mass.unwrap_or(density * area);
            let axes = Vec3::new(x, y, z);
            let outer = axes.add_scalar(1e-6);
            let volume = |a: Vec3| 4. * PI * a.x * a.y * a.z / 3.;
            let interior = volume(axes);
            let exterior = volume(outer);
            let density = mass / (exterior - interior);
            let solid = |axes: Vec3, mass: f64| {
                let [xx, yy, zz] = <[f64; 3]>::from(axes.component_mul(&axes));
                Vec3::new(yy + zz, xx + zz, xx + yy).map(|value| mass * value / 5.)
            };
            (
                mass,
                solid(outer, exterior * density) - solid(axes, interior * density),
            )
        }
        Shape::Box | Shape::HeightField(_) => {
            // Each pair of opposite faces has a uniform surface density.
            let axes = [x, y, z];
            let areas = [8. * y * z, 8. * x * z, 8. * x * y];
            let area: f64 = areas.iter().sum();
            let mass = mass.unwrap_or(density * area);
            let mut moments = Vec3::zeros();
            for (normal, face_area) in areas.into_iter().enumerate() {
                let face_mass = mass * face_area / area;
                let mut mean_squared = Vec3::from(axes).map(|length| length * length / 3.);
                mean_squared[normal] = axes[normal] * axes[normal];
                let [xx, yy, zz] = <[f64; 3]>::from(mean_squared);
                moments += face_mass * Vec3::new(yy + zz, xx + zz, xx + yy);
            }
            (mass, moments)
        }
        Shape::Plane | Shape::Mesh(_) => unreachable!("shell inertia requires a finite primitive"),
    };
    Inertia {
        mass,
        tensor: Matrix3::from_diagonal(&moments),
        ..Inertia::default()
    }
}

impl Compiler<'_> {
    pub(super) fn align_free_frames(&mut self) {
        if !self.align_free && self.free_alignment_overrides.is_empty() {
            return;
        }
        let model = &mut self.model;
        let mut has_child = vec![false; model.bodies.len()];
        for body in model.bodies.iter().skip(1) {
            has_child[body.parent] = true;
        }
        let mut to_inertial = vec![None; model.bodies.len()];
        for (id, body) in model.bodies.iter_mut().enumerate().skip(1) {
            let joint_id = body.joints.start;
            if body.joints.len() != 1
                || has_child[id]
                || model.joints[joint_id].kind != JointKind::Free
                || !self
                    .free_alignment_overrides
                    .get(&joint_id)
                    .copied()
                    .unwrap_or(self.align_free)
            {
                continue;
            }
            let inertial = Pose::from_parts(
                Translation3::from(body.inertia.center),
                body.inertia.rotation,
            );
            to_inertial[id] = Some(inertial.inverse());
            body.pose *= inertial;
            let rotation = inertial.rotation.to_rotation_matrix();
            let moments = (rotation.matrix().transpose() * body.inertia.tensor * rotation.matrix())
                .diagonal();
            body.inertia.tensor = Matrix3::from_diagonal(&moments);
            body.inertia.center = Vec3::zeros();
            body.inertia.rotation = UnitQuaternion::identity();
            write_free_pose(&mut model.qpos0[model.joints[joint_id].qpos..], &body.pose);
        }
        for (body, pose) in model
            .geoms
            .iter_mut()
            .map(|item| (item.body, &mut item.pose))
            .chain(
                model
                    .sites
                    .iter_mut()
                    .map(|item| (item.body, &mut item.pose)),
            )
            .chain(
                model
                    .cameras
                    .iter_mut()
                    .map(|item| (item.body, &mut item.pose)),
            )
        {
            if let Some(frame) = &to_inertial[body] {
                *pose = frame * *pose;
            }
        }
        for light in &mut model.lights {
            if let Some(frame) = &to_inertial[light.body] {
                light.position = frame.transform_point(&light.position.into()).coords;
                light.direction = frame.rotation * light.direction;
            }
        }
    }
}

// The Jacobi rotations and swap order match MuJoCo's principal frame convention.
// In a free joint the signs and order of those axes determine the coordinates.
pub(super) fn principal_rotation(tensor: Matrix3<f64>) -> UnitQuaternion<f64> {
    principal_rotation_with_tolerance(tensor, 0.)
}

pub(super) fn principal_rotation_with_tolerance(
    tensor: Matrix3<f64>,
    relative_tolerance: f64,
) -> UnitQuaternion<f64> {
    principal_axes(tensor, relative_tolerance).0
}

fn principal_axes(tensor: Matrix3<f64>, relative_tolerance: f64) -> (UnitQuaternion<f64>, Vec3) {
    let size = tensor.abs().max();
    let mut frame = UnitQuaternion::<f64>::identity();
    let mut diagonal = Vec3::zeros();
    for _ in 0..500 {
        let axes = principal_basis(frame);
        let principal = axes.transpose() * tensor * axes;
        diagonal = principal.diagonal();
        let (row, col, axis) = [(1, 2, 0), (0, 2, 1), (0, 1, 2)]
            .into_iter()
            .rev()
            .max_by(|&(r1, c1, _), &(r2, c2, _)| {
                principal[(r1, c1)]
                    .abs()
                    .total_cmp(&principal[(r2, c2)].abs())
            })
            .unwrap();
        let coupling = principal[(row, col)];
        if coupling.abs() <= relative_tolerance.max(4e-15) * size {
            break;
        }
        let ratio = (diagonal[col] - diagonal[row]) / (2. * coupling);
        let sign = if ratio >= 0. { 1. } else { -1. };
        let tangent = sign / (ratio.abs() + (1. + ratio * ratio).sqrt());
        let half = tangent / (1. + (1. + tangent * tangent).sqrt());
        let real = 1. / (1. + half * half).sqrt();
        let mut imaginary = Vec3::zeros();
        imaginary[axis] = if axis == 1 { half } else { -half } * real;
        frame = principal_step(frame, Quaternion::from_parts(real, imaginary));
    }
    for left in [0, 1, 0] {
        if diagonal[left] + relative_tolerance.max(1e-12) * size < diagonal[left + 1] {
            let value = diagonal[left];
            diagonal[left] = diagonal[left + 1];
            diagonal[left + 1] = value;
            let axis = (left + 2) % 3;
            // Use the compiler's rounded quarter-turn components. The
            // resulting frame keeps their rounding when already unit length
            // to MuJoCo's compiler tolerance.
            let component = 0.707106781186548;
            let quarter_turn = Quaternion::from_parts(component, Vec3::ith(axis, component));
            frame = principal_step(frame, quarter_turn);
        }
    }
    (frame, diagonal)
}

fn principal_step(frame: UnitQuaternion<f64>, step: Quaternion<f64>) -> UnitQuaternion<f64> {
    let q = frame.into_inner() * step;
    let length = (q.w * q.w + q.i * q.i + q.j * q.j + q.k * q.k).sqrt();
    UnitQuaternion::new_unchecked(if (length - 1.).abs() > 1e-14 {
        q / length
    } else {
        q
    })
}

pub(super) fn principal_basis(frame: UnitQuaternion<f64>) -> Matrix3<f64> {
    let q = frame.quaternion();
    let (w, x, y, z) = (q.w, q.i, q.j, q.k);
    let (ww, xx, yy, zz) = (w * w, x * x, y * y, z * z);
    Matrix3::new(
        ww + xx - yy - zz,
        2. * (x * y - w * z),
        2. * (x * z + w * y),
        2. * (x * y + w * z),
        ww - xx + yy - zz,
        2. * (y * z - w * x),
        2. * (x * z - w * y),
        2. * (y * z + w * x),
        ww - xx - yy + zz,
    )
}

#[derive(Clone, Copy, Debug, Default)]
enum Inference {
    #[default]
    Auto,
    Always,
    Never,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MassOptions {
    inference: Inference,
    bound_mass: f64,
    bound_inertia: f64,
    total_mass: f64,
    balance: bool,
}

impl MassOptions {
    pub(super) fn groups(node: &Element) -> Result<std::ops::RangeInclusive<u32>, String> {
        let [lo, hi] = node.array("inertiagrouprange", [0., 5.])?;
        if lo < 0. || hi < lo || hi > u32::MAX as f64 || lo.fract() != 0. || hi.fract() != 0. {
            return Err("Invalid compiler inertiagrouprange".into());
        }
        Ok(lo as u32..=hi as u32)
    }

    pub(super) fn read(node: &Element) -> Result<Self, String> {
        Ok(Self {
            inference: match node.attr("inertiafromgeom").unwrap_or("auto") {
                "auto" => Inference::Auto,
                "true" => Inference::Always,
                "false" => Inference::Never,
                value => return Err(format!("Invalid inertiafromgeom={value:?}")),
            },
            bound_mass: node.number("boundmass", 0.)?,
            bound_inertia: node.number("boundinertia", 0.)?,
            total_mass: node.number("settotalmass", -1.)?,
            balance: node.boolean("balanceinertia", false)?,
        })
    }

    pub(super) fn force_inference(&self) -> bool {
        matches!(self.inference, Inference::Always)
    }

    pub(super) fn infers(&self, explicit: bool) -> bool {
        match self.inference {
            Inference::Auto => !explicit,
            Inference::Always => true,
            Inference::Never => false,
        }
    }

    pub(super) fn inertial(
        &self,
        node: &Element,
        pose: Pose,
        scale: Scale,
    ) -> Result<Inertia, String> {
        node.leaf("pos quat euler axisangle xyaxes zaxis mass diaginertia fullinertia")?;
        let mass = node.number("mass", 0.)?;
        let diagonal: Vec3 = node.array("diaginertia", [0.; 3])?.into();
        let basis = pose.rotation.to_rotation_matrix();
        let full = node.attr("fullinertia").is_some();
        let local = if full {
            if diagonal != Vec3::zeros()
                || node.attr("euler").is_some()
                || node.attr("axisangle").is_some()
                || node.attr("xyaxes").is_some()
                || node.attr("zaxis").is_some()
            {
                return Err(
                    "Full inertia conflicts with diagonal inertia or alternate orientation".into(),
                );
            }
            let [xx, yy, zz, xy, xz, yz] = node.array("fullinertia", [0.; 6])?;
            Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz)
        } else {
            Matrix3::from_diagonal(&diagonal)
        };
        let mut inertia = Inertia {
            mass,
            center: pose.translation.vector,
            tensor: basis.matrix() * local * basis.matrix().transpose(),
            rotation: pose.rotation,
        };
        scale.inertia(&mut inertia);
        if full || (!scale.is_uniform() && diagonal != Vec3::zeros()) {
            // Anisotropic scaling promotes diagonal inertia to a full tensor.
            let (rotation, moments) = principal_axes(inertia.tensor, 0.);
            if moments.z < MIN_GEOM_MASS
                && (self.bound_inertia <= 0. || moments.z < -MIN_GEOM_MASS * moments.x.max(1.))
            {
                return Err("Full inertia must have positive principal moments".into());
            }
            inertia.rotation = rotation;
        }
        Ok(inertia)
    }

    pub(super) fn adjust(&self, inertia: &mut Inertia) -> Result<bool, String> {
        let old_mass = inertia.mass;
        inertia.mass = old_mass.max(self.bound_mass);
        let basis = inertia.rotation.to_rotation_matrix();
        let principal = (basis.matrix().transpose() * inertia.tensor * basis.matrix()).diagonal();
        let mut adjusted = principal.map(|moment| moment.max(self.bound_inertia));
        if inertia.mass < 0. || adjusted.min() < 0. {
            return Err("Mass and principal moments must be nonnegative".into());
        }
        let trace = adjusted.sum();
        if 2. * adjusted.max() > trace + 1e-12 * trace {
            if !self.balance {
                return Err("Inertial principal moments violate the triangle inequality".into());
            }
            adjusted = Vec3::repeat(trace / 3.);
        }
        if adjusted != principal {
            inertia.tensor =
                basis.matrix() * Matrix3::from_diagonal(&adjusted) * basis.matrix().transpose();
        }
        Ok(adjusted != principal || inertia.mass != old_mass)
    }

    pub(super) fn rescale(&self, bodies: &mut [Body]) -> Result<(), String> {
        if self.total_mass <= 0. {
            return Ok(());
        }
        let total = bodies
            .iter()
            .skip(1)
            .map(|body| body.inertia.mass)
            .sum::<f64>();
        let scale = self.total_mass / total.max(MIN_INERTIA);
        if !scale.is_finite() {
            return Err("Total mass scaling is out of range".into());
        }
        for body in bodies.iter_mut().skip(1) {
            body.inertia.mass *= scale;
            body.inertia.tensor *= scale;
            if !body.inertia.tensor.iter().all(|value| value.is_finite())
                || !body.inertia.mass.is_finite()
            {
                return Err("Scaled body mass or inertia is out of range".into());
            }
        }
        Ok(())
    }
}

impl Inertia {
    pub(super) fn transform(&mut self, pose: Pose) {
        self.center = pose.transform_point(&self.center.into()).coords;
        let rotation = pose.rotation.to_rotation_matrix();
        self.tensor = rotation.matrix() * self.tensor * rotation.matrix().transpose();
        self.rotation = pose.rotation * self.rotation;
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod native_tests {
    use crate::{Assets, Model, State};

    #[test]
    fn scaled_urdf_inertias_are_validated_in_compiled_units() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        for (frame, unit, bounds, valid) in [
            (r#"scale="10""#, 2e-15, "", true),
            (r#"scale="10 12 8" scaling="geometry""#, 2e-15, "", true),
            (r#"scale=".004""#, 0.002, "", false),
            (
                r#"scale=".004""#,
                0.002,
                r#"<mujoco><compiler boundinertia="2e-14"/></mujoco>"#,
                true,
            ),
        ] {
            let robot = format!(
                r#"<robot name="rotor">
                    {bounds}
                    <link name="world"/>
                    <link name="rotor">
                        <inertial>
                            <origin rpy=".2 -.3 .4"/>
                            <mass value=".5"/>
                            <inertia ixx="{}" iyy="{}" izz="{}" ixy="{}" ixz="0" iyz="0"/>
                        </inertial>
                    </link>
                    <joint name="spin" type="continuous">
                        <parent link="world"/><child link="rotor"/><axis xyz="0 0 1"/>
                        <dynamics damping="{}"/>
                    </joint>
                </robot>"#,
                3. * unit,
                2.5 * unit,
                2. * unit,
                0.1 * unit,
                0.5 * unit,
            );
            let assets = Assets::from([("rotor.urdf".into(), robot.into_bytes())]);
            let scene = format!(
                r#"<mujoco>
                    <asset><model file="rotor.urdf"/></asset>
                    <worldbody>
                        <frame {frame}><attach model="rotor" prefix="robot/"/></frame>
                    </worldbody>
                </mujoco>"#
            );
            let native = library.load_bundle("scene.xml", scene.as_bytes(), &assets);
            let rust = Model::from_xml(&scene, &assets);
            if !valid {
                assert!(
                    native
                        .err()
                        .is_some_and(|error| error.contains("positive eigenvalues")),
                    "native must reject the scaled principal moments for {frame}"
                );
                assert!(
                    rust.err()
                        .is_some_and(|error| error.contains("positive principal moments")),
                    "Rust must reject the scaled principal moments for {frame}"
                );
                continue;
            }
            let native = native.unwrap();
            let rust = rust.unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            let rust_bytes = rust.to_hermetic_mjb().unwrap();
            let expected = crate::mjb::read(&native_bytes).unwrap();
            let compiled = crate::mjb::read(&rust_bytes).unwrap();
            let inertia = |model: &crate::mjcf::Model| {
                model
                    .bodies
                    .iter()
                    .find(|body| body.name == "robot/rotor")
                    .unwrap()
                    .inertia
                    .clone()
            };
            let expected = inertia(&expected);
            let compiled = inertia(&compiled);
            assert!((compiled.mass - expected.mass).abs() < 1e-12);
            assert!((compiled.tensor - expected.tensor).norm() < 1e-22);
            assert!(compiled.rotation.angle_to(&expected.rotation) < 1e-12);

            let imported = Model::from_bytes("native.mjb", &native_bytes, &Assets::new()).unwrap();
            let exported = library.load_mjb(&rust_bytes).unwrap();
            let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
            let mut rust = [rust.make_data().unwrap(), imported.make_data().unwrap()];
            for data in &mut native {
                data.qvel_mut()[0] = 0.7;
            }
            for data in &mut rust {
                data.qvel_mut()[0] = 0.7;
            }
            for _ in 0..6 {
                native.iter_mut().for_each(|data| data.step());
                rust.iter_mut().for_each(|data| data.step().unwrap());
                for actual in [native[1].qvel(), rust[0].qvel(), rust[1].qvel()] {
                    assert!((actual[0] - native[0].qvel()[0]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn primitive_shell_inertia_matches_native_and_transfers_through_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option gravity=".1 -.2 -.4"><flag contact="disable"/></option>
            <default><geom shellinertia="true"/></default>
            <asset><hfield name="terrain" nrow="2" ncol="2" size=".3 .4 .15 .08" elevation="0 1 .5 .3"/></asset>
            <worldbody>
                <body name="sphere"><freejoint/><geom size=".15" density="13"/></body>
                <body name="capsule" pos="1 0 0"><freejoint/>
                    <geom type="capsule" size=".12" fromto="-.04 0 -.15 .03 .06 .23" density="21"/>
                </body>
                <frame scale="1.4" massscale=".7">
                    <body name="cylinder" pos="2 0 0"><freejoint/>
                        <geom type="cylinder" size=".13 .25" density="9"/>
                    </body>
                    <body name="box" pos="3 0 0"><freejoint/>
                        <geom type="box" size=".12 .18 .26" mass="2.2"/>
                    </body>
                </frame>
                <body name="ellipsoid" pos="5 0 0"><freejoint/>
                    <geom type="ellipsoid" size=".13 .21 .32" density="7"/>
                </body>
                <body name="solid" pos="6 0 0"><freejoint/>
                    <geom size=".15" density="13" shellinertia="false"/>
                </body>
                <body name="terrain" pos="7 0 0"><geom type="hfield" hfield="terrain" density="11"/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native = library
            .load_bundle("model.xml", xml.as_bytes(), &assets)
            .unwrap();
        let model = Model::from_xml(xml, &assets).unwrap();
        let exported_bytes = model.to_hermetic_mjb().unwrap();
        let native_bytes = native.to_hermetic_mjb().unwrap();
        let imported = Model::from_bytes("native.mjb", &native_bytes, &Assets::new()).unwrap();
        let exported = library.load_mjb(&exported_bytes).unwrap();
        let rust_compiled = crate::mjb::read(&exported_bytes).unwrap();
        let native_compiled = crate::mjb::read(&native_bytes).unwrap();
        let inertia = &rust_compiled.bodies[model.body_id("sphere").unwrap()].inertia;
        let expected_mass = 13. * 4. * std::f64::consts::PI * 0.15_f64.powi(2);
        assert!((inertia.mass - expected_mass).abs() < 1e-12);
        assert!(
            (inertia.tensor[(0, 0)] - 2. * expected_mass * 0.15_f64.powi(2) / 3.).abs() < 1e-12
        );
        for (actual, expected) in rust_compiled
            .bodies
            .iter()
            .zip(&native_compiled.bodies)
            .skip(1)
        {
            assert_eq!(actual.name, expected.name);
            assert!(
                (actual.inertia.mass - expected.inertia.mass).abs() < 1e-12,
                "{} mass",
                actual.name
            );
            assert!(
                (actual.inertia.tensor - expected.inertia.tensor).norm() < 1e-9,
                "{} inertia",
                actual.name
            );
            assert!(
                (actual.inertia.center - expected.inertia.center).norm() < 1e-12,
                "{} center",
                actual.name
            );
        }

        let mut native_data = native.make_data().unwrap();
        let mut exported_data = exported.make_data().unwrap();
        let mut rust_data = model.make_data().unwrap();
        let mut imported_data = imported.make_data().unwrap();
        let force: Vec<_> = (0..native_data.qvel().len())
            .map(|i| (i as f64 + 0.5).cos() * 0.17)
            .collect();
        for data in [&mut native_data, &mut exported_data] {
            data.set_state(State::AppliedForce, &force).unwrap();
            data.forward();
        }
        for data in [&mut rust_data, &mut imported_data] {
            data.set_state(State::AppliedForce, &force).unwrap();
            data.forward().unwrap();
        }
        for _ in 0..5 {
            for qacc in [exported_data.qacc(), rust_data.qacc(), imported_data.qacc()] {
                assert_eq!(qacc.len(), native_data.qacc().len());
                for (&actual, &expected) in qacc.iter().zip(native_data.qacc()) {
                    assert!((actual - expected).abs() < 1e-7, "{actual} vs {expected}");
                }
            }
            native_data.step();
            exported_data.step();
            rust_data.step().unwrap();
            imported_data.step().unwrap();
        }
    }

    #[test]
    fn mesh_shell_inertia_inherits_from_asset_defaults() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <default><default class="surface"><mesh inertia="shell"/></default></default>
            <asset><mesh name="tetra" class="surface" vertex="0 0 0 .2 0 0 0 .3 0 0 0 .4"
                  face="0 2 1 0 1 3 1 2 3 2 0 3"/></asset>
            <worldbody><body name="shell"><freejoint/>
                <geom type="mesh" mesh="tetra" shellinertia="false" density="5"/>
            </body></worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let library = crate::native::Library::open_installed().unwrap();
        let native = library
            .load_bundle("model.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let native = crate::mjb::read(&native.to_hermetic_mjb().unwrap()).unwrap();
        let rust = crate::mjb::read(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let a = &rust.bodies[1].inertia;
        let b = &native.bodies[1].inertia;
        assert!((a.mass - b.mass).abs() < 1e-12);
        assert!((a.tensor - b.tensor).norm() < 1e-8);
        assert!((a.center - b.center).norm() < 1e-8);

        let xml = xml.replace("shellinertia=\"false\"", "shellinertia=\"true\"");
        let native = library
            .load_bundle("model.xml", xml.as_bytes(), &assets)
            .err()
            .unwrap();
        let rust = Model::from_xml(&xml, &assets).err().unwrap();
        assert!(native.contains("mesh asset"), "{native}");
        assert!(rust.contains("mesh asset"), "{rust}");
    }
}
