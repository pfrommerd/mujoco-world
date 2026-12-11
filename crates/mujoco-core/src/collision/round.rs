use super::{Contact, Geom, Pose, Shape, Vec3, capsule};

pub(super) fn sphere_axial(
    radius: f64,
    axial: &Geom,
    sphere_pose: &Pose,
    axial_pose: &Pose,
    margin: f64,
) -> Option<Contact> {
    let sphere = sphere_pose.translation.vector;
    let center = axial_pose.translation.vector;
    let axis = axial_pose.rotation * Vec3::z();
    let fallback = (sphere_pose.rotation * Vec3::z()).cross(&axis);
    let offset = sphere - center;
    let along_axis = axis.dot(&offset);
    let (outer_radius, half_length) = (axial.size.x, axial.size.y);
    let round = |point, other_radius| {
        capsule::round_contact(sphere, point, [radius, other_radius], margin, fallback)
    };
    if axial.shape == Shape::Capsule {
        return round(
            center + axis * along_axis.clamp(-half_length, half_length),
            outer_radius,
        );
    }

    let radial_offset = offset - along_axis * axis;
    let radial_squared = radial_offset.norm_squared();
    let within_length = along_axis.abs() < half_length;
    let within_radius = radial_squared < outer_radius * outer_radius;
    let cap_depth = half_length - along_axis.abs();
    if within_length && (!within_radius || cap_depth >= outer_radius - radial_squared.sqrt()) {
        return round(center + along_axis * axis, outer_radius);
    }

    let outward = if along_axis > 0. { axis } else { -axis };
    if within_radius {
        let distance = -cap_depth - radius;
        return (distance <= margin).then(|| Contact {
            point: sphere - (radius + 0.5 * distance) * outward,
            normal: -outward,
            distance,
        });
    }
    let rim =
        center + half_length * outward + radial_offset * (outer_radius / radial_squared.sqrt());
    round(rim, 0.)
}

pub(super) fn capsules(
    a: Vec3,
    b: Vec3,
    p: &Pose,
    q: &Pose,
    margin: f64,
    mut add: impl FnMut(Contact),
) {
    let axes = [p.rotation * Vec3::z(), q.rotation * Vec3::z()];
    let to_segment = |pose: &Pose, half_axis| {
        let center = pose.translation.vector;
        [center - half_axis, center + half_axis]
    };
    let [a0, a1] = to_segment(p, axes[0] * a.y);
    let [b0, b1] = to_segment(q, axes[1] * b.y);
    let (u, v) = (a1 - a0, b1 - b0);
    let fallback = axes[0].cross(&axes[1]);
    for [s, t] in capsule::segment_parameters(a0 - b0, u, v)
        .into_iter()
        .flatten()
    {
        if let Some(contact) =
            capsule::round_contact(a0 + s * u, b0 + t * v, [a.x, b.x], margin, fallback)
        {
            add(contact);
        }
    }
}

#[cfg(all(test, feature = "native-bindings"))]
mod tests {
    use crate::{Assets, Model, native::Library};

    #[test]
    fn axial_primitive_contacts_match_native_after_mjb_transfer() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        for (fixed, moving, position, euler, count) in [
            ("cylinder", "sphere", ".116 .011 .03", "0 0 0", 1.),
            ("cylinder", "sphere", ".026 .015 .23", "0 0 0", 1.),
            ("cylinder", "sphere", ".123 .012 -.222", "0 0 0", 1.),
            ("cylinder", "sphere", ".062 .01 .13", "0 0 0", 1.),
            ("cylinder", "sphere", ".009 .01 .17", "0 0 0", 1.),
            ("capsule", "sphere", ".122 .016 .229", "0 0 0", 1.),
            ("capsule", "sphere", "0 0 .11", "0 .3 0", 1.),
            ("capsule", "capsule", ".12 .022 .028", "0 0 0", 2.),
            ("capsule", "capsule", ".12 .022 .028", "0 .00004 0", 2.),
            ("capsule", "capsule", ".12 .022 .028", "0 .34 0", 1.),
            ("capsule", "capsule", ".12 .022 .55", "0 0 0", 0.),
        ] {
            let size = if moving == "sphere" {
                ".065"
            } else {
                ".067 .16"
            };
            let xml = format!(
                r#"<mujoco>
                    <compiler angle="radian"/>
                    <option gravity=".13 -.11 -.4" tolerance="1e-13"/>
                    <worldbody>
                        <geom name="fixed" type="{fixed}" size=".095 .20"/>
                        <body pos="{position}" euler="{euler}">
                            <freejoint/>
                            <geom name="moving" type="{moving}" size="{size}" mass="1.7"/>
                        </body>
                    </worldbody>
                    <sensor>
                        <contact geom1="fixed" geom2="moving" num="2" data="found dist pos normal"/>
                    </sensor>
                </mujoco>"#,
            );
            let native = library
                .load_bundle("shape.xml", xml.as_bytes(), &assets)
                .unwrap();
            let model = Model::from_xml(&xml, &assets).unwrap();
            let imported =
                Model::from_bytes("shape.mjb", &native.to_hermetic_mjb().unwrap(), &assets)
                    .unwrap();
            let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
            let mut reference = native.make_data().unwrap();
            let mut roundtrip = exported.make_data().unwrap();
            reference.forward();
            roundtrip.forward();
            let label = format!("{fixed}/{moving} at {position} with rotation {euler}");
            assert_eq!(reference.sensordata()[0], count, "{label}");
            for model in [&model, &imported] {
                let mut data = model.make_data().unwrap();
                data.forward().unwrap();
                for (actual, expected) in [
                    (data.sensordata(), reference.sensordata()),
                    (data.sensordata(), roundtrip.sensordata()),
                    (data.qacc(), reference.qacc()),
                ] {
                    assert_eq!(actual.len(), expected.len());
                    for (channel, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (actual - expected).abs() < 1e-7,
                            "{label}, channel {channel}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn urdf_capsule_dynamics_match_native_after_mjb_transfer() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = Library::open_installed().unwrap();
        let assets = Assets::new();
        let urdf = br#"<robot name="capsule contact">
            <mujoco>
                <option gravity=".1 .15 -1" tolerance="1e-13">
                    <flag multiccd="disable"/>
                </option>
            </mujoco>
            <link name="world">
                <collision name="fixed">
                    <geometry><capsule radius=".095" length=".4"/></geometry>
                </collision>
            </link>
            <link name="moving">
                <inertial>
                    <mass value="1.7"/>
                    <inertia ixx=".014" iyy=".014" izz=".004" ixy="0" ixz="0" iyz="0"/>
                </inertial>
                <collision name="capsule">
                    <geometry><capsule radius=".067" length=".32"/></geometry>
                </collision>
            </link>
            <joint name="float" type="floating">
                <parent link="world"/><child link="moving"/>
                <origin xyz=".12 .022 .028"/>
            </joint>
        </robot>"#;
        let native = library.load_bundle("capsule.urdf", urdf, &assets).unwrap();
        let model = Model::from_bytes("capsule.urdf", urdf, &assets).unwrap();
        let imported =
            Model::from_bytes("capsule.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported = library.load_mjb(&model.to_hermetic_mjb().unwrap()).unwrap();
        let mut reference = native.make_data().unwrap();
        let mut roundtrip = exported.make_data().unwrap();
        let mut authored = model.make_data().unwrap();
        let mut imported = imported.make_data().unwrap();
        for step in 0..8 {
            reference.step();
            roundtrip.step();
            authored.step().unwrap();
            imported.step().unwrap();
            for (actual, expected) in [
                (authored.qacc(), reference.qacc()),
                (imported.qacc(), reference.qacc()),
                (authored.qacc(), roundtrip.qacc()),
                (authored.qpos(), reference.qpos()),
            ] {
                assert_eq!(actual.len(), expected.len());
                for (dof, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 1e-7,
                        "step {step}, component {dof}: {actual} vs {expected}",
                    );
                }
            }
        }
        assert!(reference.qpos()[0] > 0.12);
    }
}
