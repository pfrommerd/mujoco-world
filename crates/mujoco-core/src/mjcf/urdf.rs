//! Lower MuJoCo's URDF dialect into the shared model compiler.
use std::collections::{BTreeMap, BTreeSet};

use super::{
    COMPILER_ATTRIBUTES, Element, OPTION_ATTRIBUTES, OPTION_FLAG_ATTRIBUTES, Pose, SIZE_ATTRIBUTES,
    Translation3, UnitQuaternion, Vec3, muscle::LENGTH_RANGE_ATTRIBUTES,
};

fn child<'a>(node: &'a Element, tag: &str) -> Result<Option<&'a Element>, String> {
    let mut matches = node.children.iter().filter(|child| child.tag == tag);
    let child = matches.next();
    if matches.next().is_some() {
        return Err(format!("Repeated URDF <{tag}> in <{}>", node.tag));
    }
    Ok(child)
}

fn required_child<'a>(node: &'a Element, tag: &str) -> Result<&'a Element, String> {
    child(node, tag)?.ok_or_else(|| format!("<{}> requires <{tag}>", node.tag))
}

fn element(tag: &str) -> Element {
    Element {
        tag: tag.into(),
        ..Default::default()
    }
}

// MuJoCo reads known fields in URDF extensions and ignores the remaining metadata.
fn extension(
    node: &Element,
    attributes: &str,
    subelement: Option<(&str, &str)>,
) -> Result<Element, String> {
    let attrs = node
        .attrs
        .iter()
        .filter(|(key, _)| attributes.split_ascii_whitespace().any(|name| name == *key))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let mut children = Vec::new();
    if let Some((tag, attrs)) = subelement
        && let Some(node) = child(node, tag)?
    {
        children.push(extension(node, attrs, None)?);
    }
    Ok(Element {
        tag: node.tag.clone(),
        attrs,
        children,
        ..Default::default()
    })
}

fn set(node: &mut Element, key: &str, value: impl Into<String>) {
    node.attrs.insert(key.into(), value.into());
}

fn numbers(node: &mut Element, key: &str, values: &[f64]) {
    set(
        node,
        key,
        values
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join(" "),
    );
}

// MuJoCo's URDF reader treats a blank optional numeric field as omitted.
fn optional_numbers<const N: usize>(node: &Element, key: &str) -> Result<Option<[f64; N]>, String> {
    node.attr(key)
        .filter(|value| !value.trim_ascii().is_empty())
        .map(|_| node.array(key, [0.; N]))
        .transpose()
}

fn origin(node: &Element, target: &mut Element) -> Result<(), String> {
    let Some(origin) = child(node, "origin")? else {
        return Ok(());
    };
    let [roll, pitch, yaw] = optional_numbers(origin, "rpy")?.unwrap_or([0.; 3]);
    let xyz = optional_numbers(origin, "xyz")?.unwrap_or([0.; 3]);
    let pose = Pose::from_parts(
        Translation3::from(xyz),
        UnitQuaternion::from_euler_angles(roll, pitch, yaw),
    );
    let q = pose.rotation.quaternion();
    numbers(target, "pos", pose.translation.vector.as_slice());
    numbers(target, "quat", &[q.w, q.i, q.j, q.k]);
    Ok(())
}

struct Link<'a> {
    spec: &'a Element,
    parent: Option<&'a Element>,
    joints: Vec<Element>,
    children: Vec<usize>,
}

#[derive(Default)]
struct Geometries {
    names: BTreeSet<String>,
    mesh_names: BTreeSet<String>,
    mesh_counts: BTreeMap<String, usize>,
    strip_path: bool,
    meshes: BTreeMap<(String, [u64; 3]), String>,
    materials: BTreeMap<String, [f64; 4]>,
    assets: Vec<Element>,
}

pub(super) fn lower(robot: Element, dir: &str) -> Result<Element, String> {
    let mut root = element("mujoco");
    root.directory = dir.into();
    set(
        &mut root,
        "model",
        robot.attr("name").unwrap_or("MuJoCo Model"),
    );

    let empty = Element::default();
    let extensions = child(&robot, "mujoco")?.unwrap_or(&empty);
    let authored_compiler = child(extensions, "compiler")?;
    let discard_visual =
        authored_compiler.map_or(Ok(true), |node| node.boolean("discardvisual", true))?;
    let mut compiler = authored_compiler
        .map(|node| {
            extension(
                node,
                COMPILER_ATTRIBUTES,
                Some(("lengthrange", LENGTH_RANGE_ATTRIBUTES)),
            )
        })
        .transpose()?
        .unwrap_or_else(|| element("compiler"));
    compiler.attrs.remove("discardvisual");
    if let Some(angle) = compiler.attr("angle")
        && !matches!(angle, "degree" | "radian")
    {
        return Err(format!("Unsupported compiler angle {angle:?}"));
    }
    set(&mut compiler, "angle", "radian");
    for default in ["strippath", "fusestatic"] {
        compiler
            .attrs
            .entry(default.into())
            .or_insert_with(|| "true".into());
    }
    let strip_path = compiler.boolean("strippath", true)?;
    root.children.push(compiler);
    if let Some(option) = child(extensions, "option")? {
        root.children.push(extension(
            option,
            OPTION_ATTRIBUTES,
            Some(("flag", OPTION_FLAG_ATTRIBUTES)),
        )?);
    }
    if let Some(size) = child(extensions, "size")? {
        root.children.push(extension(size, SIZE_ATTRIBUTES, None)?);
    }

    let mut links = Vec::new();
    let mut ids = BTreeMap::new();
    for spec in robot.children.iter().filter(|node| node.tag == "link") {
        let name = spec.required("name")?;
        if name.is_empty() || ids.insert(name, links.len()).is_some() {
            return Err(format!("Invalid or repeated URDF link name {name:?}"));
        }
        links.push(Link {
            spec,
            parent: None,
            joints: Vec::new(),
            children: Vec::new(),
        });
    }
    let mut joint_names = BTreeSet::new();
    let mut scalar_joints = BTreeSet::new();
    for joint in robot.children.iter().filter(|node| node.tag == "joint") {
        let parent = required_child(joint, "parent")?.required("link")?;
        let child = required_child(joint, "child")?.required("link")?;
        let from = *ids
            .get(parent)
            .ok_or_else(|| format!("Unknown URDF parent link {parent:?}"))?;
        let to = *ids
            .get(child)
            .ok_or_else(|| format!("Unknown URDF child link {child:?}"))?;
        if links[to].parent.replace(joint).is_some() || child == "world" {
            return Err(format!(
                "Invalid or repeated parent for URDF link {child:?}"
            ));
        }
        // URDF assigns names to the generated joints in declaration order.
        // An already registered name leaves the later joint unnamed.
        let mut lowered = lower_joint(joint)?;
        for joint in &mut lowered {
            let name = joint.name();
            if name.is_empty() {
                continue;
            }
            if !joint_names.insert(name.clone()) {
                joint.attrs.remove("name");
            } else if matches!(joint.attr("type"), Some("slide" | "hinge")) {
                scalar_joints.insert(name);
            }
        }
        links[to].joints = lowered;
        links[from].children.push(to);
    }

    let mut geometry = Geometries {
        strip_path,
        ..Geometries::default()
    };
    collect_colors(&robot, &mut geometry.materials)?;
    // MuJoCo registers mesh and geom names in link declaration order, before
    // joints determine the tree order of the compiled geoms.
    let mut link_geometries = links
        .iter()
        .map(|link| geometry.lower_link(link.spec, discard_visual))
        .collect::<Result<Vec<_>, _>>()?;
    let roots: Vec<_> = (0..links.len())
        .filter(|&id| links[id].parent.is_none())
        .collect();
    let mut pending: Vec<_> = roots.iter().rev().copied().collect();
    let mut order = Vec::with_capacity(links.len());
    while let Some(id) = pending.pop() {
        order.push(id);
        pending.extend(links[id].children.iter().rev().copied());
    }
    if order.len() != links.len() {
        return Err("URDF joint graph contains a cycle".into());
    }
    let mut bodies = vec![None; links.len()];
    for id in order.into_iter().rev() {
        let link = &mut links[id];
        let mut body = lower_link(link)?;
        body.children.append(&mut link_geometries[id]);
        body.children
            .extend(link.children.iter().map(|&id| bodies[id].take().unwrap()));
        bodies[id] = Some(body);
    }
    let mut world = element("worldbody");
    for id in roots {
        let mut body = bodies[id].take().unwrap();
        if links[id].spec.attr("name") == Some("world") {
            world.children.extend(
                body.children
                    .drain(..)
                    .filter(|child| child.tag != "inertial"),
            );
        } else {
            world.children.push(body);
        }
    }
    let mut asset = element("asset");
    asset.children = geometry.assets;
    root.children.extend([asset, world]);
    let mut equalities = element("equality");
    for joint in robot.children.iter().filter(|node| node.tag == "joint") {
        if joint.attr("type") == Some("fixed") {
            continue;
        }
        let Some(mimic) = child(joint, "mimic")? else {
            continue;
        };
        let driver = mimic.required("joint")?;
        let [offset] = optional_numbers(mimic, "offset")?.unwrap_or([0.]);
        let [multiplier] = optional_numbers(mimic, "multiplier")?.unwrap_or([1.]);
        let name = joint.required("name")?;
        if !scalar_joints.contains(name) || !scalar_joints.contains(driver) {
            continue;
        }
        let mut equality = element("joint");
        set(&mut equality, "joint1", name);
        set(&mut equality, "joint2", driver);
        numbers(&mut equality, "polycoef", &[offset, multiplier, 0., 0., 0.]);
        equalities.children.push(equality);
    }
    root.children.push(equalities);
    Ok(root)
}

fn collect_colors(node: &Element, colors: &mut BTreeMap<String, [f64; 4]>) -> Result<(), String> {
    if node.tag == "material"
        && let Some(name) = node.attr("name")
        && !colors.contains_key(name)
        && let Some(color) = child(node, "color")?
    {
        color.required("rgba")?;
        colors.insert(name.into(), color.array("rgba", [0.; 4])?);
    }
    for node in &node.children {
        collect_colors(node, colors)?;
    }
    Ok(())
}

fn lower_link(link: &mut Link<'_>) -> Result<Element, String> {
    let mut body = element("body");
    set(&mut body, "name", link.spec.name());
    if let Some(joint) = link.parent {
        origin(joint, &mut body)?;
        body.children.append(&mut link.joints);
    }
    if let Some(inertial) = child(link.spec, "inertial")? {
        let mut lowered = element("inertial");
        origin(inertial, &mut lowered)?;
        let mass = required_child(inertial, "mass")?;
        mass.required("value")?;
        numbers(&mut lowered, "mass", &[mass.number("value", 0.)?]);
        let data = required_child(inertial, "inertia")?;
        let mut tensor = [0.; 6];
        for (value, key) in tensor
            .iter_mut()
            .zip(["ixx", "iyy", "izz", "ixy", "ixz", "iyz"])
        {
            data.required(key)?;
            *value = data.number(key, 0.)?;
        }
        if tensor.iter().any(|&value| value != 0.) {
            numbers(&mut lowered, "fullinertia", &tensor);
        }
        body.children.push(lowered);
    }

    Ok(body)
}

fn lower_joint(joint: &Element) -> Result<Vec<Element>, String> {
    let name = joint.required("name")?;
    let kind = joint.required("type")?;
    let axis = if let Some(axis) = child(joint, "axis")? {
        axis.required("xyz")?;
        Vec3::from(axis.array("xyz", [1., 0., 0.])?)
    } else {
        Vec3::x()
    };
    let mut lowered = Vec::new();
    let mut make = |name: &str, ty, direction: Vec3| {
        let mut node = element("joint");
        set(&mut node, "name", name);
        set(&mut node, "type", ty);
        numbers(&mut node, "axis", direction.as_slice());
        lowered.push(node);
    };
    match kind {
        "fixed" => return Ok(lowered),
        "revolute" | "continuous" => make(name, "hinge", axis),
        "prismatic" => make(name, "slide", axis),
        "spherical" => make(name, "ball", axis),
        "floating" => make(name, "free", axis),
        "planar" => {
            // MuJoCo tests the unnormalized lateral component when constructing
            // the slide frame. The generated hinge still uses the authored axis.
            let normal = if axis.x * axis.x + axis.y * axis.y < 1e-14 {
                Vec3::new(0., 0., if axis.z < 0. { -1. } else { 1. })
            } else {
                axis
            };
            let plane = super::rotation_from_z(super::unit(normal)?);
            make(&format!("{name}_TX"), "slide", plane * Vec3::x());
            make(&format!("{name}_TY"), "slide", plane * Vec3::y());
            make(&format!("{name}_RZ"), "hinge", axis);
        }
        _ => return Err(format!("Invalid URDF joint type {kind:?}")),
    }
    if let Some(dynamics) = child(joint, "dynamics")? {
        let damping = optional_numbers(dynamics, "damping")?.unwrap_or([0.]);
        let friction = optional_numbers(dynamics, "friction")?.unwrap_or([0.]);
        for joint in &mut lowered {
            numbers(joint, "damping", &damping);
            numbers(joint, "frictionloss", &friction);
        }
    }
    if let Some(limit) = child(joint, "limit")? {
        if kind == "continuous" {
            set(&mut lowered[0], "limited", "false");
        } else {
            let lower = optional_numbers::<1>(limit, "lower")?;
            let upper = optional_numbers::<1>(limit, "upper")?;
            if lower.is_some() || upper.is_some() {
                let range = [lower.unwrap_or([0.])[0], upper.unwrap_or([0.])[0]];
                numbers(&mut lowered[0], "range", &range);
                let active =
                    kind != "floating" && lower.is_some() && upper.is_some() && range[0] < range[1];
                if !active {
                    set(&mut lowered[0], "limited", "false");
                }
            }
        }
        let [effort] = optional_numbers(limit, "effort")?.unwrap_or([0.]);
        let effort = effort.abs();
        if effort > 0. {
            numbers(&mut lowered[0], "actuatorfrcrange", &[-effort, effort]);
        }
    }
    Ok(lowered)
}

impl Geometries {
    fn lower_link(&mut self, link: &Element, discard_visual: bool) -> Result<Vec<Element>, String> {
        let mut geoms = Vec::new();
        let mut color = None;
        for item in &link.children {
            let visual = item.tag == "visual";
            if visual && let Some(material) = child(item, "material")? {
                if let Some(value) = child(material, "color")? {
                    value.required("rgba")?;
                    color = Some(value.array("rgba", [0.; 4])?);
                } else if let Some(value) = self.materials.get(material.required("name")?) {
                    color = Some(*value);
                }
            }
            if item.tag == "collision" || visual && !discard_visual {
                geoms.push(self.lower(item, visual, color)?);
            }
        }
        Ok(geoms)
    }

    fn lower(
        &mut self,
        item: &Element,
        visual: bool,
        color: Option<[f64; 4]>,
    ) -> Result<Element, String> {
        let mut geom = element("geom");
        origin(item, &mut geom)?;
        let name = item.name();
        if !name.is_empty() && self.names.insert(name.clone()) {
            set(&mut geom, "name", name);
        }
        if visual {
            for (key, value) in [
                ("contype", "0"),
                ("conaffinity", "0"),
                ("group", "1"),
                ("density", "0"),
            ] {
                set(&mut geom, key, value);
            }
        }
        if let Some(color) = color.filter(|rgba| rgba[0] >= 0.) {
            numbers(&mut geom, "rgba", &color);
        }
        let specification = required_child(item, "geometry")?;
        let shape = ["box", "cylinder", "sphere", "capsule", "mesh"]
            .iter()
            .find_map(|kind| child(specification, kind).transpose())
            .transpose()?
            .ok_or("Unsupported URDF geometry")?;
        set(&mut geom, "type", &shape.tag);
        match shape.tag.as_str() {
            "box" => {
                shape.required("size")?;
                numbers(
                    &mut geom,
                    "size",
                    &shape.array("size", [0.; 3])?.map(|x| x / 2.),
                );
            }
            "cylinder" | "capsule" => {
                shape.required("radius")?;
                shape.required("length")?;
                numbers(
                    &mut geom,
                    "size",
                    &[
                        shape.number("radius", 0.)?,
                        shape.number("length", 0.)? / 2.,
                    ],
                );
            }
            "sphere" => {
                shape.required("radius")?;
                numbers(&mut geom, "size", &[shape.number("radius", 0.)?]);
            }
            "mesh" => {
                let filename = shape.required("filename")?;
                let basename = filename.rsplit(['/', '\\']).next().unwrap();
                let file = if self.strip_path { basename } else { filename };
                let scale = shape.array("scale", [1.; 3])?;
                let key = (file.to_owned(), scale.map(f64::to_bits));
                let name = self.meshes.entry(key).or_insert_with(|| {
                    let stem = basename.rsplit_once('.').map_or(basename, |(stem, _)| stem);
                    let count = self.mesh_counts.entry(stem.into()).or_default();
                    let candidate = if *count == 0 {
                        stem.to_owned()
                    } else {
                        format!("{stem}{count}")
                    };
                    *count += 1;
                    let mut name = candidate.clone();
                    let mut suffix = 1;
                    while !self.mesh_names.insert(name.clone()) {
                        name = format!("{candidate}_{suffix}");
                        suffix += 1;
                    }
                    let mut mesh = element("mesh");
                    set(&mut mesh, "name", &name);
                    set(&mut mesh, "file", file);
                    numbers(&mut mesh, "scale", &scale);
                    self.assets.push(mesh);
                    name
                });
                set(&mut geom, "mesh", name.as_str());
            }
            _ => unreachable!(),
        }
        Ok(geom)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Model, State};
    use std::fmt::Write;

    #[test]
    fn deep_urdf_link_trees_match_native_with_and_without_fusion() {
        const LINK_COUNT: usize = 512;
        let mesh =
            b"v 0 0 0\nv .08 0 0\nv 0 .05 0\nv 0 0 .06\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
        let assets = Assets::from([("tip.obj".into(), mesh.to_vec())]);
        for fusion in [false, true] {
            let mut xml = format!(
                r#"<robot name="long arm">
                <mujoco><compiler fusestatic="{fusion}"/></mujoco>
                <link name="root"><collision name="base"><geometry><sphere radius=".1"/></geometry></collision></link>
            "#
            );
            for i in 1..LINK_COUNT {
                let joint = if i + 1 == LINK_COUNT {
                    "continuous"
                } else {
                    "fixed"
                };
                write!(xml, r#"<link name="link{i}">"#).unwrap();
                if i + 1 == LINK_COUNT {
                    xml.push_str(r#"<collision name="tip"><geometry><mesh filename="tip.obj"/></geometry></collision>"#);
                }
                let parent = if i == 1 {
                    "root".to_owned()
                } else {
                    format!("link{}", i - 1)
                };
                write!(
                    xml,
                    r#"</link><joint name="joint{i}" type="{joint}">
                    <parent link="{parent}"/><child link="link{i}"/>
                    <origin xyz=".01 .002 .001"/><axis xyz="0 1 0"/>
                </joint>"#
                )
                .unwrap();
            }
            xml.push_str("</robot>");
            let model = Model::from_bytes("arm.urdf", xml.as_bytes(), &assets).unwrap();
            let binary = model.to_hermetic_mjb().unwrap();
            let tip = format!("link{}", LINK_COUNT - 1);
            let id = if fusion { 1 } else { LINK_COUNT };
            let data = model.make_data().unwrap();
            let expected = data.geom_poses()[1];
            assert_eq!(model.body_id(&tip), Some(id));
            let restored = Model::from_bytes("arm.mjb", &binary, &Assets::new()).unwrap();
            assert_eq!(restored.body_id(&tip), Some(id));
            assert_eq!(restored.make_data().unwrap().geom_poses()[1], expected);

            let assembly = format!(
                r#"<mujoco>
                <compiler fusestatic="{fusion}"/>
                <asset><model name="arm" file="arm.urdf"/></asset>
                <worldbody><attach model="arm" prefix="part_"/></worldbody>
            </mujoco>"#
            );
            let mut assembly_assets = assets.clone();
            assembly_assets.insert("arm.urdf".into(), xml.as_bytes().to_vec());
            let attached = Model::from_xml(&assembly, &assembly_assets).unwrap();
            let attached_tip = format!("part_{tip}");
            assert_eq!(attached.body_id(&attached_tip), Some(id));
            assert_eq!(attached.make_data().unwrap().geom_poses()[1], expected);

            #[cfg(feature = "native-bindings")]
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                let library = crate::native::Library::open_installed().unwrap();
                let native = library
                    .load_bundle("arm.urdf", xml.as_bytes(), &assets)
                    .unwrap();
                let export = library.load_mjb(&binary).unwrap();
                for reference in [&native, &export] {
                    assert_eq!(reference.scene().bodies[id].0, tip);
                    let pose = reference.make_data().unwrap().geom_poses[1];
                    assert!((pose.translation.vector - expected.translation.vector).norm() < 1e-12);
                    assert!(pose.rotation.angle_to(&expected.rotation) < 1e-12);
                }
                let native_binary = native.to_hermetic_mjb().unwrap();
                let imported =
                    Model::from_bytes("arm.mjb", &native_binary, &Assets::new()).unwrap();
                assert_eq!(imported.body_id(&tip), Some(id));
                let native_attached = library
                    .load_bundle("model.xml", assembly.as_bytes(), &assembly_assets)
                    .unwrap();
                assert_eq!(native_attached.scene().bodies[id].0, attached_tip);
                let pose = native_attached.make_data().unwrap().geom_poses[1];
                assert!((pose.translation.vector - expected.translation.vector).norm() < 1e-12);
                assert!(pose.rotation.angle_to(&expected.rotation) < 1e-12);
            }
        }
    }

    #[test]
    fn urdf_optional_numeric_fields_and_continuous_limits_match_native() {
        let robot = br#"<robot name="arm">
            <mujoco><option gravity="0 0 0"><flag contact="disable"/></option></mujoco>
            <link name="world"><collision><geometry><mesh filename="floor.obj"/></geometry></collision></link>
            <link name="arm"><collision><geometry><box size=".2 .1 .3"/></geometry></collision></link>
            <link name="slider"><collision><geometry><sphere radius=".09"/></geometry></collision></link>
            <link name="follower"><collision><geometry><sphere radius=".07"/></geometry></collision></link>
            <joint name="spin" type="continuous">
                <parent link="world"/><child link="arm"/>
                <origin xyz=" " rpy=""/>
                <dynamics damping="" friction=" "/>
                <limit lower="unbounded" upper="unbounded" effort="-4"/>
            </joint>
            <joint name="slide" type="prismatic">
                <parent link="arm"/><child link="slider"/><origin xyz=".3 0 0"/>
                <limit lower="-.2" upper=" " effort=""/>
            </joint>
            <joint name="follow" type="prismatic">
                <parent link="arm"/><child link="follower"/><origin xyz="-.3 0 0"/>
                <mimic joint="slide" offset=" " multiplier=""/>
            </joint>
        </robot>"#;
        let assets = Assets::from([(
            "floor.obj".into(),
            b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
                .to_vec(),
        )]);

        #[cfg(feature = "native-bindings")]
        let native = if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let model = library.load_bundle("arm.urdf", robot, &assets).unwrap();
            Some((library, model))
        } else {
            None
        };

        let model = Model::from_bytes("arm.urdf", robot, &assets).unwrap();
        let image = model.to_hermetic_mjb().unwrap();
        let restored = Model::from_bytes("arm.mjb", &image, &Assets::new()).unwrap();
        assert_eq!(model.meshes().len(), 1);
        assert_eq!(restored.meshes()[0].vertices, model.meshes()[0].vertices);
        let mut data = model.make_data().unwrap();
        let mut restored = restored.make_data().unwrap();
        let initial_position = [1.4, 0.35, 0.40];
        let initial_velocity = [0.85, 0.4, 0.4];
        for data in [&mut data, &mut restored] {
            data.qpos_mut().copy_from_slice(&initial_position);
            data.qvel_mut().copy_from_slice(&initial_velocity);
        }
        for _ in 0..20 {
            data.step().unwrap();
            restored.step().unwrap();
            assert_eq!(data.qpos(), restored.qpos());
        }
        assert!((data.qpos()[1] - data.qpos()[2]).abs() < 0.04);
        assert!(data.qpos()[0] > 1.4 && data.qpos()[1] > 0.35);

        #[cfg(feature = "native-bindings")]
        if let Some((library, native)) = &native {
            let imported = Model::from_bytes(
                "native.mjb",
                &native.to_hermetic_mjb().unwrap(),
                &Assets::new(),
            )
            .unwrap();
            assert_eq!(
                imported.meshes()[0].vertices.len(),
                model.meshes()[0].vertices.len()
            );
            let mut imported = imported.make_data().unwrap();
            let exported = library.load_mjb(&image).unwrap();
            let mut baseline = native.make_data().unwrap();
            let mut exported = exported.make_data().unwrap();
            for data in [&mut baseline, &mut exported] {
                data.qpos_mut().copy_from_slice(&initial_position);
                data.qvel_mut().copy_from_slice(&initial_velocity);
            }
            imported.qpos_mut().copy_from_slice(baseline.qpos());
            imported.qvel_mut().copy_from_slice(baseline.qvel());
            for _ in 0..20 {
                baseline.step();
                exported.step();
                imported.step().unwrap();
            }
            for actual in [data.qpos(), imported.qpos(), exported.qpos()] {
                assert!(
                    actual
                        .iter()
                        .zip(baseline.qpos())
                        .all(|(a, b)| (a - b).abs() < 1e-10)
                );
            }
        }

        let authored = std::str::from_utf8(robot).unwrap();
        for (from, to) in [
            (r#"type="continuous""#, r#"type="revolute""#),
            (r#"effort="-4""#, r#"effort="unbounded""#),
            (
                r#"filename="floor.obj""#,
                r#"filename="floor.obj" scale=" ""#,
            ),
            (r#"radius=".09""#, r#"radius="""#),
        ] {
            let invalid = authored.replace(from, to);
            assert!(
                Model::from_bytes("arm.urdf", invalid.as_bytes(), &assets).is_err(),
                "{to}"
            );
            #[cfg(feature = "native-bindings")]
            if let Some((library, _)) = &native {
                assert!(
                    library
                        .load_bundle("arm.urdf", invalid.as_bytes(), &assets)
                        .is_err(),
                    "{to}"
                );
            }
        }
    }

    #[test]
    fn urdf_extension_metadata_is_ignored_without_losing_mujoco_options() {
        let robot = br#"<robot name="arm" xmlns:meta="urn:model:metadata">
            <mujoco>
                <compiler fusestatic="false" angle="degree" meta:revision="5">
                    <meta:generator/><lengthrange mode="none" meta:label="defaults"/>
                </compiler>
                <option timestep=".005" gravity="2 0 0" meta:profile="testing">
                    <meta:extra/><flag contact="disable" meta:source="author">
                        <meta:note/>
                    </flag>
                </option>
                <size nuserdata="3" meta:generated="true"><meta:note/></size>
            </mujoco>
            <link name="world"/>
            <link name="arm"><collision><geometry><sphere radius=".15"/></geometry></collision></link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="arm"/><axis xyz="1 0 0"/>
                <limit lower="-.5" upper=".7" effort="4"/>
            </joint>
        </robot>"#;
        let assembly = br#"<mujoco model="assembly">
            <compiler conflict="error"/>
            <option timestep=".005" gravity="2 0 0"><flag contact="disable"/></option>
            <size nuserdata="3"/>
            <asset><model name="arm" file="arm.urdf"/></asset>
            <worldbody><attach model="arm" prefix="part_"/></worldbody>
        </mujoco>"#;
        let assets = Assets::from([("arm.urdf".into(), robot.to_vec())]);

        for (name, source, joint) in [
            ("arm.urdf", robot.as_slice(), "slide"),
            ("assembly.xml", assembly.as_slice(), "part_slide"),
        ] {
            let model = Model::from_bytes(name, source, &assets).unwrap();
            assert_eq!(model.timestep(), 0.005);
            assert_eq!(model.joint_qpos(model.joint_id(joint).unwrap()), Some(0..1));
            let bytes = model.to_hermetic_mjb().unwrap();
            let restored = Model::from_bytes("transport.mjb", &bytes, &Assets::new()).unwrap();
            let mut data = restored.make_data().unwrap();
            assert_eq!(data.state_size(State::UserData), 3);
            data.step().unwrap();
            assert!((data.qvel()[0] - 0.01).abs() < 1e-12);
            data.reset();

            #[cfg(feature = "native-bindings")]
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                let library = crate::native::Library::open_installed().unwrap();
                let fixture_assets = if name == "arm.urdf" {
                    Assets::new()
                } else {
                    assets.clone()
                };
                let upstream = library.load_bundle(name, source, &fixture_assets).unwrap();
                let reference = upstream.to_hermetic_mjb().unwrap();
                let imported =
                    Model::from_bytes("upstream.mjb", &reference, &Assets::new()).unwrap();
                let mut imported = imported.make_data().unwrap();
                let mut baseline = upstream.make_data().unwrap();
                let mut exported = library.load_mjb(&bytes).unwrap().make_data().unwrap();
                assert_eq!(baseline.state_size(State::UserData), 3);
                for _ in 0..20 {
                    data.step().unwrap();
                    imported.step().unwrap();
                    baseline.step();
                    exported.step();
                    for actual in [data.qpos(), imported.qpos(), exported.qpos()] {
                        assert!((actual[0] - baseline.qpos()[0]).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn urdf_rejects_repeated_known_children_like_native() {
        let source = r#"<robot name="repeated">
            <mujoco><option><flag gravity="disable"/><flag gravity="enable"/></option></mujoco>
            <link name="world"/>
        </robot>"#;
        let error = Model::from_xml(source, &Assets::new()).err().unwrap();
        assert!(error.contains("Repeated URDF <flag>"), "{error}");

        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let error = library
                .load_bundle("repeated.urdf", source.as_bytes(), &Assets::new())
                .err()
                .unwrap();
            assert!(error.contains("repeated element: 'flag'"), "{error}");
        }
    }
}
