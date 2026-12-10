//! Lower MuJoCo's URDF dialect into the shared model compiler.
use std::collections::{BTreeMap, BTreeSet};

use super::{Assets, Compiler, Element, Model, Pose, Translation3, UnitQuaternion, Vec3};

fn child<'a>(node: &'a Element, tag: &str) -> Option<&'a Element> {
    node.children.iter().find(|child| child.tag == tag)
}

fn required_child<'a>(node: &'a Element, tag: &str) -> Result<&'a Element, String> {
    child(node, tag).ok_or_else(|| format!("<{}> requires <{tag}>", node.tag))
}

fn element(tag: &str) -> Element {
    Element {
        tag: tag.into(),
        ..Default::default()
    }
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

fn origin(node: &Element, target: &mut Element) -> Result<(), String> {
    let Some(origin) = child(node, "origin") else {
        return Ok(());
    };
    let [roll, pitch, yaw] = origin.array("rpy", [0.; 3])?;
    let pose = Pose::from_parts(
        Translation3::from(origin.array("xyz", [0.; 3])?),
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
    children: Vec<usize>,
}

#[derive(Default)]
struct Geometries {
    names: BTreeSet<String>,
    meshes: BTreeMap<(String, [u64; 3]), String>,
    materials: BTreeMap<String, [f64; 4]>,
    assets: Vec<Element>,
}

pub(super) fn compile(robot: Element, dir: &str, assets: &Assets) -> Result<Model, String> {
    let mut root = element("mujoco");
    root.directory = dir.into();
    set(
        &mut root,
        "model",
        robot.attr("name").unwrap_or("MuJoCo Model"),
    );

    let extensions = child(&robot, "mujoco");
    let mut compiler = extensions
        .and_then(|node| child(node, "compiler"))
        .cloned()
        .unwrap_or_else(|| element("compiler"));
    let discard_visual = compiler.boolean("discardvisual", true)?;
    compiler.attrs.remove("discardvisual");
    set(&mut compiler, "angle", "radian");
    for default in ["strippath", "fusestatic"] {
        compiler
            .attrs
            .entry(default.into())
            .or_insert_with(|| "true".into());
    }
    root.children.push(compiler);
    if let Some(option) = extensions.and_then(|node| child(node, "option")) {
        root.children.push(option.clone());
    }
    if let Some(size) = extensions.and_then(|node| child(node, "size")) {
        size.check("memory njmax nconmax nstack nuserdata")?;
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
            children: Vec::new(),
        });
    }
    let mut joint_names = BTreeSet::new();
    let mut joints = BTreeMap::new();
    for joint in robot.children.iter().filter(|node| node.tag == "joint") {
        let name = joint.required("name")?;
        if name.is_empty() || !joint_names.insert(name) {
            return Err(format!("Invalid or repeated URDF joint name {name:?}"));
        }
        joints.insert(name, joint);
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
        links[from].children.push(to);
    }

    let mut geometry = Geometries::default();
    collect_colors(&robot, &mut geometry.materials)?;
    let mut world = element("worldbody");
    let mut seen = 0;
    for (i, link) in links
        .iter()
        .enumerate()
        .filter(|(_, link)| link.parent.is_none())
    {
        let mut body = lower_link(&mut geometry, &links, i, discard_visual, &mut seen, 0)?;
        if link.spec.attr("name") == Some("world") {
            world.children.extend(
                body.children
                    .drain(..)
                    .filter(|child| child.tag != "inertial"),
            );
        } else {
            world.children.push(body);
        }
    }
    if seen != links.len() {
        return Err("URDF joint graph contains a cycle".into());
    }
    let mut asset = element("asset");
    asset.children = geometry.assets;
    root.children.extend([asset, world]);
    let mut equalities = element("equality");
    for joint in robot.children.iter().filter(|node| node.tag == "joint") {
        let Some(mimic) = child(joint, "mimic") else {
            continue;
        };
        let driver = mimic.required("joint")?;
        let scalar = |joint: &Element| {
            matches!(
                joint.attr("type"),
                Some("revolute" | "continuous" | "prismatic")
            )
        };
        if !scalar(joint) || !joints.get(driver).is_some_and(|joint| scalar(joint)) {
            continue;
        }
        let name = joint.name();
        let mut equality = element("joint");
        set(&mut equality, "joint1", name);
        set(&mut equality, "joint2", driver);
        numbers(
            &mut equality,
            "polycoef",
            &[
                mimic.number("offset", 0.)?,
                mimic.number("multiplier", 1.)?,
                0.,
                0.,
                0.,
            ],
        );
        equalities.children.push(equality);
    }
    root.children.push(equalities);
    Compiler::build(root, assets)
}

fn collect_colors(node: &Element, colors: &mut BTreeMap<String, [f64; 4]>) -> Result<(), String> {
    if node.tag == "material"
        && let (Some(name), Some(color)) = (node.attr("name"), child(node, "color"))
        && !colors.contains_key(name)
    {
        color.required("rgba")?;
        colors.insert(name.into(), color.array("rgba", [0.; 4])?);
    }
    for node in &node.children {
        collect_colors(node, colors)?;
    }
    Ok(())
}

fn lower_link(
    geometries: &mut Geometries,
    links: &[Link<'_>],
    id: usize,
    discard_visual: bool,
    seen: &mut usize,
    depth: usize,
) -> Result<Element, String> {
    if depth >= 128 {
        return Err("URDF body nesting exceeds 128 levels".into());
    }
    *seen += 1;
    let link = &links[id];
    let mut body = element("body");
    set(&mut body, "name", link.spec.name());
    if let Some(joint) = link.parent {
        origin(joint, &mut body)?;
        body.children.extend(lower_joint(joint)?);
    }
    if let Some(inertial) = child(link.spec, "inertial") {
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
        numbers(&mut lowered, "fullinertia", &tensor);
        body.children.push(lowered);
    }

    let mut color = None;
    for item in &link.spec.children {
        let visual = item.tag == "visual";
        if visual && let Some(material) = child(item, "material") {
            if let Some(value) = child(material, "color") {
                value.required("rgba")?;
                color = Some(value.array("rgba", [0.; 4])?);
            } else if let Some(value) = geometries.materials.get(material.required("name")?) {
                color = Some(*value);
            }
        }
        if item.tag == "collision" || visual && !discard_visual {
            body.children.push(geometries.lower(item, visual, color)?);
        }
    }
    for &id in &link.children {
        body.children.push(lower_link(
            geometries,
            links,
            id,
            discard_visual,
            seen,
            depth + 1,
        )?);
    }
    Ok(body)
}

fn lower_joint(joint: &Element) -> Result<Vec<Element>, String> {
    let name = joint.required("name")?;
    let kind = joint.required("type")?;
    let axis = if let Some(axis) = child(joint, "axis") {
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
            let axis = super::unit(axis)?;
            let plane = super::rotation_from_z(axis);
            make(&format!("{name}_TX"), "slide", plane * Vec3::x());
            make(&format!("{name}_TY"), "slide", plane * Vec3::y());
            make(&format!("{name}_RZ"), "hinge", *axis);
        }
        _ => return Err(format!("Invalid URDF joint type {kind:?}")),
    }
    if let Some(dynamics) = child(joint, "dynamics") {
        let damping = dynamics.number("damping", 0.)?;
        let friction = dynamics.number("friction", 0.)?;
        for joint in &mut lowered {
            numbers(joint, "damping", &[damping]);
            numbers(joint, "frictionloss", &[friction]);
        }
    }
    if let Some(limit) = child(joint, "limit") {
        let lower = limit.number("lower", 0.)?;
        let upper = limit.number("upper", 0.)?;
        if kind != "continuous"
            && limit.attr("lower").is_some()
            && limit.attr("upper").is_some()
            && lower < upper
        {
            numbers(&mut lowered[0], "range", &[lower, upper]);
            set(&mut lowered[0], "limited", "true");
        }
        let effort = limit.number("effort", 0.)?.abs();
        if effort > 0. && !matches!(kind, "floating" | "spherical") {
            numbers(&mut lowered[0], "actuatorfrcrange", &[-effort, effort]);
            set(&mut lowered[0], "actuatorfrclimited", "true");
        }
    }
    Ok(lowered)
}

impl Geometries {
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
            .find_map(|kind| child(specification, kind))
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
                let file = shape.required("filename")?;
                let scale = shape.array("scale", [1.; 3])?;
                let key = (file.to_owned(), scale.map(f64::to_bits));
                let name = self.meshes.entry(key).or_insert_with(|| {
                    let name = format!("mesh_{}", self.assets.len());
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
