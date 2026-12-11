use std::collections::{BTreeMap, BTreeSet};

use super::{Compiler, Element, Model};
use crate::{ObjectType, TupleElement, custom::CustomData};

impl Compiler<'_> {
    pub(super) fn custom_data(&mut self, section: &Element) -> Result<(), String> {
        section.check("")?;
        let mut custom = CustomData::default();
        let mut tuples = BTreeMap::new();
        let mut names = BTreeSet::new();
        for entry in &section.children {
            let name = entry.required("name")?;
            if name.is_empty() || name.contains('\0') {
                return Err(format!("Invalid custom {} name", entry.tag));
            }
            if !names.insert((entry.tag.as_str(), name)) {
                return Err(format!("Duplicate custom {} {name:?}", entry.tag));
            }
            match entry.tag.as_str() {
                "numeric" => custom.numeric.push((name.into(), read_numeric(entry)?)),
                "text" => {
                    entry.leaf("name data")?;
                    let data = entry.required("data")?;
                    if data.is_empty() || data.contains('\0') {
                        return Err("Invalid MJCF custom text".into());
                    }
                    custom.text.push((name.into(), data.into()));
                }
                "tuple" => {
                    entry.check("name")?;
                    if entry.children.is_empty() {
                        return Err(format!("Custom tuple {name:?} is empty"));
                    }
                    tuples.insert(name, tuples.len());
                }
                tag => return Err(format!("Unsupported MJCF custom <{tag}>")),
            }
        }
        for entry in section.children.iter().filter(|entry| entry.tag == "tuple") {
            let mut elements = Vec::with_capacity(entry.children.len());
            for element in &entry.children {
                if element.tag != "element" {
                    return Err(format!("Unsupported <{}> in a custom tuple", element.tag));
                }
                element.leaf("objtype objname prm")?;
                let tag = element.required("objtype")?;
                let name = element.required("objname")?;
                let object_type = ObjectType::from_tag(tag)
                    .ok_or_else(|| format!("Unknown custom tuple object type {tag:?}"))?;
                let index = if object_type == ObjectType::Tuple {
                    tuples.get(name).copied()
                } else {
                    object_index(&self.model, &custom, object_type, name)
                };
                let object_id = index
                    .and_then(|index| i32::try_from(index).ok())
                    .ok_or_else(|| {
                        format!("Unknown {tag} {name:?} in custom tuple {:?}", entry.name())
                    })?;
                let parameter = element
                    .attr("prm")
                    .unwrap_or("0")
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| "Invalid custom tuple parameter")?;
                elements.push(TupleElement {
                    object_type,
                    object_id,
                    parameter,
                });
            }
            custom.tuples.push((entry.name(), elements));
        }
        self.model.custom = custom;
        Ok(())
    }
}

fn read_numeric(node: &Element) -> Result<Vec<f64>, String> {
    const MAX_SIZE: usize = 10_000_000;
    node.leaf("name size data")?;
    let mut values = node
        .attr("data")
        .unwrap_or("")
        .split_ascii_whitespace()
        .map(|word| {
            word.parse::<f64>()
                .map_err(|_| format!("Invalid custom numeric value {word:?}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let size = node.integer(
        "size",
        values
            .len()
            .try_into()
            .map_err(|_| "Custom numeric array is too large")?,
    )? as usize;
    if !(1..=MAX_SIZE).contains(&size) || values.len() > size {
        return Err("Invalid custom numeric array size".into());
    }
    values.resize(size, 0.);
    Ok(values)
}

pub(super) fn object_index(
    model: &Model,
    custom: &CustomData,
    kind: ObjectType,
    name: &str,
) -> Option<usize> {
    lookup(model, custom, None, kind, Lookup::Name(name)).map(|(id, _)| id)
}

enum Lookup<'a> {
    Id(usize),
    Name(&'a str),
}

impl Model {
    pub(crate) fn name2id(
        &self,
        scene: &crate::scene::Scene,
        kind: ObjectType,
        name: &str,
    ) -> Option<usize> {
        lookup(self, &scene.custom, Some(scene), kind, Lookup::Name(name)).map(|(id, _)| id)
    }

    pub(crate) fn id2name<'a>(
        &'a self,
        scene: &'a crate::scene::Scene,
        kind: ObjectType,
        id: usize,
    ) -> Option<&'a str> {
        lookup(self, &scene.custom, Some(scene), kind, Lookup::Id(id))
            .map(|(_, name)| name)
            .filter(|name| !name.is_empty())
    }

    pub(crate) fn actuator_input_name(&self, id: usize, input: usize) -> Option<&'static str> {
        use super::GainKind;
        let actuator = self.actuators.get(id)?;
        if input >= actuator.control_count() {
            return None;
        }
        let spec = actuator.control_spec;
        match actuator.gain_kind {
            GainKind::So3 if spec == 2 => ["qw", "qx", "qy", "qz"].get(input).copied(),
            GainKind::So3 => ["rx", "ry", "rz"].get(input).copied(),
            GainKind::Pid | GainKind::DcMotor => ["pos", "vel", "ff", "voltage"]
                .into_iter()
                .enumerate()
                .filter(|(bit, _)| spec & (1 << bit) != 0)
                .nth(input)
                .map(|(_, name)| name),
            GainKind::Fixed | GainKind::Affine => match spec {
                1 => Some("pos"),
                2 => Some("vel"),
                32 => Some("pressure"),
                _ => None,
            },
            _ => None,
        }
    }
}

// During compilation the model still owns the skin and texture tables.
// Once a scene has been extracted, queries must use the moved tables.
fn lookup<'a>(
    model: &'a Model,
    custom: &'a CustomData,
    scene: Option<&'a crate::scene::Scene>,
    kind: ObjectType,
    query: Lookup<'_>,
) -> Option<(usize, &'a str)> {
    if matches!(query, Lookup::Name("")) {
        return None;
    }
    macro_rules! named {
        ($list:expr, $($field:tt)+) => {{
            let list=&$list;
            let id=match query {
                Lookup::Id(id)=>id,
                Lookup::Name(name)=>list.iter().position(|value|value.$($field)+ == name)?,
            };
            Some((id,list.get(id)?.$($field)+.as_str()))
        }};
    }
    match kind {
        ObjectType::Body | ObjectType::XBody => named!(model.bodies, name),
        ObjectType::Joint => named!(model.joints, name),
        ObjectType::Geom => named!(model.geoms, name),
        ObjectType::Site => named!(model.sites, name),
        ObjectType::Camera => named!(model.cameras, name),
        ObjectType::Light => named!(model.lights, name),
        ObjectType::Flex => named!(model.flexes, info.name),
        ObjectType::Mesh => named!(model.mesh_frames, name),
        ObjectType::Skin => named!(scene.map_or(&model.skins, |s| &s.skins), name),
        ObjectType::HeightField => named!(model.heightfields, name),
        ObjectType::Texture => named!(scene.map_or(&model.textures, |s| &s.textures), name),
        ObjectType::Material => named!(model.materials, name),
        ObjectType::Pair => named!(model.contacts.explicit, name),
        ObjectType::Exclude => named!(model.contacts.excludes, name),
        ObjectType::Equality => named!(model.equalities, name),
        ObjectType::Tendon => named!(model.tendons, name),
        ObjectType::Actuator => named!(model.actuators, name),
        ObjectType::Sensor => named!(model.sensors, name),
        ObjectType::Numeric => named!(custom.numeric, 0),
        ObjectType::Text => named!(custom.text, 0),
        ObjectType::Tuple => named!(custom.tuples, 0),
        ObjectType::Keyframe => named!(model.keyframes, name),
        ObjectType::Plugin => {
            let id = match query {
                Lookup::Id(id) => id,
                Lookup::Name(name) => model.plugins.get_index_of(name)?,
            };
            Some((
                id,
                crate::builtin_plugins::instance_name(model.plugins.get_index(id)?.0),
            ))
        }
        _ => None,
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, ObjectType, TupleElement};

    const MODULE: &str = r#"<mujoco model="metadata">
      <compiler fusestatic="true"/>
      <custom>
        <numeric name="z_weights" size="5" data="3.5 -0 1e-35"/>
        <numeric name="a_buffer" size="2"/>
        <numeric name="b_data" data="-.75 4"/>
        <text name="z_label"><![CDATA[<tag>& text]]></text>
        <text name="a_label" data="first &amp; second"/>
        <tuple name="z_nodes">
          <element objtype="body" objname="holder" prm="1.25"/>
          <element objtype="xbody" objname="holder"/>
          <element objtype="geom" objname="ball"/>
          <element objtype="site" objname="sensor_tip" prm="-2"/>
          <element objtype="camera" objname="observer"/>
          <element objtype="light" objname="glow"/>
          <element objtype="sensor" objname="tip_position"/>
          <element objtype="key" objname="stand"/>
          <element objtype="numeric" objname="z_weights"/>
          <element objtype="text" objname="z_label"/>
          <element objtype="tuple" objname="a_more"/>
          <element objtype="tuple" objname="z_nodes"/>
        </tuple>
        <tuple name="a_more">
          <element objtype="text" objname="a_label"/>
          <element objtype="numeric" objname="b_data"/>
        </tuple>
        <tuple name="m_kept">
          <element objtype="body" objname="holder" prm="1.25"/>
          <element objtype="tuple" objname="a_more"/>
          <element objtype="tuple" objname="m_kept"/>
          <element objtype="body" objname="world"/>
        </tuple>
      </custom>
      <worldbody>
        <body name="holder" pos=".1 .2 .3">
          <geom name="ball" size=".07"/>
          <site name="sensor_tip" pos=".05 .06 .07"/>
          <camera name="observer" pos="1 2 3"/>
          <light name="glow" pos="0 1 2"/>
        </body>
      </worldbody>
      <sensor><framepos name="tip_position" objtype="site" objname="sensor_tip"/></sensor>
      <keyframe><key name="stand"/></keyframe>
    </mujoco>"#;

    #[test]
    fn custom_data_round_trips_between_rust_and_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        for (xml, assets, prefix) in [
            (MODULE, Assets::new(), ""),
            (
                r#"<mujoco><asset><model name="module" file="part.xml"/></asset>
                    <worldbody><attach model="module" prefix="add/"/></worldbody>
                </mujoco>"#,
                Assets::from([("part.xml".into(), MODULE.as_bytes().to_vec())]),
                "add/",
            ),
        ] {
            let native = library
                .load_bundle("model.xml", xml.as_bytes(), &assets)
                .unwrap();
            let source = Model::from_xml(xml, &assets).unwrap();
            let bytes = source.to_hermetic_mjb().unwrap();
            let rust_to_rust = Model::from_bytes("rust.mjb", &bytes, &Assets::new()).unwrap();
            let native_to_rust = Model::from_bytes(
                "native.mjb",
                &native.to_hermetic_mjb().unwrap(),
                &Assets::new(),
            )
            .unwrap();
            let rust_to_native = library.load_mjb(&bytes).unwrap().scene().custom;
            let expected = native.scene().custom;
            let weights = format!("{prefix}z_weights");
            let tuple = format!("{prefix}m_kept");
            let text = format!("{prefix}z_label");
            assert_eq!(
                source.custom_numeric(&weights),
                Some(&[3.5, -0., 1e-35, 0., 0.][..])
            );
            assert!(source.custom_numeric(&weights).unwrap()[1].is_sign_negative());
            assert_eq!(source.custom_text(&text), Some("<tag>& text"));
            assert!(source.custom_tuple("missing").is_none());
            assert_eq!(
                source.custom_tuple(&format!("{prefix}z_nodes")).is_some(),
                prefix.is_empty()
            );
            assert_eq!(
                source.custom_tuple(&tuple).unwrap()[0],
                TupleElement {
                    object_type: ObjectType::Body,
                    object_id: 1,
                    parameter: 1.25,
                }
            );
            for actual in [&source, &rust_to_rust, &native_to_rust] {
                for (name, values) in &expected.numeric {
                    assert_eq!(
                        actual.custom_numeric(name),
                        Some(values.as_slice()),
                        "{name}"
                    );
                }
                for (name, data) in &expected.text {
                    assert_eq!(actual.custom_text(name), Some(data.as_str()), "{name}");
                }
                for (name, elements) in &expected.tuples {
                    assert_eq!(
                        actual.custom_tuple(name),
                        Some(elements.as_slice()),
                        "{name}"
                    );
                }
            }
            assert_eq!(rust_to_native.numeric, expected.numeric, "{prefix}");
            assert_eq!(rust_to_native.text, expected.text, "{prefix}");
            assert_eq!(rust_to_native.tuples, expected.tuples, "{prefix}");
        }
    }

    #[test]
    fn attached_and_replicated_tuples_share_custom_numeric_arrays() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let part = r#"<body name="part"><geom name="ball" size=".04"/></body>"#;
        for body in [
            format!(r#"{part}<attach body="part" prefix="copy/"/>"#),
            format!(r#"<replicate count="2" sep="-" offset=".2 0 0">{part}</replicate>"#),
        ] {
            let xml = format!(
                r#"<mujoco>
                  <custom>
                    <numeric name="shared" data="1.5 2.5"/>
                    <tuple name="data"><element objtype="numeric" objname="shared"/></tuple>
                    <tuple name="items">
                      <element objtype="geom" objname="ball"/>
                      <element objtype="tuple" objname="data"/>
                    </tuple>
                  </custom>
                  <worldbody>{body}</worldbody>
                </mujoco>"#
            );
            let native = library
                .load_bundle("model.xml", xml.as_bytes(), &assets)
                .unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let expected = native.scene().custom;
            let exported = library
                .load_mjb(&rust.to_hermetic_mjb().unwrap())
                .unwrap()
                .scene()
                .custom;
            assert_eq!(exported.numeric, expected.numeric, "{body}");
            assert_eq!(exported.tuples, expected.tuples, "{body}");
        }
    }
}
