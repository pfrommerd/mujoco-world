use super::{BackendSpec, EngineModel};
use crate::ObjectType::{self, *};
use quick_xml::{Reader, events::BytesStart};
use std::collections::BTreeMap;

fn declaration(parents: &[String], tag: &str) -> Option<ObjectType> {
    let parent = parents.last()?.as_str();
    Some(match parent {
        "actuator" => Actuator,
        "sensor" => Sensor,
        "equality" => Equality,
        "tendon" => Tendon,
        "keyframe" => Keyframe,
        "plugin" if tag == "instance" => Plugin,
        "worldbody" | "body" | "frame" | "replicate" if tag == "freejoint" => Joint,
        "worldbody" | "body" | "frame" | "replicate" if tag == "flexcomp" => Flex,
        "asset" | "worldbody" | "body" | "frame" | "replicate" | "contact" | "deformable"
        | "custom" | "default" | "mujoco" => ObjectType::from_tag(tag)?,
        _ => return None,
    })
}

fn reference(tag: &str, key: &str, attrs: &[(String, String)]) -> Option<ObjectType> {
    let typed = |key: &str| {
        let value = &attrs.iter().find(|(k, _)| k == key)?.1;
        if value == "xbody" {
            Some(Body)
        } else {
            ObjectType::from_tag(value)
        }
    };
    Some(match key {
        "body" | "frame" if tag == "attach" && attrs.iter().any(|(k, _)| k == "model") => {
            return None;
        }
        "frame" if tag == "attach" => Frame,
        "body" | "body1" | "body2" | "subtree1" | "subtree2" | "target" | "nodebody" => Body,
        "joint" | "joint1" | "joint2" | "jointinparent" => Joint,
        "site" | "site1" | "site2" | "refsite" | "sidesite" | "cranksite" | "slidersite" => Site,
        "geom" | "geom1" | "geom2" => Geom,
        "tendon" | "tendon1" | "tendon2" => Tendon,
        "camera" => Camera,
        "actuator" => Actuator,
        "flex" => Flex,
        "objname" => typed("objtype")?,
        "refname" => typed("reftype")?,
        "material" => Material,
        "mesh" => Mesh,
        "hfield" => HeightField,
        "texture" => Texture,
        "instance" => Plugin,
        "class" | "childclass" => Default,
        "model" if tag == "attach" => Model,
        _ => return None,
    })
}

impl<B: EngineModel> BackendSpec<B> {
    /// Rename a named MJCF declaration and its typed XML references atomically.
    /// Includes participate in the same namespace. Generated names and arbitrary
    /// strings in plugin configurations are outside this operation.
    pub fn rename_object(&mut self, kind: ObjectType, old: &str, new: &str) -> Result<(), String> {
        if old.is_empty()
            || new.is_empty()
            || new
                .chars()
                .any(|c| c.is_control() || matches!(c, '\u{fffe}' | '\u{ffff}'))
        {
            return Err("Expected nonempty MJCF names without control characters".into());
        }
        let mut found = false;
        let mut patches = BTreeMap::new();
        self.visit_elements(|key, xml, parents, _, t, span| {
            let tag_name = t.name();
            let tag = std::str::from_utf8(tag_name.as_ref()).map_err(|e| e.to_string())?;
            let decl = declaration(parents, tag);
            let decoder = Reader::from_str(xml).decoder();
            let mut attrs = Vec::new();
            for attr in t.attributes() {
                let attr = attr.map_err(|e| e.to_string())?;
                let name = std::str::from_utf8(attr.key.as_ref()).map_err(|e| e.to_string())?;
                let value = attr
                    .decode_and_unescape_value(decoder)
                    .map_err(|e| e.to_string())?;
                attrs.push((name.to_owned(), value.into_owned()));
            }
            let mut edited = BytesStart::new(tag);
            let mut changed = false;
            for (k, v) in &attrs {
                let id = k == if tag == "default" { "class" } else { "name" };
                let target = if id { decl } else { reference(tag, k, &attrs) };
                let mut value = v.clone();
                if target == Some(kind) {
                    if id && v == new && old != new {
                        return Err(format!("Duplicate {kind:?} name {new:?}"));
                    }
                    if v == old {
                        if id && std::mem::replace(&mut found, true) {
                            return Err(format!("Ambiguous {kind:?} {old:?}"));
                        }
                        value = new.to_owned();
                    } else if tag == "flex"
                        && matches!(k.as_str(), "body" | "nodebody")
                        && v.split_whitespace().any(|s| s == old)
                    {
                        value = v
                            .split_whitespace()
                            .map(|s| if s == old { new } else { s })
                            .collect::<Vec<_>>()
                            .join(" ");
                    }
                }
                changed |= value != *v;
                edited.push_attribute((k.as_str(), value.as_str()));
            }
            if changed {
                let suffix = if xml[span.clone()].ends_with("/>") {
                    "/>"
                } else {
                    ">"
                };
                let replacement = format!(
                    "<{}{suffix}",
                    std::str::from_utf8(edited.as_ref()).map_err(|e| e.to_string())?
                );
                let (_, edits) = patches
                    .entry(key.clone())
                    .or_insert_with(|| (xml.to_owned(), Vec::new()));
                edits.push((span, replacement));
            }
            Ok(())
        })?;
        if !found {
            return Err(format!("Missing {kind:?} {old:?}"));
        }
        for (key, (mut xml, edits)) in patches {
            for (span, value) in edits.into_iter().rev() {
                xml.replace_range(span, &value);
            }
            self.commit_document(key, xml);
        }
        if old != new {
            self.renames.push((kind, old.to_owned(), new.to_owned()));
        }
        Ok(())
    }
}

#[test]
fn rename_across_files_preserves_identity() {
    use super::{MjSpec, MjVfs};
    use crate::State;
    let mut vfs = MjVfs::new();
    let xml = r#"<mujoco>
        <worldbody><include file="part.xml"/></worldbody>
        <equality><joint name="x" joint1="x"/></equality>
        <actuator><motor name="motor" joint="x"/></actuator>
        <sensor><jointpos name="q" joint="x"/><framepos name="p" objtype="body" objname="x"/></sensor>
        <custom><text name="label" data="x"/><tuple name="refs"><element objtype="joint" objname="x"/></tuple></custom>
    </mujoco>"#;
    vfs.add_from_buffer("main.xml", xml.as_bytes()).unwrap();
    vfs.add_from_buffer("part.xml",br#"<fragment><body name="x"><joint name="x" type="slide"/><joint name="y"/><geom size=".1"/></body></fragment>"#).unwrap();
    let mut spec = MjSpec::from_xml_vfs("main.xml", &vfs).unwrap();
    let model = spec.compile().unwrap();
    let mut original = model.make_data();
    original.set_state(State::Position, &[0.25, 0.8]).unwrap();
    original.set_state(State::Control, &[0.7]).unwrap();
    original.set_state(State::EqualityActive, &[0.]).unwrap();
    assert!(spec.rename_object(Joint, "x", "y").is_err());
    assert_eq!(spec.to_xml_string().unwrap(), xml);
    assert_eq!(spec.edited_includes().count(), 0);
    spec.rename_object(Joint, "x", "z").unwrap();
    spec.rename_object(Joint, "z", "travel").unwrap();
    spec.rename_object(Actuator, "motor", "drive").unwrap();
    let first = spec.recompile_with_data(&original).unwrap();
    assert_eq!(first.model().joint_id("travel"), Some(0));
    assert_eq!(first.model().body_id("x"), Some(1));
    assert_eq!(first.model().equality_id("x"), Some(0));
    assert_eq!(first.state(State::Control), [0.7]);
    assert_eq!(first.state(State::Position), [0.25, 0.8]);
    spec.rename_object(Body, "x", "carriage").unwrap();
    spec.rename_object(Equality, "x", "lock").unwrap();
    spec.rename_object(Joint, "travel", "x").unwrap();
    for mut data in [
        spec.recompile_with_data(&first).unwrap(),
        spec.recompile_with_data(&original).unwrap(),
    ] {
        assert_eq!(data.state(State::Position), [0.25, 0.8]);
        assert_eq!(data.state(State::EqualityActive), [0.]);
        assert_eq!(data.model().body_id("carriage"), Some(1));
        assert_eq!(data.model().custom_text("label"), Some("x"));
        data.try_forward().unwrap();
    }
}
