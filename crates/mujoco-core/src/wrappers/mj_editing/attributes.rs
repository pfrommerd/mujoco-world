use super::{BackendSpec, EngineModel, MjsBody, validate_xml_name};
use quick_xml::{
    Reader, Writer,
    events::{BytesStart, Event},
};

fn numbers(values: &[f64]) -> Result<String, String> {
    if values.iter().any(|x| !x.is_finite()) {
        return Err("MJCF values must be finite".into());
    }
    Ok(values
        .iter()
        .map(f64::to_string)
        .collect::<Vec<_>>()
        .join(" "))
}

impl<B: EngineModel> BackendSpec<B> {
    /// Update a unique element across the source and its includes. Use None for an unnamed
    /// element. A missing value removes the attribute and restores inheritance.
    /// Changes are atomic. Compilation validates MJCF semantics. Changing a
    /// name does not rewrite references in other elements.
    pub fn set_element_attributes(
        &mut self,
        tag: &str,
        name: Option<&str>,
        changes: &[(&str, Option<&str>)],
    ) -> Result<(), String> {
        self.edit_attributes(tag, name, changes, false)
    }

    fn edit_attributes(
        &mut self,
        tag: &str,
        name: Option<&str>,
        changes: &[(&str, Option<&str>)],
        world_only: bool,
    ) -> Result<(), String> {
        validate_xml_name(tag)?;
        for (i, &(key, value)) in changes.iter().enumerate() {
            validate_xml_name(key)?;
            if changes[..i].iter().any(|&(other, _)| other == key) {
                return Err(format!("Duplicate attribute edit {key}"));
            }
            if value.is_some_and(|s| {
                s.chars().any(|c| {
                    (c.is_ascii_control() && !matches!(c, '\n' | '\r' | '\t' | '\u{7f}'))
                        || matches!(c, '\u{fffe}' | '\u{ffff}')
                })
            }) {
                return Err(format!("Invalid XML character in {key}"));
            }
        }
        self.edit_document(tag, name, world_only, |xml, selected| {
            let mut reader = Reader::from_str(xml);
            let mut writer = Writer::new(Vec::new());
            loop {
                let event = reader.read_event().map_err(|e| e.to_string())?;
                let event = match &event {
                    Event::Eof => break,
                    Event::Start(t) | Event::Empty(t) if reader.buffer_position() == selected => {
                        let mut edited = BytesStart::new(tag);
                        for attr in t.attributes() {
                            let attr = attr.map_err(|e| e.to_string())?;
                            if !changes
                                .iter()
                                .any(|(key, _)| key.as_bytes() == attr.key.as_ref())
                            {
                                // Re-escape single-quoted source values for the writer's double quotes.
                                let key = std::str::from_utf8(attr.key.as_ref())
                                    .map_err(|e| e.to_string())?;
                                let value = attr
                                    .decode_and_unescape_value(reader.decoder())
                                    .map_err(|e| e.to_string())?;
                                edited.push_attribute((key, value.as_ref()));
                            }
                        }
                        for &(key, value) in changes {
                            if let Some(value) = value {
                                edited.push_attribute((key, value));
                            }
                        }
                        if matches!(event, Event::Start(_)) {
                            Event::Start(edited)
                        } else {
                            Event::Empty(edited)
                        }
                    }
                    _ => event,
                };
                writer.write_event(event).map_err(|e| e.to_string())?;
            }
            *xml = String::from_utf8(writer.into_inner()).map_err(|e| e.to_string())?;
            Ok(())
        })
    }

    fn set_pose(
        &mut self,
        tag: &str,
        name: &str,
        pos: [f64; 3],
        quat: [f64; 4],
    ) -> Result<(), String> {
        if quat == [0.; 4] {
            return Err("Expected a nonzero orientation quaternion".into());
        }
        let pos = numbers(&pos)?;
        let quat = numbers(&quat)?;
        let mut changes = vec![
            ("pos", Some(pos.as_str())),
            ("quat", Some(quat.as_str())),
            ("axisangle", None),
            ("euler", None),
            ("xyaxes", None),
            ("zaxis", None),
        ];
        if matches!(tag, "geom" | "site") {
            changes.push(("fromto", None));
        }
        self.edit_attributes(tag, Some(name), &changes, true)
    }

    /// Set a geom's local pose in WXYZ order. Replaces any fromto definition.
    pub fn set_geom_pose(
        &mut self,
        name: &str,
        pos: [f64; 3],
        quat: [f64; 4],
    ) -> Result<(), String> {
        self.set_pose("geom", name, pos, quat)
    }

    /// Set a site's local pose in WXYZ order. Replaces any fromto definition.
    pub fn set_site_pose(
        &mut self,
        name: &str,
        pos: [f64; 3],
        quat: [f64; 4],
    ) -> Result<(), String> {
        self.set_pose("site", name, pos, quat)
    }

    /// Set one to three size components in MJCF shape order.
    pub fn set_geom_size(&mut self, name: &str, size: &[f64]) -> Result<(), String> {
        if !(1..=3).contains(&size.len()) {
            return Err("Expected one to three geom size components".into());
        }
        self.edit_attributes("geom", Some(name), &[("size", Some(&numbers(size)?))], true)
    }

    /// Set a joint's local axis. Only joints in the world body tree are considered.
    pub fn set_joint_axis(&mut self, name: &str, axis: [f64; 3]) -> Result<(), String> {
        if axis == [0.; 3] {
            return Err("Expected a nonzero joint axis".into());
        }
        self.edit_attributes(
            "joint",
            Some(name),
            &[("axis", Some(&numbers(&axis)?))],
            true,
        )
    }

    /// Enable limits in the source model's units, or explicitly disable them.
    pub fn set_joint_range(&mut self, name: &str, range: Option<[f64; 2]>) -> Result<(), String> {
        let value = range.map(|r| numbers(&r)).transpose()?;
        self.edit_attributes(
            "joint",
            Some(name),
            &[
                (
                    "limited",
                    Some(if range.is_some() { "true" } else { "false" }),
                ),
                ("range", value.as_deref()),
            ],
            true,
        )
    }
}

impl<B: EngineModel> MjsBody<'_, B> {
    /// Set this named body or frame’s local position and WXYZ orientation.
    pub fn set_pose(&mut self, pos: [f64; 3], quat: [f64; 4]) -> Result<(), String> {
        let name = self
            .parent_name
            .as_deref()
            .ok_or("The world body has a fixed pose")?;
        self.spec.set_pose(&self.parent_tag, name, pos, quat)
    }
}

#[test]
fn edit_existing_attributes_and_recompile() {
    use super::MjSpec;
    let mut spec = MjSpec::from_xml_string(
        r#"<mujoco>
    <worldbody><body name="part" euler="0 90 0">
      <joint type="slide" name="move"/>
      <geom name="box" type="box" size=".1 .1 .1" axisangle="1 0 0 90"/>
      <site name="tip" zaxis="0 1 0"/>
    </body></worldbody>
    <equality><joint name="move" joint1="move"/></equality>
    <custom><text name="label" data="old"/></custom>
    </mujoco>"#,
    )
    .unwrap();
    let model = spec.compile().unwrap();
    let mut old = model.make_data();
    old.set_state(crate::State::Position, &[0.25]).unwrap();
    let before = spec.to_xml_string().unwrap();
    assert!(
        spec.set_element_attributes("joint", Some("move"), &[("axis", Some("1 0 0"))])
            .is_err()
    );
    assert!(
        spec.set_element_attributes("site", Some("tip"), &[("pos", None), ("pos", None)])
            .is_err()
    );
    assert!(spec.set_joint_axis("move", [0.; 3]).is_err());
    assert!(spec.set_geom_size("box", &[f64::NAN]).is_err());
    assert!(
        spec.body_mut("absent")
            .set_pose([0.; 3], [1., 0., 0., 0.])
            .is_err()
    );
    assert_eq!(before, spec.to_xml_string().unwrap());
    let q = [1., 0., 0., 0.];
    spec.body_mut("part").set_pose([1., 0., 0.], q).unwrap();
    spec.set_joint_axis("move", [1., 0., 0.]).unwrap();
    spec.set_joint_range("move", Some([-0.5, 0.5])).unwrap();
    spec.set_geom_pose("box", [0., 2., 0.], q).unwrap();
    spec.set_geom_size("box", &[0.2, 0.3, 0.4]).unwrap();
    spec.set_site_pose("tip", [0., 0., 3.], q).unwrap();
    spec.set_element_attributes("text", Some("label"), &[("data", Some("new & <edited>"))])
        .unwrap();
    let mut data = spec.recompile_with_data(&old).unwrap();
    data.try_forward().unwrap();
    assert_eq!(data.model().custom_text("label"), Some("new & <edited>"));
    assert_eq!(
        data.geom_poses()[0].translation.vector.as_slice(),
        &[1.25, 2., 0.]
    );
    assert_eq!(
        data.site_poses()[0].translation.vector.as_slice(),
        &[1.25, 0., 3.]
    );
    let hit = data
        .ray_geom(0, [1.25, 2., 1.], [0., 0., -1.])
        .unwrap()
        .unwrap();
    assert!((hit.distance - 0.6).abs() < 1e-9);
    spec.set_joint_range("move", None).unwrap();
    assert!(!spec.to_xml_string().unwrap().contains("range="));
    spec.compile().unwrap();
}
