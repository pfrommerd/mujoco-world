//! An editable XML model specification that can be compiled repeatedly.
mod attachment;
pub use attachment::Attachment;
mod attributes;
mod includes;
mod rename;
mod site;
pub use site::MjsSite;

use std::{
    marker::PhantomData,
    path::{Path, PathBuf},
};

use quick_xml::{
    Reader, Writer,
    events::{BytesStart, Event},
};

use super::{
    Assets, EngineModel, MjVfs, mj_data::BackendData, mj_model::BackendModel, virtual_path,
};

#[derive(Clone)]
enum Source {
    Disk(PathBuf, Assets),
    Bundle { entry: String, assets: Assets },
}

pub type MjSpec = BackendSpec<crate::Model>;

/// A mutable body handle used to build nested MJCF bodies and their contents.
///
/// The handle borrows its specification mutably, so edits cannot overlap with
/// another edit or outlive the specification.
pub struct MjsBody<'a, B: EngineModel> {
    spec: &'a mut BackendSpec<B>,
    parent_tag: String,
    parent_name: Option<String>,
}

#[doc(hidden)]
pub struct BackendSpec<B: EngineModel> {
    xml: String,
    source: Source,
    edited_includes: std::collections::BTreeSet<String>,
    renames: super::Renames,
    backend: PhantomData<fn() -> B>,
}

impl<B: EngineModel> Default for BackendSpec<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: EngineModel> Clone for BackendSpec<B> {
    fn clone(&self) -> Self {
        Self {
            xml: self.xml.clone(),
            source: self.source.clone(),
            edited_includes: self.edited_includes.clone(),
            renames: self.renames.clone(),
            backend: PhantomData,
        }
    }
}

impl<B: EngineModel> BackendSpec<B> {
    pub fn new() -> Self {
        Self::from_xml_string("<mujoco><worldbody/></mujoco>").expect("Empty MuJoCo spec is valid")
    }

    pub fn from_xml(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = std::path::absolute(path).map_err(|error| error.to_string())?;
        let xml = std::fs::read_to_string(&path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        Self::parse(xml, Source::Disk(path, Assets::new()))
    }

    pub fn from_xml_string(xml: &str) -> Result<Self, String> {
        Self::parse(
            xml.into(),
            Source::Bundle {
                entry: "model.xml".into(),
                assets: Assets::new(),
            },
        )
    }

    pub fn from_xml_vfs(path: impl AsRef<Path>, vfs: &MjVfs) -> Result<Self, String> {
        let path = path
            .as_ref()
            .to_str()
            .ok_or("Expected a UTF-8 model path")?;
        let entry = virtual_path(path)?;
        let xml = std::str::from_utf8(
            vfs.assets
                .get(&entry)
                .ok_or_else(|| format!("VFS file {entry:?} not found"))?,
        )
        .map_err(|error| error.to_string())?;
        Self::parse(
            xml.into(),
            Source::Bundle {
                entry,
                assets: vfs.assets.clone(),
            },
        )
    }

    fn parse(xml: String, source: Source) -> Result<Self, String> {
        let mut reader = Reader::from_str(&xml);
        let mut seen_root = false;
        let mut depth = 0;
        loop {
            match reader.read_event().map_err(|error| error.to_string())? {
                Event::Start(tag) => {
                    if depth == 0 {
                        check_root(&tag, &mut seen_root)?;
                    }
                    depth += 1;
                }
                Event::Empty(tag) if depth == 0 => check_root(&tag, &mut seen_root)?,
                Event::End(_) => depth -= 1,
                Event::Text(text) if depth == 0 && !text.iter().all(u8::is_ascii_whitespace) => {
                    return Err("Unexpected text outside the MuJoCo model".into());
                }
                Event::Eof => break,
                _ => {}
            }
        }
        if !seen_root || depth != 0 {
            return Err("Incomplete MuJoCo model specification".into());
        }
        Ok(Self {
            xml,
            source,
            edited_includes: Default::default(),
            renames: Vec::new(),
            backend: PhantomData,
        })
    }

    pub fn compile(&self) -> Result<BackendModel<B>, String> {
        let model = match &self.source {
            Source::Disk(path, assets) => B::load_path_document(path, self.xml.as_bytes(), assets)?,
            Source::Bundle { entry, assets } => B::load_bytes(entry, self.xml.as_bytes(), assets)?,
        };
        Ok(BackendModel(model, self.renames.clone()))
    }

    /// Recompile this specification and replace an existing model value.
    ///
    /// Existing simulation data borrows its model and must be dropped before
    /// calling this method; allocate new data from `model` after recompiling.
    pub fn recompile(&self, model: &mut BackendModel<B>) -> Result<(), String> {
        *model = self.compile()?;
        Ok(())
    }

    /// Compile a new owned model and data pair, preserving compatible simulation state.
    /// Named objects match by type and name. Anonymous objects match by type and index.
    /// New and incompatible objects retain their initial state. Call forward to refresh
    /// derived quantities. The source is unchanged even if compilation fails.
    pub fn recompile_with_data<M: AsRef<BackendModel<B>>>(
        &self,
        source: &BackendData<M, B>,
    ) -> Result<BackendData<BackendModel<B>, B>, String> {
        let mut result = BackendData::try_new(self.compile()?)?;
        result.restore_from(source)?;
        Ok(result)
    }

    /// Return modified include buffers keyed by absolute disk path or VFS key.
    /// No documents are written back to the original source.
    pub fn edited_includes(&self) -> impl Iterator<Item = (&str, &[u8])> {
        let assets = match &self.source {
            Source::Disk(_, assets) | Source::Bundle { assets, .. } => assets,
        };
        self.edited_includes
            .iter()
            .map(|key| (key.as_str(), assets[key].as_slice()))
    }

    /// Return the entry XML, preserving include directives. See [Self::edited_includes].
    pub fn to_xml_string(&self) -> Result<String, String> {
        Ok(self.xml.clone())
    }

    /// Borrow the MJCF world body to add bodies to the model.
    pub fn world_body_mut(&mut self) -> MjsBody<'_, B> {
        MjsBody {
            spec: self,
            parent_tag: "worldbody".into(),
            parent_name: None,
        }
    }

    /// Borrow a named body to add or edit its direct children.
    pub fn body_mut(&mut self, name: &str) -> MjsBody<'_, B> {
        MjsBody {
            spec: self,
            parent_tag: "body".into(),
            parent_name: Some(name.into()),
        }
    }

    pub fn set_timestep(&mut self, timestep: f64) -> Result<(), String> {
        if !timestep.is_finite() || timestep <= 0. {
            return Err("MuJoCo timestep must be positive and finite".into());
        }
        self.set_option("timestep", &timestep.to_string())
    }

    pub fn set_gravity(&mut self, gravity: [f64; 3]) -> Result<(), String> {
        if gravity.iter().any(|v| !v.is_finite()) {
            return Err("MuJoCo gravity must be finite".into());
        }
        self.set_option(
            "gravity",
            &format!("{} {} {}", gravity[0], gravity[1], gravity[2]),
        )
    }

    /// Set an MJCF `<option>` attribute.
    ///
    /// This exposes the complete set of simulation options supported by the
    /// selected MuJoCo backend without duplicating the upstream option schema
    /// in this wrapper. The backend validates the attribute and value when the
    /// specification is compiled.
    pub fn set_option_attribute(&mut self, name: &str, value: &str) -> Result<(), String> {
        let mut bytes = name.bytes();
        if !bytes
            .next()
            .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
            || !bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
        {
            return Err("Expected a valid MuJoCo option attribute name".into());
        }
        self.set_option(name, value)
    }

    /// Append a named MJCF element to a uniquely selected parent element.
    ///
    /// `parent_name` selects a parent by its `name` attribute; pass `None` for
    /// an unnamed parent such as `<worldbody>`. Attribute names and values are
    /// XML-escaped, while the backend validates the resulting MJCF when
    /// [`compile`](Self::compile) is called. Repeated calls can build nested
    /// structures, for example a body, its joint, and its geometry.
    pub fn add_element(
        &mut self,
        parent_tag: &str,
        parent_name: Option<&str>,
        tag: &str,
        attributes: &[(&str, &str)],
    ) -> Result<(), String> {
        validate_xml_name(parent_tag)?;
        validate_xml_name(tag)?;
        for (name, _) in attributes {
            validate_xml_name(name)?;
        }

        let mut child = BytesStart::new(tag);
        for (name, value) in attributes {
            child.push_attribute((*name, *value));
        }

        self.edit_document(parent_tag, parent_name, false, |xml, selected| {
            let mut reader = Reader::from_str(xml);
            let mut writer = Writer::new(Vec::new());
            loop {
                let start = reader.buffer_position() as usize;
                let event = reader.read_event().map_err(|e| e.to_string())?;
                if matches!(event, Event::Eof) {
                    break;
                }
                if reader.buffer_position() == selected {
                    match event {
                        Event::Empty(t) => {
                            writer
                                .write_event(Event::Start(t.borrow()))
                                .map_err(|e| e.to_string())?;
                            writer
                                .write_event(Event::Empty(child))
                                .map_err(|e| e.to_string())?;
                            writer
                                .write_event(Event::End(t.to_end()))
                                .map_err(|e| e.to_string())?;
                        }
                        Event::Start(t) => {
                            let span = reader.read_to_end(t.name()).map_err(|e| e.to_string())?;
                            writer
                                .write_event(Event::Empty(child))
                                .map_err(|e| e.to_string())?;
                            xml.insert_str(
                                span.end as usize,
                                std::str::from_utf8(writer.get_ref()).map_err(|e| e.to_string())?,
                            );
                            return Ok(());
                        }
                        _ => return Err("Invalid parent selection".into()),
                    }
                    xml.replace_range(
                        start..selected as usize,
                        std::str::from_utf8(writer.get_ref()).map_err(|e| e.to_string())?,
                    );
                    return Ok(());
                }
            }
            Err("Invalid parent selection".into())
        })
    }

    /// Delete a uniquely named MJCF element and its children.
    ///
    /// Element names are unique within an MJCF specification, so the tag and
    /// `name` pair must identify exactly one element. The `<mujoco>` document
    /// root cannot be deleted. As with [`add_element`](Self::add_element), the
    /// resulting specification is validated by the backend when compiled.
    pub fn delete_element(&mut self, tag: &str, name: &str) -> Result<(), String> {
        validate_xml_name(tag)?;
        if tag == "mujoco" || tag == "robot" {
            return Err("Cannot delete the MJCF document root".into());
        }

        self.edit_document(tag, Some(name), false, |xml, selected| {
            let mut reader = Reader::from_str(xml);
            loop {
                let start = reader.buffer_position() as usize;
                let event = reader.read_event().map_err(|e| e.to_string())?;
                if matches!(event, Event::Eof) {
                    return Err("Invalid element selection".into());
                }
                if reader.buffer_position() == selected {
                    if let Event::Start(t) = event {
                        reader.read_to_end(t.name()).map_err(|e| e.to_string())?;
                    }
                    let end = reader.buffer_position() as usize;
                    xml.replace_range(start..end, "");
                    return Ok(());
                }
            }
        })
    }

    fn set_option(&mut self, name: &str, value: &str) -> Result<(), String> {
        let mut reader = Reader::from_str(&self.xml);
        let mut events = Vec::new();
        let mut option = None;
        let mut depth = 0;
        let mut root_end = 0;
        loop {
            let event = reader.read_event().map_err(|error| error.to_string())?;
            match &event {
                Event::Start(tag) | Event::Empty(tag) => {
                    if depth == 0 && tag.name().as_ref() != b"mujoco" {
                        return Err(
                            "Simulation options can be edited on MJCF specifications".into()
                        );
                    }
                    if depth == 1 && tag.name().as_ref() == b"option" {
                        option = Some(events.len());
                    }
                    if matches!(event, Event::Start(_)) {
                        depth += 1;
                    } else if depth == 0 {
                        events.push(Event::Start(tag.clone()));
                        root_end = events.len();
                        events.push(Event::End(tag.to_end().into_owned()));
                        continue;
                    }
                }
                Event::End(_) => {
                    depth -= 1;
                    if depth == 0 {
                        root_end = events.len();
                    }
                }
                Event::Eof => break,
                _ => {}
            }
            events.push(event);
        }
        if let Some(index) = option {
            let (tag, empty) = match &events[index] {
                Event::Start(tag) => (tag, false),
                Event::Empty(tag) => (tag, true),
                _ => unreachable!(),
            };
            let mut edited = BytesStart::new("option");
            for attr in tag.attributes() {
                let attr = attr.map_err(|error| error.to_string())?;
                if attr.key.as_ref() != name.as_bytes() {
                    edited.push_attribute(attr);
                }
            }
            edited.push_attribute((name, value));
            events[index] = if empty {
                Event::Empty(edited)
            } else {
                Event::Start(edited)
            };
        } else {
            let mut tag = BytesStart::new("option");
            tag.push_attribute((name, value));
            events.insert(root_end, Event::Empty(tag));
        }
        let mut writer = Writer::new(Vec::new());
        for event in events {
            writer
                .write_event(event)
                .map_err(|error| error.to_string())?;
        }
        self.xml = String::from_utf8(writer.into_inner()).map_err(|error| error.to_string())?;
        Ok(())
    }
}

impl<B: EngineModel> MjsBody<'_, B> {
    /// Add a child body.
    pub fn add_body(&mut self, name: &str) -> Result<(), String> {
        self.add_body_with_pos(name, None)
    }

    /// Add a child body at a local position.
    pub fn add_body_with_pos(
        &mut self,
        name: &str,
        position: Option<[f64; 3]>,
    ) -> Result<(), String> {
        if name.is_empty() {
            return Err("Expected a non-empty body name".into());
        }
        let mut attributes = vec![("name", name.to_owned())];
        if let Some(position) = position {
            if position.iter().any(|value| !value.is_finite()) {
                return Err("Body position must be finite".into());
            }
            attributes.push((
                "pos",
                format!("{} {} {}", position[0], position[1], position[2]),
            ));
        }
        let attributes = attributes
            .iter()
            .map(|(key, value)| (*key, value.as_str()))
            .collect::<Vec<_>>();
        self.spec.add_element(
            &self.parent_tag,
            self.parent_name.as_deref(),
            "body",
            &attributes,
        )
    }

    /// Add a joint to this body.
    pub fn add_joint(&mut self, name: &str, joint_type: &str) -> Result<(), String> {
        self.spec.add_element(
            &self.parent_tag,
            self.parent_name.as_deref(),
            "joint",
            &[("name", name), ("type", joint_type)],
        )
    }

    /// Add a geom to this body with an MJCF type and size string.
    pub fn add_geom(&mut self, name: &str, geom_type: &str, size: &str) -> Result<(), String> {
        self.spec.add_element(
            &self.parent_tag,
            self.parent_name.as_deref(),
            "geom",
            &[("name", name), ("type", geom_type), ("size", size)],
        )
    }

    /// Add a named site at a local position on this body.
    pub fn add_site(&mut self, name: &str, position: [f64; 3]) -> Result<(), String> {
        if position.iter().any(|value| !value.is_finite()) {
            return Err("Site position must be finite".into());
        }
        let position = format!("{} {} {}", position[0], position[1], position[2]);
        self.spec.add_element(
            &self.parent_tag,
            self.parent_name.as_deref(),
            "site",
            &[("name", name), ("pos", &position)],
        )
    }
}

fn validate_xml_name(name: &str) -> Result<(), String> {
    let mut bytes = name.bytes();
    if !bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        || !bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err("Expected a valid XML element or attribute name".into());
    }
    Ok(())
}

fn element_name(
    element: &BytesStart<'_>,
    decoder: quick_xml::encoding::Decoder,
) -> Result<Option<String>, String> {
    for attribute in element.attributes() {
        let attribute = attribute.map_err(|error| error.to_string())?;
        if attribute.key.as_ref() == b"name" {
            return attribute
                .decode_and_unescape_value(decoder)
                .map(|name| Some(name.into_owned()))
                .map_err(|error| error.to_string());
        }
    }
    Ok(None)
}

fn check_root(tag: &BytesStart<'_>, seen_root: &mut bool) -> Result<(), String> {
    if *seen_root || !matches!(tag.name().as_ref(), b"mujoco" | b"robot") {
        return Err("Expected one <mujoco> or <robot> document".into());
    }
    *seen_root = true;
    Ok(())
}

#[cfg(all(
    test,
    feature = "rust-engine",
    feature = "native-bindings",
    not(target_arch = "wasm32")
))]
mod tests {
    use crate::backends::{native, rust};

    fn add_typed_model_elements<B: super::EngineModel>(spec: &mut super::BackendSpec<B>) {
        spec.world_body_mut()
            .add_body_with_pos("slider", Some([0., 0., 0.2]))
            .unwrap();
        let mut body = spec.body_mut("slider");
        body.add_joint("slide", "slide").unwrap();
        body.add_geom("shape", "sphere", ".1").unwrap();
        body.add_site("sensor_site", [0., 0., 0.1]).unwrap();
    }

    #[test]
    fn spec_recompile_matches_native_and_rust_backends() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco><option timestep="0.01" gravity="0 0 0"/>
            <worldbody><body><joint name="slide" type="slide"/>
            <geom size=".1"/></body></worldbody></mujoco>"#;
        let mut rust_spec = rust::MjSpec::from_xml_string(xml).unwrap();
        let mut native_spec = native::MjSpec::from_xml_string(xml).unwrap();
        let mut rust_model = rust_spec.compile().unwrap();
        let mut native_model = native_spec.compile().unwrap();

        rust_spec.set_timestep(0.02).unwrap();
        native_spec.set_timestep(0.02).unwrap();
        rust_spec.recompile(&mut rust_model).unwrap();
        native_spec.recompile(&mut native_model).unwrap();

        let mut rust_data = rust_model.make_data();
        let mut native_data = native_model.make_data();
        rust_data.qvel_mut()[0] = 0.5;
        native_data.qvel_mut()[0] = 0.5;
        rust_data.step();
        native_data.step();

        assert_eq!(rust_data.time(), native_data.time());
        assert_eq!(rust_data.time(), 0.02);
        assert_eq!(rust_data.qpos(), native_data.qpos());
        assert_eq!(rust_data.qvel(), native_data.qvel());
    }

    #[test]
    fn typed_spec_editing_matches_native_and_rust_backends() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let mut rust_spec = rust::MjSpec::new();
        let mut native_spec = native::MjSpec::new();
        add_typed_model_elements(&mut rust_spec);
        add_typed_model_elements(&mut native_spec);
        let rust_model = rust_spec.compile().unwrap();
        let native_model = native_spec.compile().unwrap();

        assert_eq!(rust_model.body_id("slider"), native_model.body_id("slider"));
        assert_eq!(rust_model.joint_id("slide"), native_model.joint_id("slide"));
        assert_eq!(rust_model.geom_id("shape"), native_model.geom_id("shape"));
        assert_eq!(
            rust_model.site_id("sensor_site"),
            native_model.site_id("sensor_site")
        );

        let mut rust_data = rust_model.make_data();
        let mut native_data = native_model.make_data();
        for _ in 0..10 {
            rust_data.step();
            native_data.step();
            assert_eq!(rust_data.time(), native_data.time());
            assert_eq!(rust_data.qpos(), native_data.qpos());
            assert_eq!(rust_data.qvel(), native_data.qvel());
        }
    }
}

#[test]
fn recompile_preserves_compatible_state() {
    use crate::{State::*, StateMask};
    let spec = |edited: bool| {
        let slider = r#"<body name="slider"><joint name="x" type="slide" stiffness="1" springyield=".1"/><geom size=".1"/></body>"#;
        let other = if edited {
            r#"<body name="other"><joint name="y" type="slide" ref=".25"/><geom size=".1"/></body>"#
        } else {
            r#"<body name="other"><joint name="y" type="hinge"/><geom size=".1"/></body>"#
        };
        let bodies = if edited {
            format!("{other}{slider}")
        } else {
            format!("{slider}{other}")
        };
        let extra = if edited {
            r#"<motor name="new" joint="y" nsample="2"/>"#
        } else {
            ""
        };
        MjSpec::from_xml_string(&format!(r#"<mujoco><size nuserdata="{}"/>
        <worldbody>{bodies}<body name="target" mocap="true"/></worldbody>
        <equality><joint name="lock" joint1="x"/></equality>
        <actuator>{extra}<general name="drive" joint="x" dyntype="filter" dynprm=".1" nsample="3"/></actuator>
        <sensor><jointpos name="position" joint="x" nsample="3"/></sensor>
        </mujoco>"#,if edited {3} else {2})).unwrap()
    };
    let model = spec(false).compile().unwrap();
    let mut data = model.make_data();
    for (key, values) in [
        (Time, &[2.][..]),
        (UserData, &[5., 6.]),
        (Position, &[0.4, 0.7]),
        (Velocity, &[1., 2.]),
        (AppliedForce, &[3., 4.]),
        (Warmstart, &[7., 8.]),
        (Control, &[0.6]),
        (Activation, &[0.3]),
        (Plastic, &[0.2]),
        (EqualityActive, &[0.]),
        (MocapPosition, &[1., 2., 3.]),
        (MocapQuaternion, &[0., 1., 0., 0.]),
    ] {
        data.set_state(key, values).unwrap();
    }
    data.applied_body_wrenches_mut()[1] = [1., 2., 3., 4., 5., 6.];
    data.init_ctrl_history(0, Some(&[0., 1., 2.]), &[2., 3., 4.])
        .unwrap();
    data.init_sensor_history(0, Some(&[0., 1., 2.]), &[5., 6., 7.], 0.)
        .unwrap();
    let original = data.state(StateMask::INTEGRATION);
    let same = spec(false).recompile_with_data(&data).unwrap();
    assert_eq!(same.state(StateMask::INTEGRATION), original);
    let mut updated = spec(true).recompile_with_data(&same).unwrap();
    assert_eq!(updated.state(Position), [0.25, 0.4]);
    assert_eq!(updated.state(Velocity), [0., 1.]);
    assert_eq!(updated.state(AppliedForce), [0., 3.]);
    assert_eq!(updated.state(Warmstart), [0., 7.]);
    assert_eq!(updated.state(UserData), [5., 6., 0.]);
    assert_eq!(updated.state(Control), [0., 0.6]);
    assert_eq!(
        updated.applied_body_wrenches()[2],
        data.applied_body_wrenches()[1]
    );
    for key in [
        Time,
        Plastic,
        Activation,
        EqualityActive,
        MocapPosition,
        MocapQuaternion,
    ] {
        assert_eq!(updated.state(key), data.state(key));
    }
    assert_eq!(updated.read_ctrl(1, 1., None), data.read_ctrl(0, 1., None));
    assert_eq!(
        updated.read_sensor(0, 1., None),
        data.read_sensor(0, 1., None)
    );
    updated.try_forward().unwrap();
    let invalid =
        MjSpec::from_xml_string("<mujoco><worldbody><geom size='-1'/></worldbody></mujoco>")
            .unwrap();
    assert!(invalid.recompile_with_data(&data).is_err());
    assert_eq!(original, data.state(StateMask::INTEGRATION));
}

#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
mod native_attachment;
#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
pub(crate) use native_attachment::{Pending, lower_attachments};
