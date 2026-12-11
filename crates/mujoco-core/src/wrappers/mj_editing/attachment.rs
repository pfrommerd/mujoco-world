use super::{Assets, BackendSpec, EngineModel, MjsBody, Source, element_name};
use quick_xml::{
    Reader, Writer,
    events::{BytesStart, Event},
};

/// Source subtree for an MJCF attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attachment<'a> {
    Whole,
    Body(&'a str),
    Frame(&'a str),
}

pub(super) fn attachment_attributes<'a>(
    model: Option<&'a str>,
    source: Attachment<'a>,
    prefix: &'a str,
    suffix: &'a str,
) -> Result<Vec<(&'static str, &'a str)>, String> {
    if model == Some("") || prefix.chars().chain(suffix.chars()).any(char::is_control) {
        return Err("Invalid attachment model or prefix".into());
    }
    let mut attributes = vec![("prefix", prefix)];
    if !suffix.is_empty() {
        attributes.push(("suffix", suffix));
    }
    if let Some(model) = model {
        attributes.push(("model", model));
    }
    match source {
        Attachment::Whole if model.is_none() => {
            return Err("A local attachment needs a body or frame".into());
        }
        Attachment::Whole => {}
        Attachment::Body("") | Attachment::Frame("") => {
            return Err("Missing attachment source name".into());
        }
        Attachment::Body(name) => attributes.push(("body", name)),
        Attachment::Frame(name) => attributes.push(("frame", name)),
    }
    Ok(attributes)
}

impl<B: EngineModel> MjsBody<'_, B> {
    /// Attach a registered model asset, or copy a previously declared local
    /// body or frame when model is None. The compiler namespaces the copy.
    pub fn attach(
        &mut self,
        model: Option<&str>,
        source: Attachment<'_>,
        prefix: &str,
    ) -> Result<(), String> {
        self.attach_with_suffix(model, source, prefix, "")
    }

    /// Apply both affixes to a copied namespace, like mjs_attach. Nonempty
    /// suffixes are serialized as a mujoco-core extension to MJCF.
    pub fn attach_with_suffix(
        &mut self,
        model: Option<&str>,
        source: Attachment<'_>,
        prefix: &str,
        suffix: &str,
    ) -> Result<(), String> {
        let attributes = attachment_attributes(model, source, prefix, suffix)?;
        self.spec.add_element(
            &self.parent_tag,
            self.parent_name.as_deref(),
            "attach",
            &attributes,
        )
    }
}

impl<B: EngineModel> BackendSpec<B> {
    /// Borrow a named frame as a destination for attachments and child elements.
    pub fn frame_mut(&mut self, name: &str) -> MjsBody<'_, B> {
        MjsBody {
            spec: self,
            parent_tag: "frame".into(),
            parent_name: Some(name.to_owned()),
        }
    }

    /// Register a model file using the parent specification's resource lookup.
    pub fn add_model_file(&mut self, name: &str, file: &str) -> Result<(), String> {
        if [name, file]
            .iter()
            .any(|s| s.is_empty() || s.chars().any(char::is_control))
        {
            return Err("Expected a model name and file".into());
        }
        self.visit_elements(|_, xml, parents, _, t, _| {
            if parents.last().is_some_and(|s| s == "asset")
                && t.name().as_ref() == b"model"
                && element_name(t, Reader::from_str(xml).decoder())?.as_deref() == Some(name)
            {
                return Err(format!("Duplicate model asset {name:?}"));
            }
            Ok(())
        })?;
        // A separate asset section is legal MJCF and avoids assuming the
        // parent has exactly one section or that it resides in the root file.
        let mut reader = Reader::from_str(&self.xml);
        let mut writer = Writer::new(Vec::new());
        let mut inserted = false;
        loop {
            let event = reader.read_event().map_err(|e| e.to_string())?;
            match &event {
                Event::Start(root) | Event::Empty(root) if !inserted => {
                    if root.name().as_ref() != b"mujoco" {
                        return Err("Attachments require an MJCF parent".into());
                    }
                    let asset = BytesStart::new("asset");
                    let model =
                        BytesStart::new("model").with_attributes([("name", name), ("file", file)]);
                    for item in [
                        Event::Start(root.borrow()),
                        Event::Start(asset.borrow()),
                        Event::Empty(model),
                        Event::End(asset.to_end()),
                    ] {
                        writer.write_event(item).map_err(|e| e.to_string())?;
                    }
                    if matches!(event, Event::Empty(_)) {
                        writer
                            .write_event(Event::End(root.to_end()))
                            .map_err(|e| e.to_string())?;
                    }
                    inserted = true;
                    continue;
                }
                Event::Eof => break,
                _ => {}
            }
            writer.write_event(event).map_err(|e| e.to_string())?;
        }
        self.xml = String::from_utf8(writer.into_inner()).map_err(|e| e.to_string())?;
        Ok(())
    }

    // Make disk-backed MJCF resources available even when the parent is a
    // purely virtual model. Read only explicit file references, never a directory tree.
    fn snapshot_disk_resources(&self, entry: &str, files: &mut Assets) -> Result<(), String> {
        let mut pending = vec![(entry.to_owned(), self.xml.clone(), 0usize)];
        let mut seen = std::collections::BTreeSet::new();
        while let Some((entry, xml, depth)) = pending.pop() {
            if !seen.insert(entry.clone()) {
                continue;
            }
            if depth >= 128 {
                return Err("Model asset nesting exceeds 128 levels".into());
            }
            let mut urdf = false;
            let mut dirs = std::collections::BTreeMap::new();
            let mut paths = Vec::new();
            self.visit_document(entry.clone(), xml, |key, xml, parents, _, t, _| {
                if parents.is_empty() {
                    urdf = t.name().as_ref().eq_ignore_ascii_case(b"robot");
                }
                if let Some(key) = key {
                    files
                        .entry(key.clone())
                        .or_insert_with(|| xml.as_bytes().to_vec());
                }
                let decoder = Reader::from_str(xml).decoder();
                let tag = t.name();
                let kind = match tag.as_ref() {
                    b"compiler" => {
                        for attr in ["meshdir", "texturedir", "assetdir", "strippath"] {
                            if let Some(value) =
                                t.try_get_attribute(attr).map_err(|e| e.to_string())?
                            {
                                dirs.insert(
                                    attr,
                                    value
                                        .decode_and_unescape_value(decoder)
                                        .map_err(|e| e.to_string())?
                                        .into_owned(),
                                );
                            }
                        }
                        return Ok(());
                    }
                    b"mesh" | b"hfield" | b"flexcomp" => "meshdir",
                    b"skin" => "skin",
                    b"texture" => "texturedir",
                    b"model" if parents.last().is_some_and(|p| p == "asset") => "model",
                    _ => return Ok(()),
                };
                for attr in t.attributes() {
                    let attr = attr.map_err(|e| e.to_string())?;
                    if attr.key.as_ref() == b"file"
                        || (urdf && tag.as_ref() == b"mesh" && attr.key.as_ref() == b"filename")
                        || (kind == "texturedir" && attr.key.as_ref().starts_with(b"file"))
                    {
                        let file = attr
                            .decode_and_unescape_value(decoder)
                            .map_err(|e| e.to_string())?
                            .into_owned();
                        paths.push((kind, file, key.clone()));
                    }
                }
                Ok(())
            })?;
            for (kind, file, key) in paths {
                let file = if kind != "model" && dirs.get("strippath").map_or(urdf, |s| s == "true")
                {
                    file.rsplit(['/', '\\']).next().unwrap()
                } else {
                    &file
                };
                let directory = |key: &str| dirs.get(key).map_or("", String::as_str);
                let (folder, fallback) = match kind {
                    "model" => ("", None),
                    "skin" => (directory("assetdir"), Some(directory("meshdir"))),
                    _ => (
                        dirs.get(kind).map_or(directory("assetdir"), String::as_str),
                        None,
                    ),
                };
                let join = |dir: &str, path: &str| {
                    if std::path::Path::new(path).is_absolute() {
                        Ok(path.to_owned())
                    } else {
                        crate::bundle_path::join(dir, path)
                    }
                };
                'folders: for folder in std::iter::once(folder).chain(fallback) {
                    for source in std::iter::once(entry.as_str()).chain(key.as_deref()) {
                        let base = source.rfind('/').map_or("", |i| &source[..=i]);
                        let Ok(path) = join(base, folder).and_then(|dir| join(&dir, file)) else {
                            continue;
                        };
                        if !files.contains_key(&path) {
                            if !std::path::Path::new(&path).is_file() {
                                continue;
                            }
                            let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
                            files.insert(path.clone(), bytes);
                        }
                        if kind == "model"
                            && !path.ends_with(".mjz")
                            && !path.ends_with(".zip")
                            && !seen.contains(&path)
                        {
                            let xml = std::str::from_utf8(&files[&path])
                                .map_err(|e| format!("{path}: {e}"))?;
                            pending.push((path, xml.to_owned(), depth + 1));
                        }
                        break 'folders;
                    }
                }
            }
        }
        Ok(())
    }

    /// In-memory dependencies, including registered child assets. The current
    /// entry document is returned separately by to_xml_string.
    pub fn resource_buffers(&self) -> impl Iterator<Item = (&str, &[u8])> {
        let (assets, entry) = match &self.source {
            Source::Disk(_, assets) => (assets, None),
            Source::Bundle { entry, assets } => (assets, Some(entry)),
        };
        assets
            .iter()
            .filter(move |(key, _)| Some(*key) != entry)
            .map(|(key, bytes)| (key.as_str(), bytes.as_slice()))
    }

    /// Register a snapshot of a child spec. Virtual files are relocated as a
    /// group. Disk-backed children keep their original dependency directory.
    pub fn add_model(&mut self, name: &str, child: &BackendSpec<B>) -> Result<(), String> {
        let (base, existing) = match &self.source {
            Source::Bundle { entry, assets } => (entry.as_str(), assets),
            Source::Disk(path, assets) => (path.to_str().ok_or("Expected UTF-8 filename")?, assets),
        };
        let directory = base.rsplit_once(['/', '\\']).map_or("", |(dir, _)| dir);
        let mut files = Assets::new();
        let file = match &child.source {
            Source::Bundle { entry, assets } => {
                let mut index = 0;
                let (folder, mount) = loop {
                    let folder = format!("__mjmodel_{index}");
                    let mount = crate::bundle_path::join(directory, &folder)?;
                    if !existing.keys().any(|k| k.starts_with(&format!("{mount}/")))
                        && !base.starts_with(&format!("{mount}/"))
                    {
                        break (folder, mount);
                    }
                    index += 1;
                };
                for (path, bytes) in assets {
                    let key = if std::path::Path::new(path).is_absolute() {
                        path.clone()
                    } else {
                        crate::bundle_path::join(&mount, path)?
                    };
                    files.insert(key, bytes.clone());
                }
                files.insert(
                    crate::bundle_path::join(&mount, entry)?,
                    child.xml.as_bytes().to_vec(),
                );
                format!("{folder}/{entry}")
            }
            Source::Disk(path, assets) => {
                let dir = path.parent().ok_or("Missing child directory")?;
                let mut index = 0;
                let file = loop {
                    let candidate = dir.join(format!("__mjchild_{index}.xml"));
                    let key = candidate
                        .to_str()
                        .ok_or("Expected UTF-8 filename")?
                        .replace('\\', "/");
                    if !existing.contains_key(&key)
                        && !candidate.exists()
                        && !assets.contains_key(&key)
                        && key != base
                    {
                        break key;
                    }
                    index += 1;
                };
                files.clone_from(assets);
                child.snapshot_disk_resources(&file, &mut files)?;
                files.insert(file.clone(), child.xml.as_bytes().to_vec());
                file
            }
        };
        for (key, bytes) in &files {
            if key == base || existing.get(key).is_some_and(|v| v != bytes) {
                return Err(format!("Conflicting attachment resource {key:?}"));
            }
        }
        self.add_model_file(name, &file)?;
        let assets = match &mut self.source {
            Source::Disk(_, assets) | Source::Bundle { assets, .. } => assets,
        };
        assets.extend(files);
        Ok(())
    }
}

#[test]
fn attach_registered_child_and_local_subtree() {
    use super::{MjSpec, MjVfs};
    let mut vfs = MjVfs::new();
    vfs.add_from_buffer("parts/entry.xml",br#"<mujoco><worldbody><include file="part.xml"/></worldbody>
    <actuator><motor name="drive" joint="axis"/></actuator><sensor><jointpos name="reading" joint="axis"/></sensor></mujoco>"#).unwrap();
    vfs.add_from_buffer("parts/part.xml",br#"<fragment><body name="link"><joint name="axis"/><geom name="ball" size=".1"/></body></fragment>"#).unwrap();
    let mut child = MjSpec::from_xml_vfs("parts/entry.xml", &vfs).unwrap();
    child.set_geom_size("ball", &[0.25]).unwrap();
    let mut parent=MjSpec::from_xml_string(r#"<mujoco><asset><material name="base"/></asset>
    <worldbody><frame name="mount" pos="2 0 0"/><body name="source"><site name="tip"/></body></worldbody></mujoco>"#).unwrap();
    parent.add_model("robot", &child).unwrap();
    child.set_geom_size("ball", &[0.5]).unwrap();
    let xml = parent.to_xml_string().unwrap();
    assert!(parent.add_model("robot", &child).is_err());
    assert_eq!(parent.to_xml_string().unwrap(), xml);
    parent
        .frame_mut("mount")
        .attach(Some("robot"), Attachment::Whole, "left/")
        .unwrap();
    parent
        .world_body_mut()
        .attach(Some("robot"), Attachment::Body("link"), "right/")
        .unwrap();
    parent
        .world_body_mut()
        .attach(None, Attachment::Body("source"), "copy/")
        .unwrap();
    parent
        .rename_object(crate::ObjectType::Body, "source", "template")
        .unwrap();
    let model = parent.compile().unwrap();
    let mut data = model.make_data();
    data.try_forward().unwrap();
    assert!(model.site_id("copy/tip").is_some());
    for (prefix, x) in [("left/", 2.), ("right/", 0.)] {
        assert!(model.joint_id(&format!("{prefix}axis")).is_some());
        assert!(model.actuator_id(&format!("{prefix}drive")).is_some());
        assert!(model.sensor_id(&format!("{prefix}reading")).is_some());
        let id = model.geom_id(&format!("{prefix}ball")).unwrap();
        let hit = data
            .ray_geom(id, [x, 0., 1.], [0., 0., -1.])
            .unwrap()
            .unwrap();
        assert!((hit.distance - 0.75).abs() < 1e-8);
    }
}

#[test]
fn attach_disk_frame_with_mesh() {
    use super::MjSpec;
    let dir = std::env::temp_dir().join(format!(
        "mj-child-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&dir).unwrap();
    std::fs::create_dir(dir.join("meshes")).unwrap();
    std::fs::write(
        dir.join("meshes/part.obj"),
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n",
    )
    .unwrap();
    let mut heights = [2i32, 2]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>();
    heights.extend([0f32, 1., 0., 1.].into_iter().flat_map(f32::to_le_bytes));
    std::fs::write(dir.join("meshes/terrain.bin"), heights).unwrap();
    std::fs::write(dir.join("child.xml"),r#"<mujoco><compiler meshdir="meshes"/>
    <asset><mesh name="shape" file="part.obj"/><hfield name="terrain" file="terrain.bin" size="1 1 1 .1"/></asset>
    <worldbody><frame name="piece"><body name="link"><geom name="solid" type="mesh" mesh="shape"/></body></frame><body name="other"/></worldbody></mujoco>"#).unwrap();
    let child = MjSpec::from_xml(dir.join("child.xml")).unwrap();
    let mut parent = MjSpec::new();
    parent.add_model("unit", &child).unwrap();
    parent
        .world_body_mut()
        .attach(Some("unit"), Attachment::Frame("piece"), "test/")
        .unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let model = parent.compile().unwrap();
    assert_eq!(model.heightfields().len(), 1);
    assert!(model.geom_id("test/solid").is_some());
    assert!(model.body_id("test/other").is_none());
}

#[test]
fn nested_disk_models_keep_urdf_meshes() {
    use super::MjSpec;
    let dir = std::env::temp_dir().join(format!(
        "mj-nested-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(dir.join("modules/parts/shapes")).unwrap();
    std::fs::write(dir.join("child.xml"),r#"<mujoco><compiler strippath="true"/><asset><model name="module" file="modules/main.xml"/></asset><worldbody><attach model="module" prefix="unit/"/></worldbody></mujoco>"#).unwrap();
    std::fs::write(dir.join("modules/main.xml"),r#"<mujoco><include file="parts/registry.xml"/><worldbody><attach model="robot" prefix="robot/"/></worldbody></mujoco>"#).unwrap();
    std::fs::write(
        dir.join("modules/parts/registry.xml"),
        r#"<mujocoinclude><asset><model name="robot" file="arm.urdf"/></asset></mujocoinclude>"#,
    )
    .unwrap();
    std::fs::write(dir.join("modules/parts/arm.urdf"),r#"<robot name="robot">
        <mujoco><compiler meshdir="shapes"/></mujoco>
        <link name="world"/><link name="arm"><collision><geometry><mesh filename="package://robot/tet.obj"/></geometry></collision></link>
        <joint name="axis" type="prismatic"><parent link="world"/><child link="arm"/><axis xyz="0 0 1"/></joint>
    </robot>"#).unwrap();
    std::fs::write(
        dir.join("modules/parts/shapes/tet.obj"),
        b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n",
    )
    .unwrap();
    let child = MjSpec::from_xml(dir.join("child.xml")).unwrap();
    let mut parent = MjSpec::new();
    parent.add_model("child", &child).unwrap();
    parent
        .world_body_mut()
        .attach(Some("child"), Attachment::Whole, "test/")
        .unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(parent.resource_buffers().count(), 5);
    let model = parent.compile().unwrap();
    assert_eq!(model.meshes().len(), 1);
    assert!(model.joint_id("test/unit/robot/axis").is_some());
}

#[test]
fn attachment_suffixes() {
    use super::MjSpec;
    let mut parent=MjSpec::from_xml_string(r#"<mujoco><worldbody><body name="source"><site name="marker"/></body></worldbody></mujoco>"#).unwrap();
    let child=MjSpec::from_xml_string(r#"<mujoco><worldbody><body name="link"><joint name="axis"/><geom size=".1"/></body></worldbody>
    <actuator><motor name="drive" joint="axis"/></actuator><sensor><jointpos name="reading" joint="axis"/></sensor>
    <keyframe><key name="home" qpos=".4"/></keyframe></mujoco>"#).unwrap();
    parent.add_model("unit", &child).unwrap();
    for suffix in ["_a", "_b"] {
        parent
            .world_body_mut()
            .attach_with_suffix(Some("unit"), Attachment::Whole, "arm/", suffix)
            .unwrap();
    }
    parent
        .world_body_mut()
        .attach_with_suffix(None, Attachment::Body("source"), "", "_copy")
        .unwrap();
    let model = parent.compile().unwrap();
    assert!(model.site_id("marker_copy").is_some());
    let mut data = model.make_data();
    for suffix in ["_a", "_b"] {
        for (kind, name) in [
            (crate::ObjectType::Joint, "axis"),
            (crate::ObjectType::Body, "link"),
            (crate::ObjectType::Actuator, "drive"),
            (crate::ObjectType::Sensor, "reading"),
            (crate::ObjectType::Keyframe, "home"),
        ] {
            let name = format!("arm/{name}{suffix}");
            assert!(model.name2id(kind, &name).is_some(), "{name}");
        }
        data.reset_keyframe(model.keyframe_id(&format!("arm/home{suffix}")).unwrap())
            .unwrap();
        data.try_forward().unwrap();
        let sensor = model.sensor_id(&format!("arm/reading{suffix}")).unwrap();
        assert_eq!(crate::Data::sensor(&data, sensor).unwrap(), &[0.4]);
    }
}
