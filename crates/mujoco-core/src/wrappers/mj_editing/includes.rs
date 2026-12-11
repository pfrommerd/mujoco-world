use super::{BackendSpec, EngineModel, Source, element_name};
use quick_xml::{Reader, events::Event};
use std::collections::BTreeSet;

fn directory(path: &str) -> &str {
    path.rfind('/').map_or("", |i| &path[..=i])
}

impl Source {
    fn include(
        &self,
        root: &str,
        parent: &str,
        file: &str,
    ) -> Result<(String, String, String), String> {
        if file.is_empty() || file.contains('\0') {
            return Err("Invalid MJCF include path".into());
        }
        let mut primary = None;
        for base in [root, parent] {
            let path = if matches!(self, Self::Disk(..)) && std::path::Path::new(file).is_absolute()
            {
                file.to_owned()
            } else if let Ok(path) = crate::bundle_path::join(directory(base), file) {
                path
            } else {
                continue;
            };
            primary.get_or_insert_with(|| path.clone());
            let bytes = match self {
                Self::Bundle { assets, .. } => assets.get(&path),
                Self::Disk(_, assets) => assets.get(&path),
            };
            let xml = if let Some(bytes) = bytes {
                std::str::from_utf8(bytes)
                    .map_err(|e| e.to_string())?
                    .to_owned()
            } else if matches!(self, Self::Disk(..)) && std::path::Path::new(&path).is_file() {
                std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?
            } else {
                continue;
            };
            return Ok((path.clone(), path, xml));
        }
        if let Self::Bundle { assets, .. } = self
            && let Some(path) = primary
        {
            let basename = file.rsplit(['/', '\\']).next().unwrap();
            if let Some((key, bytes)) = assets
                .iter()
                .find(|(k, _)| k.rsplit('/').next().unwrap().eq_ignore_ascii_case(basename))
            {
                return Ok((
                    path,
                    key.clone(),
                    std::str::from_utf8(bytes)
                        .map_err(|e| e.to_string())?
                        .to_owned(),
                ));
            }
        }
        Err(format!("Missing MJCF include {file:?} in {parent}"))
    }
}

impl<B: EngineModel> BackendSpec<B> {
    /// Locate a single element before committing edits. Included XML keeps
    /// its original resource path so relative asset references still resolve.
    pub(super) fn edit_document(
        &mut self,
        tag: &str,
        name: Option<&str>,
        world_only: bool,
        edit: impl FnOnce(&mut String, u64) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut selected = None;
        self.visit_elements(|key, xml, parents, _, t, span| {
            if (!world_only || parents.iter().any(|p| p == "worldbody"))
                && t.name().as_ref() == tag.as_bytes()
                && element_name(t, Reader::from_str(xml).decoder())?.as_deref() == name
            {
                if selected.is_some() {
                    return Err(format!("MJCF element <{tag}> {name:?} is ambiguous"));
                }
                selected = Some((key.clone(), xml.to_owned(), span.end as u64));
            }
            Ok(())
        })?;
        let (key, mut xml, pos) =
            selected.ok_or_else(|| format!("MJCF element <{tag}> {name:?} was not found"))?;
        edit(&mut xml, pos)?;
        self.commit_document(key, xml);
        Ok(())
    }

    pub(super) fn commit_document(&mut self, key: Option<String>, xml: String) {
        if let Some(key) = key {
            let assets = match &mut self.source {
                Source::Disk(_, assets) | Source::Bundle { assets, .. } => assets,
            };
            self.edited_includes.insert(key.clone());
            assets.insert(key, xml.into_bytes());
        } else {
            self.xml = xml;
        }
    }

    pub(super) fn visit_elements(
        &self,
        visit: impl FnMut(
            &Option<String>,
            &str,
            &[String],
            &str,
            &quick_xml::events::BytesStart<'_>,
            std::ops::Range<usize>,
        ) -> Result<(), String>,
    ) -> Result<(), String> {
        let root = match &self.source {
            Source::Disk(path, _) => path
                .to_str()
                .ok_or("Expected UTF-8 filename")?
                .replace('\\', "/"),
            Source::Bundle { entry, .. } => entry.clone(),
        };
        self.visit_document(root, self.xml.clone(), visit)
    }

    pub(super) fn visit_document(
        &self,
        root: String,
        xml: String,
        mut visit: impl FnMut(
            &Option<String>,
            &str,
            &[String],
            &str,
            &quick_xml::events::BytesStart<'_>,
            std::ops::Range<usize>,
        ) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut pending = vec![(
            root.clone(),
            None,
            xml,
            Vec::<String>::new(),
            Vec::<String>::new(),
            0usize,
        )];
        let mut seen = BTreeSet::from([root.clone()]);
        while let Some((path, key, xml, mut parents, mut classes, level)) = pending.pop() {
            let mut reader = Reader::from_str(&xml);
            let mut depth = 0usize;
            let mut start = 0;
            loop {
                let event = reader.read_event().map_err(|e| format!("{path}: {e}"))?;
                match &event {
                    Event::Start(t) | Event::Empty(t) => {
                        // The outer tag of an included file is discarded.
                        if key.is_none() || depth > 0 {
                            visit(
                                &key,
                                &xml,
                                &parents,
                                classes.last().map_or("main", String::as_str),
                                t,
                                start..reader.buffer_position() as usize,
                            )?;
                            if t.name().as_ref() == b"include" {
                                if level >= 128 {
                                    return Err("MJCF include depth exceeds 128".into());
                                }
                                let file = t
                                    .try_get_attribute("file")
                                    .map_err(|e| e.to_string())?
                                    .ok_or("Missing include file")?;
                                let file = file
                                    .decode_and_unescape_value(reader.decoder())
                                    .map_err(|e| e.to_string())?;
                                let (child, resource, text) =
                                    self.source.include(&root, &path, &file)?;
                                if !seen.insert(child.clone()) {
                                    return Err(format!("MJCF file {child:?} is already included"));
                                }
                                pending.push((
                                    child,
                                    Some(resource),
                                    text,
                                    parents.clone(),
                                    classes.clone(),
                                    level + 1,
                                ));
                            }
                            if matches!(event, Event::Start(_)) {
                                // The nearest body/frame childclass (or enclosing
                                // default class) remains in scope across includes.
                                let attr = match t.name().as_ref() {
                                    b"default" => Some("class"),
                                    b"body" | b"frame" | b"worldbody" => Some("childclass"),
                                    _ => None,
                                };
                                let inherited = classes.last().map_or("main", String::as_str);
                                let class = if let Some(attr) = attr
                                    && let Some(value) =
                                        t.try_get_attribute(attr).map_err(|e| e.to_string())?
                                {
                                    value
                                        .decode_and_unescape_value(reader.decoder())
                                        .map_err(|e| e.to_string())?
                                        .into_owned()
                                } else {
                                    inherited.to_owned()
                                };
                                classes.push(class);
                                parents.push(
                                    std::str::from_utf8(t.name().as_ref())
                                        .map_err(|e| e.to_string())?
                                        .to_owned(),
                                );
                            }
                        }
                        if matches!(event, Event::Start(_)) {
                            depth += 1;
                        }
                    }
                    Event::End(_) => {
                        depth = depth.checked_sub(1).ok_or("Unexpected closing tag")?;
                        if key.is_none() || depth > 0 {
                            parents.pop();
                            classes.pop();
                        }
                    }
                    Event::Eof => break,
                    _ => {}
                }
                start = reader.buffer_position() as usize;
            }
        }
        Ok(())
    }
}

#[test]
fn edit_nested_includes() {
    use super::{MjSpec, MjVfs};
    let files = [
        (
            "entry.xml",
            r#"<mujoco><worldbody><include file="parts/arm.xml"/></worldbody></mujoco>"#,
        ),
        (
            "parts/arm.xml",
            r#"<mujocoinclude><body name="arm"><include file="links.xml"/></body></mujocoinclude>"#,
        ),
        (
            "parts/links.xml",
            r#"<mujocoinclude><geom name="ball" size=".1"/><site name="old"/></mujocoinclude>"#,
        ),
    ];
    let dir = std::env::temp_dir().join(format!(
        "mj-edit-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&dir).unwrap();
    std::fs::create_dir(dir.join("parts")).unwrap();
    let mut vfs = MjVfs::new();
    for (name, xml) in files {
        std::fs::write(dir.join(name), xml).unwrap();
        vfs.add_from_buffer(format!("scene/{name}"), xml.as_bytes())
            .unwrap();
    }
    for mut spec in [
        MjSpec::from_xml_vfs("scene/entry.xml", &vfs).unwrap(),
        MjSpec::from_xml(dir.join("entry.xml")).unwrap(),
    ] {
        let original = spec.clone();
        spec.body_mut("arm")
            .set_pose([1., 0., 0.], [1., 0., 0., 0.])
            .unwrap();
        spec.set_geom_size("ball", &[0.4]).unwrap();
        spec.set_geom_pose("ball", [0., 1., 0.], [1., 0., 0., 0.])
            .unwrap();
        spec.delete_element("site", "old").unwrap();
        spec.body_mut("arm").add_site("new", [0.; 3]).unwrap();
        assert_eq!(spec.edited_includes().count(), 2);
        assert_eq!(original.edited_includes().count(), 0);
        let m = spec.compile().unwrap();
        let mut d = m.make_data();
        d.try_forward().unwrap();
        let hit = d.ray_geom(0, [1., 1., 1.], [0., 0., -1.]).unwrap().unwrap();
        assert!((hit.distance - 0.6).abs() < 1e-8);
        assert!(m.site_id("new").is_some() && m.site_id("old").is_none());
        assert!(original.compile().unwrap().site_id("old").is_some());
        assert_eq!(spec.to_xml_string().unwrap(), files[0].1);
    }
    for (name, xml) in files {
        assert_eq!(std::fs::read_to_string(dir.join(name)).unwrap(), xml);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn include_selection_rejects_cycles_and_duplicate_targets() {
    use super::{MjSpec, MjVfs};
    for child in [r#"<body name="arm"/>"#, r#"<include file="entry.xml"/>"#] {
        let mut vfs = MjVfs::new();
        let root = r#"<mujoco><worldbody><body name="arm"/><include file="child.xml"/></worldbody></mujoco>"#;
        vfs.add_from_buffer("entry.xml", root.as_bytes()).unwrap();
        vfs.add_from_buffer(
            "child.xml",
            format!("<fragment>{child}</fragment>").as_bytes(),
        )
        .unwrap();
        let mut spec = MjSpec::from_xml_vfs("entry.xml", &vfs).unwrap();
        assert!(spec.body_mut("arm").add_site("extra", [0.; 3]).is_err());
        assert_eq!(spec.to_xml_string().unwrap(), root);
    }
}
