use super::{
    Attachment, BackendSpec, EngineModel, attachment::attachment_attributes, element_name,
};
use quick_xml::{
    Reader, Writer,
    events::{BytesStart, Event},
};
use std::collections::{BTreeMap, BTreeSet};

/// A named site in an editable MJCF body tree.
pub struct MjsSite<'a, B: EngineModel> {
    spec: &'a mut BackendSpec<B>,
    name: String,
}

impl<B: EngineModel> BackendSpec<B> {
    pub fn site_mut(&mut self, name: &str) -> MjsSite<'_, B> {
        MjsSite {
            spec: self,
            name: name.to_owned(),
        }
    }
}

#[derive(Default)]
struct SitePose {
    position: Option<String>,
    orientation: Option<(&'static str, String)>,
}

impl<B: EngineModel> MjsSite<'_, B> {
    pub fn set_pose(&mut self, pos: [f64; 3], quat: [f64; 4]) -> Result<(), String> {
        self.spec.set_site_pose(&self.name, pos, quat)
    }

    /// Mount a copy at the site's current authored pose in its enclosing frame.
    pub fn attach(
        &mut self,
        model: Option<&str>,
        source: Attachment<'_>,
        prefix: &str,
    ) -> Result<(), String> {
        self.attach_with_suffix(model, source, prefix, "")
    }

    pub fn attach_with_suffix(
        &mut self,
        model: Option<&str>,
        source: Attachment<'_>,
        prefix: &str,
        suffix: &str,
    ) -> Result<(), String> {
        let attributes = attachment_attributes(model, source, prefix, suffix)?;
        let mut defaults = BTreeMap::new();
        let mut bases = BTreeMap::new();
        let mut target = None;
        self.spec
            .visit_elements(|key, xml, parents, inherited, t, span| {
                let decoder = Reader::from_str(xml).decoder();
                let attr = |name: &str| -> Result<Option<String>, String> {
                    let Some(value) = t.try_get_attribute(name).map_err(|e| e.to_string())? else {
                        return Ok(None);
                    };
                    Ok(Some(
                        value
                            .decode_and_unescape_value(decoder)
                            .map_err(|e| e.to_string())?
                            .into_owned(),
                    ))
                };
                if t.name().as_ref() == b"default"
                    && let Some(class) = attr("class")?
                    && class != "main"
                {
                    bases.insert(class, inherited.to_owned());
                }
                if t.name().as_ref() != b"site" {
                    return Ok(());
                }
                let is_default = parents.last().is_some_and(|p| p == "default");
                if !is_default
                    && (!parents.iter().any(|p| p == "worldbody")
                        || element_name(t, decoder)?.as_ref() != Some(&self.name))
                {
                    return Ok(());
                }
                let mut pose = SitePose {
                    position: attr("pos")?,
                    orientation: None,
                };
                for field in ["quat", "axisangle", "euler", "xyaxes", "zaxis"] {
                    if let Some(value) = attr(field)?
                        && pose.orientation.replace((field, value)).is_some()
                    {
                        return Err("Multiple site orientations".into());
                    }
                }
                if is_default {
                    defaults.insert(inherited.to_owned(), pose);
                } else {
                    if target.is_some() {
                        return Err(format!("Ambiguous site {:?}", self.name));
                    }
                    let mut end = span.end;
                    if !xml[span.clone()].ends_with("/>") {
                        let mut reader = Reader::from_str(&xml[span.start..]);
                        reader.read_event().map_err(|e| e.to_string())?;
                        reader.read_to_end(t.name()).map_err(|e| e.to_string())?;
                        end = span.start + reader.buffer_position() as usize;
                    }
                    target = Some((
                        key.clone(),
                        xml.to_owned(),
                        end,
                        attr("class")?.unwrap_or_else(|| inherited.to_owned()),
                        pose,
                    ));
                }
                Ok(())
            })?;
        let (key, mut xml, end, mut class, mut pose) =
            target.ok_or_else(|| format!("Missing site {:?}", self.name))?;
        let mut seen = BTreeSet::new();
        loop {
            if !seen.insert(class.clone()) {
                return Err("Cyclic default class".into());
            }
            if let Some(base) = defaults.get(&class) {
                pose.position = pose.position.or_else(|| base.position.clone());
                pose.orientation = pose.orientation.or_else(|| base.orientation.clone());
            }
            if class == "main" {
                break;
            }
            class = bases
                .remove(&class)
                .ok_or_else(|| format!("Unknown site class {class:?}"))?;
        }
        let mut frame = BytesStart::new("frame");
        if let Some(pos) = pose.position.as_deref() {
            frame.push_attribute(("pos", pos));
        }
        if let Some((field, value)) = pose.orientation {
            frame.push_attribute((field, value.as_str()));
        }
        let mut writer = Writer::new(Vec::new());
        let attach = BytesStart::new("attach").with_attributes(attributes);
        for event in [
            Event::Start(frame.borrow()),
            Event::Empty(attach),
            Event::End(frame.to_end()),
        ] {
            writer.write_event(event).map_err(|e| e.to_string())?;
        }
        xml.insert_str(
            end,
            std::str::from_utf8(writer.get_ref()).map_err(|e| e.to_string())?,
        );
        self.spec.commit_document(key, xml);
        Ok(())
    }
}

#[test]
fn site_mount_preserves_inherited_pose() {
    use super::{MjSpec, MjVfs};
    let mut vfs = MjVfs::new();
    vfs.add_from_buffer("model.xml",br#"<mujoco>
      <default><default class="base"><site euler="0 0 90"/><default class="dock"><site pos="0 2 0"/></default></default></default>
      <worldbody><body name="base" childclass="dock" pos="3 0 0"><frame pos="0 0 4"><include file="mount.xml"/></frame></body></worldbody>
    </mujoco>"#).unwrap();
    vfs.add_from_buffer(
        "mount.xml",
        br#"<fragment><site name="mount"></site></fragment>"#,
    )
    .unwrap();
    let mut parent = MjSpec::from_xml_vfs("model.xml", &vfs).unwrap();
    let child=MjSpec::from_xml_string(r#"<mujoco><worldbody><body name="link" pos="1 0 0"><geom name="ball" size=".1"/></body></worldbody></mujoco>"#).unwrap();
    parent.add_model("tool", &child).unwrap();
    parent
        .site_mut("mount")
        .attach(Some("tool"), Attachment::Body("link"), "a/")
        .unwrap();
    parent
        .site_mut("mount")
        .set_pose([0.; 3], [1., 0., 0., 0.])
        .unwrap();
    let model = parent.compile().unwrap();
    let mut data = model.make_data();
    data.try_forward().unwrap();
    let pos = data.geom_poses()[model.geom_id("a/ball").unwrap()]
        .translation
        .vector;
    assert!(
        (pos - nalgebra::Vector3::new(3., 3., 4.)).norm() < 1e-9,
        "{pos:?}"
    );
}
