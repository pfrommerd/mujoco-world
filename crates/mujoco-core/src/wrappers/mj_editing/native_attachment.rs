use super::{Assets, BackendSpec, Source};
use crate::ObjectType;
use std::{collections::BTreeMap, ffi::CString};

pub(crate) struct Pending {
    pub frame: CString,
    pub model: Option<CString>,
    pub source: Option<(ObjectType, CString)>,
    pub prefix: CString,
    pub suffix: CString,
}
pub(crate) struct Plan {
    pub xml: String,
    pub assets: Assets,
    pub requests: Vec<Pending>,
}

// Native XML supports only a prefix. Keep the enclosing transform by
// inserting an empty frame and attach to it through mjs_attach after parse.
pub(crate) fn lower_attachments(
    entry: &str,
    bytes: &[u8],
    assets: &Assets,
) -> Result<Option<Plan>, String> {
    let extension = |data: &[u8]| {
        data.windows(6).any(|v| v == b"suffix") && data.windows(7).any(|v| v == b"<attach")
    };
    if !extension(bytes)
        && !assets
            .iter()
            .any(|(k, v)| k.ends_with(".xml") && extension(v))
    {
        return Ok(None);
    }
    let source = if std::path::Path::new(entry).is_absolute() {
        Source::Disk(entry.into(), assets.clone())
    } else {
        Source::Bundle {
            entry: entry.into(),
            assets: assets.clone(),
        }
    };
    let mut spec = BackendSpec::<crate::backends::native::Model>::parse(
        std::str::from_utf8(bytes)
            .map_err(|e| e.to_string())?
            .into(),
        source,
    )?;
    let mut requests = Vec::new();
    let mut patches = BTreeMap::new();
    spec.visit_elements(|key, xml, _, _, t, span| {
        if t.name().as_ref() != b"attach" {
            return Ok(());
        }
        let attr = |name: &str| -> Result<Option<CString>, String> {
            let Some(a) = t.try_get_attribute(name).map_err(|e| e.to_string())? else {
                return Ok(None);
            };
            let value = a
                .decode_and_unescape_value(quick_xml::Reader::from_str(xml).decoder())
                .map_err(|e| e.to_string())?;
            CString::new(value.as_bytes())
                .map(Some)
                .map_err(|e| e.to_string())
        };
        let Some(suffix) = attr("suffix")? else {
            return Ok(());
        };
        let model = attr("model")?;
        let source = match (attr("body")?, attr("frame")?) {
            (Some(name), None) => Some((ObjectType::Body, name)),
            (None, Some(name)) => Some((ObjectType::Frame, name)),
            (None, None) if model.is_some() => None,
            _ => return Err("Invalid attachment source".into()),
        };
        if !xml[span.clone()].ends_with("/>") {
            return Err("Suffixed attachments require an empty tag".into());
        }
        let frame = format!("__mj_attachment_{}", requests.len());
        let replacement = format!("<frame name=\"{frame}\"/>");
        requests.push(Pending {
            frame: CString::new(frame).unwrap(),
            model,
            source,
            prefix: attr("prefix")?.ok_or("Missing attachment prefix")?,
            suffix,
        });
        patches
            .entry(key.clone())
            .or_insert_with(|| (xml.to_owned(), Vec::new()))
            .1
            .push((span, replacement));
        Ok(())
    })?;
    if requests.is_empty() {
        return Ok(None);
    }
    for (key, (mut xml, edits)) in patches {
        for (span, text) in edits.into_iter().rev() {
            xml.replace_range(span, &text);
        }
        spec.commit_document(key, xml);
    }
    let assets = match spec.source {
        Source::Disk(_, assets) | Source::Bundle { assets, .. } => assets,
    };
    Ok(Some(Plan {
        xml: spec.xml,
        assets,
        requests,
    }))
}
