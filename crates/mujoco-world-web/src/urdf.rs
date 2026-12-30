//! Give local meshes portable names, retaining distinct paths for identical contents.
use crate::cli::Result;
use mujoco_core::Assets;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Component, Path},
};
use xmltree::{Element, XMLNode};

fn child<'a>(parent: &'a mut Element, name: &str) -> &'a mut Element {
    if parent.get_child(name).is_none() {
        parent.children.push(XMLNode::Element(Element::new(name)))
    }
    parent.get_mut_child(name).unwrap()
}

pub fn bundle(path: &Path, root: Option<&Path>) -> Result<(Vec<u8>, Assets)> {
    let mut robot = Element::parse(fs::File::open(path)?)?;
    if !robot.name.eq_ignore_ascii_case("robot") {
        return Err("Expected a <robot> document".into());
    }
    let attrs = &mut child(child(&mut robot, "mujoco"), "compiler").attributes;
    let meshdir = attrs.remove("meshdir");
    let dir = meshdir
        .or(attrs.remove("assetdir"))
        .unwrap_or_default()
        .replace('\\', "/");
    let strip = attrs
        .insert("strippath".into(), "false".into())
        .is_none_or(|v| v == "true");
    let discard = attrs.get("discardvisual").is_none_or(|v| v == "true");
    let mut assets = Assets::new();
    for link in robot
        .children
        .iter_mut()
        .filter_map(XMLNode::as_mut_element)
        .filter(|l| l.name == "link")
    {
        for geom in link.children.iter_mut().filter_map(XMLNode::as_mut_element) {
            if geom.name != "collision" && (discard || geom.name != "visual") {
                continue;
            }
            let Some(mesh) = geom
                .get_mut_child("geometry")
                .and_then(|g| g.get_mut_child("mesh"))
            else {
                continue;
            };
            let name = mesh
                .attributes
                .get_mut("filename")
                .filter(|s| !s.is_empty())
                .ok_or("URDF mesh needs a filename")?;
            let normalized = name.replace('\\', "/");
            let filename = if strip {
                normalized.rsplit('/').next().unwrap()
            } else {
                &normalized
            };
            let path = path.parent().unwrap().join(&dir).join(filename);
            let archive = path.ancestors().skip(1).find(|p| {
                matches!(p.extension().and_then(|s| s.to_str()), Some("mjz" | "zip")) && p.is_file()
            });
            let source = archive.unwrap_or(&path);
            let resolved = source.canonicalize()?;
            if root.is_some_and(|r| !resolved.starts_with(r)) {
                return Err(format!("URDF mesh {name} is outside the project root").into());
            }
            if !resolved.is_file() {
                return Err("URDF mesh must be a regular file".into());
            }
            let identity = if archive.is_some() {
                source.to_str().ok_or("Invalid archive path")?
            } else if strip {
                filename
            } else {
                name.as_str()
            };
            let hash = Sha256::digest(identity.as_bytes());
            let basename = source
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or("Invalid mesh filename")?;
            let portable = format!("assets/{hash:x}/{basename}");
            if !assets.contains_key(&portable) {
                assets.insert(portable.clone(), fs::read(resolved)?);
            }
            *name = if archive.is_some() {
                let member = path.strip_prefix(source)?;
                if member
                    .components()
                    .any(|c| !matches!(c, Component::Normal(_)))
                {
                    return Err("Invalid archive member".into());
                }
                format!("{portable}/{}", member.to_string_lossy().replace('\\', "/"))
            } else {
                portable
            };
        }
    }
    let mut xml = Vec::new();
    robot.write(&mut xml)?;
    Ok((xml, assets))
}
