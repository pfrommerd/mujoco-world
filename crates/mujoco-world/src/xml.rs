use crate::repository::Sources;
use bytes::Bytes;
use quick_xml::{
    Reader, Writer,
    events::{BytesEnd, BytesStart, Event},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) struct Node {
    pub tag: String,
    pub attributes: BTreeMap<String, String>,
    pub children: Vec<Node>,
    #[serde(rename = "file")]
    pub base: String,
    pub line: usize,
}

impl Node {
    fn error(&self, reason: impl std::fmt::Display) -> String {
        format!("{}:{}: {reason}", self.base, self.line)
    }
}

pub(crate) fn read(location: &str, sources: &Sources) -> Result<Node, String> {
    let bytes = sources.read(location)?;
    let text = std::str::from_utf8(&bytes).map_err(|e| format!("{location}: {e}"))?;
    let mut reader = Reader::from_str(text);
    let mut nodes: Vec<Node> = Vec::new();
    let mut root = None;
    let mut line = 1;
    let mut previous = 0;
    loop {
        let position = reader.buffer_position() as usize;
        line += text.as_bytes()[previous..position]
            .iter()
            .filter(|&&c| c == b'\n')
            .count();
        previous = position;
        let event = reader
            .read_event()
            .map_err(|e| format!("{location}:{line}: {e}"))?;
        let node = match event {
            Event::Start(ref element) | Event::Empty(ref element) => {
                let attributes = element
                    .attributes()
                    .map(|attribute| {
                        let attribute = attribute.map_err(|e| e.to_string())?;
                        let key = std::str::from_utf8(attribute.key.as_ref())
                            .map_err(|e| e.to_string())?;
                        let value = attribute
                            .decode_and_unescape_value(reader.decoder())
                            .map_err(|e| e.to_string())?;
                        Ok::<_, String>((key.into(), value.into_owned()))
                    })
                    .collect::<Result<_, _>>()
                    .map_err(|e| format!("{location}:{line}: {e}"))?;
                let node = Node {
                    tag: String::from_utf8_lossy(element.name().as_ref()).into_owned(),
                    attributes,
                    children: Vec::new(),
                    base: location.into(),
                    line,
                };
                if matches!(event, Event::Start(_)) {
                    if nodes.len() >= 256 {
                        return Err(node.error("XML nesting exceeds 256 elements"));
                    }
                    nodes.push(node);
                    continue;
                }
                node
            }
            Event::End(_) => nodes
                .pop()
                .ok_or_else(|| format!("{location}:{line}: Unexpected closing tag"))?,
            Event::Eof => break,
            Event::DocType(_) => return Err(format!("{location}:{line}: DTDs are unsupported")),
            _ => continue,
        };
        if let Some(parent) = nodes.last_mut() {
            parent.children.push(node);
        } else if root.replace(node).is_some() {
            return Err(format!("{location}:{line}: Multiple XML roots"));
        }
    }
    if !nodes.is_empty() {
        return Err(format!("{location}:{line}: Unclosed XML element"));
    }
    root.ok_or_else(|| format!("{location}: Empty XML document"))
}

pub(crate) fn expand_import(root: &mut Node, sources: &Sources) -> Result<(), String> {
    let mut stack = vec![root.base.clone()];
    expand(root, sources, &mut stack, &mut BTreeSet::new())
}

fn expand(
    node: &mut Node,
    sources: &Sources,
    stack: &mut Vec<String>,
    seen: &mut BTreeSet<String>,
) -> Result<(), String> {
    let mut children = Vec::new();
    for mut child in std::mem::take(&mut node.children) {
        if child.tag != "include" {
            expand(&mut child, sources, stack, seen)?;
            children.push(child);
            continue;
        }
        let Some(file) = child.attributes.get("file") else {
            return Err(child.error("include requires a file attribute"));
        };
        if child.attributes.len() != 1 || !child.children.is_empty() {
            return Err(child.error("include accepts only the file attribute"));
        }
        let location = sources
            .resolve(&child.base, file)
            .map_err(|e| child.error(e))?;
        if stack.contains(&location) {
            return Err(child.error(format!("MJCF include cycle at {location}")));
        }
        if stack.len() >= 64 || seen.len() >= 512 {
            return Err(child.error("MJCF include limit exceeded"));
        }
        if !seen.insert(location.clone()) {
            return Err(child.error(format!("MJCF file included twice: {location}")));
        }
        if stack[0].is_empty() {
            stack[0] = child.base.clone();
        }
        let mut included = read(&location, sources).map_err(|e| child.error(e))?;
        stack.push(location);
        expand(&mut included, sources, stack, seen)?;
        stack.pop();
        children.extend(included.children);
    }
    node.children = children;
    Ok(())
}

const FACE_FILES: [&str; 6] = [
    "fileright",
    "fileleft",
    "fileup",
    "filedown",
    "filefront",
    "fileback",
];

pub(crate) fn bundle(
    root: &mut Node,
    entry: &str,
    sources: &Sources,
) -> Result<BTreeMap<String, Bytes>, String> {
    let mut bundler = Bundler {
        sources,
        assets: BTreeMap::new(),
        locations: BTreeMap::new(),
        documents: vec![entry.into()],
    };
    bundler.document(root, entry)?;
    Ok(bundler.assets)
}

struct Bundler<'a> {
    sources: &'a Sources,
    assets: BTreeMap<String, Bytes>,
    locations: BTreeMap<(bool, String), String>,
    documents: Vec<String>,
}

impl Bundler<'_> {
    fn document(&mut self, root: &mut Node, entry: &str) -> Result<(), String> {
        if root.tag != "mujoco" {
            return Err(root.error("World must have a <mujoco> root"));
        }
        expand_import(root, self.sources)?;
        let mut compiler = BTreeMap::new();
        for section in root
            .children
            .iter_mut()
            .filter(|child| child.tag == "compiler")
        {
            for key in ["assetdir", "meshdir", "texturedir", "strippath"] {
                if let Some(value) = section.attributes.remove(key) {
                    compiler.insert(key, value);
                }
            }
        }
        self.files(root, "", &compiler, entry)
    }

    fn files(
        &mut self,
        node: &mut Node,
        parent: &str,
        compiler: &BTreeMap<&str, String>,
        entry: &str,
    ) -> Result<(), String> {
        let mut fields = Vec::new();
        if parent == "asset"
            && matches!(
                node.tag.as_str(),
                "mesh" | "skin" | "hfield" | "texture" | "model"
            )
            || node.tag == "flexcomp"
        {
            fields.push("file");
        }
        if parent == "asset" && node.tag == "texture" {
            fields.extend(FACE_FILES);
        }
        for field in fields {
            let Some(file) = node.attributes.get(field) else {
                continue;
            };
            if file.is_empty() {
                continue;
            }
            let base = if node.base.is_empty() {
                entry
            } else {
                &node.base
            };
            let strip_path = compiler
                .get("strippath")
                .is_some_and(|value| value == "true");
            let directory_key = match node.tag.as_str() {
                "texture" => Some("texturedir"),
                "mesh" | "hfield" | "skin" | "flexcomp" => Some("meshdir"),
                _ => None,
            };
            let directory = directory_key
                .and_then(|key| compiler.get(key).or_else(|| compiler.get("assetdir")));
            let reference = file_reference(file, strip_path, directory.map(String::as_str));
            let location = self
                .sources
                .resolve(base, &reference)
                .map_err(|e| node.error(e))?;
            let name = Path::new(&location)
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| node.error(format!("Missing filename in {location}")))?;
            if name.contains(['\\', ':']) {
                return Err(node.error(format!("Unsupported portable filename {name:?}")));
            }
            let is_model = node.tag == "model";
            let cache_key = (is_model, location.clone());
            let key = if let Some(key) = self.locations.get(&cache_key) {
                key.clone()
            } else {
                let data = if is_model {
                    if self.documents.contains(&location) || self.documents.len() >= 64 {
                        return Err(node.error(format!(
                            "MJCF attachment cycle or nesting limit at {location}"
                        )));
                    }
                    self.documents.push(location.clone());
                    let mut document = read(&location, self.sources).map_err(|e| node.error(e))?;
                    self.document(&mut document, &location)?;
                    self.documents.pop();
                    serialize(&document)?.into_bytes().into()
                } else {
                    self.sources.read(&location).map_err(|e| node.error(e))?
                };
                let digest = Sha256::digest(&data);
                let key = format!("assets/{digest:x}/{name}");
                self.assets.entry(key.clone()).or_insert(data);
                self.locations.insert(cache_key, key.clone());
                key
            };
            // Attachments are located under assets/<digest>/. Their own relative paths
            // start there, while the main document starts at the bundle root.
            let path = if self.documents.len() > 1 {
                format!("../../{key}")
            } else {
                key
            };
            node.attributes.insert(field.into(), path);
        }
        for child in &mut node.children {
            self.files(child, &node.tag, compiler, entry)?;
        }
        Ok(())
    }
}

fn file_reference(file: &str, strip_path: bool, directory: Option<&str>) -> String {
    if file.starts_with('@') || file.contains("://") {
        return file.into();
    }
    let file = if strip_path {
        file.rsplit(['/', '\\']).next().unwrap_or(file)
    } else {
        file
    };
    if let Some(dir) = directory.filter(|dir| !dir.is_empty())
        && !Path::new(file).is_absolute()
    {
        format!("{}/{file}", dir.trim_end_matches('/'))
    } else {
        file.into()
    }
}

pub(crate) fn serialize(root: &Node) -> Result<String, String> {
    fn write(node: &Node, writer: &mut Writer<Vec<u8>>, depth: usize) -> Result<(), String> {
        if depth >= 256 {
            return Err(node.error("World nesting exceeds 256 elements"));
        }
        if !valid_name(&node.tag) {
            return Err(node.error(format!("Invalid XML tag {:?}", node.tag)));
        }
        let mut tag = BytesStart::new(node.tag.as_str());
        for (key, value) in &node.attributes {
            if !valid_name(key)
                || value
                    .chars()
                    .any(|c| c.is_control() && !matches!(c, '\t' | '\n' | '\r'))
            {
                return Err(node.error(format!("Invalid XML attribute {key:?}")));
            }
            tag.push_attribute((key.as_str(), value.as_str()));
        }
        if node.children.is_empty() {
            writer
                .write_event(Event::Empty(tag))
                .map_err(|e| node.error(e))
        } else {
            writer
                .write_event(Event::Start(tag))
                .map_err(|e| node.error(e))?;
            for child in &node.children {
                write(child, writer, depth + 1)?;
            }
            writer
                .write_event(Event::End(BytesEnd::new(node.tag.as_str())))
                .map_err(|e| node.error(e))
        }
    }

    fn valid_name(name: &str) -> bool {
        let mut chars = name.chars();
        chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || c == ':')
            && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '-' | '.'))
    }

    let mut writer = Writer::new_with_indent(Vec::new(), b' ', 2);
    write(root, &mut writer, 0)?;
    let mut xml = String::from_utf8(writer.into_inner()).map_err(|e| e.to_string())?;
    xml.push('\n');
    Ok(xml)
}
