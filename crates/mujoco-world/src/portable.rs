use std::{
    collections::BTreeMap,
    io::{Cursor, Write},
};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::xml::Node;

const TASK_TEXT: &str = "mujoco_world.task";
const PLUGIN_TEXT: &str = "mujoco_world.plugins";

#[derive(Deserialize, Serialize)]
struct Metadata {
    version: u32,
    task: Option<Value>,
    parameters: Map<String, Value>,
    exports: BTreeMap<String, String>,
}

#[derive(Serialize)]
struct Plugin<'a> {
    kind: &'a str,
    config: BTreeMap<&'a str, &'a str>,
}

pub(crate) fn embed_metadata(
    root: &mut Node,
    module: bool,
    parameters: &mut Map<String, Value>,
    exports: &mut BTreeMap<String, String>,
    task: &mut Option<Value>,
) -> Result<(), String> {
    let existing = |name| {
        root.children
            .iter()
            .filter(|node| node.tag == "custom")
            .flat_map(|node| &node.children)
            .filter(|node| {
                node.tag == "text"
                    && node
                        .attributes
                        .get("name")
                        .is_some_and(|value| value == name)
            })
            .map(|node| node.attributes.get("data"))
            .collect::<Vec<_>>()
    };
    let task_fields = existing(TASK_TEXT);
    let plugin_fields = existing(PLUGIN_TEXT);
    if task_fields.len() > 1
        || plugin_fields.len() > 1
        || module && (!task_fields.is_empty() || !plugin_fields.is_empty())
    {
        return Err(
            "The mujoco_world.task and mujoco_world.plugins custom text names are reserved".into(),
        );
    }
    let mut additions = Vec::new();
    if let Some(data) = task_fields.first() {
        let data = data.ok_or("Missing data on mujoco_world.task custom text")?;
        let metadata: Metadata = serde_json::from_str(data)
            .map_err(|error| format!("Invalid mujoco_world.task metadata: {error}"))?;
        if metadata.version != 1 {
            return Err(format!(
                "Unsupported mujoco_world.task version {}",
                metadata.version
            ));
        }
        *parameters = metadata.parameters;
        *exports = metadata.exports;
        *task = metadata.task;
    } else {
        let metadata = Metadata {
            version: 1,
            task: task.clone(),
            parameters: parameters.clone(),
            exports: exports.clone(),
        };
        additions.push((
            TASK_TEXT,
            serde_json::to_string(&metadata).map_err(|e| e.to_string())?,
        ));
    }
    if plugin_fields.is_empty() {
        let mut plugins = BTreeMap::new();
        for plugin in root
            .children
            .iter()
            .filter(|node| node.tag == "extension")
            .flat_map(|node| &node.children)
        {
            let Some(kind) = plugin.attributes.get("plugin") else {
                continue;
            };
            for instance in &plugin.children {
                let Some(name) = instance.attributes.get("name") else {
                    continue;
                };
                let config = instance
                    .children
                    .iter()
                    .filter_map(|node| {
                        Some((
                            node.attributes.get("key")?.as_str(),
                            node.attributes.get("value")?.as_str(),
                        ))
                    })
                    .collect();
                plugins.insert(name.as_str(), Plugin { kind, config });
            }
        }
        if !plugins.is_empty() {
            additions.push((
                PLUGIN_TEXT,
                serde_json::to_string(&plugins).map_err(|e| e.to_string())?,
            ));
        }
    }
    if !additions.is_empty() {
        let base = root.base.clone();
        let section = match root.children.iter().position(|node| node.tag == "custom") {
            Some(index) => &mut root.children[index],
            None => {
                root.children.push(Node {
                    tag: "custom".into(),
                    attributes: BTreeMap::new(),
                    children: Vec::new(),
                    base: base.clone(),
                    line: root.line,
                });
                root.children.last_mut().unwrap()
            }
        };
        section
            .children
            .extend(additions.into_iter().map(|(name, data)| Node {
                tag: "text".into(),
                attributes: BTreeMap::from([("name".into(), name.into()), ("data".into(), data)]),
                children: Vec::new(),
                base: base.clone(),
                line: section.line,
            }));
    }
    Ok(())
}

/// Pack portable MJCF and the files it references in a standard MJZ archive.
pub fn pack_mjz<A: AsRef<[u8]>>(
    xml: &[u8],
    assets: &BTreeMap<String, A>,
) -> Result<Vec<u8>, String> {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    let mut write = |name: &str, data: &[u8]| -> Result<(), String> {
        zip.start_file(name, options).map_err(|e| e.to_string())?;
        zip.write_all(data).map_err(|e| e.to_string())
    };
    write("model.xml", xml)?;
    for (name, data) in assets {
        if name == "model.xml"
            || name.contains(['\\', '\0', ':'])
            || name.split('/').any(|part| matches!(part, "" | "." | ".."))
        {
            return Err(format!("Invalid MJZ asset path {name:?}"));
        }
        write(name, data.as_ref())?;
    }
    zip.finish()
        .map(|bytes| bytes.into_inner())
        .map_err(|e| e.to_string())
}
