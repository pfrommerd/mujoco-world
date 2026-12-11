//! Expand model assets into the parent MJCF tree with their own source compiler settings.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::RangeInclusive,
    rc::Rc,
};

use super::{
    Bundle, Compiler, Defaults, Element, attached_keyframe, bundle_asset_path, bundle_path,
    directory, expand_includes, mass::MassOptions, merge_sections, mesh, parse, urdf,
};

mod options;
mod replicate;

pub(super) fn validate_conflict(value: Option<&str>) -> Result<(), String> {
    options::Conflict::read(value).map(|_| ())
}

pub(super) fn option_flags(option: &Element) -> Result<Option<&Element>, String> {
    let mut flags = None;
    for node in &option.children {
        if node.tag != "flag" {
            return Err(format!("Unsupported option <{}>", node.tag));
        }
        if flags.replace(node).is_some() {
            return Err("Duplicate <flag> in MJCF <option>".into());
        }
    }
    Ok(flags)
}

pub(super) fn expand(root: &mut Element, path: &str, assets: &Bundle<'_>) -> Result<(), String> {
    expand_model(root, assets, &mut vec![path.to_owned()], &mut 0)
}

fn parse_model_document(path: &str, bytes: &[u8]) -> Result<Element, String> {
    let xml = std::str::from_utf8(bytes).map_err(|error| format!("{path}: {error}"))?;
    parse(xml).map_err(|error| format!("{path}: {error}"))
}

fn read_model_archive(path: &str, assets: &Bundle<'_>) -> Result<(Element, String), String> {
    for entry in crate::mjz::root_candidates(path, "xml") {
        let document_path = format!("{path}/{entry}");
        if assets.contains_resource(&document_path)? {
            let source = parse_model_document(&document_path, &assets.bytes(&document_path))?;
            return Ok((source, document_path));
        }
    }
    Err(format!("{path}: no model XML found in archive"))
}

fn expand_model(
    root: &mut Element,
    assets: &Bundle<'_>,
    stack: &mut Vec<String>,
    next_target: &mut usize,
) -> Result<(), String> {
    if stack.len() >= 128 {
        return Err("Model asset nesting exceeds 128 levels".into());
    }
    super::flex::component::expand(root, assets)?;
    super::skin::inline_files(root, assets)?;
    let mut used_models = BTreeSet::new();
    let mut self_attachments = false;
    collect_attachment_sources(root, &mut used_models, &mut self_attachments);
    let mut model_assets = root
        .children
        .iter_mut()
        .find(|node| node.tag == "asset")
        .map(|section| &mut section.children);
    let mut imports = BTreeMap::new();
    let mut ordinary_assets = Vec::new();
    for node in model_assets
        .as_deref_mut()
        .map(std::mem::take)
        .unwrap_or_default()
    {
        if node.tag != "model" {
            ordinary_assets.push(node);
            continue;
        }
        node.leaf("name file content_type")?;
        let file = node.required("file")?;
        let content_type = node.attr("content_type").unwrap_or("");
        let extension = file.rsplit_once('.').map_or("", |(_, ext)| ext);
        let xml = matches!(extension, "xml" | "urdf");
        let archive = content_type != "text/xml" && matches!(extension, "mjz" | "zip");
        if !xml && !archive && !matches!(content_type, "" | "text/xml") {
            return Err("Unsupported content type for MJCF model asset".into());
        }
        // The main document is supplied separately from the assets and can still
        // be the target of a cyclic reference.
        let path = [root.directory.as_str(), node.directory.as_str()]
            .into_iter()
            .filter_map(|directory| bundle_path(directory, file).ok())
            .find(|path| stack.contains(path) || assets.contains(path))
            .map_or_else(
                || bundle_asset_path(assets, &root.directory, &node.directory, "", false, file),
                Ok,
            )?;
        if stack.contains(&path) {
            return Err(format!("Circular MJCF model asset {path:?}"));
        }
        let (mut source, document_path) = if archive {
            read_model_archive(&path, assets)?
        } else {
            (
                parse_model_document(&path, &assets.bytes(&path))?,
                path.clone(),
            )
        };
        let source_dir = directory(&document_path);
        match source.tag.as_str() {
            tag if tag.eq_ignore_ascii_case("robot") => {
                source =
                    urdf::lower(source, source_dir).map_err(|error| format!("{path}: {error}"))?
            }
            "mujoco" => {
                let mut included = BTreeSet::from([document_path.clone()]);
                expand_includes(
                    &mut source,
                    source_dir,
                    source_dir,
                    assets,
                    &mut included,
                    0,
                )?;
                merge_sections(&mut source)?;
                let depth = stack.len();
                stack.push(path);
                if stack.last() != Some(&document_path) {
                    stack.push(document_path);
                }
                expand_model(&mut source, assets, stack, next_target)?;
                stack.truncate(depth);
            }
            _ => {
                return Err(format!(
                    "Model asset {path:?} requires a <mujoco> or <robot> document"
                ));
            }
        }
        let name = node
            .attr("name")
            .or_else(|| source.attr("model"))
            .unwrap_or("MuJoCo Model")
            .to_owned();
        if used_models.contains(name.as_str()) {
            attached_keyframe::prepare(&mut source, assets, next_target)
                .map_err(|error| format!("Model asset {name:?} keyframes: {error}"))?;
        }
        if imports
            .insert(name.clone(), ImportedModel::new(source)?)
            .is_some()
        {
            return Err(format!("Duplicate model asset {name:?}"));
        }
    }
    if let Some(children) = model_assets {
        *children = ordinary_assets;
    }
    if imports.is_empty() && !self_attachments {
        return Ok(());
    }

    let mut attachments = Attachments {
        imports,
        model_options: options::ModelOptions::read(root)?,
        orientation: replicate::Orientation::read(root)?,
        next_target: *next_target,
        pending_keys: BTreeMap::new(),
        local_sections: if self_attachments {
            root.children
                .iter()
                .filter(|section| {
                    section.tag == "asset" || REFERENCE_SECTIONS.contains(&section.tag.as_str())
                })
                .map(|section| (section.tag.clone(), section.children.clone()))
                .collect()
        } else {
            BTreeMap::new()
        },
        sections: BTreeMap::new(),
    };
    if let Some(world) = root
        .children
        .iter_mut()
        .find(|node| node.tag == "worldbody")
    {
        let children = std::mem::take(&mut world.children);
        attachments.expand_body(world, &mut Vec::new(), children)?;
        validate_names(world)?;
    }
    *next_target = attachments.next_target;
    if self_attachments {
        for section in &mut root.children {
            if let Some(children) = attachments.local_sections.remove(&section.tag) {
                section.children = children;
            }
        }
    }
    for (tag, mut children) in attachments.sections {
        if let Some(section) = root.children.iter_mut().find(|section| section.tag == tag) {
            section.children.append(&mut children);
        } else {
            root.children.push(Element {
                tag,
                children,
                ..Element::default()
            });
        }
    }
    attachments.model_options.write(root);
    Ok(())
}

#[derive(Debug)]
pub(super) struct CompilerSettings {
    pub directory: String,
    pub mesh_dir: String,
    pub texture_dir: String,
    pub texture_passthrough: bool,
    pub strip_path: bool,
    pub angle: f64,
    pub euler_sequence: [u8; 3],
    pub autolimits: bool,
    pub align_free: bool,
    pub fit_aabb: bool,
    pub mass: MassOptions,
    pub inertia_groups: RangeInclusive<i32>,
}

struct ImportedModel {
    world: Element,
    sections: BTreeMap<String, Vec<Element>>,
    model_options: options::ModelOptions,
}

impl ImportedModel {
    fn new(source: Element) -> Result<Self, String> {
        let model_options = options::ModelOptions::read(&source)?;
        let mut sections = BTreeMap::new();
        let mut classes = BTreeMap::from([(String::new(), Defaults::default())]);
        for section in source.children {
            if section.tag == "default" {
                Compiler::root_defaults(&mut classes, &section)?;
                continue;
            }
            let tag = section.tag.clone();
            if sections.insert(tag.clone(), section).is_some() {
                return Err(format!("Duplicate MJCF model asset section <{tag}>"));
            }
        }
        let compiler = sections.remove("compiler").unwrap_or_default();
        let asset_dir = compiler.attr("assetdir").unwrap_or("");
        let angle = match compiler.attr("angle").unwrap_or("degree") {
            "degree" => std::f64::consts::PI / 180.,
            "radian" => 1.,
            value => return Err(format!("Unsupported compiler angle {value:?}")),
        };
        let euler_sequence = compiler.attr("eulerseq").unwrap_or("xyz").as_bytes();
        if euler_sequence.len() != 3 || !euler_sequence.iter().all(|axis| b"xyzXYZ".contains(axis))
        {
            return Err("MJCF eulerseq requires three axes from xyzXYZ".into());
        }
        let compiler = Rc::new(CompilerSettings {
            directory: source.directory,
            mesh_dir: compiler.attr("meshdir").unwrap_or(asset_dir).into(),
            texture_dir: compiler.attr("texturedir").unwrap_or(asset_dir).into(),
            texture_passthrough: compiler.attr("passthrough") == Some("textures"),
            strip_path: compiler.boolean("strippath", false)?,
            angle,
            euler_sequence: euler_sequence.try_into().unwrap(),
            autolimits: compiler.boolean("autolimits", true)?,
            align_free: compiler.boolean("alignfree", false)?,
            fit_aabb: compiler.boolean("fitaabb", false)?,
            mass: MassOptions::read(&compiler)?,
            inertia_groups: MassOptions::groups(&compiler)?,
        });
        let mut world = sections.remove("worldbody").unwrap_or_default();
        prepare_tree(&mut world, &classes, &compiler)?;
        let mut result = BTreeMap::new();
        for (tag, section) in sections {
            if matches!(tag.as_str(), "option" | "size" | "visual" | "statistic") {
                continue;
            }
            let mut children = section.children;
            for node in &mut children {
                if node.source_compiler.is_some() {
                    continue;
                }
                let default_tag = match tag.as_str() {
                    "equality" => Some("equality"),
                    "tendon" => Some("tendon"),
                    "actuator" | "contact" => Some(node.tag.as_str()),
                    "asset" if matches!(node.tag.as_str(), "mesh" | "texture" | "material") => {
                        Some(node.tag.as_str())
                    }
                    _ => None,
                };
                if let Some(default_tag) = default_tag {
                    *node = Compiler::apply_defaults(&classes, node, "", default_tag)?;
                }
                if tag == "asset" && node.tag == "mesh" {
                    let name = mesh::mesh_name(node)?.to_owned();
                    node.attrs.insert("name".into(), name);
                }
                if tag == "asset"
                    && node.tag == "texture"
                    && node.attr("name").is_none()
                    && let Some(file) = node.attr("file")
                {
                    let basename = file.rsplit(['/', '\\']).next().unwrap();
                    let name = basename.rsplit_once('.').map_or(basename, |(stem, _)| stem);
                    node.attrs.insert("name".into(), name.into());
                }
                node.source_compiler = Some(compiler.clone());
            }
            result.insert(tag, children);
        }
        Ok(Self {
            world,
            sections: result,
            model_options,
        })
    }
}

fn prepare_tree(
    node: &mut Element,
    classes: &BTreeMap<String, Defaults>,
    compiler: &Rc<CompilerSettings>,
) -> Result<(), String> {
    let mut pending = vec![(node, "")];
    while let Some((node, inherited)) = pending.pop() {
        if node.source_compiler.is_some() {
            continue;
        }
        let child_class = node.attrs.remove("childclass");
        let class = child_class.as_deref().unwrap_or(inherited);
        let Some((class, _)) = classes.get_key_value(class) else {
            return Err(format!("Unknown MJCF childclass {class:?}"));
        };
        node.source_compiler = Some(compiler.clone());
        for child in node.children.iter_mut().rev() {
            if child.source_compiler.is_some() {
                continue;
            }
            if matches!(child.tag.as_str(), "body" | "frame") {
                pending.push((child, class.as_str()));
            } else {
                *child = Compiler::apply_defaults(classes, child, class, &child.tag)?;
                child.source_compiler = Some(compiler.clone());
            }
        }
    }
    Ok(())
}

const REFERENCE_SECTIONS: [&str; 7] = [
    "deformable",
    "tendon",
    "actuator",
    "equality",
    "contact",
    "sensor",
    "custom",
];

type Sections = BTreeMap<String, Vec<Element>>;
type Names<'a> = BTreeSet<(&'a str, &'a str)>;

struct Attachments {
    imports: BTreeMap<String, ImportedModel>,
    model_options: options::ModelOptions,
    orientation: replicate::Orientation,
    next_target: usize,
    pending_keys: BTreeMap<String, Vec<(usize, attached_keyframe::AttachedKeyframe)>>,
    local_sections: Sections,
    sections: Sections,
}

impl Attachments {
    fn expand_body(
        &mut self,
        world: &mut Element,
        path: &mut Vec<usize>,
        children: Vec<Element>,
    ) -> Result<(), String> {
        if path.len() >= 128 {
            return Err("Expanded MJCF attachment nesting exceeds 128 levels".into());
        }
        for mut child in children {
            if child.tag == "replicate" {
                self.replicate(world, path, child)?;
            } else if child.tag == "attach" {
                let (children, sections) = self.attach(world, &child)?;
                element_at(world, path).children.extend(children);
                for (tag, records) in sections {
                    self.sections.entry(tag).or_default().extend(records);
                }
            } else if matches!(child.tag.as_str(), "body" | "frame") {
                let children = std::mem::take(&mut child.children);
                let parent = element_at(world, path);
                path.push(parent.children.len());
                parent.children.push(child);
                self.expand_body(world, path, children)?;
                path.pop();
            } else {
                element_at(world, path).children.push(child);
            }
        }
        Ok(())
    }

    fn attach(
        &mut self,
        world: &Element,
        node: &Element,
    ) -> Result<(Vec<Element>, Sections), String> {
        node.leaf("model body frame prefix suffix")?;
        let prefix = node.required("prefix")?;
        let suffix = node.attr("suffix").unwrap_or("");
        let affix = NameAffix::Attachment(prefix, suffix);
        let model = match node.attr("model") {
            Some(name) => {
                let model = self
                    .imports
                    .get(name)
                    .ok_or_else(|| format!("Unknown model asset {name:?}"))?;
                self.model_options.attach(&model.model_options, name)?;
                Some(model)
            }
            None => None,
        };
        let origin = model.map_or(world, |model| &model.world);
        let copies_world_body = node.attr("body") == Some("world");
        let entire = node.attr("body").is_none() && node.attr("frame").is_none();
        let mut selected = match (node.attr("body"), node.attr("frame"), model.is_some()) {
            (None, None, true) => origin.children.clone(),
            (None, None, false) => return Err("Self-attachment requires a body or frame".into()),
            (Some("world"), None, _) => {
                let mut copy = origin.clone();
                copy.tag = "body".into();
                copy.attrs.insert("name".into(), "world".into());
                vec![copy]
            }
            (Some(name), None, _) | (None, Some(name), _) => {
                let kind = if node.attr("body").is_some() {
                    "body"
                } else {
                    "frame"
                };
                let (element, class) = find_node(origin, kind, name, "").ok_or_else(|| {
                    let location = node.attr("model").unwrap_or("current model");
                    format!("Unknown {kind} {name:?} for attachment in {location:?}")
                })?;
                let mut copy = element.clone();
                if kind == "frame" {
                    discard_parent_flex_bodies(&mut copy);
                } else {
                    copy.flex_frame_depth = 0;
                }
                if model.is_none() && copy.source_compiler.is_none() {
                    // The selected element's defaults come from its original ancestors.
                    copy.attrs.insert("childclass".into(), class.into());
                }
                vec![copy]
            }
            _ => return Err("MJCF attach takes one body or frame".into()),
        };
        if model.is_none()
            && let [target] = selected.as_slice()
            && let Some(name) = target.attr("name")
        {
            let copy = format!("{prefix}{name}{suffix}");
            if (target.tag == "body" && copy == "world")
                || find_node(world, &target.tag, &copy, "").is_some()
            {
                return Err(format!(
                    "Cannot self-attach: {} {copy:?} already exists",
                    target.tag
                ));
            }
        }

        let mut names = BTreeSet::new();
        for element in &selected {
            collect_names(element, &mut names);
        }
        let mut sections = BTreeMap::new();
        if let Some(model) = model {
            for (tag, children) in &model.sections {
                if !children.is_empty()
                    && !matches!(tag.as_str(), "asset" | "custom" | "extension" | "keyframe")
                    && !REFERENCE_SECTIONS.contains(&tag.as_str())
                {
                    let name = node.required("model")?;
                    return Err(format!(
                        "Unsupported <{tag}> in MJCF model attachment {name:?}"
                    ));
                }
            }
            for tag in ["asset", "custom"].into_iter().chain(
                REFERENCE_SECTIONS
                    .into_iter()
                    .filter(|&tag| tag != "custom"),
            ) {
                if let Some(children) = model.sections.get(tag) {
                    for child in children {
                        if tag == "custom" && child.tag == "tuple" {
                            continue;
                        }
                        if tag == "asset"
                            && child.tag == "skin"
                            && !child.skin_from_file
                            && !skin_bones_selected(child, &names)
                        {
                            continue;
                        }
                        if entire
                            || copies_world_body
                            || matches!(tag, "asset" | "custom")
                            || references(child).iter().all(|&object| {
                                names.contains(&object) || object == ("body", "world")
                            })
                        {
                            add_name(&mut names, tag, child);
                            let mut child = child.clone();
                            let rename_world = copies_world_body || child.tag == "skin";
                            rename_objects(&mut child, affix, rename_world, Namespace::External);
                            sections
                                .entry(tag.to_owned())
                                .or_insert_with(Vec::new)
                                .push(child);
                        }
                    }
                }
            }
            if let Some(custom) = model.sections.get("custom") {
                for tuple in custom.iter().filter(|entry| entry.tag == "tuple") {
                    if tuple_references_available(tuple, &references(tuple), &names, &Names::new())
                    {
                        add_name(&mut names, "custom", tuple);
                        let mut tuple = tuple.clone();
                        rename_objects(&mut tuple, affix, false, Namespace::External);
                        sections.entry("custom".into()).or_default().push(tuple);
                    }
                }
            }
        } else {
            let mut visible = BTreeSet::from([("body", "world")]);
            collect_names(world, &mut visible);
            for (tag, children) in self.local_sections.iter().chain(&self.sections) {
                for child in children {
                    add_name(&mut visible, tag, child);
                }
            }
            sections = replicate::copy_references(
                &self.local_sections,
                &self.sections,
                &names,
                &visible,
                &[],
                affix,
                copies_world_body,
            );
        }
        for child in &mut selected {
            let namespace = if model.is_some() {
                Namespace::External
            } else {
                Namespace::Tree
            };
            rename_objects(child, affix, copies_world_body, namespace);
        }
        if let Some(extensions) = model.and_then(|model| model.sections.get("extension")) {
            let mut instances = BTreeSet::new();
            for child in selected.iter().chain(sections.values().flatten()) {
                collect_plugin_instances(child, &mut instances);
            }
            let extensions = extensions
                .iter()
                .cloned()
                .map(|mut plugin| {
                    rename_objects(&mut plugin, affix, false, Namespace::External);
                    plugin.children.retain(|instance| {
                        instance.tag != "instance"
                            || instance.attr("name").is_none_or(|name| instances.contains(name))
                    });
                    plugin
                })
                .collect();
            sections.insert("extension".into(), extensions);
        }
        let mut targets = BTreeMap::new();
        for child in selected.iter_mut().chain(sections.values_mut().flatten()) {
            attached_keyframe::relabel(child, &mut self.next_target, &mut targets);
        }
        if let Some(keys) = model.and_then(|model| model.sections.get("keyframe")) {
            let name = node.required("model")?;
            let pending = self.pending_keys.entry(name.to_owned()).or_default();
            let existing = self.sections.entry("keyframe".into()).or_default();
            pending.retain_mut(|(id, unresolved)| {
                let key = existing[*id].attached_keyframe.as_mut().unwrap();
                key.add_resolved(unresolved, &targets);
                !unresolved.is_empty()
            });
            let mut copies = Vec::with_capacity(keys.len());
            for key in keys {
                let mut copy = key.clone();
                let mut unresolved = copy
                    .attached_keyframe
                    .take()
                    .ok_or("Unprepared model asset keyframe")?;
                copy.attrs.insert(
                    "name".into(),
                    unresolved.attachment_name(prefix, &key.name(), suffix),
                );
                copy.attached_keyframe = Some(unresolved.resolved_part(&targets));
                if !unresolved.is_empty() {
                    pending.push((existing.len() + copies.len(), unresolved));
                }
                copies.push(copy);
            }
            sections.insert("keyframe".into(), copies);
        } else if model.is_none()
            && let Some(keys) = self.sections.get_mut("keyframe")
        {
            for key in keys {
                if let Some(attached) = &mut key.attached_keyframe {
                    attached.reassign(&targets);
                }
            }
        }
        Ok((selected, sections))
    }
}

fn collect_plugin_instances<'a>(node: &'a Element, names: &mut BTreeSet<&'a str>) {
    names.extend(node.attr("instance"));
    for child in &node.children {
        collect_plugin_instances(child, names);
    }
}

fn discard_parent_flex_bodies(frame: &mut Element) {
    // The generated particles belong to the enclosing body, even though their
    // source order is represented by children of this frame.
    frame.children.retain(|child| child.flex_frame_depth == 0);
    for child in frame
        .children
        .iter_mut()
        .filter(|child| child.tag == "frame")
    {
        discard_parent_flex_bodies(child);
    }
}

fn element_at<'a>(mut node: &'a mut Element, path: &[usize]) -> &'a mut Element {
    for &id in path {
        node = &mut node.children[id];
    }
    node
}

fn collect_attachment_sources(node: &Element, models: &mut BTreeSet<String>, local: &mut bool) {
    if node.tag == "replicate" {
        *local = true;
    } else if node.tag == "attach" {
        if let Some(name) = node.attr("model") {
            models.insert(name.to_owned());
        } else {
            *local = true;
        }
    }
    for child in &node.children {
        collect_attachment_sources(child, models, local);
    }
}

fn add_name<'a>(names: &mut Names<'a>, section: &'a str, child: &'a Element) {
    let name = child.attr("name").or_else(|| {
        if section == "asset" {
            let file = child.attr("file")?.rsplit(['/', '\\']).next()?;
            Some(file.rsplit_once('.').map_or(file, |(stem, _)| stem))
        } else {
            None
        }
    });
    if let Some(name) = name {
        let kind = section_kind(section, child);
        names.insert((kind, name));
    }
}

fn section_kind<'a>(section: &'a str, child: &'a Element) -> &'a str {
    match section {
        "asset" | "contact" | "custom" | "deformable" => child.tag.as_str(),
        _ => section,
    }
}

fn skin_bones_selected(skin: &Element, selected: &Names<'_>) -> bool {
    !skin.children.is_empty()
        && skin.children.iter().all(|bone| {
            bone.attr("body")
                .is_some_and(|body| selected.contains(&("body", body)))
        })
}

fn tuple_references_available(
    tuple: &Element,
    refs: &[(&str, &str)],
    selected: &Names<'_>,
    visible: &Names<'_>,
) -> bool {
    !refs.is_empty()
        && refs.iter().all(|&(kind, name)| {
            selected.contains(&(kind, name))
                || (kind, name) == ("body", "world")
                || (kind == "tuple" && tuple.attr("name") == Some(name))
                || (matches!(
                    kind,
                    "mesh" | "hfield" | "texture" | "material" | "numeric" | "text"
                ) && visible.contains(&(kind, name)))
        })
}

fn validate_names(node: &Element) -> Result<(), String> {
    let mut names = BTreeSet::new();
    let mut pending = vec![node];
    while let Some(node) = pending.pop() {
        let kind = object_kind(&node.tag);
        if matches!(
            kind,
            "body" | "joint" | "geom" | "site" | "camera" | "light"
        ) && let Some(name) = node.attr("name").filter(|name| !name.is_empty())
            && !names.insert((kind, name))
        {
            return Err(format!(
                "Duplicate {kind} {name:?} in model with attachments"
            ));
        }
        pending.extend(node.children.iter().rev());
    }
    Ok(())
}

fn find_node<'a>(
    node: &'a Element,
    kind: &str,
    name: &str,
    inherited: &'a str,
) -> Option<(&'a Element, &'a str)> {
    let inherited = node.attr("childclass").unwrap_or(inherited);
    node.children
        .iter()
        .filter(|child| matches!(child.tag.as_str(), "body" | "frame"))
        .find_map(|child| {
            if child.tag == kind && child.attr("name") == Some(name) {
                Some((child, child.attr("childclass").unwrap_or(inherited)))
            } else {
                find_node(child, kind, name, inherited)
            }
        })
}

fn object_kind(kind: &str) -> &str {
    match kind {
        "freejoint" => "joint",
        "xbody" => "body",
        _ => kind,
    }
}

fn collect_names<'a>(node: &'a Element, names: &mut BTreeSet<(&'a str, &'a str)>) {
    if let Some(name) = node.attr("name") {
        names.insert((object_kind(&node.tag), name));
    }
    for child in &node.children {
        collect_names(child, names);
    }
}

fn reference_kind<'a>(node: &'a Element, attribute: &str) -> Option<&'a str> {
    Some(match attribute {
        "body" | "body1" | "body2" | "subtree1" | "subtree2" | "target" | "node" => "body",
        "joint" | "joint1" | "joint2" | "jointinparent" => "joint",
        "site" | "site1" | "site2" | "refsite" | "sidesite" | "cranksite" | "slidersite" => "site",
        "geom" | "geom1" | "geom2" => "geom",
        "tendon" | "tendon1" | "tendon2" => "tendon",
        "camera" => "camera",
        "actuator" => "actuator",
        "flex" => "flex",
        "objname" => object_kind(node.attr("objtype")?),
        "refname" => object_kind(node.attr("reftype")?),
        _ => return None,
    })
}

fn references(node: &Element) -> Vec<(&str, &str)> {
    let mut result = Vec::new();
    for (attribute, value) in &node.attrs {
        if let Some(kind) = reference_kind(node, attribute) {
            if node.tag == "flex" && matches!(attribute.as_str(), "body" | "node") {
                result.extend(value.split_whitespace().map(|name| (kind, name)));
            } else if !value.is_empty() {
                result.push((kind, value.as_str()));
            }
        }
    }
    result.extend(node.children.iter().flat_map(references));
    result
}

#[derive(Clone, Copy)]
enum Namespace<'a> {
    External,
    Tree,
    References(&'a Names<'a>),
}

#[derive(Clone, Copy)]
enum NameAffix<'a> {
    Attachment(&'a str, &'a str),
    Suffix(&'a str),
}

impl NameAffix<'_> {
    fn apply(self, name: &mut String) {
        match self {
            Self::Attachment(prefix, suffix) => {
                name.insert_str(0, prefix);
                name.push_str(suffix);
            }
            Self::Suffix(suffix) => name.push_str(suffix),
        }
    }
}

fn rename_objects(
    node: &mut Element,
    affix: NameAffix<'_>,
    copies_world_body: bool,
    namespace: Namespace<'_>,
) {
    let reference_keys = node
        .attrs
        .keys()
        .filter_map(|key| reference_kind(node, key).map(|kind| (key.clone(), kind.to_owned())))
        .collect::<Vec<_>>();
    for (key, kind) in reference_keys {
        let value = node.attrs.get_mut(&key).unwrap();
        let rename = |name: &str| {
            (!name.is_empty() && (name != "world" || kind != "body" || copies_world_body))
                && match namespace {
                    Namespace::References(names) => names.contains(&(kind.as_str(), name)),
                    _ => true,
                }
        };
        if node.tag == "flex" && matches!(key.as_str(), "body" | "node") {
            *value = value
                .split_whitespace()
                .map(|name| {
                    let mut result = name.to_owned();
                    if rename(name) {
                        affix.apply(&mut result);
                    }
                    result
                })
                .collect::<Vec<_>>()
                .join(" ");
        } else if rename(value) {
            affix.apply(value);
        }
    }
    let asset_keys = if matches!(namespace, Namespace::External) {
        &["mesh", "hfield", "material", "texture", "instance"][..]
    } else {
        &[]
    };
    for key in std::iter::once("name").chain(asset_keys.iter().copied()) {
        if let Some(value) = node.attrs.get_mut(key)
            && !value.is_empty()
        {
            affix.apply(value);
        }
    }
    for child in &mut node.children {
        rename_objects(child, affix, copies_world_body, namespace);
    }
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Model};

    #[test]
    fn mesh_members_of_asset_archives_match_native_through_mjb() {
        let mesh =
            b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
        let mjcf = br#"<mujoco><asset><mesh name="arm" file="parts.zip/shapes/arm.obj"/></asset>
            <worldbody><body name="arm"><joint name="slide" type="slide"/>
                <geom type="mesh" mesh="arm"/>
            </body></worldbody></mujoco>"#;
        let mut archive = crate::mjz::test_archive([
            ("shapes/arm.obj", mesh.as_slice()),
            ("part.xml", mjcf.as_slice()),
            ("unused.obj", b"payload outside the model".as_slice()),
        ]);
        crate::mjz::corrupt_test_member(&mut archive, "unused.obj");
        let assets = Assets::from([
            ("scene/parts.zip".into(), archive),
            ("scene/arm.obj".into(), b"not a mesh".to_vec()),
            ("scene/unused.zip".into(), b"not an archive".to_vec()),
        ]);
        let assembly = br#"<mujoco><include file="parts.zip/part.xml"/></mujoco>"#;
        let urdf = br#"<robot name="arm">
            <mujoco><compiler meshdir="parts.zip/shapes"/></mujoco>
            <link name="world"/>
            <link name="arm"><collision><geometry><mesh filename="arm.obj"/></geometry></collision></link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="arm"/><axis xyz="0 0 1"/>
            </joint></robot>"#;

        #[cfg(feature = "native-bindings")]
        let library = std::env::var_os("MUJOCO_CORE_LIBRARY")
            .map(|_| crate::native::Library::open_installed().unwrap());

        for (entry, xml) in [
            ("scene/arm.xml", mjcf.as_slice()),
            ("scene/arm.urdf", urdf.as_slice()),
            ("scene/assembly.xml", assembly.as_slice()),
        ] {
            #[cfg(feature = "native-bindings")]
            let native = library
                .as_ref()
                .map(|library| library.load_bundle(entry, xml, &assets).unwrap());
            let model = Model::from_bytes(entry, xml, &assets).unwrap();
            assert!(model.joint_id("slide").is_some());
            assert_eq!(model.meshes().len(), 1);
            let image = model.to_hermetic_mjb().unwrap();
            let restored = Model::from_bytes("transport.mjb", &image, &Assets::new()).unwrap();
            assert_eq!(restored.meshes()[0].vertices, model.meshes()[0].vertices);
            let mut restored = restored.make_data().unwrap();
            for _ in 0..20 {
                restored.step().unwrap();
            }
            assert!(restored.qpos()[0] < 0.);

            #[cfg(feature = "native-bindings")]
            if let Some((library, native)) = library.as_ref().zip(native) {
                let from_native = Model::from_bytes(
                    "native.mjb",
                    &native.to_hermetic_mjb().unwrap(),
                    &Assets::new(),
                )
                .unwrap();
                assert_eq!(from_native.meshes()[0].faces, model.meshes()[0].faces);
                let mut imported = from_native.make_data().unwrap();
                let mut baseline = native.make_data().unwrap();
                let mut exported = library.load_mjb(&image).unwrap().make_data().unwrap();
                for _ in 0..20 {
                    baseline.step();
                    exported.step();
                    imported.step().unwrap();
                }
                for actual in [exported.qpos(), imported.qpos(), restored.qpos()] {
                    assert!((actual[0] - baseline.qpos()[0]).abs() < 1e-12, "{entry}");
                }
            }
        }

        let missing = Assets::from([
            (
                "scene/parts.zip".into(),
                crate::mjz::test_archive([("part.xml", mjcf.as_slice())]),
            ),
            ("scene/arm.obj".into(), mesh.to_vec()),
        ]);
        assert!(Model::from_bytes("scene/arm.urdf", urdf, &missing).is_err());
        let damaged = std::str::from_utf8(mjcf)
            .unwrap()
            .replace("shapes/arm.obj", "unused.obj");
        let error = Model::from_bytes("scene/damaged.xml", damaged.as_bytes(), &assets)
            .err()
            .unwrap();
        assert!(error.contains("scene/parts.zip/unused.obj"), "{error}");
        #[cfg(feature = "native-bindings")]
        if let Some(library) = library {
            assert!(
                library
                    .load_bundle("scene/arm.urdf", urdf, &missing)
                    .is_err()
            );
            assert!(
                library
                    .load_bundle("scene/damaged.xml", damaged.as_bytes(), &assets)
                    .is_err()
            );
        }
    }

    #[test]
    fn attached_mjz_urdf_embeds_its_mesh_in_the_parent_mjb() {
        let robot = br#"<robot name="arm">
            <mujoco><compiler meshdir="shapes"/></mujoco>
            <link name="world"/>
            <link name="arm"><collision><geometry><mesh filename="arm.obj"/></geometry></collision></link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="arm"/><axis xyz="0 0 1"/>
            </joint>
        </robot>"#;
        let mesh =
            b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
        let archive = crate::mjz::test_archive([
            ("robot/robot.xml", robot.as_slice()),
            ("robot/shapes/arm.obj", mesh.as_slice()),
        ]);
        let xml = br#"<mujoco>
            <asset><model name="arm" file="packages/robot.mjz" content_type="application/zip;profile=robot"/></asset>
            <worldbody><attach model="arm" prefix="robot/"/></worldbody>
        </mujoco>"#;
        let entry = "scene/model.xml";
        let assets = Assets::from([
            ("scene/packages/robot.mjz".into(), archive),
            ("scene/shapes/arm.obj".into(), b"not a mesh".to_vec()),
        ]);

        #[cfg(feature = "native-bindings")]
        let native = std::env::var_os("MUJOCO_CORE_LIBRARY").map(|_| {
            let library = crate::native::Library::open_installed().unwrap();
            let model = library.load_bundle(entry, xml, &assets).unwrap();
            (library, model)
        });

        let rust = Model::from_bytes(entry, xml, &assets).unwrap();
        assert!(rust.joint_id("robot/slide").is_some());
        assert_eq!(rust.meshes().len(), 1);
        let image = rust.to_hermetic_mjb().unwrap();
        let reloaded = Model::from_bytes("transport.mjb", &image, &Assets::new()).unwrap();
        assert_eq!(reloaded.meshes()[0].vertices, rust.meshes()[0].vertices);
        let mut reloaded = reloaded.make_data().unwrap();
        for _ in 0..20 {
            reloaded.step().unwrap();
        }
        assert!(reloaded.qpos()[0] < 0.);

        #[cfg(feature = "native-bindings")]
        if let Some((library, native)) = &native {
            let imported = Model::from_bytes(
                "native.mjb",
                &native.to_hermetic_mjb().unwrap(),
                &Assets::new(),
            )
            .unwrap();
            assert!(imported.joint_id("robot/slide").is_some());
            assert_eq!(
                imported.meshes()[0].vertices.len(),
                rust.meshes()[0].vertices.len()
            );
            let mut imported = imported.make_data().unwrap();
            let mut baseline = native.make_data().unwrap();
            let mut exported = library.load_mjb(&image).unwrap().make_data().unwrap();
            for _ in 0..20 {
                baseline.step();
                exported.step();
                imported.step().unwrap();
            }
            for actual in [exported.qpos(), imported.qpos(), reloaded.qpos()] {
                assert!((actual[0] - baseline.qpos()[0]).abs() < 1e-12);
            }
        }

        let outside_only = Assets::from([
            (
                "scene/packages/robot.mjz".into(),
                crate::mjz::test_archive([("robot/robot.xml", robot.as_slice())]),
            ),
            ("scene/shapes/arm.obj".into(), mesh.to_vec()),
        ]);
        assert!(Model::from_bytes(entry, xml, &outside_only).is_err());
        #[cfg(feature = "native-bindings")]
        if let Some((library, _)) = &native {
            assert!(library.load_bundle(entry, xml, &outside_only).is_err());
        }

        let archived_mjcf = br#"<mujoco model="package">
            <include file="parts.xml"/>
        </mujoco>"#;
        let parts = br#"<included>
            <asset><mesh name="arm" file="shapes/arm.obj"/></asset>
            <worldbody><body name="arm">
                <joint name="slide" type="slide" axis="0 0 1"/>
                <geom type="mesh" mesh="arm"/>
            </body></worldbody>
        </included>"#;
        let nested = Assets::from([(
            "scene/package.zip".into(),
            crate::mjz::test_archive([
                ("model.xml", archived_mjcf.as_slice()),
                ("parts.xml", parts.as_slice()),
                ("shapes/arm.obj", mesh.as_slice()),
            ]),
        )]);
        let xml = br#"<mujoco>
            <asset><model file="package.zip"/></asset>
            <worldbody><attach model="package" prefix="robot/"/></worldbody>
        </mujoco>"#;
        let model = Model::from_bytes(entry, xml, &nested).unwrap();
        assert!(model.joint_id("robot/slide").is_some());
        let binary = model.to_hermetic_mjb().unwrap();
        #[cfg(feature = "native-bindings")]
        if let Some((library, _)) = &native {
            let expected = library.load_bundle(entry, xml, &nested).unwrap();
            let actual = library.load_mjb(&binary).unwrap();
            assert_eq!(actual.scene().joints, expected.scene().joints);
            assert_eq!(
                actual.scene().meshes[0].faces,
                expected.scene().meshes[0].faces
            );
        }
        let restored = Model::from_bytes("transport.mjb", &binary, &Assets::new()).unwrap();
        assert_eq!(restored.meshes()[0].vertices, model.meshes()[0].vertices);
    }

    #[test]
    fn urdf_attachments_resolve_from_relocated_mjcf_includes() {
        let registry = br#"<included>
            <asset><model name="arm" file="arm.urdf" content_type="text/xml;charset=utf-8"/></asset>
            <worldbody><attach model="arm" prefix="robot/"/></worldbody>
        </included>"#;
        let robot = br#"<robot name="arm">
            <link name="world"/>
            <link name="arm"><collision><geometry><sphere radius=".1"/></geometry></collision></link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="arm"/><axis xyz="0 0 1"/>
            </joint>
        </robot>"#;
        let assets = Assets::from([
            ("relocated/REGISTRY.XML".into(), registry.to_vec()),
            ("/virtual/part.xml".into(), registry.to_vec()),
            ("scene/parts/arm.urdf".into(), robot.to_vec()),
            ("/virtual/arm.urdf".into(), robot.to_vec()),
            ("bundle://virtual/part.xml".into(), registry.to_vec()),
            ("bundle://virtual/arm.urdf".into(), robot.to_vec()),
            (
                "relocated/arm.urdf".into(),
                b"<robot name='decoy'/>".to_vec(),
            ),
        ]);
        let entry = "scene/model.xml";

        #[cfg(feature = "native-bindings")]
        let library = std::env::var_os("MUJOCO_CORE_LIBRARY")
            .map(|_| crate::native::Library::open_installed().unwrap());

        for file in [
            "parts/registry.xml",
            "/virtual/part.xml",
            "bundle://virtual/part.xml",
        ] {
            let xml = format!(r#"<mujoco><include file="{file}"/></mujoco>"#);
            #[cfg(feature = "native-bindings")]
            let native = library
                .as_ref()
                .map(|library| library.load_bundle(entry, xml.as_bytes(), &assets).unwrap());
            let rust = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
            assert!(rust.joint_id("robot/slide").is_some());
            let image = rust.to_hermetic_mjb().unwrap();
            let restored = Model::from_bytes("transport.mjb", &image, &Assets::new()).unwrap();
            let mut restored = restored.make_data().unwrap();
            for _ in 0..20 {
                restored.step().unwrap();
            }
            assert!(restored.qpos()[0] < 0.);

            #[cfg(feature = "native-bindings")]
            if let Some((library, native)) = library.as_ref().zip(native) {
                let imported = Model::from_bytes(
                    "native.mjb",
                    &native.to_hermetic_mjb().unwrap(),
                    &Assets::new(),
                )
                .unwrap();
                assert!(imported.joint_id("robot/slide").is_some());
                let mut imported = imported.make_data().unwrap();
                let mut baseline = native.make_data().unwrap();
                let mut exported = library.load_mjb(&image).unwrap().make_data().unwrap();
                for _ in 0..20 {
                    baseline.step();
                    exported.step();
                    imported.step().unwrap();
                }
                for actual in [exported.qpos(), imported.qpos(), restored.qpos()] {
                    assert!((actual[0] - baseline.qpos()[0]).abs() < 1e-12, "{file}");
                }
            }
        }
    }

    #[test]
    fn mixed_case_urdf_root_matches_native_standalone_and_attached() {
        let robot = br#"<RoBoT name="arm">
            <link name="world"/>
            <link name="arm"><collision><geometry><sphere radius=".1"/></geometry></collision></link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="arm"/><axis xyz="0 0 1"/>
            </joint>
        </RoBoT>"#;
        let attached = br#"<mujoco><include file="registry.xml"/></mujoco>"#;
        let registry = br#"<included>
            <asset><model name="arm" file="arm.urdf"/></asset>
            <worldbody><attach model="arm" prefix="robot/"/></worldbody>
        </included>"#;
        let assets = Assets::from([
            ("scene/registry.xml".into(), registry.to_vec()),
            ("scene/arm.urdf".into(), robot.to_vec()),
        ]);

        #[cfg(feature = "native-bindings")]
        let library = std::env::var_os("MUJOCO_CORE_LIBRARY")
            .map(|_| crate::native::Library::open_installed().unwrap());

        for (entry, xml, joint) in [
            ("arm.urdf", robot.as_slice(), "slide"),
            ("scene/model.xml", attached.as_slice(), "robot/slide"),
        ] {
            #[cfg(feature = "native-bindings")]
            let native = library
                .as_ref()
                .map(|library| library.load_bundle(entry, xml, &assets).unwrap());

            let model = Model::from_bytes(entry, xml, &assets).unwrap();
            assert!(model.joint_id(joint).is_some());
            let image = model.to_hermetic_mjb().unwrap();
            let restored = Model::from_bytes("transport.mjb", &image, &Assets::new()).unwrap();
            let mut rust = restored.make_data().unwrap();
            rust.step().unwrap();
            assert!((rust.qvel()[0] - model.timestep() * -9.81).abs() < 1e-12);

            #[cfg(feature = "native-bindings")]
            if let Some((library, native)) = library.as_ref().zip(native) {
                let imported = Model::from_bytes(
                    "native.mjb",
                    &native.to_hermetic_mjb().unwrap(),
                    &Assets::new(),
                )
                .unwrap();
                assert!(imported.joint_id(joint).is_some());
                let mut imported = imported.make_data().unwrap();
                let mut baseline = native.make_data().unwrap();
                let mut exported = library.load_mjb(&image).unwrap().make_data().unwrap();
                for _ in 0..20 {
                    baseline.step();
                    exported.step();
                    imported.step().unwrap();
                }
                for actual in [exported.qpos(), imported.qpos()] {
                    assert!((actual[0] - baseline.qpos()[0]).abs() < 1e-12, "{entry}");
                }
            }
        }
    }

    #[test]
    fn urdf_model_assets_resolve_from_their_mjcf_include() {
        let entry = "scene/model.xml";
        let xml = br#"<mujoco>
            <include file="parts/assets.xml"/>
            <worldbody><attach model="robot" prefix="robot/"/></worldbody>
        </mujoco>"#;
        let registry = br#"<mujocoinclude><asset><model name="robot" file="arm.urdf"/></asset></mujocoinclude>"#;
        let urdf = br#"<robot name="robot">
            <mujoco><compiler meshdir="shapes"/></mujoco>
            <link name="world"/>
            <link name="arm"><collision><geometry><mesh filename="package://robot/tet.obj"/></geometry></collision></link>
            <joint name="axis" type="prismatic"><parent link="world"/><child link="arm"/><axis xyz="0 0 1"/></joint>
        </robot>"#;
        let mesh =
            b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
        let assets = Assets::from([
            (
                "aaa/arm.urdf".into(),
                b"<robot name=\"wrong\"><link name=\"wrong\"/></robot>".to_vec(),
            ),
            ("aaa/tet.obj".into(), b"not a mesh".to_vec()),
            ("scene/parts/assets.xml".into(), registry.to_vec()),
            ("scene/parts/arm.urdf".into(), urdf.to_vec()),
            ("scene/parts/shapes/tet.obj".into(), mesh.to_vec()),
        ]);

        #[cfg(feature = "native-bindings")]
        let upstream = if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let model = library.load_bundle(entry, xml, &assets).unwrap();
            assert_eq!(model.scene().meshes.len(), 1);
            Some((library, model))
        } else {
            None
        };
        let model = Model::from_bytes(entry, xml, &assets).unwrap();
        assert_eq!(model.meshes().len(), 1);
        assert!(model.joint_id("robot/axis").is_some());
        let bytes = model.to_hermetic_mjb().unwrap();
        let restored = Model::from_bytes("transport.mjb", &bytes, &Assets::new()).unwrap();
        let mut data = restored.make_data().unwrap();
        data.step().unwrap();
        assert!(data.qvel()[0] < 0.);

        let mut shadowed_assets = assets.clone();
        shadowed_assets.insert(
            "scene/arm.urdf".into(),
            b"<robot name=\"root-relative\"><link name=\"root-relative\"/></robot>".to_vec(),
        );
        let shadowed = Model::from_bytes(entry, xml, &shadowed_assets).unwrap();
        assert!(shadowed.meshes().is_empty());

        let mut relocated_assets = assets;
        relocated_assets.remove("aaa/arm.urdf");
        relocated_assets.remove("aaa/tet.obj");
        for (from, to) in [
            ("scene/parts/arm.urdf", "relocated/arm.urdf"),
            ("scene/parts/shapes/tet.obj", "relocated/shapes/tet.obj"),
        ] {
            let bytes = relocated_assets.remove(from).unwrap();
            relocated_assets.insert(to.into(), bytes);
        }
        let relocated = Model::from_bytes(entry, xml, &relocated_assets).unwrap();
        assert_eq!(relocated.meshes().len(), 1);
        assert!(relocated.joint_id("robot/axis").is_some());

        #[cfg(feature = "native-bindings")]
        if let Some((library, upstream)) = upstream {
            let shadowed = library.load_bundle(entry, xml, &shadowed_assets).unwrap();
            assert!(shadowed.scene().meshes.is_empty());
            let relocated = library.load_bundle(entry, xml, &relocated_assets).unwrap();
            assert_eq!(relocated.scene().meshes.len(), 1);
            let exported = library.load_mjb(&bytes).unwrap();
            let native_bytes = upstream.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("native.mjb", &native_bytes, &Assets::new()).unwrap();
            let mut expected = upstream.make_data().unwrap();
            let mut native = exported.make_data().unwrap();
            let mut rust = imported.make_data().unwrap();
            expected.step();
            native.step();
            rust.step().unwrap();
            for actual in [data.qpos(), native.qpos(), rust.qpos()] {
                assert_eq!(actual.len(), 1);
                assert!((actual[0] - expected.qpos()[0]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn model_asset_cycle_reports_the_bundle_path() {
        let root = br#"<mujoco><asset><model file="parts/module.xml"/></asset></mujoco>"#;
        let module = br#"<mujoco><asset><model file="../scene.xml"/></asset></mujoco>"#;
        let assets = Assets::from([("parts/module.xml".into(), module.to_vec())]);
        let error = Model::from_bytes("scene.xml", root, &assets).err().unwrap();
        assert!(
            error.contains(r#"Circular MJCF model asset "scene.xml""#),
            "{error}"
        );
    }

    #[test]
    fn self_attachment_requires_an_already_declared_target_and_a_unique_name() {
        let body = r#"<body name="sample"><geom size=".1"/></body>"#;
        let forward = format!(
            r#"<mujoco><worldbody><attach body="sample" prefix="copy/"/>{body}</worldbody></mujoco>"#
        );
        let duplicate = format!(
            r#"<mujoco><worldbody>{body}<attach body="sample" prefix=""/></worldbody></mujoco>"#
        );
        for (xml, reason) in [
            (forward, r#"Unknown body "sample""#),
            (duplicate, r#"already exists"#),
        ] {
            let error = Model::from_xml(&xml, &Assets::new()).err().unwrap();
            assert!(error.contains(reason), "{error}");
        }
    }
}
