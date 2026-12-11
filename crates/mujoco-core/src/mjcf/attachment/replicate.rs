//! Expand a temporary frame using the same object-reference rules as self-attachment.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    Attachments, Element, NameAffix, Names, Namespace, REFERENCE_SECTIONS, Sections, add_name,
    attached_keyframe, collect_names, element_at, references, rename_objects, section_kind,
    skin_bones_selected, tuple_references_available,
};
use crate::mjcf::{Vec3, frame::rotate_authored};

#[derive(Clone, Copy)]
pub(super) struct Orientation {
    angle: f64,
    sequence: [u8; 3],
}

impl Orientation {
    pub(super) fn read(root: &Element) -> Result<Self, String> {
        let compiler = root.children.iter().find(|node| node.tag == "compiler");
        let attr = |name| compiler.and_then(|node| node.attr(name));
        let angle = match attr("angle").unwrap_or("degree") {
            "degree" => std::f64::consts::PI / 180.,
            "radian" => 1.,
            value => return Err(format!("Unsupported compiler angle {value:?}")),
        };
        let sequence = attr("eulerseq").unwrap_or("xyz").as_bytes();
        if sequence.len() != 3 || !sequence.iter().all(|axis| b"xyzXYZ".contains(axis)) {
            return Err("MJCF eulerseq requires three axes from xyzXYZ".into());
        }
        Ok(Self {
            angle,
            sequence: sequence.try_into().unwrap(),
        })
    }
}

impl Attachments {
    pub(super) fn replicate(
        &mut self,
        world: &mut Element,
        path: &mut Vec<usize>,
        mut node: Element,
    ) -> Result<(), String> {
        node.check("count offset euler sep childclass")?;
        let count = node
            .required("count")?
            .parse::<i32>()
            .map_err(|_| "Invalid replicate count")?;
        let offset = Vec3::from(node.array("offset", [0.; 3])?);
        let euler = node.array("euler", [0.; 3])?;
        let separator = node.attr("sep").unwrap_or("").to_owned();
        let children = std::mem::take(&mut node.children);
        let mut template = Element {
            tag: "frame".into(),
            ..Element::default()
        };
        if let Some(class) = node.attrs.remove("childclass") {
            template.attrs.insert("childclass".into(), class);
        }
        let parent = element_at(world, path);
        path.push(parent.children.len());
        parent.children.push(template);
        self.expand_body(world, path, children)?;
        let template = element_at(world, path).clone();
        path.pop();
        if template.children.iter().any(|child| frame_has_joint(child)) {
            return Err("MJCF replicate joints require a body inside the replicated frame".into());
        }
        let mut visible = BTreeSet::from([("body", "world")]);
        collect_names(world, &mut visible);
        for (section, records) in self.local_sections.iter().chain(&self.sections) {
            for record in records {
                add_name(&mut visible, section, record);
            }
        }
        let mut selected = BTreeSet::new();
        collect_names(&template, &mut selected);
        let mut copies = Vec::new();
        copies
            .try_reserve_exact(count.max(0) as usize)
            .map_err(|error| format!("Could not allocate MJCF replicas: {error}"))?;
        let mut records = Sections::new();
        let mut first_targets = BTreeMap::new();
        let mut position = Vec3::zeros();
        let width = count.max(0).to_string().len();
        for index in 0..count {
            let suffix = format!("{separator}{index:0width$}");
            let affix = NameAffix::Suffix(&suffix);
            let mut replica = template.clone();
            let angles = euler.map(|angle| angle * f64::from(index));
            set_values(&mut replica, "euler", &angles);
            let rotation = replica
                .pose(self.orientation.angle, self.orientation.sequence)?
                .rotation;
            set_values(&mut replica, "pos", position.as_slice());
            position += rotate_authored(rotation, offset);
            rename_objects(&mut replica, affix, false, Namespace::Tree);
            let mut targets = BTreeMap::new();
            attached_keyframe::relabel(&mut replica, &mut self.next_target, &mut targets);
            let mut references = copy_references(
                &self.local_sections,
                &self.sections,
                &selected,
                &visible,
                records.get("custom").map_or(&[], Vec::as_slice),
                affix,
                false,
            );
            for child in references.values_mut().flatten() {
                attached_keyframe::relabel(child, &mut self.next_target, &mut targets);
            }
            if index == 0 {
                first_targets = targets;
            }
            for (tag, values) in references {
                records.entry(tag).or_default().extend(values);
            }
            copies.push(replica);
        }

        let visible = visible
            .into_iter()
            .map(|(kind, name)| (kind.to_owned(), name.to_owned()))
            .collect();
        let deleted = selected
            .into_iter()
            .map(|(kind, name)| (kind.to_owned(), name.to_owned()))
            .collect();
        let mut removed_targets = BTreeSet::new();
        attached_keyframe::collect_targets(&template, &mut removed_targets);
        delete_references(
            &mut self.local_sections,
            &mut self.sections,
            &visible,
            deleted,
            &mut removed_targets,
        );
        if let Some(keys) = self.sections.get_mut("keyframe") {
            for key in keys {
                if let Some(attached) = &mut key.attached_keyframe {
                    attached.reassign(&first_targets);
                    attached.discard_targets(&removed_targets);
                }
            }
        }
        for (tag, values) in records {
            self.sections.entry(tag).or_default().extend(values);
        }
        let parent = element_at(world, path);
        parent.children.pop();
        parent.children.extend(copies);
        Ok(())
    }
}

fn frame_has_joint(node: &Element) -> bool {
    matches!(node.tag.as_str(), "joint" | "freejoint")
        || node.tag == "frame" && node.children.iter().any(frame_has_joint)
}

fn set_values(node: &mut Element, key: &str, values: &[f64]) {
    node.attrs.insert(
        key.into(),
        values
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join(" "),
    );
}

pub(super) fn copy_references(
    local: &Sections,
    generated: &Sections,
    selected: &Names<'_>,
    visible: &Names<'_>,
    previous_tuples: &[Element],
    affix: NameAffix<'_>,
    copies_world_body: bool,
) -> Sections {
    let mut selected = selected.clone();
    let mut records = Sections::new();
    for skin in local
        .get("asset")
        .into_iter()
        .chain(generated.get("asset"))
        .flatten()
    {
        if skin.tag == "skin" && !skin.skin_from_file && skin_bones_selected(skin, &selected) {
            add_name(&mut selected, "asset", skin);
            let mut copy = skin.clone();
            rename_objects(&mut copy, affix, true, Namespace::References(&selected));
            records.entry("asset".into()).or_default().push(copy);
        }
    }
    for tag in REFERENCE_SECTIONS {
        for child in local
            .get(tag)
            .into_iter()
            .chain(generated.get(tag))
            .flatten()
            .chain(if tag == "custom" {
                previous_tuples
            } else {
                &[]
            })
        {
            let refs = references(child);
            let internal_only = matches!(tag, "equality" | "deformable");
            let tuple = tag == "custom" && child.tag == "tuple";
            let matched = if tuple {
                tuple_references_available(child, &refs, &selected, visible)
            } else {
                refs.iter().any(|object| selected.contains(object))
                    && refs.iter().all(|object| {
                        selected.contains(object)
                            || *object == ("body", "world")
                            || (!internal_only && visible.contains(object))
                    })
            };
            if matched {
                add_name(&mut selected, tag, child);
                let mut copy = child.clone();
                rename_objects(
                    &mut copy,
                    affix,
                    copies_world_body && !tuple,
                    Namespace::References(&selected),
                );
                records.entry(tag.into()).or_default().push(copy);
            }
        }
    }
    records
}

fn delete_references(
    local: &mut Sections,
    generated: &mut Sections,
    visible: &BTreeSet<(String, String)>,
    mut deleted: BTreeSet<(String, String)>,
    removed_targets: &mut BTreeSet<usize>,
) {
    for tag in ["asset"].into_iter().chain(REFERENCE_SECTIONS) {
        for records in local.get_mut(tag).into_iter().chain(generated.get_mut(tag)) {
            records.retain(|node| {
                if tag == "asset" && node.tag != "skin" {
                    return true;
                }
                let refs = references(node)
                    .into_iter()
                    .map(|(kind, name)| (kind.to_owned(), name.to_owned()))
                    .collect::<Vec<_>>();
                if refs.iter().any(|object| deleted.contains(object))
                    && refs.iter().all(|object| visible.contains(object))
                {
                    attached_keyframe::collect_targets(node, removed_targets);
                    if let Some(name) = node.attr("name") {
                        let kind = section_kind(tag, node);
                        deleted.insert((kind.to_owned(), name.to_owned()));
                    }
                    false
                } else {
                    true
                }
            });
        }
    }
}
