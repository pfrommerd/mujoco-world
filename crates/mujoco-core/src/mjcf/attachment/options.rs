//! Combine model-wide options and size requests when an external model is attached.

use std::cmp::Ordering;

use crate::mjcf::{Element, LegacyArena, actuator_groups, memory_size, values};

#[derive(Clone, Copy)]
pub(super) enum Conflict {
    Warning,
    Merge,
    Error,
}

impl Conflict {
    pub(super) fn read(value: Option<&str>) -> Result<Self, String> {
        match value.unwrap_or("warning") {
            "warning" => Ok(Self::Warning),
            "merge" => Ok(Self::Merge),
            "error" => Ok(Self::Error),
            value => Err(format!("Invalid compiler conflict policy {value:?}")),
        }
    }
}

pub(super) struct ModelOptions {
    policy: Conflict,
    option: Option<Element>,
    size: Option<Element>,
    visual: Option<Element>,
}

#[derive(Clone, Copy)]
enum Rule {
    Min,
    Max,
    Flag,
    Exact,
}

impl ModelOptions {
    pub(super) fn read(root: &Element) -> Result<Self, String> {
        let section = |tag| root.children.iter().find(|node| node.tag == tag);
        let policy = Conflict::read(section("compiler").and_then(|node| node.attr("conflict")))?;
        let option = section("option").cloned();
        if let Some(option) = &option {
            super::option_flags(option)?;
            actuator_groups(option.attr("actuatorgroupdisable").unwrap_or(""))?;
        }
        let mut size = section("size").cloned();
        if let Some(node) = &mut size {
            let legacy = LegacyArena::parse(node)?;
            for (field, value) in [
                ("njmax", legacy.constraint_rows),
                ("nconmax", legacy.contacts),
            ] {
                if value.is_none() {
                    node.attrs.remove(field);
                }
            }
        }
        Ok(Self {
            policy,
            option,
            size,
            visual: section("visual").cloned(),
        })
    }

    pub(super) fn attach(&mut self, child: &Self, model: &str) -> Result<(), String> {
        let mut warnings = Vec::new();
        for (parent, child) in [
            (&mut self.option, &child.option),
            (&mut self.size, &child.size),
        ] {
            let Some(child) = child else { continue };
            let node = parent.get_or_insert_with(|| Element {
                tag: child.tag.clone(),
                ..Element::default()
            });
            for (key, value) in &child.attrs {
                if child.tag == "size" && key == "nstack" {
                    // Upstream uses the parent's legacy stack request for the assembled model.
                    continue;
                }
                merge_field(node, key, value, self.policy, model, &mut warnings)?;
            }
            if child.tag == "option"
                && let Some(child_flags) = super::option_flags(child)?
            {
                if let Some(flags) = node.children.iter_mut().find(|entry| entry.tag == "flag") {
                    for (key, value) in &child_flags.attrs {
                        merge_field(flags, key, value, self.policy, model, &mut warnings)?;
                    }
                } else {
                    let mut flags = Element {
                        tag: "flag".into(),
                        ..Element::default()
                    };
                    for (key, value) in &child_flags.attrs {
                        merge_field(&mut flags, key, value, self.policy, model, &mut warnings)?;
                    }
                    if !flags.attrs.is_empty() {
                        node.children.push(flags);
                    }
                }
            }
        }
        if let Some(visual) = &child.visual {
            let mut merged = Element {
                tag: "visual".into(),
                ..Element::default()
            };
            for group in &visual.children {
                let mut target = self
                    .visual
                    .as_ref()
                    .and_then(|node| node.children.iter().find(|target| target.tag == group.tag))
                    .cloned()
                    .unwrap_or_else(|| Element {
                        tag: group.tag.clone(),
                        ..Element::default()
                    });
                for (field, value) in &group.attrs {
                    if matches!(
                        (group.tag.as_str(), field.as_str()),
                        ("global", "realtime") | ("map", "znear" | "zfar")
                    ) {
                        merge_field(&mut target, field, value, self.policy, model, &mut warnings)?;
                    }
                }
                if !target.attrs.is_empty() {
                    merged.children.push(target);
                }
            }
            if !merged.children.is_empty() {
                let parent = self.visual.get_or_insert_with(|| Element {
                    tag: "visual".into(),
                    ..Element::default()
                });
                crate::mjcf::scene_settings::merge_visual(parent, merged);
            }
        }
        if !warnings.is_empty() {
            eprintln!("Warning attaching model {model:?}\n{}", warnings.join("\n"));
        }
        Ok(())
    }

    pub(super) fn write(self, root: &mut Element) {
        for section in [self.option, self.size, self.visual].into_iter().flatten() {
            if let Some(node) = root
                .children
                .iter_mut()
                .find(|node| node.tag == section.tag)
            {
                *node = section;
            } else if !section.attrs.is_empty() || !section.children.is_empty() {
                root.children.push(section);
            }
        }
    }
}

fn merge_field(
    parent: &mut Element,
    field: &str,
    child: &str,
    policy: Conflict,
    model: &str,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    if parent.tag == "option" && field == "actuatorgroupdisable" {
        if matches!(policy, Conflict::Merge) {
            let groups =
                actuator_groups(parent.attr(field).unwrap_or(""))? | actuator_groups(child)?;
            let list = (0..31)
                .filter(|group| groups & (1 << group) != 0)
                .map(|group| group.to_string())
                .collect::<Vec<_>>()
                .join(" ");
            parent.attrs.insert(field.into(), list);
        }
        return Ok(());
    }
    let rule = match (parent.tag.as_str(), field) {
        ("global", "realtime") | ("map", "znear") => Rule::Min,
        ("map", "zfar") => Rule::Max,
        (
            "option",
            "timestep" | "tolerance" | "ls_tolerance" | "noslip_tolerance" | "ccd_tolerance"
            | "sleep_tolerance",
        ) => Rule::Min,
        (
            "option",
            "iterations" | "ls_iterations" | "noslip_iterations" | "ccd_iterations"
            | "sdf_iterations" | "sdf_initpoints",
        )
        | (
            "size",
            "memory" | "njmax" | "nconmax" | "nkey" | "nuserdata" | "nuser_body" | "nuser_jnt"
            | "nuser_geom" | "nuser_site" | "nuser_cam" | "nuser_tendon" | "nuser_actuator"
            | "nuser_sensor",
        ) => Rule::Max,
        ("flag", _) => Rule::Flag,
        _ => Rule::Exact,
    };
    let origin = parent.attr(field);
    if let Some(origin) = origin {
        if equivalent(rule, &parent.tag, field, origin, child)? {
            return Ok(());
        }
        let choose_child = match policy {
            Conflict::Warning => false,
            Conflict::Error => return Err(conflict(model, field, origin, child)),
            Conflict::Merge => match rule {
                Rule::Exact => return Err(conflict(model, field, origin, child)),
                Rule::Min | Rule::Max => {
                    let order = compare_numeric(&parent.tag, field, child, origin)?;
                    order
                        == if matches!(rule, Rule::Min) {
                            Ordering::Less
                        } else {
                            Ordering::Greater
                        }
                }
                Rule::Flag => {
                    let enable_bit = matches!(
                        field,
                        "override"
                            | "energy"
                            | "fwdinv"
                            | "invdiscrete"
                            | "sleep"
                            | "diagexact"
                            | "ipc"
                            | "speculative"
                    );
                    child == if enable_bit { "enable" } else { "disable" }
                }
            },
        };
        let winner = if choose_child { "child" } else { "parent" };
        warnings.push(format!(
            "{field}: parent {origin:?}, child {child:?}, using {winner} value"
        ));
        if choose_child {
            parent.attrs.insert(field.into(), child.into());
        }
    } else {
        let adopted = matches!(policy, Conflict::Merge);
        if (adopted || !matches!(rule, Rule::Flag))
            && let Some(default) = default_value(&parent.tag, field)
            && !equivalent(rule, &parent.tag, field, default, child)?
        {
            let winner = if adopted { "child" } else { "parent" };
            warnings.push(format!(
                "{field}: parent default {default:?}, child {child:?}, using {winner} value"
            ));
        }
        if adopted {
            parent.attrs.insert(field.into(), child.into());
        }
    }
    Ok(())
}

fn conflict(model: &str, field: &str, parent: &str, child: &str) -> String {
    format!("Attach conflict for model {model:?} at {field}: parent {parent:?}, child {child:?}")
}

fn numeric(field: &str, value: &str) -> Result<f64, String> {
    let parsed = values(value)?;
    match parsed.as_slice() {
        &[value] => Ok(value),
        _ => Err(format!("Invalid value for model option {field:?}")),
    }
}

fn compare_numeric(
    section: &str,
    field: &str,
    first: &str,
    second: &str,
) -> Result<Ordering, String> {
    if field == "memory" {
        return Ok(memory_size(first)?.cmp(&memory_size(second)?));
    }
    let value = |text| {
        numeric(field, text).map(|value| {
            if matches!(section, "global" | "map") {
                f64::from(value as f32)
            } else {
                value
            }
        })
    };
    let first = value(first)?;
    let second = value(second)?;
    Ok(first.partial_cmp(&second).unwrap())
}

fn equivalent(
    rule: Rule,
    section: &str,
    field: &str,
    first: &str,
    second: &str,
) -> Result<bool, String> {
    if first == second {
        return Ok(true);
    }
    if matches!(rule, Rule::Min | Rule::Max) {
        return Ok(compare_numeric(section, field, first, second)? == Ordering::Equal);
    }
    Ok(match (values(first), values(second)) {
        (Ok(a), Ok(b)) => a == b,
        _ => first.split_whitespace().eq(second.split_whitespace()),
    })
}

fn default_value(section: &str, field: &str) -> Option<&'static str> {
    Some(match (section, field) {
        ("global", "realtime") => "1",
        ("map", "znear") => "0.01",
        ("map", "zfar") => "50",
        ("option", "timestep") => "0.002",
        ("option", "gravity") => "0 0 -9.81",
        ("option", "magnetic") => "0 -0.5 0",
        ("option", "integrator") => "Euler",
        ("option", "iterations") => "100",
        ("option", "tolerance") => "1e-8",
        ("option", "ls_iterations") => "50",
        ("option", "ls_tolerance") => "0.01",
        ("option", "sdf_initpoints") => "40",
        ("option", "sdf_iterations") => "10",
        ("option", "solver") => "Newton",
        ("option", "jacobian") => "auto",
        ("option", "cone") => "pyramidal",
        ("option", "impratio") => "1",
        ("option", "o_margin") => "0",
        ("option", "o_solref") => "0.02 1",
        ("option", "o_solimp") => "0.9 0.95 0.001 0.5 2",
        ("option", "o_friction") => "1 1 0.005 0.0001 0.0001",
        ("size", "nkey" | "nuserdata") => "0",
        ("size", "memory" | "njmax" | "nconmax") => "-1",
        (
            "flag",
            "sensor" | "contact" | "filterparent" | "gravity" | "constraint" | "equality"
            | "frictionloss" | "limit" | "warmstart" | "island" | "spring" | "damper" | "eulerdamp"
            | "actuation" | "clampctrl" | "refsafe",
        ) => "enable",
        ("flag", "override" | "diagexact") => "disable",
        _ => return None,
    })
}
