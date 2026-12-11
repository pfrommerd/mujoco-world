// XML edits can move compiled addresses. Match each state slice by its owning
// object, with a separate namespace for anonymous objects at a fixed index.
use crate::{ObjectType, State};
use std::{collections::HashMap, ops::Range};

#[derive(Hash, PartialEq, Eq)]
struct Key {
    kind: i32,
    name: Option<String>,
    anonymous: Option<usize>,
    layout: String,
    component: i32,
}

#[derive(Default)]
pub(super) struct Layout(HashMap<Key, Range<usize>>);

impl Layout {
    pub(super) fn add(
        &mut self,
        kind: ObjectType,
        id: usize,
        name: Option<&str>,
        layout: &str,
        component: State,
        range: Range<usize>,
    ) {
        let name = name.filter(|s| !s.is_empty());
        self.0.insert(
            Key {
                kind: kind as i32,
                name: name.map(str::to_owned),
                anonymous: name.is_none().then_some(id),
                layout: layout.to_owned(),
                component: component as i32,
            },
            range,
        );
    }
}

// Both concrete backends expose these methods. Keep them off the public
// ModelView trait, which also serves lightweight external implementations.
macro_rules! recompile_methods {
    () => {
        fn transfer_state(
            &self,
            data: &Self::Data,
            target: &Self,
            out: &mut Self::Data,
            renames: &[(crate::ObjectType, String, String)],
        ) -> Result<(), String> {
            use crate::view::ModelView;
            use crate::wrappers::recompile::Layout;
            use crate::{ObjectType::*, State::*, StateMask};
            let previous_name = |kind, name: &str| {
                let mut name = name.to_owned();
                for (ty, old, new) in renames.iter().rev() {
                    if *ty == kind {
                        if name == *new {
                            name = old.clone();
                        } else if name == *old {
                            return None;
                        }
                    }
                }
                Some(name)
            };
            let layout = |model: &Self, d: &Self::Data, edited: bool| {
                let mut map = Layout::default();
                let mut plastic = Vec::new();
                let mut add = |kind, id, tag: &str, component, range| {
                    let name = model.id2name(kind, id);
                    if edited && let Some(name) = name.filter(|s| !s.is_empty()) {
                        if let Some(old) = previous_name(kind, name) {
                            map.add(kind, id, Some(&old), tag, component, range);
                        }
                    } else {
                        map.add(kind, id, name, tag, component, range);
                    }
                };
                for id in 0.. {
                    let Some(q) = model.joint_qpos(id) else { break };
                    let v = model.joint_dofs(id).unwrap();
                    let tag = format!("{:?}", model.joint_type(id));
                    add(Joint, id, &tag, Position, q);
                    for component in [Velocity, AppliedForce, Warmstart] {
                        add(Joint, id, &tag, component, v.clone());
                    }
                    if let Some(start) = model.plastic_start(Joint, id) {
                        plastic.push((start, Joint, id, tag));
                    }
                }
                for (kind, count) in [
                    (Tendon, model.tendons().len()),
                    (Flex, model.flexes().len()),
                ] {
                    for id in 0..count {
                        if let Some(start) = model.plastic_start(kind, id) {
                            plastic.push((start, kind, id, String::new()));
                        }
                    }
                }
                plastic.sort_by_key(|p| p.0);
                let mut end = d.state_size(Plastic);
                for (start, kind, id, tag) in plastic.into_iter().rev() {
                    add(kind, id, &tag, Plastic, start..end);
                    end = start;
                }
                for id in 0..d.state_size(AppliedBodyWrench) / 6 {
                    add(Body, id, "", AppliedBodyWrench, 6 * id..6 * id + 6);
                    if let Some(m) = model.body_mocap_id(id) {
                        add(Body, id, "", MocapPosition, 3 * m..3 * m + 3);
                        add(Body, id, "", MocapQuaternion, 4 * m..4 * m + 4);
                    }
                }
                for id in 0..d.state_size(EqualityActive) {
                    add(Equality, id, "", EqualityActive, id..id + 1);
                }
                let mut offset = 0;
                for (kind, count) in [
                    (Actuator, model.actuator_names().count()),
                    (Sensor, model.sensors().len()),
                ] {
                    for id in 0..count {
                        let info = if kind == Actuator {
                            let a = model.actuator_info(id).unwrap();
                            add(kind, id, "", Control, a.controls);
                            if let Some(range) = a.activation {
                                add(kind, id, "", Activation, range);
                            }
                            model.ctrl_history_info(id)
                        } else {
                            model.sensor_history_info(id)
                        };
                        if let Some(h) = info.filter(|h| h.samples > 0) {
                            let end = offset + 2 + h.samples * (1 + h.dimension);
                            add(kind, id, &h.dimension.to_string(), History, offset..end);
                            offset = end;
                        }
                    }
                }
                map
            };
            let old = layout(self, data, false);
            let new = layout(target, out, true);
            for component in StateMask::INTEGRATION.components() {
                if component == crate::State::Plugin {
                    continue;
                }
                let src = data.state(component);
                let mut dst = out.state(component);
                if matches!(component, Time | UserData) {
                    let n = src.len().min(dst.len());
                    dst[..n].copy_from_slice(&src[..n]);
                } else {
                    new.copy_component(&old, component, &src, &mut dst)?;
                }
                out.set_state(component, &dst)?;
            }
            for id in 0..target.plugin_count() {
                let old_id = match target
                    .id2name(crate::ObjectType::Plugin, id)
                    .filter(|s| !s.is_empty())
                {
                    Some(name) => previous_name(crate::ObjectType::Plugin, name)
                        .and_then(|n| self.name2id(crate::ObjectType::Plugin, &n)),
                    None => self
                        .id2name(crate::ObjectType::Plugin, id)
                        .is_none_or(str::is_empty)
                        .then_some(id),
                };
                if let Some(i) = old_id
                    && self.plugin_kind(i) == target.plugin_kind(id)
                    && let Some(src) = data.plugin_state(i)
                    && let Some(dst) = out.plugin_state_mut(id)
                    && src.len() == dst.len()
                {
                    dst.copy_from_slice(src);
                }
            }
            Ok(())
        }
    };
}
pub(super) use recompile_methods;

impl Layout {
    pub(super) fn copy_component(
        &self,
        old: &Self,
        component: State,
        src: &[f64],
        dst: &mut [f64],
    ) -> Result<(), String> {
        for (key, to) in &self.0 {
            if key.component != component as i32 {
                continue;
            }
            if let Some(from) = old.0.get(key)
                && from.len() == to.len()
            {
                let values = src.get(from.clone()).ok_or("Invalid source state layout")?;
                dst.get_mut(to.clone())
                    .ok_or("Invalid destination state layout")?
                    .copy_from_slice(values);
            }
        }
        Ok(())
    }
}
