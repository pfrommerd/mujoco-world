//! Retain keyframe values by source object so attachments can change the state layout.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    rc::Rc,
};

use super::{Bundle, Compiler, Element, Keyframe, Vec3, key_blocks, key_plastic};

#[derive(Clone, Copy)]
pub(super) enum Target {
    Joint(usize),
    Tendon(usize),
    Flex(usize),
    Actuator(usize),
    Mocap(usize),
}

impl Target {
    fn ranges(self, compiler: &Compiler<'_>) -> [Range<usize>; 3] {
        match self {
            Self::Joint(id) => {
                let joint = &compiler.model.joints[id];
                let nq = joint.kind.widths().0;
                [
                    joint.qpos..joint.qpos + nq,
                    joint.dofs(),
                    joint
                        .plastic_address
                        .map_or(0..0, |start| start..start + nq),
                ]
            }
            Self::Tendon(id) => [
                0..0,
                0..0,
                compiler.model.tendons[id]
                    .plastic_address
                    .map_or(0..0, |start| start..start + 2),
            ],
            Self::Flex(id) => {
                let flex = &compiler.model.flexes[id];
                [
                    0..0,
                    0..0,
                    flex.elasticity
                        .plastic_address
                        .map_or(0..0, |start| start..start + flex.plastic_size()),
                ]
            }
            Self::Actuator(id) => {
                let actuator = &compiler.model.actuators[id];
                [
                    actuator.activation.as_ref().map_or(0..0, |activation| {
                        activation.index..activation.index + activation.count
                    }),
                    actuator.control_start..actuator.control_start + actuator.control_count(),
                    0..0,
                ]
            }
            Self::Mocap(id) => [3 * id..3 * id + 3, 4 * id..4 * id + 4, 0..0],
        }
    }

    fn channels(self, state: &Keyframe) -> [&[f64]; 3] {
        match self {
            Self::Joint(_) => [&state.qpos, &state.qvel, &state.plastic],
            Self::Tendon(_) | Self::Flex(_) => [&[], &[], &state.plastic],
            Self::Actuator(_) => [&state.act, &state.ctrl, &[]],
            Self::Mocap(_) => [&state.mocap_pos, &state.mocap_quat, &[]],
        }
    }

    fn channels_mut(self, state: &mut Keyframe) -> [&mut [f64]; 3] {
        match self {
            Self::Joint(_) => [&mut state.qpos, &mut state.qvel, &mut state.plastic],
            Self::Tendon(_) | Self::Flex(_) => [&mut [], &mut [], &mut state.plastic],
            Self::Actuator(_) => [&mut state.act, &mut state.ctrl, &mut []],
            Self::Mocap(_) => [&mut state.mocap_pos, &mut state.mocap_quat, &mut []],
        }
    }
}

#[derive(Clone, Debug)]
struct Binding {
    target: usize,
    ranges: [Range<usize>; 3],
}

#[derive(Clone, Debug)]
pub(super) struct AttachedKeyframe {
    state: Rc<Keyframe>,
    bindings: Vec<Binding>,
    pending_name: bool,
}

impl AttachedKeyframe {
    pub(super) fn reassign(&mut self, targets: &BTreeMap<usize, usize>) {
        for binding in &mut self.bindings {
            if let Some(&target) = targets.get(&binding.target) {
                binding.target = target;
            }
        }
    }

    pub(super) fn discard_targets(&mut self, targets: &BTreeSet<usize>) {
        self.bindings
            .retain(|binding| !targets.contains(&binding.target));
    }

    pub(super) fn resolved_part(&mut self, targets: &BTreeMap<usize, usize>) -> Self {
        let mut resolved = Self {
            state: self.state.clone(),
            bindings: Vec::new(),
            pending_name: true,
        };
        self.bindings.retain_mut(|binding| {
            if let Some(&target) = targets.get(&binding.target) {
                resolved.bindings.push(Binding {
                    target,
                    ranges: binding.ranges.clone(),
                });
                false
            } else {
                true
            }
        });
        resolved
    }

    pub(super) fn add_resolved(&mut self, pending: &mut Self, targets: &BTreeMap<usize, usize>) {
        self.bindings
            .append(&mut pending.resolved_part(targets).bindings);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    pub(super) fn attachment_name(&self, prefix: &str, name: &str, suffix: &str) -> String {
        // MuJoCo keeps names that a nested attachment has already entered in its pending state.
        if self.pending_name {
            name.into()
        } else {
            format!("{prefix}{name}{suffix}")
        }
    }

    pub(super) fn compile(
        &self,
        compiler: &Compiler<'_>,
        key: &Element,
        default: &Keyframe,
    ) -> Result<Keyframe, String> {
        let mut output = default.clone();
        output.name = key.name();
        output.time = key.number("time", 0.)?;
        for binding in &self.bindings {
            let target = *compiler
                .keyframe_targets
                .get(&binding.target)
                .ok_or("Missing attached keyframe object")?;
            let destination = target.ranges(compiler);
            let source = target.channels(&self.state);
            for (i, field) in target.channels_mut(&mut output).into_iter().enumerate() {
                let range = &destination[i];
                let values = &source[i][binding.ranges[i].clone()];
                if !values.is_empty() {
                    if values.len() != range.len() {
                        return Err("Attached keyframe object changed state width".into());
                    }
                    field[range.clone()].copy_from_slice(values);
                }
            }
            let position = destination[0].start;
            let velocity = destination[1].start;
            match target {
                Target::Joint(id) => {
                    if let Some(&scale) = compiler.slide_scales.get(&id) {
                        if !binding.ranges[0].is_empty() {
                            output.qpos[position] *= scale;
                        }
                        if !binding.ranges[1].is_empty() {
                            output.qvel[velocity] *= scale;
                        }
                        if !binding.ranges[2].is_empty() {
                            output.plastic[destination[2].start] *= scale;
                        }
                    }
                    if let Some(frame) = compiler.free_frames.get(&id) {
                        if !binding.ranges[0].is_empty() {
                            let point = &mut output.qpos[position..position + 3];
                            let compiled = frame.world_point(Vec3::from_column_slice(point));
                            point.copy_from_slice(compiled.as_slice());
                        }
                        if !binding.ranges[1].is_empty() {
                            let vector = &mut output.qvel[velocity..velocity + 3];
                            let compiled = frame.world_vector(Vec3::from_column_slice(vector));
                            vector.copy_from_slice(compiled.as_slice());
                        }
                    }
                }
                Target::Tendon(id) => {
                    let (scale, linear) = compiler.tendon_scales[id];
                    if linear && !binding.ranges[2].is_empty() {
                        for value in &mut output.plastic[destination[2].clone()] {
                            *value *= scale.length;
                        }
                    }
                }
                Target::Flex(id) => {
                    if !binding.ranges[2].is_empty() {
                        super::flex::scale_plastic(&compiler.model.flexes[id], &mut output.plastic);
                    }
                }
                Target::Actuator(_) => {
                    for index in destination[0].clone() {
                        if let Some(factor) = compiler.actuator_state_scales.get(&index) {
                            output.act[index] *= factor;
                        }
                    }
                    for index in destination[1].clone() {
                        if let Some(factor) = compiler.actuator_input_scales.get(&index) {
                            output.ctrl[index] *= factor;
                        }
                    }
                }
                Target::Mocap(id) => {
                    if let Some(frame) = compiler.mocap_frames.get(&id)
                        && !binding.ranges[0].is_empty()
                    {
                        let point = &mut output.mocap_pos[position..position + 3];
                        let compiled = frame.world_point(Vec3::from_column_slice(point));
                        point.copy_from_slice(compiled.as_slice());
                    }
                }
            }
        }
        crate::dynamics::normalize_positions(&compiler.model, &mut output.qpos);
        super::normalize_key_mocap(&mut output.mocap_quat);
        Ok(output)
    }
}

pub(super) fn prepare(
    source: &mut Element,
    assets: &Bundle<'_>,
    next: &mut usize,
) -> Result<(), String> {
    let Some(keys) = source.children.iter().position(|node| {
        node.tag == "keyframe"
            && node
                .children
                .iter()
                .any(|key| key.attached_keyframe.is_none())
    }) else {
        return Ok(());
    };
    for section in &mut source.children {
        match section.tag.as_str() {
            "worldbody" => mark_tree(section, next),
            "actuator" | "tendon" | "deformable" => {
                for item in &mut section.children {
                    mark_target(item, next);
                }
            }
            _ => {}
        }
    }
    let mut reference = source.clone();
    reference.children.retain(|node| {
        !matches!(
            node.tag.as_str(),
            "keyframe" | "option" | "visual" | "statistic"
        )
    });
    let compiler = Compiler::build_compiler(reference, assets, true)?;
    let default = compiler.default_keyframe();
    let authored_qpos = compiler.authored_key_qpos()?;
    for key in &mut source.children[keys].children {
        if key.attached_keyframe.is_some() {
            continue;
        }
        if key.tag != "key" {
            return Err(format!("Unsupported MJCF keyframe element <{}>", key.tag));
        }
        key.leaf("name time qpos qvel act ctrl mpos mquat plastic")?;
        let (qpos, nq) = key_blocks(key, "qpos", &authored_qpos, 1)?;
        let (qvel, nv) = key_blocks(key, "qvel", &default.qvel, 1)?;
        let (act, na) = key_blocks(key, "act", &default.act, 1)?;
        let (ctrl, nu) = key_blocks(key, "ctrl", &default.ctrl, 1)?;
        let (mocap_pos, np) = key_blocks(key, "mpos", &default.mocap_pos, 3)?;
        let (mocap_quat, nr) = key_blocks(key, "mquat", &default.mocap_quat, 4)?;
        let (plastic, nplastic) = key_plastic(key, &default.plastic)?;
        let state = Rc::new(Keyframe {
            name: String::new(),
            time: 0.,
            qpos,
            qvel,
            act,
            ctrl,
            mocap_pos,
            mocap_quat,
            plastic,
        });
        let mut bindings = Vec::new();
        for (&id, &target) in &compiler.keyframe_targets {
            let supplied = match target {
                Target::Joint(_) => [nq, nv, nplastic],
                Target::Tendon(_) | Target::Flex(_) => [0, 0, nplastic],
                Target::Actuator(_) => [na, nu, 0],
                Target::Mocap(_) => [np, nr, 0],
            };
            let mut ranges = target.ranges(&compiler);
            for i in 0..3 {
                if ranges[i].start >= supplied[i] {
                    ranges[i] = 0..0;
                }
            }
            if ranges.iter().any(|range| !range.is_empty()) {
                bindings.push(Binding { target: id, ranges });
            }
        }
        key.attached_keyframe = Some(AttachedKeyframe {
            state,
            bindings,
            pending_name: false,
        });
    }
    Ok(())
}

fn mark_tree(node: &mut Element, next: &mut usize) {
    if matches!(node.tag.as_str(), "joint" | "freejoint") || node.attr("mocap") == Some("true") {
        mark_target(node, next);
    }
    for child in &mut node.children {
        mark_tree(child, next);
    }
}

fn mark_target(node: &mut Element, next: &mut usize) {
    if node.keyframe_target.is_none() {
        node.keyframe_target = Some(*next);
        *next += 1;
    }
}

pub(super) fn relabel(node: &mut Element, next: &mut usize, targets: &mut BTreeMap<usize, usize>) {
    if let Some(old) = node.keyframe_target {
        node.keyframe_target = Some(*next);
        targets.insert(old, *next);
        *next += 1;
    }
    for child in &mut node.children {
        relabel(child, next, targets);
    }
}

pub(super) fn collect_targets(node: &Element, targets: &mut BTreeSet<usize>) {
    if let Some(target) = node.keyframe_target {
        targets.insert(target);
    }
    for child in &node.children {
        collect_targets(child, targets);
    }
}

impl Compiler<'_> {
    pub(super) fn default_keyframe(&self) -> Keyframe {
        let (mocap_pos, mocap_quat) = self.model.initial_mocap_state();
        Keyframe {
            name: String::new(),
            time: 0.,
            qpos: self.model.qpos0.clone(),
            qvel: vec![0.; self.model.nv],
            act: vec![0.; self.model.na],
            ctrl: vec![0.; self.model.nu],
            mocap_pos,
            mocap_quat,
            plastic: vec![f64::NAN; self.model.nplastic],
        }
    }

    pub(super) fn authored_key_qpos(&self) -> Result<Vec<f64>, String> {
        let mut qpos = self.model.qpos0.clone();
        for (&id, &scale) in &self.slide_scales {
            qpos[self.model.joints[id].qpos] /= scale;
        }
        for (&id, &frame) in &self.free_frames {
            let start = self.model.joints[id].qpos;
            let point = &mut qpos[start..start + 3];
            let original = frame.authored_point(Vec3::from_column_slice(point))?;
            point.copy_from_slice(original.as_slice());
        }
        Ok(qpos)
    }
}
