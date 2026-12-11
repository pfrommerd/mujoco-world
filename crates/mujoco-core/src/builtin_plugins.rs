pub(crate) const NAMES: [&str; 3] = [
    "mujoco_world.osc",
    "mujoco_world.parallel_gripper",
    "mujoco_world.kinematic_position",
];

pub(crate) fn check(name: &str) -> Result<(), String> {
    if field_slot(name).is_some()
        || NAMES.contains(&name)
        || matches!(name, "mujoco.pid" | "mujoco.sensor.touch_grid")
    {
        Ok(())
    } else {
        Err(format!("Unsupported MuJoCo plugin {name:?}"))
    }
}

// Inline plugins have no public name. Use an internal key that cannot be an
// XML name, preserving anonymous registration order in the sorted plugin map.
pub(crate) fn instance_key(name: &str, anonymous: &mut usize) -> String {
    if !name.is_empty() {
        return name.to_owned();
    }
    let key = format!("\0{anonymous:010}");
    *anonymous += 1;
    key
}

pub(crate) fn instance_name(key: &str) -> &str {
    if key.starts_with('\0') { "" } else { key }
}

pub(crate) const FIELDS: [(&str, &[&str]); 5] = [
    ("mujoco.sdf.bolt", &["radius"]),
    ("mujoco.sdf.bowl", &["height", "radius", "thickness"]),
    (
        "mujoco.sdf.gear",
        &["alpha", "diameter", "teeth", "thickness", "innerdiameter"],
    ),
    ("mujoco.sdf.nut", &["radius"]),
    ("mujoco.sdf.torus", &["radius1", "radius2"]),
];
pub(crate) fn field_slot(kind: &str) -> Option<usize> {
    FIELDS.iter().position(|entry| entry.0 == kind)
}

/// Standard wheel slots, followed by the project's controllers in registration order.
#[cfg(feature = "rust-engine")]
const EXTRA_LAYOUTS: [(&str, &[&str]); 5] = [
    (crate::mjcf::touch_grid::KIND, crate::mjcf::touch_grid::KEYS),
    ("mujoco.pid", crate::mjcf::plugin_pid::KEYS),
    ("mujoco_world.osc", &[
        "joints", "outputs", "controls", "site", "limits", "kp", "damping", "null_kp", "coupled",
    ]),
    ("mujoco_world.parallel_gripper", &[
        "joints", "outputs", "controls", "ranges", "kp", "kv", "force",
    ]),
    ("mujoco_world.kinematic_position", &["joints", "outputs", "kp", "kv"]),
];

#[cfg(feature = "rust-engine")]
pub(crate) fn layout(kind: &str) -> Option<(i32, &'static [&'static str])> {
    FIELDS.iter().chain(&EXTRA_LAYOUTS).enumerate().find_map(|(slot, &(name, keys))| {
        (kind == name).then_some((slot as i32, keys))
    })
}

#[cfg(feature = "rust-engine")]
pub(crate) fn layout_at_slot(slot: i32) -> Option<(&'static str, &'static [&'static str])> {
    FIELDS.iter().chain(&EXTRA_LAYOUTS).nth(usize::try_from(slot).ok()?).copied()
}

#[cfg(feature = "rust-engine")]
pub(crate) fn state_count(kind: &str, config: &std::collections::BTreeMap<String, String>) -> usize {
    if kind == NAMES[0] {
        config.get("joints").map_or(0, |joints| joints.split_ascii_whitespace().count())
    } else {
        0
    }
}
