//! Held-key state for a task's keyboard bindings.
use std::collections::BTreeMap;

use mujoco_world::task::{KeyBinding, KeyCommand};
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use serde::Serialize;

#[derive(Serialize)]
struct Help {
    code: String,
    label: String,
}

#[derive(Default)]
pub(crate) struct Keyboard {
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    help: Vec<Help>,
    commands: Vec<KeyCommand>,
    held: Vec<bool>,
    pending: Vec<(usize, f64)>,
}

impl Keyboard {
    pub(crate) fn new(bindings: &[KeyBinding]) -> Self {
        Self {
            help: bindings
                .iter()
                .map(|binding| Help {
                    code: binding.code.clone(),
                    label: binding.label.clone(),
                })
                .collect(),
            commands: bindings.iter().map(|binding| binding.command).collect(),
            held: vec![false; bindings.len()],
            pending: Vec::new(),
        }
    }
}

#[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
impl Keyboard {
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn help(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(&self.help)
    }

    pub(crate) fn key(&mut self, index: usize, down: bool) {
        if let Some(held) = self.held.get_mut(index) {
            if down && !*held {
                if let KeyCommand::Set { control, value } = self.commands[index] {
                    self.pending.push((control, value));
                }
            }
            *held = down;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.held.fill(false);
        self.pending.clear();
    }

    pub(crate) fn tick(&mut self, ctrl: &mut [f64], dt: f64) {
        for (control, value) in self.pending.drain(..) {
            ctrl[control] = value;
        }
        if !self.held.contains(&true) {
            return;
        }
        let mut increments = BTreeMap::new();
        let mut rotations = BTreeMap::<_, Vector3<f64>>::new();
        for (&command, &held) in self.commands.iter().zip(&self.held) {
            if !held {
                continue;
            }
            match command {
                KeyCommand::Increment {
                    control,
                    rate,
                    range,
                } => {
                    increments.entry(control).or_insert((0., range)).0 += rate;
                }
                KeyCommand::Rotate {
                    controls,
                    axis,
                    rate,
                } => {
                    rotations.entry(controls).or_default()[axis as usize] += rate;
                }
                KeyCommand::Set { .. } => {}
            }
        }
        for (control, (rate, range)) in increments {
            if rate != 0. {
                let value = ctrl[control] + dt * rate;
                ctrl[control] = range.map_or(value, |[lo, hi]| value.clamp(lo, hi));
            }
        }
        for (controls, angular) in rotations {
            if angular != Vector3::zeros() {
                let [w, x, y, z] = controls.map(|id| ctrl[id]);
                let current = UnitQuaternion::try_new(Quaternion::new(w, x, y, z), 1e-15)
                    .unwrap_or_else(UnitQuaternion::identity);
                let next = UnitQuaternion::from_scaled_axis(dt * angular) * current;
                let next = next.quaternion().normalize();
                for (id, value) in controls.into_iter().zip([next.w, next.i, next.j, next.k]) {
                    ctrl[id] = value;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mujoco_world::task::{Binding, keyboard::resolve};
    use serde_json::json;

    #[test]
    fn held_controls_and_queued_key_presses() {
        let bindings = serde_json::from_value::<Vec<Binding>>(json!([
            {"code":"ArrowRight","label":"+X","command":{"type":"increment","control":"arm/x","rate":1,"range":[0,1]}},
            {"code":"ArrowLeft","label":"-X","command":{"type":"increment","control":"arm/x","rate":-1,"range":[0,1]}},
            {"code":"KeyQ","label":"Rotate","command":{"type":"rotate","controls":["w","x","y","z"],"axis":"z","rate":1}},
            {"code":"KeyF","label":"Close","command":{"type":"set","control":"grip","value":1}}
        ])).unwrap();
        let actions = ["scoped_x", "w", "x", "y", "z", "grip"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| (name.into(), i))
            .collect::<Vec<_>>();
        let exports = BTreeMap::from([("arm/x".into(), "scoped_x".into())]);
        let mut keyboard = Keyboard::new(&resolve(&bindings, &actions, &exports).unwrap());
        let mut ctrl = [0.9, 1., 0., 0., 0., -1.];
        for key in 0..4 {
            keyboard.key(key, true);
        }
        keyboard.key(3, false);
        keyboard.tick(&mut ctrl, 0.5);
        assert_eq!(ctrl[0], 0.9);
        assert_eq!(ctrl[5], 1.);
        assert!((ctrl[1] - 0.25_f64.cos()).abs() < 1e-14);
        assert!((ctrl[4] - 0.25_f64.sin()).abs() < 1e-14);
        keyboard.key(1, false);
        keyboard.tick(&mut ctrl, 0.5);
        assert_eq!(ctrl[0], 1.);
        keyboard.key(3, true);
        keyboard.clear();
        ctrl[5] = -1.;
        let before = ctrl;
        keyboard.tick(&mut ctrl, 0.5);
        assert_eq!(ctrl, before);
    }
}
