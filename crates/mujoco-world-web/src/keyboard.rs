use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub(crate) struct Binding {
    code: String,
    label: String,
    command: Command,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum Command {
    Increment {
        control: String,
        rate: f64,
        range: Option<[f64; 2]>,
    },
    Set {
        control: String,
        value: f64,
    },
    Rotate {
        controls: [String; 4],
        axis: Axis,
        rate: f64,
    },
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Axis {
    X,
    Y,
    Z,
}

#[derive(Clone, Copy)]
enum Resolved {
    Increment {
        control: usize,
        rate: f64,
        range: Option<[f64; 2]>,
    },
    Set {
        control: usize,
        value: f64,
    },
    Rotate {
        controls: [usize; 4],
        axis: Axis,
        rate: f64,
    },
}

#[derive(Serialize)]
struct Help {
    code: String,
    label: String,
}

#[derive(Default)]
pub(crate) struct Keyboard {
    help: Vec<Help>,
    commands: Vec<Resolved>,
    held: Vec<bool>,
    pending: Vec<(usize, f64)>,
}

impl Keyboard {
    pub(crate) fn compile(
        bindings: &[Binding],
        actions: &[(String, usize)],
        exports: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let mut keyboard = Self::default();
        let mut codes = BTreeSet::new();
        let mut ranges = BTreeMap::new();
        for Binding {
            code,
            label,
            command,
        } in bindings
        {
            let error = |message: &str| format!("Keyboard binding {code:?}: {message}");
            if code.is_empty() || !code.bytes().all(|c| c.is_ascii_alphanumeric()) {
                return Err(error(
                    "expected a physical key code such as KeyW or ArrowUp",
                ));
            }
            if label.trim().is_empty() {
                return Err(error("expected a help label"));
            }
            if !codes.insert(code) {
                return Err(error("duplicate key code"));
            }
            let resolve = |name: &str| {
                let emitted = exports.get(name).map_or(name, String::as_str);
                actions
                    .iter()
                    .find(|(action, _)| action == emitted)
                    .map(|(_, id)| *id)
                    .ok_or_else(|| error(&format!("unknown task control {name:?}")))
            };
            let resolved = match command {
                Command::Increment {
                    control,
                    rate,
                    range,
                } => {
                    let control = resolve(control)?;
                    if !rate.is_finite()
                        || range
                            .is_some_and(|[lo, hi]| !lo.is_finite() || !hi.is_finite() || lo > hi)
                    {
                        return Err(error("expected a finite rate and an ordered finite range"));
                    }
                    if ranges
                        .insert(control, *range)
                        .is_some_and(|other| other != *range)
                    {
                        return Err(error(
                            "increments for the same control must use the same range",
                        ));
                    }
                    Resolved::Increment {
                        control,
                        rate: *rate,
                        range: *range,
                    }
                }
                Command::Set { control, value } => {
                    if !value.is_finite() {
                        return Err(error("expected a finite value"));
                    }
                    Resolved::Set {
                        control: resolve(control)?,
                        value: *value,
                    }
                }
                Command::Rotate {
                    controls,
                    axis,
                    rate,
                } => {
                    let controls = [
                        resolve(&controls[0])?,
                        resolve(&controls[1])?,
                        resolve(&controls[2])?,
                        resolve(&controls[3])?,
                    ];
                    if !rate.is_finite() || controls.into_iter().collect::<BTreeSet<_>>().len() != 4
                    {
                        return Err(error(
                            "expected a finite rate and four distinct WXYZ controls",
                        ));
                    }
                    Resolved::Rotate {
                        controls,
                        axis: *axis,
                        rate: *rate,
                    }
                }
            };
            keyboard.help.push(Help {
                code: code.clone(),
                label: label.clone(),
            });
            keyboard.commands.push(resolved);
            keyboard.held.push(false);
        }
        Ok(keyboard)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let mut keyboard = Keyboard::compile(&bindings, &actions, &exports).unwrap();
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

    #[test]
    fn invalid_bindings_name_the_key() {
        for (commands, message) in [
            (
                vec![json!({"type":"set","control":"missing","value":0})],
                "unknown task control",
            ),
            (
                vec![json!({"type":"increment","control":"x","rate":1,"range":[1,0]})],
                "ordered finite range",
            ),
            (
                vec![json!({"type":"set","control":"x","value":0}); 2],
                "duplicate key code",
            ),
        ] {
            let bindings: Vec<Binding> = commands
                .into_iter()
                .map(|command| {
                    serde_json::from_value(json!({"code":"KeyX","label":"Test","command":command}))
                        .unwrap()
                })
                .collect();
            let error = Keyboard::compile(&bindings, &[("x".into(), 0)], &BTreeMap::new())
                .err()
                .unwrap();
            assert!(error.contains("KeyX") && error.contains(message), "{error}");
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
                if let Resolved::Set { control, value } = self.commands[index] {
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
                Resolved::Increment {
                    control,
                    rate,
                    range,
                } => {
                    increments.entry(control).or_insert((0., range)).0 += rate;
                }
                Resolved::Rotate {
                    controls,
                    axis,
                    rate,
                } => {
                    rotations.entry(controls).or_default()[axis as usize] += rate;
                }
                Resolved::Set { .. } => {}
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
