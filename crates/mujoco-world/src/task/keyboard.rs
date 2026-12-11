//! Keyboard bindings for interactive clients, resolved to action control slots.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// An authored key binding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub code: String,
    pub label: String,
    pub command: Command,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum Command {
    /// Change a control at `rate` per second while held.
    Increment {
        control: String,
        rate: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        range: Option<[f64; 2]>,
    },
    /// Set a control when pressed.
    Set { control: String, value: f64 },
    /// Rotate a WXYZ quaternion command about a world axis while held.
    Rotate {
        controls: [String; 4],
        axis: Axis,
        rate: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    X,
    Y,
    Z,
}

/// A binding whose controls are indices into the model's `ctrl`.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyBinding {
    pub code: String,
    pub label: String,
    pub command: KeyCommand,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KeyCommand {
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

impl Binding {
    fn error(&self, message: &str) -> String {
        format!("Keyboard binding {:?}: {message}", self.code)
    }

    /// Check the binding on its own, before any controls are known.
    pub fn check(&self) -> Result<(), String> {
        let code = &self.code;
        if code.is_empty() || !code.bytes().all(|c| c.is_ascii_alphanumeric()) {
            return Err(self.error("expected a physical key code such as KeyW or ArrowUp"));
        }
        if self.label.trim().is_empty() {
            return Err(self.error("expected a help label"));
        }
        match &self.command {
            Command::Increment { rate, range, .. } => {
                if !rate.is_finite()
                    || range.is_some_and(|[lo, hi]| !lo.is_finite() || !hi.is_finite() || lo > hi)
                {
                    return Err(self.error("expected a finite rate and an ordered finite range"));
                }
            }
            Command::Set { value, .. } => {
                if !value.is_finite() {
                    return Err(self.error("expected a finite value"));
                }
            }
            Command::Rotate { controls, rate, .. } => {
                if !rate.is_finite() || controls.iter().collect::<BTreeSet<_>>().len() != 4 {
                    return Err(
                        self.error("expected a finite rate and four distinct WXYZ controls")
                    );
                }
            }
        }
        Ok(())
    }
}

/// Resolve bindings against the task's action controls (`(emitted name, ctrl index)`).
pub fn resolve(
    bindings: &[Binding],
    actions: &[(String, usize)],
    exports: &BTreeMap<String, String>,
) -> Result<Vec<KeyBinding>, String> {
    let mut codes = BTreeSet::new();
    let mut ranges = BTreeMap::new();
    bindings
        .iter()
        .map(|binding| {
            binding.check()?;
            if !codes.insert(&binding.code) {
                return Err(binding.error("duplicate key code"));
            }
            let resolve = |name: &str| {
                let emitted = exports.get(name).map_or(name, String::as_str);
                actions
                    .iter()
                    .find(|(action, _)| action == emitted)
                    .map(|(_, id)| *id)
                    .ok_or_else(|| binding.error(&format!("unknown task control {name:?}")))
            };
            let command = match &binding.command {
                Command::Increment {
                    control,
                    rate,
                    range,
                } => {
                    let control = resolve(control)?;
                    if ranges
                        .insert(control, *range)
                        .is_some_and(|other| other != *range)
                    {
                        return Err(binding
                            .error("increments for the same control must use the same range"));
                    }
                    KeyCommand::Increment {
                        control,
                        rate: *rate,
                        range: *range,
                    }
                }
                Command::Set { control, value } => KeyCommand::Set {
                    control: resolve(control)?,
                    value: *value,
                },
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
                    if controls.into_iter().collect::<BTreeSet<_>>().len() != 4 {
                        return Err(
                            binding.error("expected a finite rate and four distinct WXYZ controls")
                        );
                    }
                    KeyCommand::Rotate {
                        controls,
                        axis: *axis,
                        rate: *rate,
                    }
                }
            };
            Ok(KeyBinding {
                code: binding.code.clone(),
                label: binding.label.clone(),
                command,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
            let error = resolve(&bindings, &[("x".into(), 0)], &BTreeMap::new())
                .err()
                .unwrap();
            assert!(error.contains("KeyX") && error.contains(message), "{error}");
        }
    }
}
