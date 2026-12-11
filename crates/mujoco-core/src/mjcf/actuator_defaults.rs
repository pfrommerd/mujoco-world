//! Actuator defaults shared by the mechanical transmission and input shortcuts.
use super::{
    ACTUATOR_SHORTCUTS, ActivationKind, Attributes, BiasKind, Defaults, Element, GainKind,
    apply_attributes, dcmotor,
};

pub(super) fn merge(attrs: &mut Attributes, node: &Element) -> Result<(), String> {
    if node.attr("actrange").is_some() && !matches!(node.tag.as_str(), "general" | "intvelocity" | "plugin") {
        return Err(format!("Unsupported MJCF attribute <{}> actrange", node.tag));
    }
    // A local range replaces range generation inherited from the class.
    let keys: &[&str] = match node.tag.as_str() {
        "position" => &["ctrlrange"],
        "intvelocity" => &["actrange"],
        "pid" => &["ctrlrange", "posrange"],
        _ => &[],
    };
    if keys.iter().any(|key| node.attr(key).is_some()) {
        attrs.remove("inheritrange");
        for &key in keys {
            attrs.remove(key);
        }
    } else if node.number("inheritrange", 0.)? > 0. {
        for &key in keys {
            attrs.remove(key);
        }
    }
    if node.tag == "general"
        && let Some(gain) = node.attr("gaintype")
        && attrs.get("gaintype").map_or("fixed", String::as_str) != gain
    {
        attrs.remove("input");
    }
    apply_attributes(attrs, &node.attrs);
    Ok(())
}

pub(super) struct Parameters {
    pub gain: [f64; 10],
    pub bias: [f64; 10],
    pub parameters: [f64; 10],
    pub gain_kind: GainKind,
    pub bias_kind: BiasKind,
    pub kind: Option<ActivationKind>,
    pub damping: [f64; 3],
    pub motor_force_range: Option<[f64; 2]>,
}

impl Parameters {
    pub fn read(node: &Element) -> Result<Self, String> {
        let mut gain = [0.; 10];
        gain[0] = 1.;
        let mut parameters = gain;
        let mut gain_kind = GainKind::Fixed;
        let mut bias_kind = BiasKind::None;
        let mut bias = [0.; 10];
        let damping = node.partial_array("damping", [0.; 3])?;
        let mut motor_force_range = None;
        let kind = match node.tag.as_str() {
            "adhesion" => {
                gain[0] = node.number("gain", 1.)?;
                None
            }
            "damper" => {
                let kv = node.number("kv", 0.)?;
                if kv < 0. {
                    return Err("Damper requires nonnegative kv and an explicit ctrlrange".into());
                }
                gain_kind = GainKind::Affine;
                gain[0] = 0.;
                gain[2] = -kv;
                None
            }
            "cylinder" => {
                let diameter = node.number("diameter", -1.)?;
                gain[0] = node.number("area", 1.)?;
                if diameter >= 0. {
                    gain[0] = std::f64::consts::FRAC_PI_4 * diameter * diameter;
                }
                bias_kind = BiasKind::Affine;
                bias[..3].copy_from_slice(&node.array("bias", [0.; 3])?);
                parameters[0] = node.number("timeconst", 1.)?;
                Some(ActivationKind::Filter)
            }
            "position" | "intvelocity" => {
                gain[0] = node.number("kp", 1.)?;
                bias_kind = BiasKind::Affine;
                bias[1] = -gain[0];
                let damping = node.number("kv", 0.)?;
                let ratio = node.number("dampratio", 0.)?;
                if damping < 0.
                    || ratio < 0.
                    || node.attr("kv").is_some() && node.attr("dampratio").is_some()
                {
                    return Err(
                        "Position and integrated velocity require a nonnegative kv or dampratio"
                            .into(),
                    );
                }
                bias[2] = ratio - damping;
                let timeconst = node.number("timeconst", 0.)?;
                if timeconst < 0. {
                    return Err("Actuator timeconst cannot be negative".into());
                }
                if node.tag == "intvelocity" {
                    Some(ActivationKind::Integrator)
                } else if timeconst > 0. {
                    parameters[0] = timeconst;
                    Some(ActivationKind::FilterExact)
                } else {
                    None
                }
            }
            "velocity" => {
                gain[0] = node.number("kv", 1.)?;
                bias_kind = BiasKind::Affine;
                bias[2] = -gain[0];
                None
            }
            "muscle" => {
                let [activation, deactivation] = node.array("timeconst", [0.01, 0.04])?;
                let smoothing = node.number("tausmooth", 0.)?;
                if smoothing < 0. {
                    return Err("Muscle tausmooth cannot be negative".into());
                }
                parameters[0] = if activation >= 0. { activation } else { 0.01 };
                parameters[1] = if deactivation >= 0. {
                    deactivation
                } else {
                    0.04
                };
                parameters[2] = smoothing;
                let range = node.array("range", [0.75, 1.05])?;
                gain = [0.75, 1.05, -1., 200., 0.5, 1.6, 1.5, 1.3, 1.2, 0.];
                for (value, authored) in gain.iter_mut().zip(range) {
                    if authored >= 0. {
                        *value = authored;
                    }
                }
                for (index, key) in ["force", "scale", "lmin", "lmax", "vmax", "fpmax", "fvmax"]
                    .into_iter()
                    .enumerate()
                {
                    let value = &mut gain[index + 2];
                    let authored = node.number(key, *value)?;
                    if authored >= 0. {
                        *value = authored;
                    }
                }
                gain_kind = GainKind::Muscle;
                bias_kind = BiasKind::Muscle;
                bias = gain;
                Some(ActivationKind::Muscle)
            }
            "orientation" => {
                gain_kind = GainKind::So3;
                bias_kind = BiasKind::So3;
                gain[0] = node.number("kp", 1.)?;
                bias[1] = -gain[0];
                let damping = node.number("kv", 0.)?;
                let ratio = node.number("dampratio", 0.)?;
                if damping < 0.
                    || ratio < 0.
                    || node.attr("kv").is_some() && node.attr("dampratio").is_some()
                {
                    return Err("Orientation requires a nonnegative kv or dampratio".into());
                }
                bias[2] = ratio - damping;
                None
            }
            "pid" => {
                gain_kind = GainKind::Pid;
                bias_kind = BiasKind::Affine;
                gain[0] = node.number("ki", 0.)?;
                bias[1] = -node.number("kp", 1.)?;
                let damping = node.number("kv", 0.)?;
                let ratio = node.number("dampratio", 0.)?;
                if damping < 0.
                    || ratio < 0.
                    || node.attr("kv").is_some() && node.attr("dampratio").is_some()
                {
                    return Err("PID requires a nonnegative kv or dampratio".into());
                }
                bias[2] = ratio - damping;
                parameters[0] = if gain[0] != 0. {
                    node.number("imax", 0.)?
                } else {
                    0.
                };
                parameters[1] = node.number("slewmax", 0.)?;
                (gain[0] != 0. || parameters[1] != 0.).then_some(ActivationKind::Pid)
            }
            "dcmotor" => {
                let motor = dcmotor::Parameters::read(
                    node,
                    node.attr("input") == Some("none"),
                    damping[0],
                )?;
                gain = motor.gain;
                bias = motor.bias;
                parameters = motor.dynamics;
                motor_force_range = motor.force_range;
                gain_kind = GainKind::DcMotor;
                bias_kind = BiasKind::DcMotor;
                Some(ActivationKind::DcMotor)
            }
            "general" | "plugin" => {
                gain = node.partial_array("gainprm", gain)?;
                parameters = node.partial_array("dynprm", parameters)?;
                gain_kind = match node.attr("gaintype").unwrap_or("fixed") {
                    "fixed" => GainKind::Fixed,
                    "affine" => GainKind::Affine,
                    "muscle" => GainKind::Muscle,
                    "dcmotor" => GainKind::DcMotor,
                    "so3" => GainKind::So3,
                    "pid" => GainKind::Pid,
                    "user" => GainKind::User,
                    value => return Err(format!("Unsupported actuator gain {value:?}")),
                };
                bias_kind = match node.attr("biastype").unwrap_or("none") {
                    "none" => BiasKind::None,
                    "affine" => BiasKind::Affine,
                    "muscle" => BiasKind::Muscle,
                    "dcmotor" => BiasKind::DcMotor,
                    "so3" => BiasKind::So3,
                    "user" => BiasKind::User,
                    value => return Err(format!("Unsupported actuator bias {value:?}")),
                };
                bias = node.partial_array("biasprm", bias)?;
                match node.attr("dyntype").unwrap_or("none") {
                    "none" => None,
                    "integrator" => Some(ActivationKind::Integrator),
                    "filter" => Some(ActivationKind::Filter),
                    "filterexact" => Some(ActivationKind::FilterExact),
                    "muscle" => Some(ActivationKind::Muscle),
                    "dcmotor" => Some(ActivationKind::DcMotor),
                    "pid" => Some(ActivationKind::Pid),
                    "user" => Some(ActivationKind::User),
                    value => return Err(format!("Unsupported actuator dynamics {value:?}")),
                }
            }
            _ => None,
        };
        Ok(Self {
            gain,
            bias,
            parameters,
            gain_kind,
            bias_kind,
            kind,
            damping,
            motor_force_range,
        })
    }
}

fn numbers(values: &[f64]) -> String {
    values
        .iter()
        .map(f64::to_string)
        .collect::<Vec<_>>()
        .join(" ")
}

fn copy_fields(src: &Attributes, dst: &mut Attributes, keys: &[&str]) {
    for &key in keys {
        if let Some(value) = src.get(key) {
            dst.insert(key.into(), value.clone());
        }
    }
}

impl Parameters {
    // A general actuator reads the control rows left by the class shortcut.
    fn general(&self, node: &Element) -> Attributes {
        let mut a = Attributes::new();
        let gain = match self.gain_kind {
            GainKind::Fixed => "fixed",
            GainKind::Affine => "affine",
            GainKind::Muscle => "muscle",
            GainKind::So3 => "so3",
            GainKind::Pid => "pid",
            GainKind::DcMotor => "dcmotor",
            GainKind::User => "user",
        };
        let bias = match self.bias_kind {
            BiasKind::None => "none",
            BiasKind::Affine => "affine",
            BiasKind::Muscle => "muscle",
            BiasKind::So3 => "so3",
            BiasKind::DcMotor => "dcmotor",
            BiasKind::User => "user",
        };
        let dynamics = match self.kind {
            None | Some(ActivationKind::Plugin) => "none",
            Some(ActivationKind::Filter) => "filter",
            Some(ActivationKind::FilterExact) => "filterexact",
            Some(ActivationKind::Integrator) => "integrator",
            Some(ActivationKind::Muscle) => "muscle",
            Some(ActivationKind::Pid) => "pid",
            Some(ActivationKind::DcMotor) => "dcmotor",
            Some(ActivationKind::User) => "user",
        };
        for (field, value) in [
            ("gaintype", gain),
            ("biastype", bias),
            ("dyntype", dynamics),
        ] {
            a.insert(field.into(), value.into());
        }
        a.insert("gainprm".into(), numbers(&self.gain));
        a.insert("biasprm".into(), numbers(&self.bias));
        a.insert("dynprm".into(), numbers(&self.parameters));
        copy_fields(
            &node.attrs,
            &mut a,
            &[
                "input",
                "inheritrange",
                "actrange",
                "actlimited",
                "velrange",
                "ffrange",
            ],
        );
        match node.tag.as_str() {
            "position" => {
                a.insert("input".into(), "pos".into());
            }
            "velocity" | "intvelocity" => {
                a.insert("input".into(), "vel".into());
            }
            "cylinder" => {
                a.insert("input".into(), "pressure".into());
            }
            "damper" | "adhesion" => {
                a.insert("ctrllimited".into(), "true".into());
            }
            "dcmotor" => {
                a.insert("actearly".into(), "true".into());
                a.insert("actlimited".into(), "false".into());
                if let Some(range) = self.motor_force_range {
                    a.insert("forcerange".into(), numbers(&range));
                }
            }
            _ => {}
        }
        a
    }

    fn shortcut(&self, tag: &str, node: &Element) -> Option<Attributes> {
        let mut a = Attributes::new();
        let g = self.gain;
        let b = self.bias;
        let d = self.parameters;
        match (self.gain_kind, tag) {
            (GainKind::Fixed, "position" | "intvelocity")
            | (GainKind::Pid, "pid")
            | (GainKind::So3, "orientation") => {
                let kp = if tag == "pid" { -b[1] } else { g[0] };
                a.insert("kp".into(), kp.to_string());
                if b[2] != 0. {
                    a.insert(
                        if b[2] < 0. { "kv" } else { "dampratio" }.into(),
                        b[2].abs().to_string(),
                    );
                }
                if tag != "orientation" {
                    copy_fields(&node.attrs, &mut a, &["inheritrange"]);
                }
                if tag == "position" && self.kind == Some(ActivationKind::FilterExact) {
                    a.insert("timeconst".into(), d[0].to_string());
                }
                if tag == "pid" {
                    a.insert("ki".into(), g[0].to_string());
                    a.insert("imax".into(), d[0].to_string());
                    a.insert("slewmax".into(), d[1].to_string());
                    copy_fields(&node.attrs, &mut a, &["input", "velrange", "ffrange"]);
                } else if tag == "orientation" {
                    copy_fields(&node.attrs, &mut a, &["input"]);
                }
            }
            (GainKind::Fixed, "velocity") => {
                a.insert("kv".into(), g[0].to_string());
            }
            (GainKind::Fixed, "adhesion") => {
                a.insert("gain".into(), g[0].to_string());
            }
            (GainKind::Fixed, "cylinder") => {
                a.insert("area".into(), g[0].to_string());
                a.insert("bias".into(), numbers(&b[..3]));
                a.insert("timeconst".into(), d[0].to_string());
            }
            (GainKind::Affine, "damper") => {
                a.insert("kv".into(), (-g[2]).to_string());
            }
            (GainKind::Muscle, "muscle") => {
                a.insert("timeconst".into(), numbers(&d[..2]));
                a.insert("tausmooth".into(), d[2].to_string());
                a.insert("range".into(), numbers(&g[..2]));
                for (key, value) in ["force", "scale", "lmin", "lmax", "vmax", "fpmax", "fvmax"]
                    .into_iter()
                    .zip(&g[2..])
                {
                    a.insert(key.into(), value.to_string());
                }
            }
            (GainKind::DcMotor, "dcmotor") => {
                copy_fields(&node.attrs, &mut a, &["input"]);
                let limit = node.array("forcerange", [0.; 2]).ok()?;
                let torque = if limit[1] > 0.
                    && limit[0] == -limit[1]
                    && node.attr("forcelimited") == Some("true")
                {
                    limit[1]
                } else {
                    0.
                };
                a.insert("resistance".into(), g[0].to_string());
                a.insert("motorconst".into(), g[1].to_string());
                a.insert("saturation".into(), numbers(&[torque, 0., d[1]]));
                a.insert("inductance".into(), numbers(&[0., d[0]]));
                a.insert("cogging".into(), numbers(&b[..3]));
                a.insert(
                    "controller".into(),
                    numbers(&[g[4], g[5], g[6], d[7], d[8], g[7]]),
                );
                a.insert(
                    "thermal".into(),
                    numbers(&[d[2], d[3], 0., g[2], g[3], d[4]]),
                );
                a.insert("lugre".into(), numbers(&[d[5], d[6], b[3], b[4], b[5]]));
            }
            _ => return None,
        }
        Some(a)
    }
}

pub(super) fn register(
    defaults: &mut Defaults,
    parent: &Defaults,
    child: &Element,
) -> Result<(), String> {
    let table = &mut defaults.attributes;
    let mut resolved = child.clone();
    resolved.attrs = table.get(&child.tag).cloned().unwrap_or_default();
    merge(&mut resolved.attrs, child)?;
    let common = table.entry("actuator".into()).or_default();
    let mut mechanical = Attributes::new();
    copy_fields(
        &child.attrs,
        &mut mechanical,
        &[
            "group",
            "gear",
            "cranklength",
            "damping",
            "armature",
            "ctrlrange",
            "ctrllimited",
            "forcerange",
            "forcelimited",
            "actrange",
            "nsample",
            "delay",
            "interp",
            "user",
        ],
    );
    apply_attributes(common, &mechanical);
    if let Some(range) = child.attr("posrange") {
        common.insert("ctrlrange".into(), range.into());
    }
    if child.number("inheritrange", 0.)? > 0.
        && matches!(child.tag.as_str(), "position" | "pid")
        && child.attr("ctrlrange").is_none()
        && child.attr("posrange").is_none()
    {
        common.remove("ctrlrange");
    }
    if child.tag == "intvelocity"
        && child.number("inheritrange", 0.)? > 0.
        && child.attr("actrange").is_none()
    {
        common.remove("actrange");
    }
    resolved.attrs.extend(common.clone());
    if child.tag != "general" {
        resolved.attrs.remove("actlimited");
    }
    // A class has one current control model. Nonmatching shortcuts get
    // their nearest compatible ancestor, even after a sibling overwrote it.
    let rows = Parameters::read(&resolved)?;
    for &tag in ACTUATOR_SHORTCUTS {
        let attrs = if tag == "general" {
            Some(if child.tag == "general" {
                resolved.attrs.clone()
            } else {
                rows.general(&resolved)
            })
        } else if child.tag == tag {
            let mut attrs = resolved.attrs.clone();
            if tag == "cylinder" {
                attrs.remove("diameter");
                attrs.insert("area".into(), rows.gain[0].to_string());
            }
            Some(attrs)
        } else {
            (child.tag == "general")
                .then(|| rows.shortcut(tag, &resolved))
                .flatten()
                .or_else(|| parent.attributes.get(tag).cloned())
        };
        if let Some(mut attrs) = attrs {
            // Store common fields once so clearing an inherited range cannot
            // reveal a stale copy from an earlier shortcut.
            for key in table["actuator"].keys() {
                attrs.remove(key);
            }
            if tag == "pid" {
                attrs.remove("posrange");
            }
            table.insert(tag.into(), attrs);
        } else {
            table.remove(tag);
        }
    }
    Ok(())
}
