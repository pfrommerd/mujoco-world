use std::collections::BTreeSet;

use super::{Compiler, Element, Geom, Softness};

pub(crate) const DISABLE_CONTACT: i32 = 1 << 4;
pub(crate) const DISABLE_FILTER_PARENT: i32 = 1 << 10;
pub(crate) const ENABLE_OVERRIDE: i32 = 1;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ContactMaterial {
    pub dimension: u32,
    pub softness: Softness,
    pub friction: [f64; 3],
    pub gap: f64,
    pub adhesion: f64,
    pub priority: i32,
    pub solmix: f64,
}

impl From<&Geom> for ContactMaterial {
    fn from(geom: &Geom) -> Self {
        Self {
            dimension: geom.condim,
            softness: geom.softness,
            friction: geom.friction,
            gap: geom.gap,
            adhesion: geom.adhesion,
            priority: geom.priority,
            solmix: geom.solmix,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FlexContact {
    pub masks: [u32; 2],
    pub material: ContactMaterial,
    pub self_collision: i32,
    pub active_layers: i32,
    pub passive: bool,
}

impl FlexContact {
    pub fn overlaps(self, masks: [u32; 2]) -> bool {
        self.masks[0] & masks[1] != 0 || self.masks[1] & masks[0] != 0
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ContactParameters {
    pub dimension: u32,
    pub softness: Softness,
    pub friction: [f64; 5],
    pub gap: f64,
    pub adhesion: f64,
}

impl ContactParameters {
    pub(crate) fn from_geoms(first: &Geom, second: &Geom) -> Self {
        Self::combine(first.into(), second.into())
    }

    pub(crate) fn combine(first: ContactMaterial, second: ContactMaterial) -> Self {
        let expand =
            |[sliding, torsion, rolling]: [f64; 3]| [sliding, sliding, torsion, rolling, rolling];
        let (dimension, mut softness, friction, adhesion) = if first.priority == second.priority {
            let mix = match (first.solmix >= 1e-15, second.solmix >= 1e-15) {
                (true, true) => first.solmix / (first.solmix + second.solmix),
                (false, false) => 0.5,
                (true, false) => 1.,
                (false, true) => 0.,
            };
            (
                first.dimension.max(second.dimension),
                first.softness.blend(second.softness, mix),
                expand(std::array::from_fn(|i| {
                    first.friction[i].max(second.friction[i])
                })),
                first.adhesion + second.adhesion,
            )
        } else {
            let dominant = if first.priority > second.priority {
                first
            } else {
                second
            };
            (
                dominant.dimension,
                dominant.softness,
                expand(dominant.friction),
                dominant.adhesion,
            )
        };
        softness.margin = first.softness.margin + second.softness.margin;
        Self {
            dimension,
            softness,
            friction,
            gap: first.gap + second.gap,
            adhesion,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ExplicitPair {
    pub name: String,
    pub geoms: [usize; 2],
    pub parameters: ContactParameters,
    pub friction_reference: [f64; 2],
}

#[derive(Clone, Debug)]
pub(crate) struct ContactExclude {
    pub name: String,
    pub signature: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct Contacts {
    pub explicit: Vec<ExplicitPair>,
    pub excludes: Vec<ContactExclude>,
    pub enabled: bool,
    pub filter_parent: bool,
    pub impedance_ratio: f64,
    pub elliptic: bool,
    pub overrides: ContactOverride,
}

impl super::Model {
    pub(crate) fn has_surface_velocity(&self) -> bool {
        self.geoms
            .iter()
            .any(|geom| geom.surface_velocity != [0.; 6])
    }

    pub(crate) fn has_adhesion(&self) -> bool {
        self.geoms.iter().any(|geom| geom.adhesion != 0.)
            || self
                .contacts
                .explicit
                .iter()
                .any(|pair| pair.parameters.adhesion != 0.)
    }
}

impl Default for Contacts {
    fn default() -> Self {
        Self {
            explicit: vec![],
            excludes: vec![],
            enabled: true,
            filter_parent: true,
            impedance_ratio: 1.,
            elliptic: false,
            overrides: ContactOverride::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ContactOverride {
    pub enabled: bool,
    pub softness: Softness,
    pub friction: [f64; 5],
}

impl Default for ContactOverride {
    fn default() -> Self {
        Self {
            enabled: false,
            softness: Softness {
                reference: [0.02, 1.],
                impedance: [0.9, 0.95, 0.001, 0.5, 2.],
                margin: 0.,
            },
            friction: [1., 1., 0.005, 0.0001, 0.0001],
        }
    }
}

impl ContactOverride {
    pub fn margin(&self, margin: f64) -> f64 {
        if self.enabled {
            self.softness.margin
        } else {
            margin
        }
    }
}

pub(crate) fn body_signature(a: usize, b: usize) -> u32 {
    ((a.min(b) as u32) << 16) | b.max(a) as u32
}

pub(crate) fn valid_dimension(dimension: u32) -> bool {
    matches!(dimension, 1 | 3 | 4 | 6)
}

impl Compiler<'_> {
    pub(super) fn contacts(&mut self, section: &Element) -> Result<(), String> {
        section.check("")?;
        let (mut pair_names, mut exclude_names) = (BTreeSet::new(), BTreeSet::new());
        for entry in &section.children {
            let name = entry.name();
            match entry.tag.as_str() {
                "pair" => {
                    let node = self.with_defaults(entry, "")?;
                    node.leaf("name geom1 geom2 condim solref solreffriction solimp margin gap friction adhesion")?;
                    if !name.is_empty() && !pair_names.insert(name.clone()) {
                        return Err(format!("Duplicate contact pair {name:?}"));
                    }
                    let geom = |key| {
                        let name = node.required(key)?;
                        self.model
                            .geoms
                            .iter()
                            .position(|geom| !name.is_empty() && geom.name == name)
                            .ok_or_else(|| format!("Unknown contact geom {name:?}"))
                    };
                    let mut geoms = [geom("geom1")?, geom("geom2")?];
                    geoms.sort_by_key(|&id| self.model.geoms[id].body);
                    let dimension = node.integer("condim", 3)?;
                    if !valid_dimension(dimension) {
                        return Err(format!("Invalid contact pair {name:?}"));
                    }
                    let [first, second] = geoms.map(|id| {
                        self.containers
                            .scale(self.geom_containers[&self.model.geoms[id].name])
                    });
                    let scale = first.mean(second);
                    let length = scale.length;
                    let mut friction =
                        node.partial_array("friction", [1., 1., 0.005, 0.0001, 0.0001])?;
                    for coefficient in &mut friction[2..] {
                        *coefficient *= length;
                    }
                    let mut softness = Softness::read(&node, false)?;
                    softness.impedance[2] *= length;
                    softness.margin *= length;
                    let gap = node.number("gap", 0.)? * length;
                    let parameters = ContactParameters {
                        dimension,
                        softness,
                        friction,
                        gap,
                        adhesion: node.number("adhesion", 0.)? * scale.force(1),
                    };
                    self.model.contacts.explicit.push(ExplicitPair {
                        name,
                        geoms,
                        parameters,
                        friction_reference: node.partial_array("solreffriction", [0.; 2])?,
                    });
                }
                "exclude" => {
                    entry.leaf("name body1 body2")?;
                    if !name.is_empty() && !exclude_names.insert(name.clone()) {
                        return Err(format!("Duplicate contact exclusion {name:?}"));
                    }
                    let body = |key| {
                        let name = entry.required(key)?;
                        self.model
                            .bodies
                            .iter()
                            .position(|body| !name.is_empty() && body.name == name)
                            .ok_or_else(|| format!("Unknown contact body {name:?}"))
                    };
                    let (first, second) = (body("body1")?, body("body2")?);
                    self.model.contacts.excludes.push(ContactExclude {
                        name,
                        signature: body_signature(first, second),
                    });
                }
                tag => return Err(format!("Unsupported contact <{tag}>")),
            }
        }
        self.model.contacts.explicit.sort_by_key(|pair| {
            let [first, second] = pair.geoms.map(|geom| self.model.geoms[geom].body);
            body_signature(first, second)
        });
        self.model
            .contacts
            .excludes
            .sort_by_key(|exclude| exclude.signature);
        Ok(())
    }
}
