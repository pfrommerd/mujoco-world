use std::collections::BTreeSet;

use super::{Compiler, Element, Geom, Softness};

pub(crate) const DISABLE_CONTACT: i32 = 1 << 4;
pub(crate) const DISABLE_FILTER_PARENT: i32 = 1 << 10;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ContactParameters {
    pub dimension: u32,
    pub softness: Softness,
    pub friction: [f64; 5],
    pub gap: f64,
}

impl ContactParameters {
    pub(crate) fn from_geoms(first: &Geom, second: &Geom) -> Self {
        let expand =
            |[sliding, torsion, rolling]: [f64; 3]| [sliding, sliding, torsion, rolling, rolling];
        let (dimension, mut softness, friction) = if first.priority == second.priority {
            let mix = match (first.solmix >= 1e-15, second.solmix >= 1e-15) {
                (true, true) => first.solmix / (first.solmix + second.solmix),
                (false, false) => 0.5,
                (true, false) => 1.,
                (false, true) => 0.,
            };
            (
                first.condim.max(second.condim),
                first.softness.blend(second.softness, mix),
                expand(std::array::from_fn(|i| {
                    first.friction[i].max(second.friction[i])
                })),
            )
        } else {
            let dominant = if first.priority > second.priority {
                first
            } else {
                second
            };
            (
                dominant.condim,
                dominant.softness,
                expand(dominant.friction),
            )
        };
        softness.margin = first.softness.margin + second.softness.margin;
        Self {
            dimension,
            softness,
            friction,
            gap: first.gap + second.gap,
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
}

impl Default for Contacts {
    fn default() -> Self {
        Self {
            explicit: vec![],
            excludes: vec![],
            enabled: true,
            filter_parent: true,
            impedance_ratio: 1.,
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
                    if !valid_dimension(dimension) || geoms[0] == geoms[1] {
                        return Err(format!("Invalid contact pair {name:?}"));
                    }
                    if node.number("adhesion", 0.)? != 0. {
                        return Err("Unsupported contact pair adhesion".into());
                    }
                    let friction =
                        node.partial_array("friction", [1., 1., 0.005, 0.0001, 0.0001])?;
                    let softness = Softness::read(&node, false)?;
                    let gap = node.number("gap", 0.)?;
                    let parameters = ContactParameters {
                        dimension,
                        softness,
                        friction,
                        gap,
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
