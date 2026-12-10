use std::collections::BTreeSet;

use super::{Compiler, Element, Model, Softness, values};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Transmission {
    Joint(usize),
    Tendon(usize),
}

impl Transmission {
    pub(crate) fn index(self) -> usize {
        match self {
            Self::Joint(id) | Self::Tendon(id) => id,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SpatialWrap {
    Site(usize),
    Pulley(f64),
    Geom { id: usize, side: Option<usize> },
}

#[derive(Clone, Debug)]
pub(crate) enum TendonPath {
    Fixed(Vec<(usize, f64)>),
    Spatial(Vec<SpatialWrap>),
}

impl TendonPath {
    pub(crate) fn body_ids<'a>(&'a self, model: &'a Model) -> impl Iterator<Item = usize> + 'a {
        let path = match self {
            Self::Fixed(_) => &[][..],
            Self::Spatial(path) => path.as_slice(),
        };
        path.iter().filter_map(move |item| match *item {
            SpatialWrap::Site(id) => Some(model.sites[id].body),
            SpatialWrap::Geom { id, .. } => Some(model.geoms[id].body),
            SpatialWrap::Pulley(_) => None,
        })
    }

    pub(crate) fn columns(&self, model: &Model) -> Vec<usize> {
        let mut columns: Vec<_> = match self {
            Self::Fixed(terms) => terms
                .iter()
                .map(|&(joint, _)| model.joints[joint].dof)
                .collect(),
            Self::Spatial(_) => self
                .body_ids(model)
                .flat_map(|body| model.bodies[body].ancestors.iter().copied())
                .collect(),
        };
        columns.sort_unstable();
        columns.dedup();
        columns
    }

    pub(crate) fn validate(&self, armature: f64) -> Result<(), String> {
        let Self::Spatial(path) = self else {
            return Ok(());
        };
        let mut has_segment = false;
        for (i, item) in path.iter().enumerate() {
            let before = i.checked_sub(1).and_then(|index| path.get(index));
            let after = path.get(i + 1);
            match *item {
                SpatialWrap::Site(id) => {
                    if !before.is_some_and(|item| !matches!(item, SpatialWrap::Pulley(_)))
                        && !after.is_some_and(|item| !matches!(item, SpatialWrap::Pulley(_)))
                    {
                        return Err(
                            "A spatial tendon site requires another site in its branch".into()
                        );
                    }
                    if matches!(after, Some(SpatialWrap::Site(next)) if *next == id) {
                        return Err("Consecutive spatial tendon sites must be distinct".into());
                    }
                    has_segment = true;
                }
                SpatialWrap::Geom { .. } => {
                    if !matches!(before, Some(SpatialWrap::Site(_)))
                        || !matches!(after, Some(SpatialWrap::Site(_)))
                    {
                        return Err("A wrapping geom must be between two tendon sites".into());
                    }
                    if armature != 0. {
                        return Err("Tendon armature requires a path without wrapping geoms".into());
                    }
                }
                SpatialWrap::Pulley(divisor) => {
                    if divisor <= 0.
                        || after.is_none()
                        || matches!(before, Some(SpatialWrap::Pulley(_)))
                    {
                        return Err("Invalid pulley placement or divisor".into());
                    }
                }
            }
        }
        if !has_segment {
            return Err("A spatial tendon requires a path between sites".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Tendon {
    pub name: String,
    pub path: TendonPath,
    pub range: Option<[f64; 2]>,
    pub force_range: Option<[f64; 2]>,
    pub stiffness: [f64; 3],
    pub damping: [f64; 3],
    pub armature: f64,
    pub friction_loss: f64,
    pub spring_range: Option<[f64; 2]>,
    pub limit: Softness,
    pub friction: Softness,
    pub group: u32,
    pub width: f64,
    pub rgba: [f32; 4],
    pub user: Vec<f64>,
}

impl Compiler<'_> {
    pub(super) fn tendons(&mut self, section: &Element) -> Result<(), String> {
        section.check("")?;
        let mut names = BTreeSet::new();
        for entry in &section.children {
            if !matches!(entry.tag.as_str(), "fixed" | "spatial") {
                return Err(format!("Unsupported tendon <{}>", entry.tag));
            }
            let node = self.with_defaults(entry, "")?;
            node.check("name limited range actuatorfrclimited actuatorfrcrange stiffness damping armature frictionloss springlength springyield margin solreflimit solimplimit solreffriction solimpfriction group width rgba user")?;
            let name = node.name();
            if !name.is_empty() && !names.insert(name.clone()) {
                return Err(format!("Duplicate tendon name {name:?}"));
            }
            if node.number("springyield", 0.)? != 0. {
                return Err("Unsupported tendon plasticity".into());
            }
            let path = if entry.tag == "fixed" {
                self.fixed_tendon_path(&node)?
            } else {
                self.spatial_tendon_path(&node)?
            };
            let spring_range = match node
                .attr("springlength")
                .map(values)
                .transpose()?
                .as_deref()
            {
                None | Some([-1.]) | Some([-1., -1.]) => None,
                Some(&[length]) => Some([length; 2]),
                Some(&[lower, upper]) if lower <= upper => Some([lower, upper]),
                _ => return Err(format!("Invalid springlength for tendon {name:?}")),
            };
            let armature = node.number("armature", 0.)?;
            let friction_loss = node.number("frictionloss", 0.)?;
            if armature < 0. || friction_loss < 0. {
                return Err(format!(
                    "Negative armature or frictionloss for fixed tendon {name:?}"
                ));
            }
            path.validate(armature)?;
            self.model.tendons.push(Tendon {
                name,
                path,
                range: self.range(&node, "range", "limited", false)?,
                force_range: self.range(&node, "actuatorfrcrange", "actuatorfrclimited", true)?,
                stiffness: node.partial_array("stiffness", [0.; 3])?,
                damping: node.partial_array("damping", [0.; 3])?,
                armature,
                friction_loss,
                spring_range,
                limit: Softness::read(&node, true)?,
                friction: Softness {
                    reference: node.partial_array("solreffriction", [0.02, 1.])?,
                    impedance: node.partial_array("solimpfriction", [0.9, 0.95, 0.001, 0.5, 2.])?,
                    margin: 0.,
                },
                group: node.integer("group", 0)?,
                width: node.number("width", 0.003)?,
                rgba: node
                    .partial_array("rgba", [0.5, 0.5, 0.5, 1.])?
                    .map(|value| value as f32),
                user: node
                    .attr("user")
                    .map(values)
                    .transpose()?
                    .unwrap_or_default(),
            });
        }
        Ok(())
    }

    fn fixed_tendon_path(&self, node: &Element) -> Result<TendonPath, String> {
        let mut seen = BTreeSet::new();
        let mut terms = Vec::new();
        for wrap in &node.children {
            if wrap.tag != "joint" {
                return Err("A fixed tendon can only wrap scalar joints".into());
            }
            wrap.leaf("joint coef")?;
            let target = wrap.required("joint")?;
            wrap.required("coef")?;
            let joint = self
                .model
                .joint_id(target)
                .filter(|&id| self.model.joints[id].dofs().len() == 1)
                .ok_or_else(|| format!("Fixed tendon requires a scalar joint, got {target:?}"))?;
            if !seen.insert(joint) {
                return Err(format!("Joint {target:?} is repeated in a fixed tendon"));
            }
            terms.push((joint, wrap.number("coef", 1.)?));
        }
        if terms.is_empty() {
            return Err("A fixed tendon requires at least one joint".into());
        }
        Ok(TendonPath::Fixed(terms))
    }

    fn spatial_tendon_path(&self, node: &Element) -> Result<TendonPath, String> {
        let site = |name| {
            self.model
                .site_id(name)
                .filter(|_| !name.is_empty())
                .ok_or_else(|| format!("Unknown tendon site {name:?}"))
        };
        let mut path = Vec::new();
        for wrap in &node.children {
            path.push(match wrap.tag.as_str() {
                "site" => {
                    wrap.leaf("site")?;
                    SpatialWrap::Site(site(wrap.required("site")?)?)
                }
                "pulley" => {
                    wrap.leaf("divisor")?;
                    wrap.required("divisor")?;
                    SpatialWrap::Pulley(wrap.number("divisor", 1.)?)
                }
                "geom" => {
                    wrap.leaf("geom sidesite")?;
                    let name = wrap.required("geom")?;
                    let id = self
                        .model
                        .geoms
                        .iter()
                        .position(|geom| !name.is_empty() && geom.name == name)
                        .ok_or_else(|| format!("Unknown tendon geom {name:?}"))?;
                    if !matches!(
                        self.model.geoms[id].shape,
                        crate::Shape::Sphere | crate::Shape::Cylinder
                    ) {
                        return Err(format!(
                            "Tendon wrapping geom {name:?} must be a sphere or cylinder"
                        ));
                    }
                    SpatialWrap::Geom {
                        id,
                        side: wrap.attr("sidesite").map(site).transpose()?,
                    }
                }
                other => return Err(format!("Unsupported spatial tendon element <{other}>")),
            });
        }
        Ok(TendonPath::Spatial(path))
    }
}
