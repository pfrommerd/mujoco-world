use std::collections::BTreeSet;

use super::{Compiler, Element, JointKind, Model, Scale, Softness, values};
use crate::user_data::UserKind;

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
    pub spring_yield: f64,
    pub plastic_address: Option<usize>,
    pub limit: Softness,
    pub friction: Softness,
    pub group: u32,
    pub width: f64,
    pub rgba: [f32; 4],
    pub material: Option<usize>,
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
            node.check("name limited range actuatorfrclimited actuatorfrcrange stiffness damping armature frictionloss springlength springyield margin solreflimit solimplimit solreffriction solimpfriction group width rgba material user")?;
            let name = node.name();
            if !name.is_empty() && !names.insert(name.clone()) {
                return Err(format!("Duplicate tendon name {name:?}"));
            }
            let spring_yield = node.number("springyield", 0.)?;
            if spring_yield < 0. {
                return Err("Invalid springyield for tendon".into());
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
            let plastic_address = (spring_yield > 0.).then(|| {
                let offset = self.model.nplastic;
                self.model.nplastic += 2;
                offset
            });
            let mut tendon = Tendon {
                name,
                path,
                range: self.range(&node, "range", "limited", false)?,
                force_range: self.range(&node, "actuatorfrcrange", "actuatorfrclimited", true)?,
                stiffness: node.partial_array("stiffness", [0.; 3])?,
                damping: node.partial_array("damping", [0.; 3])?,
                armature,
                friction_loss,
                spring_range,
                spring_yield,
                plastic_address,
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
                material: self.material_id(node.attr("material"))?,
            };
            let dimensions = self.scale_tendon(&mut tendon);
            self.tendon_scales.push(dimensions);
            if let Some(target) = node.keyframe_target {
                self.keyframe_targets.insert(
                    target,
                    super::attached_keyframe::Target::Tendon(self.model.tendons.len()),
                );
            }
            self.model.tendons.push(tendon);
            self.authored_user.push(UserKind::Tendon, &node)?;
        }
        Ok(())
    }

    fn scale_tendon(&self, tendon: &mut Tendon) -> (Scale, bool) {
        let (scale, linear) = match &tendon.path {
            TendonPath::Fixed(terms) => (
                self.containers
                    .common_scale(terms.iter().map(|&(id, _)| self.joint_containers[id])),
                terms
                    .iter()
                    .any(|&(id, _)| self.model.joints[id].kind == JointKind::Slide),
            ),
            TendonPath::Spatial(path) => (
                self.containers
                    .common_scale(path.iter().filter_map(|wrap| match *wrap {
                        SpatialWrap::Site(id) => {
                            Some(self.site_containers[&self.model.sites[id].name])
                        }
                        SpatialWrap::Geom { id, .. } => {
                            Some(self.geom_containers[&self.model.geoms[id].name])
                        }
                        SpatialWrap::Pulley(_) => None,
                    })),
                true,
            ),
        };
        let powers = i32::from(linear);
        let coordinate = if linear { scale.length } else { 1. };
        let force_power = 2 - powers;
        let force = scale.force(force_power);
        if let TendonPath::Fixed(terms) = &mut tendon.path {
            for (id, coef) in terms {
                *coef *= coordinate / self.slide_scales.get(id).copied().unwrap_or(1.);
            }
        }
        for range in [&mut tendon.range, &mut tendon.spring_range]
            .into_iter()
            .flatten()
        {
            *range = range.map(|value| value * coordinate);
        }
        if let Some(range) = &mut tendon.force_range {
            *range = range.map(|value| value * force);
        }
        tendon.limit.margin *= coordinate;
        tendon.spring_yield *= coordinate;
        tendon.limit.impedance[2] *= coordinate;
        tendon.friction.impedance[2] *= coordinate;
        tendon.width *= scale.length;
        for (order, (stiffness, damping)) in tendon
            .stiffness
            .iter_mut()
            .zip(&mut tendon.damping)
            .enumerate()
        {
            let factor = scale.force(force_power - (order as i32 + 1) * powers);
            *stiffness *= factor;
            *damping *= factor;
        }
        tendon.armature *= scale.force(force_power - powers);
        tendon.friction_loss *= force;
        (scale, linear)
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

#[cfg(test)]
mod appearance_tests {
    use crate::{Assets, Model, TendonInfo};

    const MODEL: &str = r#"<mujoco model="rope">
        <default>
            <default class="painted"><tendon material="paint" width=".017"/></default>
        </default>
        <asset>
            <texture name="fiber" type="2d" builtin="checker" width="4" height="4"/>
            <material name="paint" texture="fiber" rgba=".2 .4 .6 .7"/>
        </asset>
        <worldbody>
            <site name="a" pos="0 0 1"/>
            <site name="vertical" pos="0 0 1.3"/>
            <site name="far" pos="2 0 1"/>
            <body name="load" pos=".6 .1 1.15">
                <joint name="lift" type="slide" axis="0 0 1"/>
                <geom size=".06" mass="1"/>
                <site name="b"/>
            </body>
        </worldbody>
        <tendon>
            <spatial name="span" class="painted" range="0 .85" margin=".02" solimplimit=".2 .9 .4 .5 2">
                <site site="a"/><site site="b"/>
            </spatial>
            <spatial name="vertical" material="paint" rgba=".6 .3 .2 .8" stiffness="2" springlength="0 .8">
                <site site="a"/><site site="vertical"/>
            </spatial>
            <spatial name="taut" stiffness="2" springlength="0 .8"><site site="a"/><site site="far"/></spatial>
            <spatial name="damped" range="0 .85" damping=".1"><site site="a"/><site site="b"/></spatial>
            <spatial name="driven" range="0 .85"><site site="a"/><site site="b"/></spatial>
            <fixed name="joint_tendon"><joint joint="lift" coef="1"/></fixed>
        </tendon>
        <actuator><motor tendon="driven"/></actuator>
    </mujoco>"#;

    #[test]
    fn tendon_materials_and_hanging_curves_match_native_through_mjb() {
        let assets = Assets::new();
        let model = Model::from_xml(MODEL, &assets).unwrap();
        let check = |tendons: &[TendonInfo]| {
            assert_eq!(tendons[0].material, Some(0));
            assert_eq!(tendons[0].rgba, [0.2, 0.4, 0.6, 0.7]);
            assert_eq!(tendons[0].width, 0.017);
            assert_eq!(tendons[1].material, Some(0));
            assert_eq!(tendons[1].rgba, [0.6, 0.3, 0.2, 0.8]);
            assert_eq!(tendons[2].material, None);
        };
        check(model.tendons());
        let bytes = model.to_hermetic_mjb().unwrap();
        let restored = Model::from_bytes("tendons.mjb", &bytes, &assets).unwrap();
        check(restored.tendons());
        let mut data = restored.make_data().unwrap();
        let points = 29;
        let curve = data.tendon_catenary(0, points).unwrap();
        assert_eq!(curve.len(), points as usize);
        assert!(curve.iter().any(|point| point.z < 0.9));
        assert_eq!(data.tendon_catenary(1, points).unwrap().len(), 3);
        assert_eq!(data.tendon_catenary(2, points).unwrap().len(), 2);
        for id in 3..7 {
            assert!(data.tendon_catenary(id, points).is_none());
        }
        assert!(data.tendon_catenary(0, 2).is_none());
        assert!(data.tendon_limit_impedance(0).is_none());
        data.qpos_mut()[0] = 0.82;
        data.forward().unwrap();
        let limit = data.tendon_limit_impedance(0).unwrap();
        assert!(limit > 0.2 && limit < 0.9);
        data.reset();

        let no_gravity = MODEL.replace(
            "<mujoco model=\"rope\">",
            "<mujoco model=\"rope\"><option><flag gravity=\"disable\"/></option>",
        );
        let disabled = Model::from_xml(&no_gravity, &assets).unwrap();
        assert!(
            disabled
                .make_data()
                .unwrap()
                .tendon_catenary(0, points)
                .is_none()
        );
        let bad_material = MODEL.replace("material=\"paint\"", "material=\"missing\"");
        assert!(Model::from_xml(&bad_material, &assets).is_err());
        let without_appearance = MODEL.replace(
            "<mujoco model=\"rope\">",
            "<mujoco model=\"rope\"><compiler discardvisual=\"true\"/>",
        );
        let pruned = Model::from_xml(&without_appearance, &assets).unwrap();
        assert!(pruned.materials().is_empty());
        assert!(
            pruned
                .tendons()
                .iter()
                .all(|tendon| tendon.material.is_none())
        );
        assert_eq!(
            pruned
                .make_data()
                .unwrap()
                .tendon_catenary(0, points)
                .unwrap(),
            curve,
        );

        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let native = library
                .load_bundle("rope.xml", MODEL.as_bytes(), &assets)
                .unwrap();
            let exported = library.load_mjb(&bytes).unwrap();
            check(&native.scene().tendons);
            check(&exported.scene().tendons);
            let native_bytes = native.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("native.mjb", &native_bytes, &assets).unwrap();
            check(imported.tendons());
            assert!(
                library
                    .load_bundle("bad.xml", bad_material.as_bytes(), &assets)
                    .is_err()
            );
            let mut native = [native.make_data().unwrap(), exported.make_data().unwrap()];
            let mut rust = [data, imported.make_data().unwrap()];
            for height in [0., -0.23, 0.29, 0.82] {
                for data in &mut native {
                    data.qpos_mut()[0] = height;
                    data.forward();
                }
                for data in &mut rust {
                    data.qpos_mut()[0] = height;
                    data.forward().unwrap();
                }
                for id in 0..7 {
                    let expected = native[0].tendon_catenary(id, points);
                    for actual in [
                        rust[0].tendon_catenary(id, points),
                        rust[1].tendon_catenary(id, points),
                        native[1].tendon_catenary(id, points),
                    ] {
                        assert_eq!(
                            actual.as_ref().map(Vec::len),
                            expected.as_ref().map(Vec::len)
                        );
                        if let (Some(actual), Some(expected)) = (actual, &expected) {
                            for (a, b) in actual.iter().zip(expected) {
                                assert!(
                                    (a - b).norm() < 1e-8,
                                    "tendon {id} at {height}: {a:?} vs {b:?}"
                                );
                            }
                        }
                    }
                    let impedance = native[0].tendon_limit_impedance(id);
                    for candidate in [
                        rust[0].tendon_limit_impedance(id),
                        rust[1].tendon_limit_impedance(id),
                        native[1].tendon_limit_impedance(id),
                    ] {
                        match (candidate, impedance) {
                            (None, None) => {}
                            (Some(a), Some(b)) => assert!((a - b).abs() < 1e-10),
                            values => panic!("tendon {id} at {height}: {values:?}"),
                        }
                    }
                }
            }
        }
    }
}
