//! Apply compile-time visual pruning while preserving geom-derived inertia.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::RangeInclusive,
};

use super::{Compiler, Element, Shape, frame::FramedChild};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GeomUsage {
    Keep,
    InertiaOnly,
    Discard,
}

#[derive(Default)]
pub(super) struct VisualPruning {
    pub(super) geoms: BTreeSet<String>,
    pub(super) meshes: BTreeSet<String>,
    pub(super) materials: BTreeSet<String>,
    pub(super) textures: BTreeSet<String>,
    pub(super) needed_meshes: BTreeSet<String>,
    detach_appearance: bool,
}

impl VisualPruning {
    pub(super) fn read(sections: &BTreeMap<&str, &Element>) -> Self {
        let mut result = Self::default();
        if let Some(contact) = sections.get("contact") {
            for pair in contact.children.iter().filter(|entry| entry.tag == "pair") {
                for attribute in ["geom1", "geom2"] {
                    result.keep(Some("geom"), pair.attr(attribute));
                }
            }
        }
        if let Some(tendon) = sections.get("tendon") {
            for wrap in tendon.children.iter().flat_map(|entry| &entry.children) {
                result.keep(Some("geom"), wrap.attr("geom"));
            }
        }
        if let Some(sensor) = sections.get("sensor") {
            for entry in &sensor.children {
                for attribute in ["geom", "geom1", "geom2"] {
                    result.keep(Some("geom"), entry.attr(attribute));
                }
                result.keep(Some("mesh"), entry.attr("mesh"));
                result.keep(entry.attr("objtype"), entry.attr("objname"));
                result.keep(entry.attr("reftype"), entry.attr("refname"));
            }
        }
        if let Some(custom) = sections.get("custom") {
            for element in custom.children.iter().flat_map(|entry| &entry.children) {
                result.keep(element.attr("objtype"), element.attr("objname"));
            }
        }
        result
    }

    fn keep(&mut self, kind: Option<&str>, name: Option<&str>) {
        let Some(name) = name.filter(|name| !name.is_empty()) else {
            return;
        };
        let names = match kind {
            Some("geom") => &mut self.geoms,
            Some("mesh") => &mut self.meshes,
            Some("material") => &mut self.materials,
            Some("texture") => &mut self.textures,
            _ => return,
        };
        names.insert(name.into());
    }
}

impl Compiler<'_> {
    pub(super) fn configure_visual_pruning(
        &mut self,
        sections: &BTreeMap<&str, &Element>,
    ) -> Result<(), String> {
        let pruning = VisualPruning::read(sections);
        let mut meshes = pruning.meshes.clone();
        self.visual_pruning = Some(pruning);
        let mut removed = false;
        if let Some(worldbody) = sections.get("worldbody") {
            removed = self.collect_visual_meshes(worldbody, "", &mut meshes)?;
        }
        let pruning = self.visual_pruning.as_mut().unwrap();
        if let Some(assets) = sections.get("asset") {
            for asset in &assets.children {
                removed |= match asset.tag.as_str() {
                    "mesh" => !meshes.contains(super::mesh::mesh_name(asset)?),
                    "material" => !asset
                        .attr("name")
                        .is_some_and(|name| pruning.materials.contains(name)),
                    "texture" => !super::texture::texture_name(asset)
                        .is_some_and(|name| pruning.textures.contains(name)),
                    _ => false,
                };
            }
        }
        pruning.needed_meshes = meshes;
        pruning.detach_appearance = removed;
        Ok(())
    }

    pub(super) fn detach_appearance(&self) -> bool {
        self.visual_pruning
            .as_ref()
            .is_some_and(|pruning| pruning.detach_appearance)
    }

    pub(super) fn geom_inertia_groups<'a>(
        &'a self,
        body: &'a Element,
        children: &[FramedChild<'_>],
    ) -> Option<&'a RangeInclusive<i32>> {
        if body.tag == "worldbody" {
            return None;
        }
        let (options, groups) = body
            .source_compiler
            .as_ref()
            .map_or((self.mass_options, &self.inertia_groups), |source| {
                (source.mass, &source.inertia_groups)
            });
        options
            .infers(children.iter().any(|child| child.node.tag == "inertial"))
            .then_some(groups)
    }

    pub(super) fn geom_usage(
        &self,
        node: &Element,
        groups: Option<&RangeInclusive<i32>>,
    ) -> Result<GeomUsage, String> {
        let Some(pruning) = &self.visual_pruning else {
            return Ok(GeomUsage::Keep);
        };
        if node.collision_mask("contype")? != 0
            || node.collision_mask("conaffinity")? != 0
            || node.attr("fluidshape") == Some("ellipsoid")
            || node
                .attr("name")
                .is_some_and(|name| pruning.geoms.contains(name))
        {
            return Ok(GeomUsage::Keep);
        }
        if let Some(groups) = groups
            && groups.contains(&node.parse_integer("group", 0_i32)?)
            && node.attr("type") != Some("plane")
        {
            let has_mass = if node.attr("mass").is_some() {
                node.number("mass", 0.)? != 0.
            } else {
                node.number("density", 1000.)? != 0.
            };
            if has_mass {
                return Ok(GeomUsage::InertiaOnly);
            }
        }
        Ok(GeomUsage::Discard)
    }

    fn collect_visual_meshes(
        &self,
        node: &Element,
        inherited: &str,
        names: &mut BTreeSet<String>,
    ) -> Result<bool, String> {
        let class = node.attr("childclass").unwrap_or(inherited);
        let children = self
            .framed_children(node, class, super::Scale::default())?
            .children;
        let groups = self.geom_inertia_groups(node, &children);
        let mut removed = false;
        for child in children {
            match child.node.tag.as_str() {
                "body" => removed |= self.collect_visual_meshes(child.node, child.class, names)?,
                "geom" | "site" => {
                    let element = self.with_defaults(child.node, child.class)?;
                    let usage = if element.tag == "geom" {
                        self.geom_usage(&element, groups)?
                    } else {
                        GeomUsage::Keep
                    };
                    removed |= usage != GeomUsage::Keep;
                    if let Some(name) = element.attr("mesh").filter(|name| !name.is_empty())
                        && usage != GeomUsage::Discard
                    {
                        names.insert(name.into());
                    }
                }
                _ => {}
            }
        }
        Ok(removed)
    }

    pub(super) fn discard_inertia_meshes(&mut self) {
        let Some(pruning) = &self.visual_pruning else {
            return;
        };
        let mut kept = vec![false; self.model.meshes.len()];
        for shape in self
            .model
            .geoms
            .iter()
            .map(|geom| geom.shape)
            .chain(self.model.sites.iter().map(|site| site.shape))
        {
            if let Shape::Mesh(id) = shape {
                kept[id] = true;
            }
        }
        for name in &pruning.meshes {
            if let Some(&id) = self.meshes.get(name) {
                kept[id] = true;
            }
        }
        let mut next = 0;
        let remap: Vec<_> = kept
            .iter()
            .map(|&keep| {
                keep.then(|| {
                    let id = next;
                    next += 1;
                    id
                })
            })
            .collect();
        fn retain<T>(items: &mut Vec<T>, kept: &[bool]) {
            let mut mask = kept.iter();
            items.retain(|_| *mask.next().unwrap());
        }
        retain(std::rc::Rc::make_mut(&mut self.model.meshes), &kept);
        retain(&mut self.model.mesh_frames, &kept);
        retain(&mut self.model.mesh_attributes, &kept);
        retain(&mut self.mesh_inertias, &kept);
        retain(&mut self.mesh_materials, &kept);
        self.meshes.retain(|_, id| {
            if let Some(index) = remap[*id] {
                *id = index;
                true
            } else {
                false
            }
        });
        self.hulls.clear();
        for shape in self
            .model
            .geoms
            .iter_mut()
            .map(|geom| &mut geom.shape)
            .chain(self.model.sites.iter_mut().map(|site| &mut site.shape))
        {
            if let Shape::Mesh(id) = shape {
                *id = remap[*id].unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Model, ObjectType, TextureRole};

    const MODEL: &str = r#"<mujoco model="pruned appearance">
        <compiler discardvisual="true"/>
        <option timestep=".002" gravity="1.3 -.7 -9.81" density="4" viscosity=".1">
            <flag contact="disable"/>
        </option>
        <default><default class="visual"><geom contype="0" conaffinity="0" group="1"/></default></default>
        <asset>
            <mesh name="mass_mesh" vertex="0 0 0 .21 0 0 0 .17 0 0 0 .13"
                  face="0 2 1 0 1 3 0 3 2 1 2 3"/>
            <mesh name="kept_mesh" vertex="0 0 0 .38 0 0 0 .28 0 0 0 .19"
                  face="0 2 1 0 1 3 0 3 2 1 2 3"/>
            <mesh name="named_mesh" vertex="0 0 0 .31 0 0 0 .25 0 0 0 .18"
                  face="0 2 1 0 1 3 0 3 2 1 2 3"/>
            <texture name="retained_texture" type="2d" builtin="flat" width="2" height="2"/>
            <texture name="discarded_texture" type="2d" builtin="checker" width="2" height="2"/>
            <material name="retained_material" texture="discarded_texture" rgba=".1 .6 .8 1"/>
            <material name="discarded_material" texture="retained_texture"/>
        </asset>
        <worldbody>
            <geom name="base" type="mesh" mesh="kept_mesh" material="retained_material"/>
            <body name="arm" pos="0 0 1">
                <joint name="hinge" axis="1 .4 .2"/>
                <geom name="collision" type="box" size=".11 .19 .07" pos="0 .19 0"
                      mass=".6" material="discarded_material"/>
                <frame pos="0 .22 .1" euler="5 10 17" childclass="visual">
                    <geom name="mass_donor" type="mesh" mesh="mass_mesh" mass=".34"/>
                    <geom name="sensor_target" size=".015" mass="0"/>
                    <geom name="fluid" type="ellipsoid" size=".03 .05 .06" mass="0"
                          fluidshape="ellipsoid"/>
                </frame>
            </body>
        </worldbody>
        <sensor><framepos name="probe" objtype="geom" objname="sensor_target"/></sensor>
        <custom><tuple name="assets">
            <element objtype="material" objname="retained_material"/>
            <element objtype="texture" objname="retained_texture"/>
            <element objtype="mesh" objname="named_mesh"/>
        </tuple></custom>
    </mujoco>"#;

    #[test]
    fn discarded_geom_mesh_preserves_inertia_and_named_references() {
        let assets = Assets::new();
        let model = Model::from_xml(MODEL, &assets).unwrap();
        let bytes = model.to_hermetic_mjb().unwrap();
        let restored = Model::from_bytes("pruned.mjb", &bytes, &assets).unwrap();
        for model in [&model, &restored] {
            let names: Vec<_> = model
                .geoms()
                .iter()
                .map(|geom| geom.name.as_str())
                .collect();
            assert_eq!(names, ["base", "collision", "sensor_target", "fluid"]);
            assert!(model.geoms().iter().all(|geom| geom.material.is_none()));
            assert_eq!(model.meshes().len(), 2);
            assert_eq!(model.materials().len(), 1);
            assert_eq!(model.textures().len(), 1);
            assert_eq!(model.materials()[0].texture(TextureRole::Rgb), None);
            let tuple = model.custom_tuple("assets").unwrap();
            assert_eq!(tuple[0].object_type, ObjectType::Material);
            assert_eq!(tuple[1].object_type, ObjectType::Texture);
            assert_eq!(tuple[2].object_type, ObjectType::Mesh);
            assert_eq!(tuple[0].object_id, 0);
            assert_eq!(tuple[1].object_id, 0);
            assert_eq!(tuple[2].object_id, 1);
        }
        let forced = MODEL.replace(
            "discardvisual=\"true\"",
            "discardvisual=\"true\" inertiafromgeom=\"true\"",
        );
        let error = Model::from_xml(&forced, &assets).err().unwrap();
        assert!(error.contains("would change inertia"), "{error}");

        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let upstream = library
                .load_bundle("pruned.xml", MODEL.as_bytes(), &assets)
                .unwrap();
            let expected_scene = upstream.scene();
            let portable = library.load_mjb(&bytes).unwrap();
            for scene in [&expected_scene, &portable.scene()] {
                assert_eq!(
                    scene
                        .geoms
                        .iter()
                        .map(|geom| geom.name.as_str())
                        .collect::<Vec<_>>(),
                    ["base", "collision", "sensor_target", "fluid"]
                );
                assert_eq!(scene.meshes.len(), 2);
                assert_eq!(scene.custom.tuples[0].1[2].object_id, 1);
                assert_eq!(scene.materials.len(), 1);
                assert_eq!(scene.textures.len(), 1);
            }
            assert!(
                library
                    .load_bundle("forced.xml", forced.as_bytes(), &assets)
                    .is_err()
            );
            let native_bytes = upstream.to_hermetic_mjb().unwrap();
            let imported = Model::from_bytes("imported.mjb", &native_bytes, &assets).unwrap();
            let mut rust = [restored.make_data().unwrap(), imported.make_data().unwrap()];
            let mut native = [upstream.make_data().unwrap(), portable.make_data().unwrap()];
            for data in &mut rust {
                data.qpos_mut()[0] = 0.25;
                data.qvel_mut()[0] = -0.3;
            }
            for data in &mut native {
                data.qpos_mut()[0] = 0.25;
                data.qvel_mut()[0] = -0.3;
            }
            let compare = |actual: &[f64], expected: &[f64]| {
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() < 1e-8, "{a} vs {b}");
                }
            };
            for _ in 0..25 {
                for data in &mut native {
                    data.step();
                }
                compare(native[1].qacc(), native[0].qacc());
                for data in &mut rust {
                    data.step().unwrap();
                    compare(data.qacc(), native[0].qacc());
                    compare(data.qpos(), native[0].qpos());
                    compare(data.sensordata(), native[0].sensordata());
                }
            }
        }
    }

    #[test]
    fn discarded_assets_can_be_absent_from_the_bundle() {
        let source = r#"<mujoco>
            <compiler discardvisual="true"/>
            <asset>
                <mesh name="art" file="missing.obj"/>
                <texture name="paint" type="2d" file="missing.png"/>
                <material name="paint" texture="paint"/>
            </asset>
            <worldbody>
                <geom type="mesh" mesh="art" material="paint" contype="0" conaffinity="0"/>
                <body><freejoint/><geom size=".2" material="paint"/></body>
            </worldbody>
        </mujoco>"#;
        let assets = Assets::new();
        let model = Model::from_xml(source, &assets).unwrap();
        assert_eq!(model.geoms().len(), 1);
        assert!(model.meshes().is_empty());
        assert!(model.textures().is_empty());
        assert!(model.materials().is_empty());
        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let native = library
                .load_bundle("without-assets.xml", source.as_bytes(), &assets)
                .unwrap();
            assert_eq!(native.scene().geoms.len(), 1);
            assert!(native.scene().meshes.is_empty());
        }
    }

    #[test]
    fn appearance_links_survive_when_all_objects_are_retained() {
        let source = r#"<mujoco>
            <compiler discardvisual="true"/>
            <asset>
                <texture name="paint" type="2d" builtin="flat" width="2" height="2"/>
                <material name="color" texture="paint"/>
            </asset>
            <worldbody><geom size=".2" material="color"/></worldbody>
            <custom><tuple name="keep">
                <element objtype="material" objname="color"/>
                <element objtype="texture" objname="paint"/>
            </tuple></custom>
        </mujoco>"#;
        let assets = Assets::new();
        let model = Model::from_xml(source, &assets).unwrap();
        assert_eq!(model.geoms()[0].material, Some(0));
        assert_eq!(model.materials()[0].texture(TextureRole::Rgb), Some(0));
        #[cfg(feature = "native-bindings")]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let native = library
                .load_bundle("retained.xml", source.as_bytes(), &assets)
                .unwrap();
            let scene = native.scene();
            assert_eq!(scene.geoms[0].material, Some(0));
            assert_eq!(scene.materials[0].texture(TextureRole::Rgb), Some(0));
        }
    }
}
