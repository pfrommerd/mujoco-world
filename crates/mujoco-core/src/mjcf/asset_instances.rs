//! Resolve asset instances in geom order, followed by sites, as MuJoCo does.

use std::collections::{BTreeMap, BTreeSet};

use super::{Compiler, Element, Frame, FramedChild, GeomUsage, Matrix3};

type MatrixKey = [u64; 9];

#[derive(Default)]
pub(super) struct AssetInstances {
    entries: Vec<(usize, Matrix3<f64>)>,
    ids: BTreeMap<(usize, MatrixKey), usize>,
}

impl AssetInstances {
    fn plan(count: usize, uses: Vec<(usize, Matrix3<f64>)>) -> Self {
        let mut instances = Self {
            entries: (0..count).map(|id| (id, Matrix3::identity())).collect(),
            ids: BTreeMap::new(),
        };
        let mut seen = vec![false; count];
        for (asset, map) in uses {
            instances
                .ids
                .entry((asset, matrix_key(map)))
                .or_insert_with(|| {
                    if seen[asset] {
                        let id = instances.entries.len();
                        instances.entries.push((asset, map));
                        id
                    } else {
                        seen[asset] = true;
                        instances.entries[asset].1 = map;
                        asset
                    }
                });
        }
        instances
    }

    fn id(&self, asset: usize, map: Matrix3<f64>) -> Result<usize, String> {
        self.ids
            .get(&(asset, matrix_key(map)))
            .copied()
            .ok_or_else(|| "Missing compiled frame asset instance".into())
    }

    fn names(&self, names: &BTreeMap<String, usize>) -> Result<Vec<String>, String> {
        let mut result = vec![String::new(); names.len()];
        for (name, &id) in names {
            result[id].clone_from(name);
        }
        let mut counts = vec![0; names.len()];
        for &(asset, _) in &self.entries[names.len()..] {
            counts[asset] += 1;
            let instance = format!("{}@{}", result[asset], counts[asset]);
            if names.contains_key(&instance) {
                return Err(format!(
                    "Asset instance name {instance:?} is already in use"
                ));
            }
            result.push(instance);
        }
        Ok(result)
    }
}

fn matrix_key(map: Matrix3<f64>) -> MatrixKey {
    std::array::from_fn(|i| {
        let value = map.as_slice()[i];
        if value == 0. { 0 } else { value.to_bits() }
    })
}

#[derive(Default)]
struct AssetUses {
    geom_meshes: Vec<(usize, Matrix3<f64>)>,
    site_meshes: Vec<(usize, Matrix3<f64>)>,
    inertia_meshes: Vec<(usize, Matrix3<f64>)>,
    heightfields: Vec<(usize, Matrix3<f64>)>,
    collision_hulls: BTreeSet<(usize, MatrixKey)>,
}

impl Compiler<'_> {
    pub(super) fn compile_asset_instances(
        &mut self,
        worldbody: Option<&Element>,
        mesh_specs: Vec<Element>,
    ) -> Result<(), String> {
        let mut uses = AssetUses::default();
        if let Some(worldbody) = worldbody
            && (!self.meshes.is_empty() || !self.heightfields.is_empty())
        {
            self.collect_asset_uses(worldbody, &mut uses)?;
        }
        uses.geom_meshes.append(&mut uses.site_meshes);
        if let Some(pruning) = &self.visual_pruning {
            for id in pruning
                .meshes
                .iter()
                .filter_map(|name| self.meshes.get(name).copied())
            {
                if !uses.geom_meshes.iter().any(|&(mesh, _)| mesh == id) {
                    uses.geom_meshes.push((id, Matrix3::identity()));
                }
            }
        }
        uses.geom_meshes.append(&mut uses.inertia_meshes);
        let meshes = AssetInstances::plan(self.meshes.len(), uses.geom_meshes);
        let names = meshes.names(&self.meshes)?;
        for ((asset, map), name) in meshes.entries.iter().zip(names) {
            let need_hull = uses.collision_hulls.contains(&(*asset, matrix_key(*map)));
            self.mesh(&mesh_specs[*asset], name, *map, need_hull)?;
        }
        self.mesh_instances = meshes;

        let heightfields = AssetInstances::plan(self.heightfields.len(), uses.heightfields);
        let names = heightfields.names(&self.heightfields)?;
        let originals = std::mem::take(&mut self.model.heightfields);
        for ((asset, map), name) in heightfields.entries.iter().zip(names) {
            let mut field = originals[*asset].clone();
            field.name = name;
            let axes = [0, 1, 2].map(|axis| {
                let mut lateral = map.column(axis).into_owned();
                lateral[axis] = 0.;
                if lateral == super::Vec3::zeros() {
                    map[(axis, axis)]
                } else {
                    map.column(axis).norm()
                }
            });
            for (value, axis) in field.size.iter_mut().zip([0, 1, 2, 2]) {
                *value *= axes[axis];
                if !value.is_finite() || *value <= 0. {
                    return Err(format!(
                        "Invalid scaled heightfield size for {:?}",
                        field.name
                    ));
                }
            }
            self.model.heightfields.push(field);
        }
        self.heightfield_instances = heightfields;
        Ok(())
    }

    fn collect_asset_uses(&self, world: &Element, uses: &mut AssetUses) -> Result<(), String> {
        let mut pending = vec![FramedChild {
            node: world,
            class: "",
            frame: Frame::default(),
            container: 0,
        }];
        while let Some(FramedChild {
            node: element,
            class,
            frame,
            ..
        }) = pending.pop()
        {
            let mut scale = frame.scale;
            if element.tag == "body" {
                scale = scale.rotated(self.pose(element)?.rotation);
            }
            let class = element.attr("childclass").unwrap_or(class);
            let children = self.framed_children(element, class, scale)?.children;
            let inertia_groups = self.geom_inertia_groups(element, &children);
            for framed in children
                .iter()
                .filter(|child| matches!(child.node.tag.as_str(), "geom" | "site"))
            {
                let node = self.with_defaults(framed.node, framed.class)?;
                let usage = if node.tag == "geom" {
                    self.geom_usage(&node, inertia_groups)?
                } else {
                    GeomUsage::Keep
                };
                if usage == GeomUsage::Discard {
                    continue;
                }
                if let Some(name) = node.attr("mesh").filter(|name| !name.is_empty()) {
                    let map = self.asset_map(&node, framed.frame)?;
                    let mesh = self.mesh_id(name)?;
                    if matches!(usage, GeomUsage::Keep)
                        && node.attr("type") == Some("mesh")
                        && (node.tag == "site"
                            || node.collision_mask("contype")? != 0
                            || node.collision_mask("conaffinity")? != 0
                            || node
                                .attr("name")
                                .is_some_and(|name| self.explicit_contact_geoms.contains(name)))
                    {
                        uses.collision_hulls.insert((mesh, matrix_key(map)));
                    }
                    let assets = match (usage, node.tag.as_str()) {
                        (GeomUsage::InertiaOnly, _) => &mut uses.inertia_meshes,
                        (_, "geom") => &mut uses.geom_meshes,
                        _ => &mut uses.site_meshes,
                    };
                    assets.push((mesh, map));
                }
                if node.tag == "geom"
                    && let Some(name) = node.attr("hfield")
                {
                    uses.heightfields.push((
                        self.heightfield_id(name)?,
                        self.asset_map(&node, framed.frame)?,
                    ));
                }
            }
            pending.extend(
                children
                    .into_iter()
                    .rev()
                    .filter(|child| child.node.tag == "body"),
            );
        }
        Ok(())
    }

    fn asset_map(&self, element: &Element, frame: Frame) -> Result<Matrix3<f64>, String> {
        if element.attr("fromto").is_some() {
            return Err(format!(
                "fromto cannot be used with an asset on <{}>",
                element.tag
            ));
        }
        Ok(frame.scale.rotated(self.pose(element)?.rotation).map())
    }

    pub(super) fn mesh_instance(
        &self,
        name: &str,
        element: &Element,
        frame: Frame,
    ) -> Result<usize, String> {
        self.mesh_instances
            .id(self.mesh_id(name)?, self.asset_map(element, frame)?)
    }

    pub(super) fn heightfield_instance(
        &self,
        name: &str,
        element: &Element,
        frame: Frame,
    ) -> Result<usize, String> {
        self.heightfield_instances
            .id(self.heightfield_id(name)?, self.asset_map(element, frame)?)
    }

    fn heightfield_id(&self, name: &str) -> Result<usize, String> {
        self.heightfields
            .get(name)
            .copied()
            .ok_or_else(|| format!("Unknown heightfield {name:?}"))
    }
}
