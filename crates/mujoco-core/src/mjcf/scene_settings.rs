use super::{Element, Geom, Model, SceneStatistics, Shape, Vec3, VisualSettings};
use crate::dynamics::Data;

pub(super) fn visual(section: &Element) -> Result<VisualSettings, String> {
    section.check("")?;
    let mut visual = VisualSettings::default();
    let mut groups = super::BTreeSet::new();
    for group in &section.children {
        if !VisualSettings::is_group(&group.tag)
            || !group.children.is_empty()
            || !groups.insert(group.tag.as_str())
        {
            return Err(format!("Invalid visual <{}>", group.tag));
        }
        for (field, value) in &group.attrs {
            visual.set(&group.tag, field, value)?;
        }
        if visual.global.realtime <= 0. || visual.map.znear <= 0. {
            return Err("Visual realtime and znear must be positive".into());
        }
    }
    Ok(visual)
}

pub(super) fn merge_visual(parent: &mut Element, child: Element) {
    for group in child.children {
        if let Some(target) = parent
            .children
            .iter_mut()
            .find(|node| node.tag == group.tag)
        {
            target.attrs.extend(group.attrs);
        } else {
            parent.children.push(group);
        }
    }
}

impl Model {
    pub(super) fn statistics(&self, authored: Option<&Element>) -> Result<SceneStatistics, String> {
        let mut stats = SceneStatistics::default();
        let poses = self.reference_body_poses();
        let centers = self
            .bodies
            .iter()
            .zip(&poses)
            .map(|(body, pose)| pose.transform_point(&body.inertia.center.into()).coords)
            .collect::<Vec<_>>();
        let mut min = Vec3::repeat(1e10);
        let mut max = Vec3::repeat(-1e10);
        let mut include = |point: Vec3, radius: f64| {
            min = min.inf(&(point - Vec3::repeat(radius)));
            max = max.sup(&(point + Vec3::repeat(radius)));
        };
        let mut body_size = vec![1e-5_f64; self.bodies.len()];
        for (id, body) in self.bodies.iter().enumerate().skip(1) {
            include(poses[id].translation.vector, 0.);
            include(centers[id], 0.);
            for joint in &self.joints[body.joints.clone()] {
                let anchor = poses[id].transform_point(&joint.pos.into()).coords;
                include(anchor, 0.);
                for member in [id, body.parent] {
                    body_size[member] = body_size[member].max((anchor - centers[member]).norm());
                }
            }
        }
        for site in &self.sites {
            include((poses[site.body] * site.pose).translation.vector, 0.);
        }
        for geom in &self.geoms {
            let point = (poses[geom.body] * geom.pose).translation.vector;
            let radius = self.geom_radius(geom);
            if radius > 0. {
                body_size[geom.body] =
                    body_size[geom.body].max(radius + (point - centers[geom.body]).norm());
            }
            let extent = if geom.shape == Shape::Plane {
                let side = geom.size.x.max(geom.size.y);
                if side > 0. { side * 0.1 } else { 0.01 }
            } else {
                radius
            };
            include(point, extent);
        }
        for flex in &self.flexes {
            for edge in &flex.info.edges {
                let [(a, x), (b, y)] = edge.map(|id| flex.vertices[id]);
                let first = poses[a].transform_point(&x.into());
                let second = poses[b].transform_point(&y.into());
                let length = (first - second).norm();
                for body in [a, b] {
                    body_size[body] = body_size[body].max(length);
                }
            }
        }
        stats.center = ((min + max) * 0.5).into();
        if max.x > min.x {
            stats.extent = (max - min).max().max(1e-5);
        }
        if self.bodies.len() > 1 {
            let count = (self.bodies.len() - 1) as f64;
            stats.mean_mass = self
                .bodies
                .iter()
                .skip(1)
                .map(|body| body.inertia.mass)
                .sum::<f64>()
                / count;
            stats.mean_size = body_size[1..].iter().sum::<f64>() / count;
        }
        stats.extent = stats.extent.max(2. * stats.mean_size);
        if self.nv > 0 && authored.is_none_or(|node| node.attr("meaninertia").is_none()) {
            stats.mean_inertia = Data::reference_mean_inertia(self);
        }
        if let Some(node) = authored {
            node.leaf("meaninertia meanmass meansize extent center")?;
            stats.mean_inertia = node.number("meaninertia", stats.mean_inertia)?;
            stats.mean_mass = node.number("meanmass", stats.mean_mass)?;
            stats.mean_size = node.number("meansize", stats.mean_size)?;
            stats.extent = node.number("extent", stats.extent)?;
            stats.center = node.array("center", stats.center)?;
            if stats.extent <= 0. {
                return Err("Statistic extent must be strictly positive".into());
            }
        }
        Ok(stats)
    }

    pub(crate) fn geom_bounds(&self, id: usize) -> ([f64; 6], f64) {
        self.imported_geom_bounds.as_ref().map_or_else(
            || {
                let geom = &self.geoms[id];
                (crate::mjb::geom_aabb(self, geom), self.geom_radius(geom))
            },
            |bounds| bounds[id],
        )
    }

    pub(crate) fn geom_radius(&self, geom: &Geom) -> f64 {
        match geom.shape {
            Shape::Plane => 0.,
            Shape::HeightField(id) => {
                let [x, y, top, base] = self.heightfields[id].size;
                Vec3::new(x, y, top.max(base)).norm()
            }
            Shape::Sphere => geom.size.x,
            Shape::Capsule => geom.size.x + geom.size.y,
            Shape::Ellipsoid => geom.size.max(),
            Shape::Cylinder => geom.size.x.hypot(geom.size.y),
            Shape::Mesh(_) | Shape::Box => geom.size.norm(),
        }
    }
}
