// Analytic fields from MuJoCo plugin/sdf (Apache-2.0).
use super::{Compiler, Element, PluginDefinition, Vec3};
use crate::{
    Mesh,
    builtin_plugins::{FIELDS, field_slot},
};
use std::f64::consts::{FRAC_1_SQRT_2, TAU};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Field {
    Bolt(f64),
    Nut(f64),
    Bowl(f64, f64, f64),
    Torus(f64, f64),
    Gear([f64; 5]),
}

impl Compiler<'_> {
    pub(super) fn field(&mut self, node: &Element) -> Result<(String, Field), String> {
        let [plugin] = node.children.as_slice() else {
            return Err("Expected one SDF plugin".into());
        };
        if plugin.tag != "plugin" {
            return Err("Expected SDF plugin".into());
        }
        plugin.check("plugin instance")?;
        let kind = plugin
            .attr("instance")
            .and_then(|k| self.model.plugins.get(k))
            .map(|p| p.kind.as_str())
            .or_else(|| plugin.attr("plugin"))
            .ok_or("Unknown SDF plugin")?
            .to_owned();
        let name = self.plugin_instance(plugin, &kind)?;
        let field = Field::parse(&self.model.plugins[&name])?;
        Ok((name, field))
    }
}

impl Field {
    pub(crate) fn parse(p: &PluginDefinition) -> Result<Self, String> {
        let slot = field_slot(&p.kind).ok_or("Expected SDF plugin")?;
        let keys = FIELDS[slot].1;
        let mut args = match slot {
            0 | 3 => [0.26, 0., 0., 0., 0.],
            1 => [0.4, 1., 0.02, 0., 0.],
            2 => [0., 2.8, 25., 0.2, -1.],
            _ => [0.35, 0.15, 0., 0., 0.],
        };
        for (k, v) in &p.config {
            let index = keys
                .iter()
                .position(|&s| s == k)
                .ok_or_else(|| format!("Unknown SDF attribute {k}"))?;
            args[index] = v
                .parse::<f64>()
                .map_err(|_| format!("Invalid SDF attribute {k}"))?;
        }
        let [a, b, c, d, _] = args;
        if !args.iter().all(|v| v.is_finite())
            || match slot {
                0 | 3 => a <= 0.,
                1 => b <= 0. || a.abs() > b || c <= 0.,
                2 => b <= 0. || c <= 0. || d <= 0.,
                _ => a <= 0. || b <= 0.,
            }
        {
            return Err("Invalid SDF dimensions".into());
        }
        Ok(match slot {
            0 => Self::Bolt(a),
            1 => Self::Bowl(a, b, c),
            2 => Self::Gear(args),
            3 => Self::Nut(a),
            _ => Self::Torus(a, b),
        })
    }

    fn gradient(self, point: Vec3) -> Vec3 {
        if let Self::Torus(major, _) = self {
            let radial = point.xy().norm();
            let offset = radial - major;
            let direction = if radial >= 1e-15 {
                Vec3::new(point.x / radial, point.y / radial, 0.)
            } else {
                Vec3::x()
            };
            return (offset * direction + point.z * Vec3::z())
                / offset.hypot(point.z).max(1e-15);
        }
        let distance = self.distance(point);
        Vec3::from_fn(|axis, _| {
            let mut sample = point;
            sample[axis] += 1e-8;
            (self.distance(sample) - distance) / 1e-8
        })
    }

    pub(crate) fn distance(self, p: Vec3) -> f64 {
        let [x, y, z] = p.into();
        let r = x.hypot(y);
        match self {
            Self::Torus(a, b) => (r - a).hypot(z) - b,
            Self::Bowl(h, a, t) => {
                let w = (a * a - h * h).max(0.).sqrt();
                (if h * r < w * z {
                    (r - w).hypot(z - h)
                } else {
                    (r.hypot(z) - a).abs()
                }) - t
            }
            Self::Nut(a) | Self::Bolt(a) => {
                let angle = y.atan2(x);
                let k = FRAC_1_SQRT_2;
                let radial = r - a;
                let thread =
                    (radial - ((z * 12. - angle / TAU).rem_euclid(1.) - 0.5).abs() / 12.) * k;
                let cone = (z - radial) * k;
                let head = (r * (angle - (angle * 6. / TAU).round() * TAU / 6.).cos() - 0.5)
                    .max((z + 0.25).abs() - 0.25)
                    .max((z + radial - 0.22) * k);
                if matches!(self, Self::Bolt(_)) {
                    head.min(thread.max((z + 0.5).abs() - 0.5).max(-cone - k))
                } else {
                    head.max(-thread.max(-cone - 0.5 * k).min(-cone - 0.05 * k))
                }
            }
            Self::Gear(args) => {
                let a = gear(r, y.atan2(x), args);
                let b = z.abs() - args[3] * 0.5;
                a.max(b).min(0.) + a.max(0.).hypot(b.max(0.))
            }
        }
    }
    fn bounds(self) -> Vec3 {
        let (r, h) = match self {
            Self::Torus(a, b) => (a + b, b),
            Self::Bowl(_, a, t) => (a + t, a + t),
            Self::Nut(_) => (0.6, 1.),
            Self::Bolt(a) => ((1.2 * a).max(0.6), 1.),
            Self::Gear([_, d, n, t, _]) => ((d * 0.625).max((d / 2. + d / n) * 1.05), t * 0.55),
        };
        Vec3::new(r, r, h)
    }
}
fn smooth(a: f64, b: f64, k: f64) -> f64 {
    if k <= 1e-15 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0., 1.);
    b * (1. - h) + a * h - k * h * (1. - h)
}
fn gear(r: f64, angle: f64, [offset, d, n, _, inner]: [f64; 5]) -> f64 {
    let outer = d / 2. + d / n;
    let root = outer - 2.2 * d / n;
    let bore = if inner < 0. {
        root - 0.14 * d
    } else {
        inner / 2.
    };
    if r < bore {
        return bore - r;
    }
    if r > outer + 0.2 {
        return r - outer;
    }
    let pressure = (3.096e-5 * n * n - 6.557e-3 * n + 0.551).cos().acos();
    let base = d * 0.5 * pressure.cos();
    let stride = TAU / n;
    let shift = stride / 2. - 2. * (pressure.tan() - pressure);
    let side = |a: f64| {
        let phi = (a + shift / 2.).rem_euclid(stride) - shift / 2.;
        let wall = phi - stride + shift;
        if base < r {
            wall.max((r * r - base * base).sqrt() - base * (phi + (base / r).acos()))
        } else {
            wall
        }
    };
    let a = r - outer;
    let b = side(angle + offset).max(side(-angle - offset - shift));
    let tooth = a.max(b).max(-smooth(a.max(-b), b.max(-a), 0.0035 * d));
    smooth(r - root, tooth, base - root).max(bore - r)
}

mod marching;

#[derive(Clone, Debug)]
pub(crate) enum Surface {
    Plugin(String, Field),
    Mesh(parry3d_f64::shape::SharedShape),
    Octree(std::rc::Rc<Vec<super::MeshSdfNode>>),
}
impl Surface {
    pub(crate) fn mesh(mesh: &Mesh) -> Result<Self, String> {
        use parry3d_f64::shape::{SharedShape, TriMeshFlags};
        SharedShape::trimesh_with_flags(
            mesh.vertices.iter().copied().map(Into::into).collect(),
            mesh.faces.clone(),
            TriMeshFlags::ORIENTED,
        )
        .map(Self::Mesh)
        .map_err(|e| format!("Invalid SDF mesh: {e}"))
    }
    pub(crate) fn plugin(&self) -> Option<&str> {
        match self {
            Self::Plugin(name, _) => Some(name),
            _ => None,
        }
    }
    pub(crate) fn gradient(&self, p: Vec3) -> Vec3 {
        match self {
            Self::Plugin(_, field) => field.gradient(p),
            Self::Octree(nodes) => super::mesh::mesh_sdf_gradient(nodes, p),
            Self::Mesh(_) => crate::collision::sdf::gradient(&|point| self.distance(point), p),
        }
    }
    pub(crate) fn distance(&self, p: Vec3) -> f64 {
        match self {
            Self::Plugin(_, field) => field.distance(p),
            Self::Octree(nodes) => super::mesh_sdf_distance(nodes, p),
            Self::Mesh(mesh) => {
                // Only the feature query applies oriented face, edge and vertex normals.
                let (proj, _) = mesh.project_local_point_and_get_feature(&p.into());
                let d = (proj.point.coords - p).norm();
                if proj.is_inside { -d } else { d }
            }
        }
    }
}

// Native MJB consumers require a local octree for plugin-free SDF geoms.
// Sample only near the surface after the first two levels. The signed
// distance is Lipschitz, so distant cells cannot contain a crossing.
impl Surface {
    pub(super) fn build_octree(&self, frame: &mut super::MeshFrame) {
        const MAX_DEPTH: i32 = 6;
        const CELLS: usize = 1 << MAX_DEPTH;
        const SIDE: usize = CELLS + 1;
        // All corners and subdivision probes lie on the same dyadic grid.
        struct Samples<'a> {
            field: &'a Surface,
            min: Vec3,
            step: Vec3,
            values: Vec<Option<f64>>,
        }

        impl Samples<'_> {
            fn point(&self, vertex: [usize; 3]) -> Vec3 {
                self.min + self.step.component_mul(&Vec3::from(vertex.map(|i| i as f64)))
            }

            fn distance(&mut self, vertex: [usize; 3]) -> f64 {
                let [x, y, z] = vertex;
                let index = (z * SIDE + y) * SIDE + x;
                if let Some(distance) = self.values[index] {
                    return distance;
                }
                let distance = self.field.distance(self.point(vertex));
                self.values[index] = Some(distance);
                distance
            }
        }

        fn visit(
            samples: &mut Samples<'_>,
            nodes: &mut Vec<super::MeshSdfNode>,
            cells: &mut Vec<([usize; 3], usize)>,
            min: [usize; 3],
            width: usize,
            depth: i32,
        ) -> i32 {
            let corner = |index: usize, stride: usize| {
                std::array::from_fn(|axis| min[axis] + ((index >> axis) & 1) * stride)
            };
            let half = samples.step * (width as f64 * 0.5);
            let center = samples.point(min) + half;
            let index = nodes.len();
            cells.push((min, width));
            nodes.push(super::MeshSdfNode {
                depth,
                children: [-1; 8],
                bounds: [center.x, center.y, center.z, half.x, half.y, half.z],
                coefficients: std::array::from_fn(|i| samples.distance(corner(i, width))),
            });
            if depth < MAX_DEPTH
                && (depth < 2
                    || samples.distance(min.map(|i| i + width / 2)).abs() < half.norm() * 1.5)
            {
                let children = std::array::from_fn(|i| {
                    visit(
                        samples,
                        nodes,
                        cells,
                        corner(i, width / 2),
                        width / 2,
                        depth + 1,
                    )
                });
                nodes[index].children = children;
            }
            index as i32
        }

        // Match fine-grid boundary samples to the adjacent coarse
        // interpolant. Process coarse leaves first so edge constraints
        // already applied to a coarse cell are inherited by its neighbors.
        fn stitch(nodes: &mut [super::MeshSdfNode], cells: &[([usize; 3], usize)]) {
            let cell_index = |[x, y, z]: [usize; 3]| (z * CELLS + y) * CELLS + x;
            let mut owners = vec![0; CELLS.pow(3)];
            let mut leaves = Vec::new();
            for (index, node) in nodes.iter().enumerate() {
                if node.children[0] != -1 {
                    continue;
                }
                leaves.push(index);
                let ([x, y, z], width) = cells[index];
                for z in z..z + width {
                    for y in y..y + width {
                        let start = cell_index([x, y, z]);
                        owners[start..start + width].fill(index);
                    }
                }
            }
            leaves.sort_unstable_by_key(|&index| (nodes[index].depth, index));

            for index in leaves {
                let (min, width) = cells[index];
                for corner in 0..8 {
                    let vertex: [usize; 3] =
                        std::array::from_fn(|axis| min[axis] + ((corner >> axis) & 1) * width);
                    let mut coarse = index;
                    for neighbor in 0..8 {
                        let cell = std::array::from_fn(|axis| {
                            (vertex[axis] + ((neighbor >> axis) & 1))
                                .saturating_sub(1)
                                .min(CELLS - 1)
                        });
                        let owner = owners[cell_index(cell)];
                        if (nodes[owner].depth, owner) < (nodes[coarse].depth, coarse) {
                            coarse = owner;
                        }
                    }
                    if nodes[coarse].depth == nodes[index].depth {
                        continue;
                    }
                    let (origin, width) = cells[coarse];
                    let fractions: [f64; 3] = std::array::from_fn(|axis| {
                        (vertex[axis] - origin[axis]) as f64 / width as f64
                    });
                    let weights = [fractions.map(|t| 1. - t), fractions];
                    nodes[index].coefficients[corner] = nodes[coarse]
                        .coefficients
                        .iter()
                        .enumerate()
                        .map(|(i, value)| {
                            value
                                * (0..3)
                                    .map(|axis| weights[(i >> axis) & 1][axis])
                                    .product::<f64>()
                        })
                        .sum();
                }
            }
        }

        let center = (frame.max + frame.min) * 0.5;
        let half = ((frame.max - frame.min) * 0.55).map(|size| size.max(1e-12));
        let mut samples = Samples {
            field: self,
            min: center - half,
            step: half * (2. / CELLS as f64),
            values: vec![None; SIDE.pow(3)],
        };
        let nodes = std::rc::Rc::make_mut(&mut frame.octree);
        let mut cells = Vec::new();
        visit(&mut samples, nodes, &mut cells, [0; 3], CELLS, 0);
        stitch(nodes, &cells);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Assets, mjb,
        mjcf::{Model, mesh_sdf_distance},
    };

    #[test]
    fn spindle_torus_ray_reports_the_plugin_axis_normal() {
        let assets = Assets::new();
        let xml = r#"<mujoco>
            <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring">
                <config key="radius1" value=".15"/>
                <config key="radius2" value=".25"/>
            </instance></plugin></extension>
            <asset><mesh name="ring"><plugin instance="ring"/></mesh></asset>
            <worldbody><geom type="sdf" mesh="ring"><plugin instance="ring"/></geom></worldbody>
        </mujoco>"#;
        let model = crate::Model::from_xml(xml, &assets).unwrap();
        let mut data = model.make_data().unwrap();
        data.fwd_kinematics().unwrap();
        let origin = [0., 0., 1.];
        let direction = [0., 0., -1.];
        let options = crate::RayOptions::default();
        let hit = data.ray(origin, direction, options).unwrap().unwrap();
        assert!((hit.distance - 0.8).abs() < 1e-6);
        assert!((Vec3::from(hit.normal) - Vec3::new(-0.6, 0., 0.8)).norm() < 1e-6);

        #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
            let mut data = native.make_data().unwrap();
            data.fwd_kinematics().unwrap();
            let expected = data.ray(origin, direction, options).unwrap().unwrap();
            assert!((hit.distance - expected.distance).abs() < 1e-6);
            assert!((Vec3::from(hit.normal) - Vec3::from(expected.normal)).norm() < 1e-6);
        }
    }

    #[test]
    fn analytic_mesh_rejects_asset_and_frame_scaling() {
        for (asset, frame) in [(r#"scale="1 2 1""#, ""), ("", r#"scale="2""#)] {
            let xml = format!(
                r#"<mujoco>
                <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
                <asset><mesh name="ring" {asset}><plugin instance="ring"/></mesh></asset>
                <worldbody><frame {frame}><geom type="sdf" mesh="ring"><plugin instance="ring"/></geom></frame></worldbody>
            </mujoco>"#
            );
            let assets = Assets::new();
            assert!(Model::from_xml(&xml, &assets).is_err());
            #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                let library = crate::native::Library::open_installed().unwrap();
                assert!(
                    library
                        .load_bundle("scaled.xml", xml.as_bytes(), &assets)
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn mesh_field_exports_signed_octree_without_plugin() {
        let mut model=Model::from_xml(r#"<mujoco>
          <asset><mesh name="cube" vertex="-1 -1 -1 1 -1 -1 1 1 -1 -1 1 -1 -1 -1 1 1 -1 1 1 1 1 -1 1 1"/></asset>
          <worldbody><geom type="sdf" mesh="cube"/></worldbody>
        </mujoco>"#,&Assets::new()).unwrap();
        let scene = model.take_scene();
        let mut bytes = mjb::write(&model, &scene).unwrap();
        let decoded = mjb::read(&bytes).unwrap();
        let field = decoded.geoms[0].sdf.as_ref().unwrap();
        assert!(field.plugin().is_none());
        let tree = &decoded.mesh_frames[0].octree;
        let half_size = (model.mesh_frames[0].max - model.mesh_frames[0].min) * 0.55;
        assert_eq!(&tree[0].bounds[3..], half_size.as_slice());
        assert_eq!(tree.iter().map(|node| node.depth).max(), Some(6));
        let [x, y, z, _, _, _] = tree[0].bounds;
        let center = Vec3::new(x, y, z);
        for axis in 0..3 {
            for cell in 1..64 {
                let mut fraction = Vec3::new(0.314, -0.217, 0.471);
                fraction[axis] = cell as f64 / 32. - 1.;
                let point = center + half_size.component_mul(&fraction);
                let offset = Vec3::ith(axis, 1e-8);
                let before = mesh_sdf_distance(tree, point - offset);
                let after = mesh_sdf_distance(tree, point + offset);
                assert!((before - after).abs() < 1e-6, "SDF seam at {point:?}");
            }
        }
        for (p, inside) in [(Vec3::zeros(), true), (Vec3::new(3., 0., 0.), false)] {
            assert_eq!(field.distance(p) < 0., inside);
            assert_eq!(mesh_sdf_distance(tree, p) < 0., inside);
        }
        #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            use crate::{Model as RustModel, backends::native::Model as NativeModel};
            let assets = Assets::new();
            let native_model = NativeModel::from_bytes("cube.mjb", &bytes, &assets).unwrap();
            let rust_model = RustModel::from_bytes("cube.mjb", &bytes, &assets).unwrap();
            let mut native = native_model.make_data().unwrap();
            let mut rust = rust_model.make_data().unwrap();
            native.fwd_kinematics().unwrap();
            rust.fwd_kinematics().unwrap();
            for (origin, expected) in [
                ([3., 0., 0.], Some(2.)),
                ([0., 0., 0.], Some(1.)),
                ([3., 1.2, 0.], None),
            ] {
                let direction = [-1., 0., 0.];
                let options = crate::RayOptions::default();
                let native_hit = native.ray(origin, direction, options).unwrap();
                let rust_hit = rust.ray(origin, direction, options).unwrap();
                for hit in [native_hit, rust_hit] {
                    match (hit, expected) {
                        (Some(hit), Some(distance)) => {
                            assert!((hit.distance - distance).abs() < 1e-5);
                        }
                        (None, None) => {}
                        _ => panic!("Unexpected ray result for {origin:?}: {hit:?}"),
                    }
                }
            }
        }
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let coefficients = image.arrays["oct_coeff"];
        let start = coefficients.as_ptr() as usize - bytes.as_ptr() as usize;
        let end = start + coefficients.len();
        // A positive field has no surface even though the display mesh is unchanged.
        for value in bytes[start..end].chunks_exact_mut(8) {
            value.copy_from_slice(&1.25_f64.to_le_bytes());
        }
        let decoded = mjb::read(&bytes).unwrap();
        let field = decoded.geoms[0].sdf.as_ref().unwrap();
        assert_eq!(field.distance(Vec3::zeros()), 1.25);
    }
}
