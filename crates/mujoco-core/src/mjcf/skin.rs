use std::collections::BTreeSet;

use super::{
    Bundle, Compiler, Element, Quaternion, Scale, UnitQuaternion, Vec3, bundle_asset_path,
};
use crate::{Skin, SkinBone};

pub(super) fn inline_files(root: &mut Element, assets: &Bundle<'_>) -> Result<(), String> {
    let mut skins = Vec::new();
    if let Some(deformable) = root
        .children
        .iter_mut()
        .find(|node| node.tag == "deformable")
    {
        let entries = std::mem::take(&mut deformable.children);
        for entry in entries {
            if entry.tag == "skin" {
                skins.push(entry);
            } else {
                deformable.children.push(entry);
            }
        }
    }
    if !skins.is_empty() {
        let index = match root.children.iter().position(|node| node.tag == "asset") {
            Some(index) => index,
            None => {
                root.children.push(Element {
                    tag: "asset".into(),
                    ..Element::default()
                });
                root.children.len() - 1
            }
        };
        root.children[index].children.extend(skins);
    }

    let compiler = root.children.iter().find(|node| node.tag == "compiler");
    let directory = |key| {
        compiler
            .and_then(|node| node.attr(key))
            .unwrap_or_default()
            .to_owned()
    };
    let strip = compiler.map_or(Ok(false), |node| node.boolean("strippath", false))?;
    let asset_dir = directory("assetdir");
    let mesh_dir = directory("meshdir");
    let Some(section) = root.children.iter_mut().find(|node| node.tag == "asset") else {
        return Ok(());
    };
    for node in section
        .children
        .iter_mut()
        .filter(|node| node.tag == "skin")
    {
        let Some(file) = node.attrs.remove("file").filter(|file| !file.is_empty()) else {
            continue;
        };
        if !node.children.is_empty()
            || ["vertex", "texcoord", "face"]
                .iter()
                .any(|attr| node.attr(attr).is_some())
        {
            return Err("Skin specifies both a file and inline data".into());
        }
        let basename = file.rsplit(['/', '\\']).next().unwrap_or("");
        let (stem, extension) = basename
            .rsplit_once('.')
            .ok_or("Skin file has no extension")?;
        if !extension.eq_ignore_ascii_case("skn") {
            return Err(format!("Unsupported skin file {file:?}"));
        }
        let find =
            |dir| bundle_asset_path(assets, &root.directory, &node.directory, dir, strip, &file);
        let path = find(&asset_dir).or_else(|_| find(&mesh_dir))?;
        node.attrs
            .entry("name".into())
            .or_insert_with(|| stem.to_owned());
        read_file(node, &assets.bytes(&path)).map_err(|error| format!("{path}: {error}"))?;
        node.skin_from_file = true;
    }
    Ok(())
}

impl Compiler<'_> {
    pub(super) fn skins(&mut self, assets: &Element) -> Result<(), String> {
        let mut names = BTreeSet::new();
        for node in assets.children.iter().filter(|node| node.tag == "skin") {
            node.check("name group rgba inflate material vertex texcoord face")?;
            let name = node.required("name")?;
            if name.is_empty() || !names.insert(name) {
                return Err(format!("Invalid or repeated skin name {name:?}"));
            }
            let mut skin = Skin {
                name: name.into(),
                group: node.integer("group", 0)?,
                rgba: node
                    .partial_array("rgba", [0.5, 0.5, 0.5, 1.])?
                    .map(|value| value as f32),
                inflate: node.number("inflate", 0.)? as f32,
                material: self.material_id(node.attr("material"))?,
                vertices: vectors::<3, f32>(node.required("vertex")?)?,
                texcoords: vectors::<2, f32>(node.attr("texcoord").unwrap_or_default())?,
                triangles: vectors::<3, usize>(node.required("face")?)?,
                bones: Vec::new(),
            };
            let nvert = skin.vertices.len();
            if skin.group > 5
                || nvert == 0
                || skin.triangles.is_empty()
                || (!skin.texcoords.is_empty() && skin.texcoords.len() != nvert)
                || skin.triangles.iter().flatten().any(|&id| id >= nvert)
            {
                return Err(format!("Invalid geometry or group for skin {name:?}"));
            }
            let mut totals = vec![0_f32; nvert];
            let mut gauge: Option<Scale> = None;
            for bone in &node.children {
                if bone.tag != "bone" {
                    return Err(format!("Invalid <{}> in skin", bone.tag));
                }
                bone.leaf("body bindpos bindquat vertid vertweight")?;
                let body_name = bone.required("body")?;
                let body = self
                    .model
                    .bodies
                    .iter()
                    .position(|body| body.name == body_name)
                    .ok_or_else(|| format!("Unknown body {body_name:?} in skin"))?;
                let [bind_position] = vectors::<3, f32>(bone.required("bindpos")?)?
                    .try_into()
                    .map_err(|_| "Invalid skin bind position")?;
                let [[w, x, y, z]]: [[f32; 4]; 1] = vectors::<4, f32>(bone.required("bindquat")?)?
                    .try_into()
                    .map_err(|_| "Invalid skin bind quaternion")?;
                let bind = UnitQuaternion::try_new(
                    Quaternion::new(w as f64, x as f64, y as f64, z as f64),
                    1e-15,
                )
                .unwrap_or_else(UnitQuaternion::identity);
                let rotation = bind.quaternion();
                let bind_quaternion =
                    [rotation.w, rotation.i, rotation.j, rotation.k].map(|value| value as f32);
                let ids = list::<usize>(bone.required("vertid")?)?;
                let weights = list::<f32>(bone.required("vertweight")?)?;
                if ids.is_empty() || ids.len() != weights.len() {
                    return Err("Skin bone requires one weight per influenced vertex".into());
                }
                let weights: Vec<_> = ids.into_iter().zip(weights).collect();
                for &(id, weight) in &weights {
                    *totals
                        .get_mut(id)
                        .ok_or("Skin bone index is out of bounds")? += weight;
                }
                let container = self.body_containers.get(body_name).copied().unwrap_or(0);
                let current = self.containers.scale(container).rotated(bind.conjugate());
                if let Some(expected) = gauge {
                    if expected.is_uniform() != current.is_uniform()
                        || expected.length != current.length
                        || (!current.is_uniform()
                            && (expected.map() - current.map()).amax() > 1e-6 * expected.length)
                    {
                        return Err("The bones of a skin must have the same scale".into());
                    }
                } else {
                    gauge = Some(current);
                }
                skin.bones.push(SkinBone {
                    body,
                    bind_position,
                    bind_quaternion,
                    weights,
                });
            }
            if totals
                .iter()
                .any(|&weight| !weight.is_finite() || weight <= 1e-15)
            {
                return Err("Every skin vertex must have positive total weight".into());
            }
            let gauge = gauge.ok_or("Skin requires at least one bone")?;
            let scale = |point: [f32; 3]| {
                <[f64; 3]>::from(gauge.point(Vec3::from(point.map(f64::from))))
                    .map(|value| value as f32)
            };
            for bone in &mut skin.bones {
                bone.bind_position = scale(bone.bind_position);
                for (id, weight) in &mut bone.weights {
                    *weight /= totals[*id];
                }
            }
            for point in &mut skin.vertices {
                *point = scale(*point);
            }
            skin.inflate = (f64::from(skin.inflate) * gauge.length) as f32;
            self.model.skins.push(skin);
        }
        Ok(())
    }
}

fn list<T: std::str::FromStr>(text: &str) -> Result<Vec<T>, String> {
    text.split_ascii_whitespace()
        .map(|word| {
            word.parse()
                .map_err(|_| format!("Invalid skin value {word:?}"))
        })
        .collect()
}

fn vectors<const N: usize, T: std::str::FromStr + Copy>(text: &str) -> Result<Vec<[T; N]>, String> {
    let data = list::<T>(text)?;
    if data.len() % N != 0 {
        return Err("Incomplete skin vector".into());
    }
    Ok(data
        .chunks_exact(N)
        .map(|row| row.try_into().unwrap())
        .collect())
}

struct SkinFile<'a>(&'a [u8]);

impl<'a> SkinFile<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], String> {
        let (data, tail) = self
            .0
            .split_at_checked(length)
            .ok_or("Truncated SKN file")?;
        self.0 = tail;
        Ok(data)
    }

    fn count(&mut self) -> Result<usize, String> {
        let value = i32::from_le_bytes(self.take(4)?.try_into().unwrap());
        usize::try_from(value).map_err(|_| "Negative SKN size".into())
    }

    fn array(&mut self, count: usize, components: usize, float: bool) -> Result<String, String> {
        let length = count
            .checked_mul(components * 4)
            .ok_or("SKN array is too large")?;
        Ok(self
            .take(length)?
            .chunks_exact(4)
            .map(|bytes| {
                let bytes = bytes.try_into().unwrap();
                if float {
                    f32::from_le_bytes(bytes).to_string()
                } else {
                    i32::from_le_bytes(bytes).to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(" "))
    }
}

fn read_file(node: &mut Element, bytes: &[u8]) -> Result<(), String> {
    let mut file = SkinFile(bytes);
    let vertices = file.count()?;
    let texcoords = file.count()?;
    let triangles = file.count()?;
    let bones = file.count()?;
    node.attrs
        .insert("vertex".into(), file.array(vertices, 3, true)?);
    node.attrs
        .insert("texcoord".into(), file.array(texcoords, 2, true)?);
    node.attrs
        .insert("face".into(), file.array(triangles, 3, false)?);
    for _ in 0..bones {
        let name = file.take(40)?;
        let name = name[..39].split(|&byte| byte == 0).next().unwrap();
        let body = std::str::from_utf8(name)
            .map_err(|_| "Invalid SKN bone name")?
            .to_owned();
        let bindpos = file.array(1, 3, true)?;
        let bindquat = file.array(1, 4, true)?;
        let entries = file.count()?;
        node.children.push(Element {
            tag: "bone".into(),
            attrs: [
                ("body".into(), body),
                ("bindpos".into(), bindpos),
                ("bindquat".into(), bindquat),
                ("vertid".into(), file.array(entries, 1, false)?),
                ("vertweight".into(), file.array(entries, 1, true)?),
            ]
            .into(),
            ..Element::default()
        });
    }
    if !file.0.is_empty() {
        return Err("Trailing data in SKN file".into());
    }
    Ok(())
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, SkinVertex};

    const INLINE: &str = r#"<skin name="inline" group="2" inflate=".003" material="fabric"
                              vertex="0 0 0 .2 0 0 0 .25 0 .2 .25 .08"
                              texcoord="0 0 1 0 0 1 1 1" face="0 1 2 1 3 2">
              <bone body="carrier" bindpos=".03 .01 .04" bindquat="1 0 0 .15" vertid="0 1 2" vertweight="2 3 4"/>
              <bone body="leaf" bindpos=".11 .07 .02" bindquat="1 .08 0 0" vertid="1 2 3" vertweight="1 2 3"/>
            </skin>"#;

    fn binary_skin() -> Vec<u8> {
        let mut bytes = Vec::new();
        for size in [4_i32, 4, 2, 2] {
            bytes.extend(size.to_le_bytes());
        }
        for value in [0., 0., 0., 0.2_f32, 0., 0., 0., 0.25, 0., 0.2, 0.25, 0.08] {
            bytes.extend(value.to_le_bytes());
        }
        for value in [0., 0., 1., 0., 0., 1., 1., 1_f32] {
            bytes.extend(value.to_le_bytes());
        }
        for index in [0_i32, 1, 2, 1, 3, 2] {
            bytes.extend(index.to_le_bytes());
        }
        for (body, bind, ids, weights) in [
            (
                "carrier",
                [0.03, 0.01, 0.04, 1., 0., 0., 0.15_f32],
                [0_i32, 1, 2],
                [2., 3., 4_f32],
            ),
            (
                "leaf",
                [0.11, 0.07, 0.02, 1., 0.08, 0., 0.],
                [1, 2, 3],
                [1., 2., 3.],
            ),
        ] {
            let mut name = [0; 40];
            name[..body.len()].copy_from_slice(body.as_bytes());
            bytes.extend(name);
            for value in bind {
                bytes.extend(value.to_le_bytes());
            }
            bytes.extend(3_i32.to_le_bytes());
            for id in ids {
                bytes.extend(id.to_le_bytes());
            }
            for weight in weights {
                bytes.extend(weight.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn skinned_surfaces_match_native_after_hermetic_mjb_transfer() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        for (scaled, attached) in [(false, false), (true, false), (false, true)] {
            let frame = if scaled { "scale=\"1.4\"" } else { "" };
            let module = format!(
                r#"<mujoco model="module">
              <compiler fusestatic="true"/>
              <asset>
                <material name="fabric" rgba=".2 .4 .7 .8"/>
                {INLINE}
                <skin file="parts/cloth.skn" inflate=".006"/>
              </asset>
              <deformable>{}</deformable>
              <worldbody><frame {frame}>
                <body name="carrier" pos=".08 -.11 .3" euler="7 14 -9">
                  <geom size=".04"/>
                  <body name="leaf" pos=".14 .03 .02" euler="-10 4 17">
                    <joint name="hinge" axis="0 1 0"/>
                    <geom size=".06"/>
                  </body>
                </body>
              </frame></worldbody>
            </mujoco>"#,
                INLINE
                    .replace("name=\"inline\"", "name=\"deformable\"")
                    .replace("material=\"fabric\"", "")
            );
            let entry = "robot/model.xml";
            let mut assets = Assets::from([("robot/parts/cloth.skn".into(), binary_skin())]);
            let xml = if attached {
                assets.insert("robot/module.xml".into(), module.into_bytes());
                r#"<mujoco><asset><model file="module.xml"/></asset>
                    <worldbody><attach model="module" body="carrier" prefix="copy/"/></worldbody>
                </mujoco>"#
                    .to_owned()
            } else {
                module
            };
            let native = library.load_bundle(entry, xml.as_bytes(), &assets).unwrap();
            let rust = Model::from_bytes(entry, xml.as_bytes(), &assets).unwrap();
            let bytes = rust.to_hermetic_mjb().unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            drop(assets);
            let native_export = library.load_mjb(&bytes).unwrap();
            let restored = Model::from_bytes("rust.mjb", &bytes, &Assets::new()).unwrap();
            let imported = Model::from_bytes("native.mjb", &native_bytes, &Assets::new()).unwrap();
            let scene = native.scene();
            assert_eq!(scene.skins.len(), 3);
            for skins in [
                rust.skins(),
                restored.skins(),
                imported.skins(),
                &native_export.scene().skins,
            ] {
                assert_eq!(skins, scene.skins, "scaled={scaled}, attached={attached}");
            }
            let mut reference = native.make_data().unwrap();
            let mut exported_data = native_export.make_data().unwrap();
            let mut data = rust.make_data().unwrap();
            let mut restored_data = restored.make_data().unwrap();
            let mut imported_data = imported.make_data().unwrap();
            for angle in [0., 0.57, -0.83] {
                for data in [&mut reference, &mut exported_data] {
                    data.qpos_mut()[0] = angle;
                    data.kinematics();
                }
                let expected = reference.reference_skin_vertices();
                for (data, model) in [
                    (&mut data, &rust),
                    (&mut restored_data, &restored),
                    (&mut imported_data, &imported),
                ] {
                    data.qpos_mut()[0] = angle;
                    data.kinematics();
                    let mut actual = Vec::new();
                    let mut buffer = Vec::new();
                    for skin in model.skins() {
                        skin.deform(data.body_poses(), &mut buffer).unwrap();
                        actual.extend_from_slice(&buffer);
                    }
                    compare(&actual, &expected);
                }
                compare(&exported_data.reference_skin_vertices(), &expected);
            }
        }
    }

    fn compare(actual: &[SkinVertex], expected: &[SkinVertex]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            for (a, b) in actual
                .position
                .into_iter()
                .chain(actual.normal)
                .zip(expected.position.into_iter().chain(expected.normal))
            {
                assert!((a - b).abs() < 2e-6, "{actual:?} vs {expected:?}");
            }
        }
    }

    #[test]
    fn inline_skin_bones_follow_replicated_bodies() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = format!(
            r#"<mujoco>
            <compiler fusestatic="true"/>
            <asset><material name="fabric"/>{INLINE}</asset>
            <worldbody><replicate count="2" sep="-" offset=".4 0 0" euler="0 0 25">
                <body name="carrier"><geom size=".04"/>
                  <body name="leaf" pos=".14 .03 .02"><joint name="hinge"/><geom size=".06"/></body>
                </body>
            </replicate></worldbody>
        </mujoco>"#
        );
        let native = library
            .load_bundle("model.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let expected = native.scene();
        assert_eq!(expected.skins.len(), 2);
        assert_eq!(rust.skins(), expected.skins);
        assert_eq!(rust.skins()[1].name, "inline-1");
        assert_eq!(
            library
                .load_mjb(&rust.to_hermetic_mjb().unwrap())
                .unwrap()
                .scene()
                .skins,
            expected.skins
        );
    }
}
