#[cfg(test)]
use std::io::Cursor;
use std::io::{Read, Seek};

use crate::Assets;

pub(crate) fn find_root<R: Read + Seek>(
    entry: &str,
    archive: &zip::ZipArchive<R>,
) -> Result<String, String> {
    let metadata = archive.metadata();
    for extension in ["xml", "urdf", "mjb"] {
        for root in root_candidates(entry, extension) {
            if let Some(index) = archive.index_for_name(&root)
                && !metadata
                    .entry(index)
                    .map_err(|e| format!("{entry}: {e}"))?
                    .is_dir()
            {
                return Ok(root);
            }
        }
    }
    Err(format!(
        "{entry}: no root MJCF, URDF, or MJB model in archive"
    ))
}

pub(crate) fn root_candidates(entry: &str, extension: &str) -> [String; 4] {
    let filename = entry.rsplit(['/', '\\']).next().unwrap_or(entry);
    let stem = filename.rsplit_once('.').map_or(filename, |(stem, _)| stem);
    [
        format!("model.{extension}"),
        format!("{stem}.{extension}"),
        format!("{stem}/{stem}.{extension}"),
        format!("{stem}/model.{extension}"),
    ]
}

pub(crate) fn mount_path(entry: &str) -> String {
    // MuJoCo identifies archive providers by a lowercase extension. Keep the
    // directory so references outside the archive resolve in the supplied VFS.
    let entry = entry.replace('\\', "/");
    let prefix = &entry[..entry.len() - entry.trim_start_matches('/').len()];
    let mut components = Vec::new();
    for component in entry.split('/') {
        match component {
            "" | "." => {}
            ".." if components.last().is_some_and(|last| *last != "..") => {
                components.pop();
            }
            ".." if !prefix.is_empty() => {}
            _ => components.push(component),
        }
    }
    let path = components.join("/");
    let (stem, extension) = path.rsplit_once('.').unwrap();
    format!("{prefix}{stem}.{}", extension.to_ascii_lowercase())
}

pub(crate) fn open_archive<R: Read + Seek>(
    entry: &str,
    reader: R,
) -> Result<zip::ZipArchive<R>, String> {
    let archive = zip::ZipArchive::new(reader).map_err(|e| format!("{entry}: {e}"))?;
    let metadata = archive.metadata();
    if metadata.has_duplicate_names() {
        return Err(format!("{entry}: repeated archive file name"));
    }
    for i in 0..metadata.len() {
        let member = metadata.entry(i).map_err(|e| format!("{entry}: {e}"))?;
        if member.is_dir() {
            continue;
        }
        let name = member.name().map_err(|e| format!("{entry}: {e}"))?;
        if name.contains(['\\', '\0', ':'])
            || name.split('/').any(|part| matches!(part, "" | "." | ".."))
        {
            return Err(format!("{entry}: invalid archive path {name:?}"));
        }
        if member
            .unix_mode()
            .is_some_and(|mode| mode & 0o170000 == 0o120000)
        {
            return Err(format!("{entry}: symbolic link {name:?} in model archive"));
        }
    }
    Ok(archive)
}

pub(crate) fn read_member<R: Read>(
    entry: &str,
    name: &str,
    member: zip::read::ZipFile<'_, R>,
) -> Result<Vec<u8>, String> {
    let size = usize::try_from(member.size())
        .ok()
        .filter(|&size| size < isize::MAX as usize)
        .ok_or_else(|| format!("{entry}/{name}: file is too large"))?;
    let mut contents = Vec::new();
    // Read one extra byte so an incorrect declared size cannot cause unbounded growth.
    member
        .take(size as u64 + 1)
        .read_to_end(&mut contents)
        .map_err(|e| format!("{entry}/{name}: {e}"))?;
    if contents.len() != size {
        return Err(format!("{entry}/{name}: archive size mismatch"));
    }
    Ok(contents)
}

pub(crate) fn read_named<R: Read + Seek>(
    entry: &str,
    archive: &mut zip::ZipArchive<R>,
    name: &str,
) -> Result<Option<Vec<u8>>, String> {
    match archive.by_name(name) {
        Ok(member) if !member.is_dir() => read_member(entry, name, member).map(Some),
        Ok(_) | Err(zip::result::ZipError::FileNotFound) => Ok(None),
        Err(error) => Err(format!("{entry}/{name}: {error}")),
    }
}

fn file_names<R: Read + Seek>(
    entry: &str,
    archive: &zip::ZipArchive<R>,
) -> Result<std::collections::BTreeSet<String>, String> {
    let metadata = archive.metadata();
    let mut keys = std::collections::BTreeSet::new();
    for index in 0..metadata.len() {
        let member = metadata.entry(index).map_err(|e| format!("{entry}: {e}"))?;
        if !member.is_dir() {
            keys.insert(
                member
                    .name()
                    .map_err(|e| format!("{entry}: {e}"))?
                    .into_owned(),
            );
        }
    }
    Ok(keys)
}

pub(crate) fn urdf_aliases<R: Read + Seek>(
    entry: &str,
    root: &str,
    archive: &mut zip::ZipArchive<R>,
    xml: &[u8],
    supplied: &Assets,
) -> Result<Assets, String> {
    use quick_xml::{Reader, events::Event};

    let mut reader = Reader::from_reader(xml);
    let mut parents: Vec<Vec<u8>> = Vec::new();
    let mut meshes = Vec::new();
    let mut discard_visual = true;
    let mut strip_path = true;
    let mut mesh_dir = None;
    let mut asset_dir = None;
    loop {
        let event = reader
            .read_event()
            .map_err(|e| format!("{entry}/{root}: {e}"))?;
        match event {
            Event::Start(ref node) | Event::Empty(ref node) => {
                let tag = node.name();
                match parents.as_slice() {
                    [] if !tag.as_ref().eq_ignore_ascii_case(b"robot") => return Ok(Assets::new()),
                    [_, extension] if extension == b"mujoco" && tag.as_ref() == b"compiler" => {
                        for (name, flag) in [
                            ("discardvisual", &mut discard_visual),
                            ("strippath", &mut strip_path),
                        ] {
                            if let Some(attr) = node
                                .try_get_attribute(name)
                                .map_err(|e| format!("{entry}/{root}: {e}"))?
                            {
                                *flag = attr
                                    .unescape_value()
                                    .map_err(|e| format!("{entry}/{root}: {e}"))?
                                    != "false";
                            }
                        }
                        for (name, directory) in
                            [("assetdir", &mut asset_dir), ("meshdir", &mut mesh_dir)]
                        {
                            if let Some(attr) = node
                                .try_get_attribute(name)
                                .map_err(|e| format!("{entry}/{root}: {e}"))?
                            {
                                *directory = Some(
                                    attr.unescape_value()
                                        .map_err(|e| format!("{entry}/{root}: {e}"))?
                                        .into_owned(),
                                );
                            }
                        }
                    }
                    [_, link, geom, geometry]
                        if link == b"link"
                            && (geom == b"collision" || geom == b"visual")
                            && geometry == b"geometry"
                            && tag.as_ref() == b"mesh" =>
                    {
                        if let Some(attr) = node
                            .try_get_attribute("filename")
                            .map_err(|e| format!("{entry}/{root}: {e}"))?
                        {
                            let name = attr
                                .unescape_value()
                                .map_err(|e| format!("{entry}/{root}: {e}"))?;
                            meshes.push((name.into_owned(), geom == b"visual"));
                        }
                    }
                    _ => {}
                }
                if matches!(event, Event::Start(_)) {
                    parents.push(tag.as_ref().to_vec());
                }
            }
            Event::End(_) => {
                parents.pop();
            }
            Event::Eof => break,
            _ => {}
        }
    }
    let qualified = |name: &str| {
        name.contains("://")
            || name.starts_with(['/', '\\'])
            || matches!(name.as_bytes(), [letter, b':', ..] if letter.is_ascii_alphabetic())
    };
    let mesh_dir = mesh_dir.or(asset_dir).filter(|dir| qualified(dir));
    let meshes: std::collections::BTreeSet<_> = meshes
        .into_iter()
        .filter(|(_, visual)| !*visual || !discard_visual)
        .filter_map(|(file, _)| {
            let file = if strip_path {
                file.rsplit(['/', '\\']).next().unwrap()
            } else {
                &file
            };
            if qualified(file) {
                Some(file.to_owned())
            } else {
                mesh_dir.as_ref().map(|dir| {
                    let separator = if dir.ends_with(['/', '\\']) { "" } else { "/" };
                    format!("{dir}{separator}{file}")
                })
            }
        })
        .filter(|name| !supplied.contains_key(name))
        .collect();
    let mut assets = Assets::new();
    if meshes.is_empty() {
        return Ok(assets);
    }
    let keys = file_names(entry, archive)?;
    for name in meshes {
        if let Ok(key) = crate::mjb_bundle::resolve_asset_path(
            root,
            &name,
            |key| keys.contains(key),
            keys.iter().map(String::as_str),
        ) && let Some(bytes) = read_named(entry, archive, &key)?
        {
            assets.insert(name, bytes);
        }
    }
    Ok(assets)
}

pub(crate) fn read_binary<R: Read + Seek>(
    entry: &str,
    root: &str,
    archive: &mut zip::ZipArchive<R>,
    supplied: &Assets,
) -> Result<Vec<u8>, String> {
    use std::borrow::Cow;

    let model = read_named(entry, archive, root)?
        .ok_or_else(|| format!("{entry}: missing binary model {root:?}"))?;
    let keys = file_names(entry, archive)?;
    let model = match crate::mjb_bundle::embed_available_textures_from(&model, |path| {
        let Some(key) = crate::mjb_bundle::find_asset_path(
            root,
            path,
            |key| keys.contains(key) || supplied.contains_key(key),
            keys.iter()
                .chain(supplied.keys().filter(|key| !keys.contains(*key)))
                .map(String::as_str),
        )? else {
            return Ok(None);
        };
        if !keys.contains(&key) {
            return Ok(Some(Cow::Borrowed(&supplied[&key])));
        }
        read_named(entry, archive, &key)?
            .map(Cow::Owned)
            .map(Some)
            .ok_or_else(|| format!("{entry}: missing bundled texture {key:?}"))
    })? {
        Cow::Borrowed(_) => model,
        Cow::Owned(embedded) => embedded,
    };
    Ok(model)
}

#[cfg(test)]
pub(crate) fn test_archive<'a>(files: impl IntoIterator<Item = (&'a str, &'a [u8])>) -> Vec<u8> {
    use std::io::Write;
    let mut archive = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, bytes) in files {
        archive
            .start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        archive.write_all(bytes).unwrap();
    }
    archive.finish().unwrap().into_inner()
}

#[cfg(test)]
pub(crate) fn corrupt_test_member(archive: &mut [u8], name: &str) {
    let offset = {
        let mut zip = zip::ZipArchive::new(Cursor::new(&*archive)).unwrap();
        zip.by_name(name).unwrap().data_start().unwrap() as usize
    };
    archive[offset] ^= 0xff;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;

    #[test]
    fn archived_urdf_resolves_external_and_archive_relative_meshes() {
        #[cfg(not(feature = "rust-engine"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let urdf = br#"<robot name="arm with shared resources">
            <mujoco><compiler strippath="false"/></mujoco>
            <link name="world"/>
            <link name="arm">
                <collision name="inside">
                    <geometry><mesh filename="../meshes/tool.obj"/></geometry>
                </collision>
                <collision name="outside">
                    <origin xyz=".5 0 0"/>
                    <geometry><mesh filename="../../robot-assets/base.obj"/></geometry>
                </collision>
                <collision name="package">
                    <origin xyz="1 0 0"/>
                    <geometry><mesh filename="package://shared/collision.obj"/></geometry>
                </collision>
            </link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="arm"/><axis xyz="0 0 1"/>
            </joint>
        </robot>"#;
        let mesh = |x| {
            format!(
                "v 0 0 0\nv {x} 0 0\nv 0 .14 0\nv 0 0 .16\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
            )
            .into_bytes()
        };
        let tool = mesh(0.12);
        let mut archive = test_archive([
            ("arm/model.xml", urdf.as_slice()),
            ("meshes/tool.obj", tool.as_slice()),
            ("shared/collision.obj", b"resource override".as_slice()),
        ]);
        corrupt_test_member(&mut archive, "shared/collision.obj");
        let assets = Assets::from([
            ("workspace/robots/robot-assets/base.obj".into(), mesh(0.18)),
            ("package://shared/collision.obj".into(), mesh(0.21)),
            ("unrelated/base.obj".into(), mesh(0.5)),
        ]);
        let entry = "workspace/robots/arm.mjz";
        #[cfg(feature = "native-bindings")]
        let native = if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
            let library = crate::native::Library::open_installed().unwrap();
            let model = library
                .load_archived_model(entry, &format!("{entry}/arm/model.xml"), &archive, &assets)
                .unwrap();
            Some((library, model))
        } else {
            None
        };
        let model = Model::from_bytes(entry, &archive, &assets).unwrap();
        assert_eq!(model.meshes().len(), 3);
        let binary = model.to_hermetic_mjb().unwrap();
        let imported = Model::from_bytes("arm.mjb", &binary, &Assets::new()).unwrap();
        assert_eq!(imported.meshes().len(), 3);
        let mut rust = model.make_data().unwrap();
        rust.step().unwrap();
        assert!((rust.qvel()[0] + 9.81 * model.timestep()).abs() < 1e-12);
        #[cfg(feature = "native-bindings")]
        if let Some((library, native)) = native {
            let from_native = native.to_hermetic_mjb().unwrap();
            let from_native =
                Model::from_bytes("native.mjb", &from_native, &Assets::new()).unwrap();
            let from_rust = library.load_mjb(&binary).unwrap();
            let mut upstream = native.make_data().unwrap();
            let mut exported = from_rust.make_data().unwrap();
            let mut imported = from_native.make_data().unwrap();
            upstream.step();
            exported.step();
            imported.step().unwrap();
            for (positions, state) in [
                (rust.geom_poses(), rust.qpos()),
                (imported.geom_poses(), imported.qpos()),
                (&exported.geom_poses, exported.qpos()),
            ] {
                assert_eq!(positions.len(), 3);
                for (actual, expected) in positions.iter().zip(&upstream.geom_poses) {
                    assert!(
                        (actual.translation.vector - expected.translation.vector).norm() < 1e-12
                    );
                    assert!(actual.rotation.angle_to(&expected.rotation) < 1e-12);
                }
                assert!((state[0] - upstream.qpos()[0]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn top_level_archives_load_only_model_dependencies() {
        #[cfg(not(feature = "rust-engine"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = br#"<mujoco model="archived arm">
            <asset><mesh name="arm" file="shapes/arm.obj"/></asset>
            <worldbody><body><joint name="slide" type="slide"/>
                <geom type="mesh" mesh="arm"/>
            </body></worldbody>
        </mujoco>"#;
        let urdf = br#"<robot name="archived arm">
            <mujoco><compiler meshdir="shapes"/></mujoco>
            <link name="world"/>
            <link name="arm"><collision><geometry><mesh filename="arm.obj"/></geometry></collision></link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="arm"/><axis xyz="0 0 1"/>
            </joint>
        </robot>"#;
        let mesh =
            b"v 0 0 0\nv .21 0 0\nv 0 .17 0\nv 0 0 .13\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
        let binary = Model::from_xml(
            std::str::from_utf8(xml).unwrap(),
            &Assets::from([("shapes/arm.obj".into(), mesh.to_vec())]),
        )
        .unwrap()
        .to_hermetic_mjb()
        .unwrap();
        for (entry, root, model, mesh_path) in [
            ("arm.mjz", "model.xml", xml.as_slice(), "shapes/arm.obj"),
            (
                "ARM.ZIP",
                "ARM/model.urdf",
                urdf.as_slice(),
                "ARM/shapes/arm.obj",
            ),
            ("arm.mjz", "model.mjb", binary.as_slice(), "shapes/arm.obj"),
        ] {
            let mut archive = test_archive([
                (root, model),
                (mesh_path, mesh.as_slice()),
                ("unrelated.dat", b"outside the model".as_slice()),
            ]);
            corrupt_test_member(&mut archive, "unrelated.dat");
            let model = Model::from_bytes(entry, &archive, &Assets::new()).unwrap();
            assert_eq!(model.name(), "archived arm");
            assert_eq!(model.meshes().len(), 1);
            let image = model.to_hermetic_mjb().unwrap();
            let reloaded = Model::from_bytes("transport.mjb", &image, &Assets::new()).unwrap();
            assert_eq!(reloaded.meshes()[0].vertices, model.meshes()[0].vertices);
            let mut data = reloaded.make_data().unwrap();
            data.step().unwrap();
            assert!((data.qvel()[0] + 9.81 * model.timestep()).abs() < 1e-12);

            #[cfg(feature = "native-bindings")]
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                let library = crate::native::Library::open_installed().unwrap();
                let native_model = if root.ends_with(".mjb") {
                    library.load_mjb(&binary).unwrap()
                } else {
                    library
                        .load_archived_model(
                            "archive.mjz",
                            &format!("archive.mjz/{root}"),
                            &archive,
                            &Assets::new(),
                        )
                        .unwrap()
                };
                let mut native_data = native_model.make_data().unwrap();
                let mut exported = library.load_mjb(&image).unwrap().make_data().unwrap();
                let native_image = native_model.to_hermetic_mjb().unwrap();
                let imported =
                    Model::from_bytes("native.mjb", &native_image, &Assets::new()).unwrap();
                let mut imported = imported.make_data().unwrap();
                native_data.step();
                exported.step();
                imported.step().unwrap();
                for qpos in [data.qpos(), exported.qpos(), imported.qpos()] {
                    assert!(
                        (qpos[0] - native_data.qpos()[0]).abs() < 1e-12,
                        "{entry}/{root}"
                    );
                }
            }
        }
    }

    #[test]
    fn urdf_archive_embeds_meshes_in_a_transportable_mjb() {
        #[cfg(not(feature = "rust-engine"))]
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let urdf = br#"<robot name="archived robot">
            <mujoco><compiler meshdir="package://arm/"/></mujoco>
            <link name="world"/>
            <link name="arm">
                <visual><geometry><mesh filename="package://arm/preview.obj"/></geometry></visual>
                <collision><geometry><mesh filename="package://arm/tetra.obj"/></geometry></collision>
            </link>
            <joint name="slide" type="prismatic">
                <parent link="world"/><child link="arm"/><axis xyz="0 0 1"/>
            </joint>
        </robot>"#;
        let mesh =
            b"v 0 0 0\nv .12 0 0\nv 0 .14 0\nv 0 0 .16\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
        let mut archive = test_archive([
            ("robot/model.urdf", urdf.as_slice()),
            ("robot/tetra.obj", mesh.as_slice()),
            ("robot/preview.obj", mesh.as_slice()),
        ]);
        corrupt_test_member(&mut archive, "robot/preview.obj");
        let model = Model::from_bytes("robot.mjz", &archive, &Assets::new()).unwrap();
        let bytes = model.to_hermetic_mjb().unwrap();
        let reloaded = Model::from_bytes("transport.mjb", &bytes, &Assets::new()).unwrap();
        assert_eq!(reloaded.name(), "archived robot");
        assert_eq!(reloaded.meshes().len(), 1);
        assert_eq!(
            reloaded.joint_qpos(reloaded.joint_id("slide").unwrap()),
            Some(0..1)
        );
        let mut data = reloaded.make_data().unwrap();
        data.step().unwrap();
        assert!(data.qvel()[0] < 0.);
    }
}
