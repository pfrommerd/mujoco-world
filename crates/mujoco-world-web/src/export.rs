use crate::{
    cli::{Format, Result},
    repository::{binary, extension},
    urdf,
};
use mujoco_core::{Assets, Model};
use mujoco_world_web::World;
use std::{fs, path::Path};

pub static SITE: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/assets.rs"));

pub fn check_site() -> Result<()> {
    if SITE.is_empty() {
        return Err(
            "Missing embedded viewer. Run the release build described in docs/web-viewer.md".into(),
        );
    }
    Ok(())
}

fn assets(root: &Path, folder: &Path, files: &mut Assets) -> Result<()> {
    if folder.symlink_metadata()?.file_type().is_symlink() {
        return Err("Bundle assets cannot be symlinks".into());
    }
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() {
            assets(root, &path, files)?
        } else if kind.is_file() {
            let name = path
                .strip_prefix(root)?
                .to_str()
                .ok_or("Invalid asset filename")?
                .replace('\\', "/");
            files.insert(name, fs::read(path)?);
        } else {
            return Err(format!("Expected regular asset: {}", path.display()).into());
        }
    }
    Ok(())
}

pub fn write(world: &Path, output: &Path, format: Format, seed: u64) -> Result<()> {
    check_site()?;
    let world = world.canonicalize()?;
    if output.try_exists()? || output.is_symlink() {
        return Err("Output already exists".into());
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if parent.canonicalize()?.starts_with(&world) {
        return Err("Export destination must be outside the world bundle".into());
    }
    let (entry, model, files) = if world.is_file() && binary(&world) {
        (
            world
                .file_name()
                .unwrap()
                .to_str()
                .ok_or("Invalid model name")?,
            fs::read(&world)?,
            Assets::new(),
        )
    } else if world.is_file() && extension(&world) == "urdf" {
        let (xml, files) = urdf::bundle(&world, None)?;
        ("model.urdf", xml, files)
    } else {
        let path = world.join("model.xml");
        if !path.symlink_metadata()?.is_file() {
            return Err("Expected regular model.xml".into());
        }
        let mut files = Assets::new();
        let folder = world.join("assets");
        if folder.try_exists()? || folder.is_symlink() {
            assets(&world, &folder, &mut files)?
        }
        ("model.xml", fs::read(path)?, files)
    };
    let (entry, model) = match format {
        Format::Mjb => (
            "model.mjb",
            Model::from_bytes(entry, &model, &files)?.to_hermetic_mjb()?,
        ),
        Format::Mjz if entry.ends_with(".xml") || entry.ends_with(".urdf") => {
            ("model.mjz", mujoco_world::pack_mjz(&model, &files)?)
        }
        Format::Mjz if extension(&world) == "mjb" => {
            return Err("MJZ export requires the original model XML and assets".into());
        }
        Format::Mjz => (entry, model),
    };
    let loaded = World::load_bytes(entry, &model, &Assets::new(), "", seed)?;
    let manifest = serde_json::json!({"name":loaded.model.name(),"model":entry,"taskSeed":seed.to_string(),"worldBytes":model.len()});
    fs::create_dir(output)?;
    let result = (|| {
        for &(name, bytes) in SITE {
            let path = output.join(name);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, bytes)?;
        }
        fs::write(output.join("LICENSE"), include_bytes!("../../../LICENSE"))?;
        fs::write(output.join("NOTICE"), include_bytes!("../../../NOTICE"))?;
        fs::create_dir(output.join("world"))?;
        fs::write(output.join("world").join(entry), model)?;
        fs::write(output.join("world.json"), serde_json::to_vec(&manifest)?)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(output);
    }
    result
}
