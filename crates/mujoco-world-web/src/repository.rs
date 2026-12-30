use crate::{cli::Result, urdf};
use mujoco_core::{Assets, Model};
use mujoco_world::AssetRepository;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub struct Repository {
    repository: AssetRepository,
    root: PathBuf,
}

pub fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|v| v.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
}

pub fn binary(path: &Path) -> bool {
    matches!(extension(path).as_str(), "mjb" | "mjz" | "zip")
}

impl Repository {
    pub fn discover(start: &Path) -> Result<Self> {
        if !start.is_dir() {
            return Err("Repository discovery needs a directory".into());
        }
        let repository = AssetRepository::discover(start)?;
        let root = repository
            .project_root()
            .ok_or("Repository has no project root")?
            .canonicalize()?;
        Ok(Self { repository, root })
    }
    fn local(&self, source: &str) -> Result<PathBuf> {
        if source.contains("://") {
            return Err("Enter a local source path or a configured repository alias".into());
        }
        let path = self
            .root
            .join(source)
            .canonicalize()
            .map_err(|e| format!("{source}: {e}"))?;
        if !path.starts_with(&self.root) {
            return Err("World source is outside the project root".into());
        }
        if !path.is_file() {
            return Err("World path must be a source file or repository alias".into());
        }
        Ok(path)
    }
    pub fn compile(&self, source: &str) -> Result<Vec<u8>> {
        let resolved;
        let entry = if source.starts_with('@') {
            source
        } else {
            resolved = self.local(source)?;
            let path = Path::new(source);
            if binary(path) {
                let model = Model::from_bytes(
                    path.file_name().unwrap().to_str().unwrap(),
                    &fs::read(resolved)?,
                    &Assets::new(),
                )?;
                return Ok(model.to_hermetic_mjb()?);
            }
            if extension(path) == "urdf" {
                let (xml, assets) = urdf::bundle(&resolved, Some(&self.root))?;
                return Ok(Model::from_bytes("model.urdf", &xml, &assets)?.to_hermetic_mjb()?);
            }
            resolved.to_str().ok_or("World path is not UTF-8")?
        };
        let world = self
            .repository
            .load(entry)?
            .compile(0, &Default::default())?;
        let assets = world
            .assets
            .into_iter()
            .map(|(name, data)| (name, data.to_vec()))
            .collect();
        Ok(Model::from_xml(&world.xml, &assets)?.to_hermetic_mjb()?)
    }
}
