//! Compile JSX worlds into portable MJCF for the upstream MuJoCo engine.
mod jsx;
mod mirror;
mod portable;
mod repository;
mod setup;
mod sources_config;
mod xml;

#[cfg(feature = "python")]
mod python;

pub use jsx::{Kind, Parameter};
pub use portable::pack_mjz;
pub use repository::AssetRepository;

use bytes::Bytes;
use repository::{Sources, resolve_entry};
use serde_json::{Map, Value};
use std::{collections::BTreeMap, path::PathBuf, rc::Rc};

/// An entry file and its mount mapping, ready to inspect or compile.
pub struct Bundle {
    repository: AssetRepository,
    entry: String,
    entry_bytes: Bytes,
    local_root: Option<PathBuf>,
}

/// Portable MJCF, its assets, resolved parameters, and public name paths.
pub struct CompiledWorld {
    pub xml: String,
    pub assets: BTreeMap<String, Bytes>,
    pub parameters: Map<String, Value>,
    pub exports: BTreeMap<String, String>,
    /// Declarative task program, when the TSX entry registers one.
    pub task: Option<Value>,
}

impl AssetRepository {
    /// Read a local or mounted entry file and capture the current mounts.
    pub fn load(&self, source: &str) -> Result<Bundle, String> {
        let (local_root, entry) = resolve_entry(source)?;
        if !setup::is_module(&entry) && !entry.ends_with(".xml") {
            return Err(format!(
                "{entry}: expected a .tsx, .ts, .jsx, .js, or .xml source"
            ));
        }
        let sources = Sources::new(self.mounts.clone(), local_root.clone(), BTreeMap::new())?;
        let entry_bytes = sources.read(&entry)?;
        Ok(Bundle {
            repository: self.clone(),
            entry,
            entry_bytes,
            local_root,
        })
    }
}

impl Bundle {
    /// Inspect the declared parameters without evaluating the world.
    pub fn schema(&self) -> Result<BTreeMap<String, Parameter>, String> {
        if setup::is_module(&self.entry) {
            setup::header(&self.entry, &self.entry_bytes)
        } else {
            Ok(BTreeMap::new())
        }
    }

    /// Compile the retained entry and read its dependencies from the captured mounts.
    pub fn compile(
        &self,
        seed: u64,
        parameters: &Map<String, Value>,
    ) -> Result<CompiledWorld, String> {
        let entry = &self.entry;
        let sources = Rc::new(Sources::new(
            self.repository.mounts.clone(),
            self.local_root.clone(),
            BTreeMap::from([(entry.clone(), Some(self.entry_bytes.clone()))]),
        )?);
        let module = setup::is_module(entry);
        let (world, mut parameters) = if module {
            setup::evaluate(entry, sources.clone(), seed, parameters)?
        } else {
            if !parameters.is_empty() {
                return Err(format!("{entry}: an MJCF file takes no parameters"));
            }
            let mut document = xml::read(entry, &sources)?;
            xml::expand_import(&mut document, &sources)?;
            let exports = setup::xml_exports(&document, sources.clone())?;
            (
                setup::RenderedWorld {
                    document,
                    exports,
                    task: None,
                },
                Map::new(),
            )
        };
        let setup::RenderedWorld {
            document: mut root,
            mut exports,
            mut task,
        } = world;
        let assets = xml::bundle(&mut root, entry, &sources)?;
        portable::embed_metadata(&mut root, module, &mut parameters, &mut exports, &mut task)?;
        let xml = xml::serialize(&root)?;
        Ok(CompiledWorld {
            xml,
            assets,
            parameters,
            exports,
            task,
        })
    }
}
