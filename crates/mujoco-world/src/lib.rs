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
use std::{
    collections::BTreeMap,
    path::PathBuf,
    rc::Rc,
    sync::{Arc, Mutex},
};

/// Files read through a bundle's mounts (missing files as `None`), kept across compiles,
/// and the bytes held by large entries.
type FileCache = Arc<Mutex<(BTreeMap<String, Option<Bytes>>, usize)>>;

/// Files up to this size (modules, data, small assets) are always cached.
const SMALL_FILE: usize = 256 * 1024;

/// Budget for caching larger asset files across compiles, from
/// `MUJOCO_WORLD_FILE_CACHE_MB` (default 1024). Larger files beyond it are read again.
fn file_cache_budget() -> usize {
    std::env::var("MUJOCO_WORLD_FILE_CACHE_MB")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1024)
        * 1024
        * 1024
}

/// An entry and everything it depends on, ready to inspect or compile.
///
/// Loading transforms the entry's static module graph to JavaScript and reads its
/// files once. Compiling evaluates the cached modules; modules imported dynamically
/// and asset files are read on first use and cached for later compiles, so repeated
/// compiles (new seeds or parameters) do no source transformation and little file I/O
/// (large assets are cached up to `MUJOCO_WORLD_FILE_CACHE_MB`). Load the entry again
/// to pick up changed sources.
pub struct Bundle {
    repository: AssetRepository,
    entry: String,
    entry_bytes: Bytes,
    local_root: Option<PathBuf>,
    modules: setup::ModuleCache,
    files: FileCache,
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
        let modules = setup::ModuleCache::default();
        if setup::is_module(&entry) {
            setup::prepare(&entry, &sources, &modules);
        }
        Ok(Bundle {
            repository: self.clone(),
            entry,
            entry_bytes,
            local_root,
            modules,
            files: Arc::new(Mutex::new((sources.cached(), 0))),
        })
    }
}

impl Bundle {
    /// Inspect the declared parameters without evaluating the world.
    pub fn schema(&self) -> Result<BTreeMap<String, Parameter>, String> {
        if setup::is_module(&self.entry) {
            if let Some(code) = self.modules.lock().expect("module cache").get(&self.entry) {
                return Ok(code.header.clone());
            }
            setup::header(&self.entry, &self.entry_bytes)
        } else {
            Ok(BTreeMap::new())
        }
    }

    /// Evaluate the cached modules and bundle the world's assets.
    pub fn compile(
        &self,
        seed: u64,
        parameters: &Map<String, Value>,
    ) -> Result<CompiledWorld, String> {
        let entry = &self.entry;
        let mut files = self.files.lock().expect("file cache").0.clone();
        files.insert(entry.clone(), Some(self.entry_bytes.clone()));
        let sources = Rc::new(Sources::new(
            self.repository.mounts.clone(),
            self.local_root.clone(),
            files,
        )?);
        let module = setup::is_module(entry);
        let (world, mut parameters) = if module {
            setup::evaluate(entry, sources.clone(), seed, parameters, &self.modules)?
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
        // Keep the files this compile read for the next one: small ones always, large
        // ones within the budget.
        let budget = file_cache_budget();
        let mut cache = self.files.lock().expect("file cache");
        for (location, bytes) in sources.cached() {
            if cache.0.contains_key(&location) {
                continue;
            }
            let size = bytes.as_ref().map_or(0, Bytes::len);
            if size > SMALL_FILE {
                if cache.1 + size > budget {
                    continue;
                }
                cache.1 += size;
            }
            cache.0.insert(location, bytes);
        }
        drop(cache);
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
