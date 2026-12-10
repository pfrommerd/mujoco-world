//! Compile JSX worlds into portable MJCF for the upstream MuJoCo engine.
mod jsx;
mod repository;
mod setup;
mod xml;

#[cfg(feature = "python")]
mod python;

pub use jsx::{Kind, Parameter};
pub use repository::{AssetRepository, Repositories};

use bytes::Bytes;
use repository::Sources;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

pub struct CompiledWorld {
    pub xml: String,
    pub assets: BTreeMap<String, Bytes>,
    pub parameters: Map<String, Value>,
}

pub fn parameter_schema(
    source: &str,
    repositories: &Repositories,
) -> Result<BTreeMap<String, Parameter>, String> {
    let (sources, entry) = Sources::new(source, repositories)?;
    if setup::is_module(&entry) {
        setup::header(&entry, &sources)
    } else if entry.ends_with(".xml") {
        Ok(BTreeMap::new())
    } else {
        Err(format!("{entry}: expected a .jsx, .js, or .xml source"))
    }
}

pub fn compile_world(
    source: &str,
    repositories: &Repositories,
    seed: u64,
    parameters: &Map<String, Value>,
) -> Result<CompiledWorld, String> {
    let (sources, entry) = Sources::new(source, repositories)?;
    let sources = std::rc::Rc::new(sources);
    let (mut root, parameters) = if setup::is_module(&entry) {
        setup::evaluate(&entry, sources.clone(), seed, parameters)?
    } else if entry.ends_with(".xml") {
        if !parameters.is_empty() {
            return Err(format!("{entry}: an MJCF file takes no parameters"));
        }
        (xml::read(&entry, &sources)?, Map::new())
    } else {
        return Err(format!("{entry}: expected a .jsx, .js, or .xml source"));
    };
    let assets = xml::bundle(&mut root, &entry, &sources)?;
    let xml = xml::serialize(&root)?;
    Ok(CompiledWorld {
        xml,
        assets,
        parameters,
    })
}
