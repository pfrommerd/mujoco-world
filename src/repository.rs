use bytes::Bytes;
use object_store::{ObjectStore, ObjectStoreExt, path::Path as ObjectPath};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Default)]
pub struct AssetRepository {
    pub(crate) mounts: Arc<BTreeMap<String, Mount>>,
}

#[derive(Clone)]
pub(crate) struct Mount {
    store: Arc<dyn ObjectStore>,
    prefix: String,
}

impl AssetRepository {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mount(
        &mut self,
        name: &str,
        store: Arc<dyn ObjectStore>,
        prefix: &str,
    ) -> Result<(), String> {
        validate_name(name)?;
        let prefix = prefix.trim_matches('/');
        validate_key(prefix)?;
        Arc::make_mut(&mut self.mounts).insert(
            name.into(),
            Mount {
                store,
                prefix: prefix.into(),
            },
        );
        Ok(())
    }
}

pub(crate) struct Sources {
    mounts: Arc<BTreeMap<String, Mount>>,
    local_root: Option<PathBuf>,
    cache: RefCell<BTreeMap<String, Option<Bytes>>>,
    runtime: Option<tokio::runtime::Runtime>,
}

impl Drop for Sources {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

fn validate_key(key: &str) -> Result<(), String> {
    if key.contains(['\\', '\0', '?', '#'])
        || (!key.is_empty() && key.split('/').any(|part| matches!(part, "" | "." | "..")))
    {
        return Err(format!("Invalid object key {key:?}"));
    }
    Ok(())
}

fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
    {
        return Err(format!("Invalid repository name {name:?}"));
    }
    Ok(())
}

fn asset_uri(uri: &str) -> Result<(&str, &str), String> {
    let (name, key) = uri
        .strip_prefix("asset://")
        .and_then(|uri| uri.split_once('/'))
        .ok_or_else(|| format!("Expected asset://<mount>/<key>, got {uri:?}"))?;
    validate_name(name)?;
    validate_key(key)?;
    if key.is_empty() {
        return Err(format!("Missing object key in {uri:?}"));
    }
    Ok((name, key))
}

fn local_path(path: &Path) -> Result<PathBuf, String> {
    path.canonicalize()
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn local_location(path: &Path) -> Result<String, String> {
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("{}: path is not UTF-8", path.display()))
}

pub(crate) fn resolve_entry(entry: &str) -> Result<(Option<PathBuf>, String), String> {
    if entry.starts_with("asset://") {
        asset_uri(entry)?;
        Ok((None, entry.to_owned()))
    } else if entry.contains("://") {
        Err(format!("Unsupported source URI {entry:?}"))
    } else {
        let path = local_path(Path::new(entry))?;
        Ok((path.parent().map(Path::to_path_buf), local_location(&path)?))
    }
}

impl Sources {
    pub fn new(
        mounts: Arc<BTreeMap<String, Mount>>,
        local_root: Option<PathBuf>,
        cache: BTreeMap<String, Option<Bytes>>,
    ) -> Result<Self, String> {
        let runtime = if mounts.is_empty() {
            None
        } else {
            Some(
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| format!("Could not start asset repository runtime: {e}"))?,
            )
        };
        Ok(Self {
            mounts,
            local_root,
            cache: RefCell::new(cache),
            runtime,
        })
    }

    pub fn resolve(&self, base: &str, reference: &str) -> Result<String, String> {
        if reference.starts_with("asset://") {
            asset_uri(reference)?;
            return Ok(reference.into());
        }
        if reference.contains("://") || reference.contains(['\\', '\0']) {
            return Err(format!("Unsupported file reference {reference:?}"));
        }
        if base.starts_with("asset://") {
            let (name, key) = asset_uri(base)?;
            if reference.starts_with('/') {
                return Err(format!("Absolute reference {reference:?} inside {base}"));
            }
            let mut components: Vec<_> = key.split('/').collect();
            components.pop();
            for part in reference.split('/') {
                match part {
                    "." => {}
                    ".." => {
                        components
                            .pop()
                            .ok_or_else(|| format!("{reference:?} escapes repository {name:?}"))?;
                    }
                    other => components.push(other),
                }
            }
            let uri = format!("asset://{name}/{}", components.join("/"));
            asset_uri(&uri)?;
            return Ok(uri);
        }
        let root = self
            .local_root
            .as_ref()
            .ok_or("Local access requires a local entry file")?;
        let base = Path::new(base)
            .parent()
            .ok_or("Relative reference requires a source file")?;
        let path = base.join(reference);
        // Resolve symlinks even on a missing leaf. Check the nearest existing ancestor,
        // then check the final path again when reading an existing file.
        let mut ancestor = path.as_path();
        loop {
            match ancestor.canonicalize() {
                Ok(found) if found.starts_with(root) => break,
                Ok(_) => return Err(format!("{reference:?} escapes the entry directory")),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    ancestor = ancestor
                        .parent()
                        .ok_or_else(|| format!("{}: {e}", path.display()))?;
                }
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
        }
        match path.canonicalize() {
            Ok(path) => local_location(&path),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => local_location(&path),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub fn read(&self, location: &str) -> Result<Bytes, String> {
        self.get(location)?
            .ok_or_else(|| format!("{location}: file not found"))
    }

    pub fn exists(&self, location: &str) -> Result<bool, String> {
        Ok(self.get(location)?.is_some())
    }

    fn get(&self, location: &str) -> Result<Option<Bytes>, String> {
        if let Some(bytes) = self.cache.borrow().get(location) {
            return Ok(bytes.clone());
        }
        let bytes = if location.starts_with("asset://") {
            let (name, key) = asset_uri(location)?;
            let mount = self
                .mounts
                .get(name)
                .ok_or_else(|| format!("{location}: unknown asset repository {name:?}"))?;
            let key = if mount.prefix.is_empty() {
                key.into()
            } else {
                format!("{}/{key}", mount.prefix)
            };
            let key = ObjectPath::parse(&key).map_err(|e| format!("{location}: {e}"))?;
            let runtime = self
                .runtime
                .as_ref()
                .expect("mounted stores have a runtime");
            let fetch = || {
                runtime.block_on(async {
                    match mount.store.get(&key).await {
                        Ok(result) => result.bytes().await.map(Some),
                        Err(object_store::Error::NotFound { .. }) => Ok(None),
                        Err(e) => Err(e),
                    }
                })
            };
            let result = if tokio::runtime::Handle::try_current().is_ok() {
                std::thread::scope(|scope| scope.spawn(fetch).join())
                    .map_err(|_| format!("{location}: asset fetch thread panicked"))?
            } else {
                fetch()
            };
            result.map_err(|e| format!("{location}: {e}"))?
        } else {
            let root = self
                .local_root
                .as_ref()
                .ok_or("Local access requires a local entry file")?;
            match Path::new(location).canonicalize() {
                Ok(path) if path.starts_with(root) => Some(
                    std::fs::read(path)
                        .map_err(|e| format!("{location}: {e}"))?
                        .into(),
                ),
                Ok(_) => return Err(format!("{location}: escapes the entry directory")),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(format!("{location}: {e}")),
            }
        };
        self.cache
            .borrow_mut()
            .insert(location.into(), bytes.clone());
        Ok(bytes)
    }
}
