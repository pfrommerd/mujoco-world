use bytes::Bytes;
use object_store::{ObjectStore, ObjectStoreExt, local::LocalFileSystem, path::Path as ObjectPath};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Default)]
pub struct AssetRepository {
    pub(crate) mounts: Arc<BTreeMap<String, Mount>>,
    pub(crate) project_root: Option<PathBuf>,
}

#[derive(Clone)]
pub(crate) struct Mount {
    store: Arc<dyn ObjectStore>,
    prefix: String,
    pub(crate) local_root: Option<PathBuf>,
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
        self.mount_store(name, store, prefix, None)
    }

    /// Mount a directory and allow TypeScript mirrors to link to it directly.
    pub fn mount_local(
        &mut self,
        name: &str,
        directory: &Path,
        prefix: &str,
    ) -> Result<(), String> {
        let store = LocalFileSystem::new_with_prefix(directory)
            .map_err(|error| format!("{}: {error}", directory.display()))?;
        self.mount_local_store(name, Arc::new(store), prefix)
    }

    pub(crate) fn mount_local_store(
        &mut self,
        name: &str,
        store: Arc<LocalFileSystem>,
        prefix: &str,
    ) -> Result<(), String> {
        let key = prefix.trim_matches('/');
        validate_key(key)?;
        let key = ObjectPath::parse(key).map_err(|error| error.to_string())?;
        // An empty object-store key cannot be converted to a file path.
        let probe = store
            .path_to_filesystem(&key.join("mujoco-world-mount"))
            .map_err(|error| error.to_string())?;
        let local_root = probe
            .parent()
            .ok_or("Local store has no directory root")?
            .to_owned();
        self.mount_store(name, store, prefix, Some(local_root))
    }

    fn mount_store(
        &mut self,
        name: &str,
        store: Arc<dyn ObjectStore>,
        prefix: &str,
        local_root: Option<PathBuf>,
    ) -> Result<(), String> {
        validate_name(name)?;
        let prefix = prefix.trim_matches('/');
        validate_key(prefix)?;
        Arc::make_mut(&mut self.mounts).insert(
            name.into(),
            Mount {
                store,
                prefix: prefix.into(),
                local_root,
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

pub(crate) fn asset_alias(alias: &str) -> Result<(&str, &str), String> {
    let (name, key) = alias
        .strip_prefix('@')
        .and_then(|path| path.split_once('/'))
        .ok_or_else(|| format!("Expected @<mount>/<key>, got {alias:?}"))?;
    validate_name(name)?;
    validate_key(key)?;
    if key.is_empty() {
        return Err(format!("Missing object key in {alias:?}"));
    }
    Ok((name, key))
}

fn module_alias(alias: &str) -> Result<String, String> {
    let (_, key) = asset_alias(alias)?;
    if Path::new(key).extension().is_none() {
        Ok(format!("{alias}.tsx"))
    } else {
        Ok(alias.to_owned())
    }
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
    if entry.starts_with('@') {
        Ok((None, module_alias(entry)?))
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
        if reference.starts_with('@') {
            asset_alias(reference)?;
            return Ok(reference.into());
        }
        if reference.contains("://") || reference.contains(['\\', '\0']) {
            return Err(format!("Unsupported file reference {reference:?}"));
        }
        if base.starts_with('@') {
            let (name, key) = asset_alias(base)?;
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
            let alias = format!("@{name}/{}", components.join("/"));
            asset_alias(&alias)?;
            return Ok(alias);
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

    pub fn resolve_module(&self, specifier: &str, referrer: &str) -> Result<String, String> {
        if specifier.starts_with('@') {
            module_alias(specifier)
        } else if specifier.starts_with("./") || specifier.starts_with("../") {
            self.resolve(referrer, specifier)
        } else {
            Err(format!("Unsupported import {specifier:?}"))
        }
    }

    /// Every file read or probed so far (missing files as `None`).
    pub fn cached(&self) -> BTreeMap<String, Option<Bytes>> {
        self.cache.borrow().clone()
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
        let bytes = if location.starts_with('@') {
            let (name, key) = asset_alias(location)?;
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
