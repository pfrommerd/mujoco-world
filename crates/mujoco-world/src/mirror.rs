use crate::{
    AssetRepository, jsx,
    repository::{Sources, asset_alias, resolve_entry},
};
use bytes::Bytes;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::ErrorKind,
    path::{Component, Path, PathBuf},
};

const MARKER: &str = ".mujoco-world-mirror";
const FORMAT: &str = "mujoco-world TypeScript mirror v1\n";
const CONFIG: &str = "tsconfig.json";
const DECLARATIONS: &str = "mujoco-world.d.ts";

struct SourceFile {
    bytes: Bytes,
    imports: Vec<String>,
}

impl AssetRepository {
    /// Create or refresh a TypeScript project for the named world entries.
    pub fn mirror_typescript(&self, roots: &[&str], directory: &Path) -> Result<PathBuf, String> {
        if roots.is_empty() {
            return Err("At least one TypeScript mirror root is required".into());
        }
        let mut files = BTreeMap::new();
        let mut entries = BTreeSet::new();
        for root in roots {
            let (local_root, entry) = resolve_entry(root)?;
            if jsx::source_type(&entry).is_none() {
                return Err(format!(
                    "{entry}: TypeScript mirror roots must be code modules"
                ));
            }
            let sources = Sources::new(self.mounts.clone(), local_root, BTreeMap::new())?;
            collect(&sources, &entry, &mut files)?;
            entries.insert(entry);
        }

        let parent = directory
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let output_name = directory
            .file_name()
            .ok_or("Expected a mirror directory name")?;
        fs::create_dir_all(parent).map_err(|error| at(parent, error))?;
        let parent = parent.canonicalize().map_err(|error| at(parent, error))?;
        let output = parent.join(output_name);
        let stage = tempfile::Builder::new()
            .prefix(".mujoco-mirror-")
            .tempdir_in(&parent)
            .map_err(|error| at(&parent, error))?;
        let staged = stage.path().join("output");
        fs::create_dir(&staged).map_err(|error| at(&staged, error))?;
        self.write_mirror(&staged, entries, files)?;

        let previous = stage.path().join("previous");
        let had_previous = match fs::symlink_metadata(&output) {
            Ok(info) => {
                if !info.file_type().is_dir() || !managed(&output) {
                    return Err(format!(
                        "{}: expected a new destination or a generated TypeScript mirror",
                        output.display()
                    ));
                }
                fs::rename(&output, &previous).map_err(|error| at(&output, error))?;
                // Preserve a directory that was replaced by another process after inspection.
                if !managed(&previous) {
                    return Err(restore(
                        stage,
                        &previous,
                        &output,
                        "TypeScript mirror destination changed during refresh".into(),
                    ));
                }
                true
            }
            Err(error) if error.kind() == ErrorKind::NotFound => false,
            Err(error) => return Err(at(&output, error)),
        };
        if let Err(error) = fs::rename(&staged, &output) {
            let message = at(&output, error);
            return Err(if had_previous {
                restore(stage, &previous, &output, message)
            } else {
                message
            });
        }
        Ok(output.join(CONFIG))
    }

    fn write_mirror(
        &self,
        directory: &Path,
        entries: BTreeSet<String>,
        files: BTreeMap<String, SourceFile>,
    ) -> Result<(), String> {
        let mut paths = BTreeMap::new();
        let mut targets = BTreeMap::new();
        let mut links = BTreeSet::new();
        for (location, source) in files {
            let target = if location.starts_with('@') {
                let (name, key) = asset_alias(&location)?;
                let key_path = Path::new(key);
                if key.contains([':', '*'])
                    || !key_path
                        .components()
                        .all(|part| matches!(part, Component::Normal(_)))
                {
                    return Err(format!("{location}: unsupported mirror filename"));
                }
                let mount_path = directory.join("mounts").join(name);
                let path = mount_path.join(key_path);
                if let Some(local) = &self.mounts[name].local_root {
                    if links.insert(name.to_owned()) {
                        let parent = mount_path.parent().expect("mount directory has a parent");
                        fs::create_dir_all(parent).map_err(|error| at(parent, error))?;
                        link_directory(local, &mount_path)
                            .map_err(|error| at(&mount_path, error))?;
                    }
                } else {
                    let parent = path.parent().expect("mounted file has a parent");
                    fs::create_dir_all(parent).map_err(|error| at(parent, error))?;
                    fs::write(&path, &source.bytes).map_err(|error| at(&path, error))?;
                }
                let target = format!("./mounts/{name}/{key}");
                paths.insert(location.clone(), [target.clone()]);
                if let Some(stem) = key.strip_suffix(".tsx")
                    && Path::new(stem).extension().is_none()
                    && !stem.is_empty()
                    && !stem.ends_with('/')
                {
                    paths.insert(format!("@{name}/{stem}"), [target.clone()]);
                }
                target
            } else {
                location.clone()
            };
            targets.insert(location, target);
        }
        let mut entry_files = vec![format!("./{DECLARATIONS}")];
        entry_files.extend(entries.iter().map(|entry| targets[entry].clone()));
        let config = json!({
            "compilerOptions": {
                "target": "ES2022",
                "module": "ESNext",
                "moduleResolution": "Bundler",
                "jsx": "preserve",
                "noEmit": true,
                "allowJs": true,
                "allowImportingTsExtensions": true,
                "allowArbitraryExtensions": true,
                "resolveJsonModule": true,
                "preserveSymlinks": true,
                "paths": paths
            },
            "files": entry_files,
        });
        let config = serde_json::to_string_pretty(&config).map_err(|error| error.to_string())?;
        for (name, data) in [
            (CONFIG, &*config),
            (DECLARATIONS, SUPPORT),
            (MARKER, FORMAT),
        ] {
            let path = directory.join(name);
            fs::write(&path, data).map_err(|error| at(&path, error))?;
        }
        Ok(())
    }
}

fn collect(
    sources: &Sources,
    entry: &str,
    files: &mut BTreeMap<String, SourceFile>,
) -> Result<(), String> {
    let mut pending = vec![entry.to_owned()];
    let mut visited = BTreeSet::new();
    while let Some(location) = pending.pop() {
        if !visited.insert(location.clone()) {
            continue;
        }
        if !files.contains_key(&location) {
            let bytes = sources.read(&location)?;
            let imports = if jsx::source_type(&location).is_some() {
                let text =
                    std::str::from_utf8(&bytes).map_err(|error| format!("{location}: {error}"))?;
                jsx::dependencies(&location, text)?
            } else {
                Vec::new()
            };
            files.insert(location.clone(), SourceFile { bytes, imports });
        }
        for specifier in files[&location]
            .imports
            .iter()
            .rev()
            .filter(|specifier| *specifier != "mjcf")
        {
            let dependency = sources
                .resolve_module(specifier, &location)
                .map_err(|error| format!("{location}: {error}"))?;
            pending.push(dependency);
        }
    }
    Ok(())
}

fn managed(directory: &Path) -> bool {
    fs::symlink_metadata(directory).is_ok_and(|info| info.file_type().is_dir())
        && fs::read_to_string(directory.join(MARKER)).is_ok_and(|contents| contents == FORMAT)
}

fn restore(stage: tempfile::TempDir, previous: &Path, output: &Path, message: String) -> String {
    if let Err(error) = fs::rename(previous, output) {
        let _ = stage.keep();
        format!(
            "{message}. Could not restore previous output: {error}. Backup: {}",
            previous.display()
        )
    } else {
        message
    }
}

fn at(path: &Path, error: std::io::Error) -> String {
    format!("{}: {error}", path.display())
}

#[cfg(unix)]
use std::os::unix::fs::symlink as link_directory;
#[cfg(windows)]
use std::os::windows::fs::symlink_dir as link_directory;

const SUPPORT: &str = r#"// Generated by mujoco-world mirror.
declare namespace JSX {
    interface IntrinsicElements {
        [tag: string]: Record<string, unknown>;
    }
    type LibraryManagedAttributes<Component, Self> =
        (Self extends { props: infer Props } ? Props :
         Self extends { children: unknown } ? {} : Self) & { name?: string };
}
declare module "mjcf";
declare module "*.xml" {
    const tree: any;
    export default tree;
}
declare module "*.yaml" {
    const value: unknown;
    export default value;
}
declare module "*.yml" {
    const value: unknown;
    export default value;
}
"#;
