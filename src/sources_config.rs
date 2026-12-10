use crate::AssetRepository;
use serde::Deserialize;
use std::{collections::BTreeMap, env, fs, io::ErrorKind, path::Path};
use url::Url;

const SOURCES_FILE: &str = "sources.toml";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourcesConfig {
    sources: BTreeMap<String, SourceConfig>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceConfig {
    path: Option<std::path::PathBuf>,
    url: Option<String>,
    #[serde(default)]
    prefix: String,
}

impl AssetRepository {
    /// Load the nearest sources.toml above a file or directory.
    pub fn discover(start: &Path) -> Result<Self, String> {
        let start = start
            .canonicalize()
            .map_err(|e| format!("{}: {e}", start.display()))?;
        let directory = if start.is_dir() {
            &start
        } else {
            start.parent().unwrap_or(&start)
        };
        for ancestor in directory.ancestors() {
            let path = ancestor.join(SOURCES_FILE);
            match path.metadata() {
                Ok(_) => return Self::from_sources(&path),
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(format!("{}: {error}", path.display())),
            }
        }
        Err(format!(
            "No {SOURCES_FILE} found above {}",
            directory.display()
        ))
    }

    /// Build a repository from an explicit sources.toml file.
    pub fn from_sources(path: &Path) -> Result<Self, String> {
        // Relative mounts belong to the directory containing the config, even
        // when the config file itself is a symbolic link.
        let directory = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let root = directory
            .canonicalize()
            .map_err(|e| format!("{}: {e}", directory.display()))?;
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let config: SourcesConfig =
            toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut repository = Self::new();
        for (name, source) in config.sources {
            let result = match (source.path, source.url) {
                (Some(directory), None) => {
                    repository.mount_local(&name, &root.join(directory), &source.prefix)
                }
                (None, Some(url)) => mount_url(&mut repository, &name, &url, &source.prefix),
                _ => Err("expected exactly one of path or url".into()),
            };
            result.map_err(|error| format!("{}: sources.{name}: {error}", path.display()))?;
        }
        repository.project_root = Some(root);
        Ok(repository)
    }

    /// Directory containing the repository configuration, if loaded from a file.
    pub fn project_root(&self) -> Option<&Path> {
        self.project_root.as_deref()
    }
}

fn mount_url(
    repository: &mut AssetRepository,
    name: &str,
    url: &str,
    prefix: &str,
) -> Result<(), String> {
    let url = Url::parse(url).map_err(|error| error.to_string())?;
    if url.scheme() == "file" {
        let directory = url.to_file_path().map_err(|_| "invalid local file URL")?;
        return repository.mount_local(name, &directory, prefix);
    }
    let mut options = env::vars_os()
        .filter_map(|(key, value)| {
            let key = key.to_str()?;
            if ["AWS_", "AZURE_", "GOOGLE_"]
                .iter()
                .any(|prefix| key.starts_with(prefix))
            {
                Some((key.to_ascii_lowercase(), value.into_string().ok()?))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    if url.scheme() == "http" {
        options.push(("allow_http".into(), "true".into()));
    }
    let (store, path) =
        object_store::parse_url_opts(&url, options).map_err(|error| error.to_string())?;
    let prefix = [path.as_ref(), prefix.trim_matches('/')]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("/");
    repository.mount(name, store.into(), &prefix)
}
