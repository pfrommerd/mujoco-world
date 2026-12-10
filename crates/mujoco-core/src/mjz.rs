use std::io::{Cursor, Read};

use crate::Assets;

pub(crate) fn unpack(entry: &str, bytes: &[u8]) -> Result<(String, Vec<u8>, Assets), String> {
    let filename = entry.rsplit(['/', '\\']).next().unwrap_or(entry);
    let stem = filename.rsplit_once('.').map_or(filename, |(stem, _)| stem);
    let mut archive =
        zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| format!("{entry}: {e}"))?;
    let mut files = Assets::new();
    for i in 0..archive.len() {
        let mut member = archive.by_index(i).map_err(|e| format!("{entry}: {e}"))?;
        if member.is_dir() {
            continue;
        }
        let name = member
            .name()
            .map_err(|e| format!("{entry}: {e}"))?
            .into_owned();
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
        let size = usize::try_from(member.size())
            .ok()
            .filter(|&size| size < isize::MAX as usize)
            .ok_or_else(|| format!("{name}: file is too large"))?;
        let mut contents = Vec::new();
        // Read the declared length and one extra byte so a false size never causes unbounded growth.
        member
            .by_ref()
            .take(size as u64 + 1)
            .read_to_end(&mut contents)
            .map_err(|e| format!("{entry}/{name}: {e}"))?;
        if contents.len() != size {
            return Err(format!("{entry}/{name}: archive size mismatch"));
        }
        if files.insert(name.clone(), contents).is_some() {
            return Err(format!("{entry}: repeated archive file {name:?}"));
        }
    }

    for root in [
        "model.xml".into(),
        format!("{stem}.xml"),
        format!("{stem}/{stem}.xml"),
        format!("{stem}/model.xml"),
    ] {
        if let Some(model) = files.remove(&root) {
            return Ok((root, model, files));
        }
    }
    Err(format!("{entry}: no root model XML in archive"))
}
