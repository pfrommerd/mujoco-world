pub(crate) fn join(directory: &str, path: &str) -> Result<String, String> {
    if path.starts_with(['/', '\\']) || path.contains(':') || path.contains('\0') {
        return Err(format!(
            "Expected a relative model bundle path, got {path:?}"
        ));
    }
    let prefix_end = if let Some(scheme) = directory.find("://") {
        scheme + 3
    } else if matches!(directory.as_bytes(), [letter, b':', b'/' | b'\\', ..] if letter.is_ascii_alphabetic())
    {
        3
    } else {
        directory.len() - directory.trim_start_matches(['/', '\\']).len()
    };
    let (prefix, directory) = directory.split_at(prefix_end);
    let mut parts = directory
        .split(['/', '\\'])
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>();
    for part in path.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." if parts.pop().is_some() => {}
            ".." => return Err(format!("Model path {path:?} escapes the bundle")),
            part => parts.push(part),
        }
    }
    Ok(format!("{prefix}{}", parts.join("/")))
}

#[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
pub(crate) fn same_entry(left: &str, right: &str) -> bool {
    left == right
        || join("", left).is_ok_and(|left| join("", right).is_ok_and(|right| left == right))
}
