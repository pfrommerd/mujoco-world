//! Embed only the assets referenced by this dx build. The build directory can
//! also contain hashed files from previous builds.
use std::{env, fs, path::Path};

fn embed(root: &Path, out: &Path) -> String {
    let mut files = vec!["index.html".to_owned()];
    let mut entries = String::new();
    let mut index = 0;
    while index < files.len() {
        let name = files[index].clone();
        index += 1;
        let mut path = root.join(&name);
        if name.ends_with(".html") || name.ends_with(".js") {
            // dx 0.7 emits /./assets/ for the default base path. Both the
            // module and its WASM fetch must resolve relative to the page.
            let text = fs::read_to_string(&path)
                .unwrap()
                .replace("/./assets/", "./assets/");
            for reference in text.split(['"', '\'']) {
                if let Some(file) = reference.strip_prefix("./assets/")
                    && !file.contains('/')
                    && !files.iter().any(|n| n == &reference[2..])
                {
                    files.push(reference[2..].to_owned());
                }
            }
            path = out.join("site").join(&name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, text).unwrap();
        }
        entries.push_str(&format!("({name:?},include_bytes!({path:?})),\n"));
    }
    assert!(
        files.iter().any(|name| name.ends_with(".wasm")),
        "dx did not produce a linked WebAssembly module"
    );
    entries
}
fn main() {
    println!("cargo:rerun-if-env-changed=MUJOCO_WEB_PUBLIC");
    let out = env::var_os("OUT_DIR").unwrap();
    let out = Path::new(&out);
    let entries = if let Some(dir) = env::var_os("MUJOCO_WEB_PUBLIC") {
        let root = fs::canonicalize(dir).unwrap();
        println!("cargo:rerun-if-changed={}", root.display());
        embed(&root, out)
    } else {
        String::new()
    };
    fs::write(out.join("assets.rs"), format!("&[{entries}]")).unwrap();
}
