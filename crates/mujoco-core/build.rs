#[cfg(feature = "native-qhull")]
use std::{env, fs, path::PathBuf};

#[cfg(not(feature = "native-qhull"))]
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}

#[cfg(feature = "native-qhull")]
fn main() {
    println!("cargo:rerun-if-changed=vendor/qhull");
    println!("cargo:rerun-if-changed=src/mjcf/mesh/qhull_shim.c");
    if env::var_os("CARGO_FEATURE_RUST_ENGINE").is_none() {
        return;
    }

    let root = PathBuf::from("vendor/qhull");
    let mut sources: Vec<_> = fs::read_dir(root.join("libqhull_r"))
        .expect("read vendored Qhull sources")
        .map(|entry| entry.expect("read Qhull source entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "c"))
        .collect();
    sources.sort();

    cc::Build::new()
        .include(&root)
        .file("src/mjcf/mesh/qhull_shim.c")
        .files(sources)
        .flag_if_supported("-std=c99")
        .flag_if_supported("-ffp-contract=off")
        .warnings(false)
        .compile("mujoco_core_qhull");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" || target_os == "macos" {
        println!("cargo:rustc-link-lib=m");
    }
}
