//! Build the client first so the native binary always embeds a matching bundle.
use std::{env, fs, path::Path, process::Command};

fn run(cmd: &mut Command) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("Could not start {cmd:?}: {e}"));
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1))
    }
}
fn main() {
    let exe = env::current_exe().unwrap();
    // Cargo puts examples in <target>/<profile>/examples.
    let target = exe.ancestors().nth(3).unwrap();
    let name = env!("CARGO_PKG_NAME");
    let public = target.join("dx").join(name).join("release/web/public");
    run(Command::new("dx").args([
        "build",
        "--package",
        name,
        "--bin",
        name,
        "--web",
        "--no-default-features",
        "--features",
        "web",
        "--release",
        "--locked",
    ]));
    run(Command::new(env!("CARGO"))
        .args([
            "build",
            "--release",
            "--locked",
            "--package",
            name,
            "--bin",
            name,
        ])
        .env("MUJOCO_WEB_PUBLIC", public));
    // Keep a distributable copy independent of subsequent native-only Cargo builds.
    let dist = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../dist");
    fs::create_dir_all(&dist).unwrap();
    let binary = format!("{name}{}", env::consts::EXE_SUFFIX);
    fs::copy(target.join("release").join(&binary), dist.join(&binary)).unwrap();
    println!("Packaged {}", dist.join(binary).display());
}
