//! Names the forward-pass sources compiled in: the model file of this checkout, and the base it
//! is compared against (`INSYSTEM_AB_BASE`: a directory holding another `forward.rs`; this
//! checkout's own when unset).

use std::path::PathBuf;
use std::process::Command;

fn id(bytes: &[u8]) -> String {
    let h = bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
    format!("{h:016x}")
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..").canonicalize().unwrap();
    let current = root.join("models/gpt_oss/forward.rs");
    let base = match std::env::var("INSYSTEM_AB_BASE") {
        Ok(dir) if !dir.is_empty() => PathBuf::from(dir).canonicalize().expect("INSYSTEM_AB_BASE").join("forward.rs"),
        _ => current.clone(),
    };
    for (name, path) in [("INSYSTEM_FORWARD", &current), ("INSYSTEM_BASE_FORWARD", &base)] {
        let src = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        println!("cargo:rustc-env={name}={}", path.display());
        println!("cargo:rustc-env={name}_ID={}", id(&src));
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:rerun-if-env-changed=INSYSTEM_AB_BASE");
    let sha = Command::new("git").args(["rev-parse", "HEAD"]).current_dir(&root).output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    println!("cargo:rustc-env=INSYSTEM_GIT_SHA={}", sha.unwrap_or_else(|| "unknown".into()));
    println!("cargo:rerun-if-changed={}", root.join(".git/HEAD").display());
}
