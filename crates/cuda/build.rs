//! Names the model sources compiled in: the model directory of this checkout, and the base it is
//! compared against (`INSYSTEM_AB_BASE`: another model directory; this checkout's own when
//! unset). The base's weights are compiled as their own module only when they differ.

use std::path::{Path, PathBuf};
use std::process::Command;

fn id(parts: &[&[u8]]) -> String {
    let h = parts.iter().flat_map(|p| p.iter()).fold(0xcbf29ce484222325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
    format!("{h:016x}")
}

fn read(dir: &Path, file: &str, env: &str) -> Vec<u8> {
    let path = dir.join(file);
    println!("cargo:rustc-env={env}={}", path.display());
    println!("cargo:rerun-if-changed={}", path.display());
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..").canonicalize().unwrap();
    let current = root.join("models/gpt_oss");
    let base = match std::env::var("INSYSTEM_AB_BASE") {
        Ok(dir) if !dir.is_empty() => PathBuf::from(dir).canonicalize().expect("INSYSTEM_AB_BASE"),
        _ => current.clone(),
    };
    let (w, f) = (read(&current, "weights.rs", "INSYSTEM_WEIGHTS"), read(&current, "forward.rs", "INSYSTEM_FORWARD"));
    let (bw, bf) = (read(&base, "weights.rs", "INSYSTEM_BASE_WEIGHTS"), read(&base, "forward.rs", "INSYSTEM_BASE_FORWARD"));
    println!("cargo:rustc-env=INSYSTEM_MODEL_ID={}", id(&[&w, &f]));
    println!("cargo:rustc-env=INSYSTEM_BASE_MODEL_ID={}", id(&[&bw, &bf]));
    println!("cargo:rustc-check-cfg=cfg(insystem_base_weights)");
    if w != bw {
        println!("cargo:rustc-cfg=insystem_base_weights");
    }
    println!("cargo:rerun-if-env-changed=INSYSTEM_AB_BASE");
    let sha = Command::new("git").args(["rev-parse", "HEAD"]).current_dir(&root).output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    println!("cargo:rustc-env=INSYSTEM_GIT_SHA={}", sha.unwrap_or_else(|| "unknown".into()));
    println!("cargo:rerun-if-changed={}", root.join(".git/HEAD").display());
}
