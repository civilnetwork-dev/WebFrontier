//! Builds the Zig half (data plane and native engine) and links it.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("..");
    let profile = std::env::var("PROFILE").unwrap_or_default();
    let optimize = if profile == "release" {
        "ReleaseFast"
    } else {
        "ReleaseSafe"
    };
    let status = Command::new("zig")
        .current_dir(&root)
        .args(["build", "native", &format!("-Doptimize={optimize}")])
        .status()
        .expect("zig must be on PATH to build webfrontier-server");
    assert!(status.success(), "zig build native failed");
    println!(
        "cargo:rustc-link-search=native={}",
        root.join("zig-out/lib").display()
    );
    println!("cargo:rustc-link-lib=static=webfrontier_native");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rustc-link-lib=ntdll");
    }
    for dir in ["engines/core/src", "server/zig"] {
        println!("cargo:rerun-if-changed={}", root.join(dir).display());
    }
    println!(
        "cargo:rerun-if-changed={}",
        root.join("build.zig").display()
    );
}
