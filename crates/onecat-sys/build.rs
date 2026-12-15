use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=ONECAT_SM70_LIB_DIR");

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));

    let header_dir = manifest_dir.join("../../csrc/sm70/include/onecat");
    if header_dir.exists() {
        println!("cargo:rerun-if-changed={}", header_dir.display());
    }

    let lib_dir = if let Ok(custom) = env::var("ONECAT_SM70_LIB_DIR") {
        PathBuf::from(custom)
    } else {
        let candidates = [
            manifest_dir.join("../../build/cpp"),
            manifest_dir.join("../../build/csrc/sm70"),
            manifest_dir.join("../../build/sm70"),
            manifest_dir.join("../../build"),
        ];
        candidates
            .into_iter()
            .find(|p| p.join("lib1cat_sm70.so").exists() || p.exists())
            .unwrap_or_else(|| manifest_dir.join("../../build/csrc/sm70"))
    };

    let canonical_dir = lib_dir.canonicalize().unwrap_or(lib_dir);
    let lib_dir_str = canonical_dir.to_string_lossy();

    println!("cargo:rustc-link-search=native={lib_dir_str}");
    println!("cargo:rustc-link-lib=dylib=1cat_sm70");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_str}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
    } else if target_os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_str}");
    }
}
