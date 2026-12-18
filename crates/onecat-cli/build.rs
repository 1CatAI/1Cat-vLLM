// SPDX-License-Identifier: Apache-2.0
// Embed $ORIGIN and $ORIGIN/../lib RUNPATH into the `onecat` executable so
// co-located `lib1cat_sm70.so` (and bundled CUDA runtime libs) resolve with zero LD_LIBRARY_PATH.
// When `ONECAT_RELEASE_BUILD=1` is set, omit the absolute build-directory RPATH so release
// binaries contain no build-host filesystem paths.

fn main() {
    println!("cargo:rerun-if-env-changed=ONECAT_SM70_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_RELEASE_BUILD");
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib");
        let release_build = std::env::var("ONECAT_RELEASE_BUILD")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
        if !release_build
            && let Ok(dir) = std::env::var("ONECAT_SM70_LIB_DIR")
            && !dir.is_empty()
        {
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{dir}");
        }
    }
}
