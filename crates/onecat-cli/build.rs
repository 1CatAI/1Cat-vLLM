// SPDX-License-Identifier: Apache-2.0
// Embed $ORIGIN and $ORIGIN/../lib RUNPATH into the `onecat` executable so
// co-located `lib1cat_sm70.so` (and bundled CUDA runtime libs) resolve with zero LD_LIBRARY_PATH.

fn main() {
    println!("cargo:rerun-if-env-changed=ONECAT_SM70_LIB_DIR");
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib");
        if let Ok(dir) = std::env::var("ONECAT_SM70_LIB_DIR")
            && !dir.is_empty()
        {
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{dir}");
        }
    }
}
