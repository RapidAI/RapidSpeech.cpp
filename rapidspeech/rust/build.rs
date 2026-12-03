use std::{env, path, path::PathBuf};

fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let source = manifest.parent().unwrap().parent().unwrap();
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let header = source.join("include/rapidspeech.h");

    println!("cargo:rerun-if-env-changed=RAPIDSPEECH_LIB_DIR");
    println!("cargo:rerun-if-env-changed=LIBCLANG_PATH");

    bindgen::Builder::default()
        .header(header.to_str().expect("header path must be UTF-8"))
        .allowlist_function("rs_.*")
        .allowlist_type("rs_.*")
        .allowlist_var("RS_.*")
        // Declared in the public header, but currently missing from the native library.
        .blocklist_function("rs_asr_stream_set_max_audio_s")
        .prepend_enum_name(false)
        .derive_default(true)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("failed to generate RapidSpeech bindings from include/rapidspeech.h")
        .write_to_file(out_dir.join("bindings.rs"))
        .expect("failed to write RapidSpeech bindings");

    let (lib_dir, runtime_dir) = if let Some(dir) = env::var_os("RAPIDSPEECH_LIB_DIR") {
        let dir = path::absolute(dir).expect("invalid RAPIDSPEECH_LIB_DIR");
        let library = match target_os.as_str() {
            "macos" => "librapidspeech-core.dylib",
            "windows" => "rapidspeech-core.lib",
            _ => "librapidspeech-core.so",
        };
        let library = dir.join(library);
        assert!(library.is_file(), "missing {}", library.display());
        println!("cargo:rerun-if-changed={}", library.display());
        (dir.clone(), dir)
    } else {
        for path in [
            "CMakeLists.txt",
            "cmake",
            "ggml",
            "include",
            "rapidspeech/src",
            "third_party",
        ] {
            println!("cargo:rerun-if-changed={}", source.join(path).display());
        }
        let mut config = cmake::Config::new(source);
        config
            .profile("Release")
            .define("BUILD_SHARED_LIBS", "ON")
            .define("CMAKE_INSTALL_LIBDIR", "lib")
            .define("CMAKE_INSTALL_BINDIR", "bin")
            .define("RS_BUILD_CLI", "OFF")
            .define("RS_BUILD_TESTS", "OFF");
        if target_os == "linux" {
            // All installed CMake-built libraries can resolve their own dependencies.
            config.define("CMAKE_INSTALL_RPATH", "$ORIGIN");
        }
        let install = config.build();
        let lib_dir = install.join("lib");
        let runtime_dir = if target_os == "windows" {
            install.join("bin")
        } else {
            lib_dir.clone()
        };
        (lib_dir, runtime_dir)
    };

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    if runtime_dir != lib_dir {
        println!("cargo:rustc-link-search=native={}", runtime_dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=rapidspeech-core");
    println!("cargo:runtime_dir={}", runtime_dir.display());
    if matches!(target_os.as_str(), "macos" | "linux") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", runtime_dir.display());
    }
}
