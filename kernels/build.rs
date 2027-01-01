// build.rs - the NPU tier's guard, which turns an exception thrown inside ggml into an error: guard.cpp on Linux,
// guard_win.c on Windows on ARM (both in src/platform/npu). `npu_guard` is set where it was built. Elsewhere there is
// no Snapdragon NPU and nothing to build.
fn main() {
    println!("cargo:rerun-if-changed=src/platform/npu/guard.cpp");
    println!("cargo:rerun-if-changed=src/platform/npu/guard_win.c");
    println!("cargo:rerun-if-changed=src/platform/hip/fitq2_hip.hip");
    println!("cargo:rerun-if-changed=src/platform/hip/dense_hip.hip");
    println!("cargo:rerun-if-changed=src/platform/hip/mqa_hip.hip");
    println!("cargo:rerun-if-changed=src/platform/hip/gdp_hip.hip");
    println!("cargo:rerun-if-changed=src/platform/hip/qwen_hip.hip");
    println!("cargo:rerun-if-changed=src/platform/hip/minicpm_vit_hip.hip");
    println!("cargo:rerun-if-changed=src/platform/hip/rabitq_hip.cuh");
    println!("cargo:rerun-if-changed=src/platform/metal/fitq2_metal.mm");
    println!("cargo:rerun-if-changed=src/platform/metal/fitq2_metal.metal");
    println!("cargo:rerun-if-changed=src/platform/cuda/fitq2_cuda.cu");
    println!("cargo:rerun-if-changed=src/platform/cuda/gemma_cuda.cu");
    println!("cargo:rerun-if-changed=src/platform/cuda/fitq2_decode.cuh");
    println!("cargo:rustc-check-cfg=cfg(npu_guard)");
    println!("cargo:rustc-check-cfg=cfg(fitq2_hip)");
    println!("cargo:rustc-check-cfg=cfg(fitq2_metal)");
    println!("cargo:rustc-check-cfg=cfg(fitq2_cuda)");
    let var = |name: &str| std::env::var(name).unwrap_or_default();
    let (os, arch, env) = (var("CARGO_CFG_TARGET_OS"), var("CARGO_CFG_TARGET_ARCH"), var("CARGO_CFG_TARGET_ENV"));
    if os == "linux" && (arch == "aarch64" || arch == "x86_64") {
        cc::Build::new().cpp(true).file("src/platform/npu/guard.cpp").compile("torc_npu_guard");
        println!("cargo:rustc-cfg=npu_guard");
    } else if os == "windows" && arch == "aarch64" {
        let mut b = cc::Build::new();
        b.file("src/platform/npu/guard_win.c");
        // clang knows __try only with Microsoft's extensions on
        if env != "msvc" {
            b.flag("-fms-extensions");
        }
        // not fatal: an x86-64 machine checking the ARM build has no ARM compiler, and the engine runs without it
        match b.try_compile("torc_npu_guard") {
            Ok(()) => println!("cargo:rustc-cfg=npu_guard"),
            Err(e) => println!(
                "cargo:warning=no C compiler for the NPU tier's guard, so an exception in ggml will end the process: {e}"
            ),
        }
    }
    if std::env::var_os("CARGO_FEATURE_HIP").is_some() {
        build_hip();
    }
    if std::env::var_os("CARGO_FEATURE_METAL").is_some() && os == "macos" {
        build_metal();
    }
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        build_cuda();
    }
}

fn build_cuda() {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=MISFIT_CUDA_ARCH");

    let cuda_env = std::env::var("CUDA_PATH")
        .or_else(|_| std::env::var("CUDA_HOME"))
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let nvcc = std::env::var("NVCC")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| cuda_env.as_ref().map(|r| r.join("bin/nvcc")).filter(|p| p.is_file()))
        .or_else(|| {
            let p = PathBuf::from("/usr/local/cuda/bin/nvcc");
            p.is_file().then_some(p)
        })
        .unwrap_or_else(|| PathBuf::from("nvcc"));

    let nvcc_check = Command::new(&nvcc).arg("--version").output();
    if !matches!(nvcc_check, Ok(ref o) if o.status.success()) {
        panic!("feature `cuda` enabled, but nvcc ({}) could not be executed", nvcc.display());
    }

    let cuda_path = cuda_env
        .or_else(|| {
            nvcc.parent().and_then(Path::parent).filter(|p| p.join("lib64").is_dir()).map(Path::to_path_buf)
        })
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));

    let arch = std::env::var("MISFIT_CUDA_ARCH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "sm_120".to_string());

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR set"));
    let obj_path = out_dir.join("fitq2_cuda.o");
    let gemma_obj_path = out_dir.join("gemma_cuda.o");
    let lib_path = out_dir.join("libtorc_fitq2_cuda.a");

    for (src, obj) in [
        ("src/platform/cuda/fitq2_cuda.cu", &obj_path),
        ("src/platform/cuda/gemma_cuda.cu", &gemma_obj_path),
    ] {
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-O3", "--std=c++17", "-Isrc/platform/cuda", "-Xcompiler", "-fPIC"]);
        for a in arch.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).filter(|s| !s.is_empty()) {
            let sm = a.strip_prefix("sm_").unwrap_or(a);
            cmd.arg("-gencode").arg(format!("arch=compute_{sm},code=sm_{sm}"));
        }
        cmd.args(["-c", src, "-o"]).arg(obj);
        let status = cmd.status().expect("failed to invoke nvcc");
        if !status.success() {
            panic!("nvcc failed to compile {src} (status: {status})");
        }
    }

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .arg(&gemma_obj_path)
        .status()
        .expect("failed to invoke ar");
    if !ar_status.success() {
        panic!("ar failed to archive libtorc_fitq2_cuda.a (status: {ar_status})");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=torc_fitq2_cuda");
    let lib_dir = if cuda_path.join("lib64").is_dir() {
        cuda_path.join("lib64")
    } else {
        cuda_path.join("lib")
    };
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-cfg=fitq2_cuda");
}

fn build_metal() {
    use std::fs;
    use std::path::PathBuf;

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR set"));
    let metal_src = fs::read_to_string("src/platform/metal/fitq2_metal.metal")
        .expect("failed to read src/platform/metal/fitq2_metal.metal");
    let inc_path = out_dir.join("fitq2_metal_src.inc");
    let inc_content = format!("static const char* kFitq2MetalSource = R\"MISFIT_MSL(\n{metal_src}\n)MISFIT_MSL\";\n");
    fs::write(&inc_path, inc_content).expect("failed to write fitq2_metal_src.inc");

    cc::Build::new()
        .cpp(true)
        .file("src/platform/metal/fitq2_metal.mm")
        .include(&out_dir)
        .flag("-ObjC++")
        .flag("-fobjc-arc")
        .flag("-std=c++17")
        .flag("-O3")
        .compile("torc_fitq2_metal");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-cfg=fitq2_metal");
}

fn build_hip() {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=MISFIT_HIP_ARCH");
    println!("cargo:rerun-if-env-changed=AMDGPU_TARGETS");

    let rocm_env = std::env::var("ROCM_PATH").ok().filter(|s| !s.is_empty()).map(PathBuf::from);
    let hipcc = std::env::var("HIPCC")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| rocm_env.as_ref().map(|r| r.join("bin/hipcc")).filter(|p| p.is_file()))
        .or_else(|| {
            let p = PathBuf::from("/opt/rocm/bin/hipcc");
            p.is_file().then_some(p)
        })
        .unwrap_or_else(|| PathBuf::from("hipcc"));

    let hip_check = Command::new(&hipcc).arg("--version").output();
    if !matches!(hip_check, Ok(ref o) if o.status.success()) {
        panic!("feature `hip` enabled, but hipcc ({}) could not be executed", hipcc.display());
    }

    let rocm_path = rocm_env
        .or_else(|| {
            hipcc.parent().and_then(Path::parent).filter(|p| p.join("lib").is_dir()).map(Path::to_path_buf)
        })
        .unwrap_or_else(|| PathBuf::from("/opt/rocm"));

    let targets = std::env::var("MISFIT_HIP_ARCH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("AMDGPU_TARGETS").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| "gfx1151".to_string());

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR set"));
    let obj_path = out_dir.join("fitq2_hip.o");
    let dense_obj_path = out_dir.join("dense_hip.o");
    let mqa_obj_path = out_dir.join("mqa_hip.o");
    let gdp_obj_path = out_dir.join("gdp_hip.o");
    let qwen_obj_path = out_dir.join("qwen_hip.o");
    let minicpm_vit_obj_path = out_dir.join("minicpm_vit_hip.o");
    let lib_path = out_dir.join("libtorc_fitq2_hip.a");

    for (src, obj) in [
        ("src/platform/hip/fitq2_hip.hip", &obj_path),
        ("src/platform/hip/dense_hip.hip", &dense_obj_path),
        ("src/platform/hip/mqa_hip.hip", &mqa_obj_path),
        ("src/platform/hip/gdp_hip.hip", &gdp_obj_path),
        ("src/platform/hip/qwen_hip.hip", &qwen_obj_path),
        ("src/platform/hip/minicpm_vit_hip.hip", &minicpm_vit_obj_path),
    ] {
        let mut cmd = Command::new(&hipcc);
        cmd.args(["-O3", "-std=c++17", "-fPIC"]);
        for arch in targets.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).filter(|s| !s.is_empty()) {
            cmd.arg(format!("--offload-arch={arch}"));
        }
        cmd.args(["-c", src, "-o"]).arg(obj);
        let status = cmd.status().expect("failed to invoke hipcc");
        if !status.success() {
            panic!("hipcc failed to compile {src} (status: {status})");
        }
    }

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .arg(&dense_obj_path)
        .arg(&mqa_obj_path)
        .arg(&gdp_obj_path)
        .arg(&qwen_obj_path)
        .arg(&minicpm_vit_obj_path)
        .status()
        .expect("failed to invoke ar");
    if !ar_status.success() {
        panic!("ar failed to archive libtorc_fitq2_hip.a (status: {ar_status})");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=torc_fitq2_hip");
    println!("cargo:rustc-link-search=native={}", rocm_path.join("lib").display());
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-cfg=fitq2_hip");
}
