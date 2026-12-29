//! fitq2bench - microbenchmark comparing FITQ 2.0 scalar, x86 SIMD (AVX2 / AVX-VNNI / AVX-512 VNNI),
//! ARM64 NEON, and optional HIP backends on realistic NemoChonk shapes.

use kernels::fitq2::{
    CODE_FQ2, CODE_FQ3P5, CODE_FQ4, CODE_PLAIN8, Fitq2A8, Fitq2View, backend_info, build_test_slab,
    fitq2_matmul_range_scalar,
};
use std::time::Instant;

fn bench_one(
    label: &str,
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    y_ref: &[f32],
    iters: usize,
    mut run: impl FnMut(&mut [f32]),
) {
    let mut y = vec![0.0f32; a8.m * view.rows_n];
    // Warmup
    run(&mut y);
    let max_err = y_ref.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let t0 = Instant::now();
    for _ in 0..iters {
        run(&mut y);
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let weight_bytes = view.tiles_bytes.len() as f64 + (view.srow_f32.len() * 4) as f64;
    let ops = 2.0 * a8.m as f64 * view.rows_n as f64 * view.cols_k as f64;
    let gbs = (weight_bytes / 1e9) / dt;
    let gops = (ops / 1e9) / dt;
    println!(
        "  {label:<18} {:>8.3} ms  {:>7.2} GB/s  {:>8.2} GOP/s  max_err={max_err:.2e}",
        dt * 1000.0,
        gbs,
        gops
    );
}

fn main() {
    let info = backend_info();
    println!(
        "FITQ2 active_backend={} compiled_hip={} hip_available={} hip_arch={:?} fallback={:?}",
        info.selected.name(),
        info.compiled_hip,
        info.hip_available,
        info.hip_arch,
        info.fallback_reason
    );

    let shapes: &[(usize, usize)] = &[(4096, 4096), (1536, 4096)];
    let codes: &[(&str, i32)] = &[
        ("fq2", CODE_FQ2),
        ("fq3p5", CODE_FQ3P5),
        ("fq4", CODE_FQ4),
        ("plain8", CODE_PLAIN8),
    ];
    let ms: &[usize] = &[1, 4, 32];

    for &(n, k) in shapes {
        for &(cname, cid) in codes {
            let slab = build_test_slab(cid, n, k, 128, 128, 0x1357_9BDF ^ (n as u64), false);
            let view = Fitq2View::parse(&slab).expect("valid slab");
            for &m in ms {
                let x: Vec<f32> = (0..m * k).map(|i| (((i * 31 + 7) % 101) as f32 / 50.0) - 1.0).collect();
                let mut a8 = Fitq2A8::default();
                a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, m >= 2);
                let mut y_ref = vec![0.0f32; m * n];
                fitq2_matmul_range_scalar(&view, &a8, &mut y_ref, n, 0, n / 16);

                let iters = if m <= 4 { 5 } else { 2 };
                println!("\nshape={n}x{k} code={cname} M={m} ({:.2} MiB tiles):", view.tiles_bytes.len() as f64 / (1024.0 * 1024.0));
                bench_one("scalar", &view, &a8, &y_ref, 1, |y| {
                    fitq2_matmul_range_scalar(&view, &a8, y, n, 0, n / 16);
                });
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                        bench_one("x86-avx2", &view, &a8, &y_ref, iters, |y| {
                            unsafe { kernels::x86_fitq2::fitq2_avx2_range(&view, &a8, y, n, 0, n / 16) };
                        });
                    }
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                        && std::arch::is_x86_feature_detected!("avxvnni")
                    {
                        bench_one("x86-avx-vnni", &view, &a8, &y_ref, iters, |y| {
                            unsafe { kernels::x86_fitq2::fitq2_avxvnni_range(&view, &a8, y, n, 0, n / 16) };
                        });
                    }
                    if std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                        && std::arch::is_x86_feature_detected!("avx512vl")
                        && std::arch::is_x86_feature_detected!("avx512vnni")
                    {
                        bench_one("x86-avx512-vnni", &view, &a8, &y_ref, iters, |y| {
                            unsafe { kernels::x86_fitq2::fitq2_avx512vnni_range(&view, &a8, y, n, 0, n / 16) };
                        });
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    if std::arch::is_aarch64_feature_detected!("dotprod") {
                        bench_one("neon-dotprod", &view, &a8, &y_ref, iters, |y| {
                            unsafe { kernels::neon_fitq2::fitq2_dotprod_range(&view, &a8, y, n, 0, n / 16) };
                        });
                    }
                    if std::arch::is_aarch64_feature_detected!("i8mm")
                        && std::arch::is_aarch64_feature_detected!("dotprod")
                    {
                        bench_one("neon-i8mm", &view, &a8, &y_ref, iters, |y| {
                            unsafe { kernels::neon_fitq2::fitq2_i8mm_range(&view, &a8, y, n, 0, n / 16) };
                        });
                    }
                }
                #[cfg(fitq2_hip)]
                {
                    bench_one("hip", &view, &a8, &y_ref, iters, |y| {
                        kernels::hip::fitq2_hip_matmul_range(&view, &a8, y, n, 0, n / 16)
                            .expect("hip matmul failed");
                    });
                }
            }
        }
    }
    #[cfg(fitq2_hip)]
    kernels::hip::clear_weight_cache();
}
