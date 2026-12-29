//! fitq2bench - head-to-head microbenchmark comparing FITQ 2.0 scalar, x86 SIMD (AVX2 / AVX-VNNI / AVX-512 VNNI),
//! and HIP backends (A8 IU8 GEMV/WMMA vs A16 FP16 GEMV/WMMA) on identical FTQ2 inputs and shapes.

use kernels::fitq2::{
    CODE_FQ1P5, CODE_FQ1P75, CODE_FQ2, CODE_FQ2P5, CODE_FQ3, CODE_FQ3P5, CODE_FQ4, CODE_FQ5P5, CODE_FQ6, CODE_PLAIN8,
    Fitq2A8, Fitq2View, backend_info, build_test_slab, fitq2_dequantize_f64, fitq2_matmul_range_scalar,
};
use std::time::Instant;

fn cpu_time_s() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/self/stat")
            && let Some(pos) = s.rfind(')')
        {
            let fields: Vec<&str> = s[pos + 2..].split_whitespace().collect();
            if fields.len() > 12 {
                let ut: f64 = fields[11].parse().unwrap_or(0.0);
                let st: f64 = fields[12].parse().unwrap_or(0.0);
                return (ut + st) / 100.0;
            }
        }
    }
    0.0
}

fn median_and_spread(vals: &mut [f64]) -> (f64, f64, f64) {
    vals.sort_by(|a, b| a.total_cmp(b));
    let mn = vals[0];
    let mx = vals[vals.len() - 1];
    let med = vals[vals.len() / 2];
    (med, mn, mx)
}

fn run_crossover() {
    #[cfg(not(fitq2_hip))]
    {
        eprintln!("--crossover requires --features hip");
        std::process::exit(2);
    }
    #[cfg(fitq2_hip)]
    {
        let shapes: &[(&str, usize, usize, &[(&str, i32)])] = &[
            (
                "nano-moe-up",
                4096,
                768,
                &[
                    ("fq1p5", CODE_FQ1P5),
                    ("fq1p75", CODE_FQ1P75),
                    ("fq2", CODE_FQ2),
                    ("fq2p5", CODE_FQ2P5),
                    ("fq3", CODE_FQ3),
                    ("fq3p5", CODE_FQ3P5),
                    ("fq4", CODE_FQ4),
                ],
            ),
            (
                "nano-moe-down",
                768,
                4096,
                &[
                    ("fq1p5", CODE_FQ1P5),
                    ("fq1p75", CODE_FQ1P75),
                    ("fq2", CODE_FQ2),
                    ("fq2p5", CODE_FQ2P5),
                    ("fq3", CODE_FQ3),
                    ("fq3p5", CODE_FQ3P5),
                    ("fq4", CODE_FQ4),
                ],
            ),
            (
                "nano315-q",
                3072,
                3072,
                &[("fq2p5", CODE_FQ2P5), ("fq3p5", CODE_FQ3P5), ("fq5p5", CODE_FQ5P5), ("fq6", CODE_FQ6), ("plain8", CODE_PLAIN8)],
            ),
            (
                "nano315-k",
                9216,
                3072,
                &[("fq2p5", CODE_FQ2P5), ("fq3p5", CODE_FQ3P5), ("fq5p5", CODE_FQ5P5), ("fq6", CODE_FQ6), ("plain8", CODE_PLAIN8)],
            ),
            (
                "nano315-w1",
                12288,
                3072,
                &[("fq2p5", CODE_FQ2P5), ("fq3p5", CODE_FQ3P5), ("fq5p5", CODE_FQ5P5), ("fq6", CODE_FQ6), ("plain8", CODE_PLAIN8)],
            ),
            (
                "nano315-w2",
                3072,
                12288,
                &[("fq2p5", CODE_FQ2P5), ("fq3p5", CODE_FQ3P5), ("fq5p5", CODE_FQ5P5), ("fq6", CODE_FQ6), ("plain8", CODE_PLAIN8)],
            ),
            (
                "nano315-og",
                3072,
                1536,
                &[("fq2p5", CODE_FQ2P5), ("fq3p5", CODE_FQ3P5), ("fq5p5", CODE_FQ5P5), ("fq6", CODE_FQ6), ("plain8", CODE_PLAIN8)],
            ),
        ];
        let ms: &[usize] = &[1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512];
        println!("shape_tag,n,k,code,m,kernel,med_ms,min_ms,max_ms,gbs,tflops,cos,max_err");
        for &(tag, n, k, codes) in shapes {
            for &(cname, cid) in codes {
                let slab = build_test_slab(cid, n, k, 128, 128, 0x2468_ACE0 ^ (n as u64) ^ (k as u64), false);
                let view = Fitq2View::parse(&slab).expect("valid slab");
                let weight_bytes = view.tiles_bytes.len() as f64 + (view.srow_f32.len() * 4) as f64;
                let _ = kernels::hip::prewarm_fitq2_slab(&view).expect("prewarm");
                for &m in ms {
                    let x: Vec<f32> = (0..m * k).map(|i| (((i * 31 + 7) % 101) as f32 / 50.0) - 1.0).collect();
                    let mut a8 = Fitq2A8::default();
                    a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, m >= 2);
                    let mut y_ref = vec![0.0f32; m * n];
                    if m <= 8 {
                        fitq2_matmul_range_scalar(&view, &a8, &mut y_ref, n, 0, n / 16);
                    }
                    let ops = 2.0 * m as f64 * n as f64 * k as f64;
                    let iters = if m <= 8 { 16 } else if m <= 64 { 8 } else { 4 };
                    let mut ys = [vec![0.0f32; m * n], vec![0.0f32; m * n], vec![0.0f32; m * n], vec![0.0f32; m * n]];
                    let klist = [("a8_gemv", false, 1), ("a8_wmma", false, 2), ("a16_gemv", true, 1), ("a16_wmma", true, 2)];
                    for (ki, &(kname, is_a16, mode)) in klist.iter().enumerate() {
                        let mut samples = [0.0f64; 3];
                        for s in &mut samples {
                            let ns = if is_a16 {
                                kernels::hip::fitq2_hip_matmul_f32_resident(&view, &x, m, &mut ys[ki], mode, iters).unwrap()
                            } else {
                                kernels::hip::fitq2_hip_matmul_a8_resident(&view, &a8, &mut ys[ki], mode, iters).unwrap()
                            };
                            *s = ns as f64 / 1e6;
                        }
                        let (med, mn, mx) = median_and_spread(&mut samples);
                        let dt_s = med / 1000.0;
                        let gbs = (weight_bytes / 1e9) / dt_s;
                        let tf = (ops / 1e12) / dt_s;
                        let (cs, me) = if m <= 8 {
                            let me = ys[ki].iter().zip(&y_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                            (cosine(&ys[ki], &y_ref), me)
                        } else {
                            let me = ys[ki].iter().zip(&ys[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                            (cosine(&ys[ki], &ys[0]), me)
                        };
                        println!("{tag},{n},{k},{cname},{m},{kname},{med:.4},{mn:.4},{mx:.4},{gbs:.2},{tf:.2},{cs:.6},{me:.2e}");
                    }
                }
            }
        }
        kernels::hip::clear_weight_cache();
    }
}

fn run_moe_block() {
    #[cfg(not(fitq2_hip))]
    {
        eprintln!("--moe-block requires --features hip");
        std::process::exit(2);
    }
    #[cfg(fitq2_hip)]
    {
        let lat = 768usize;
        let d_ff = 4096usize;
        let k_top = 10usize;
        let n_pool = 20usize;
        let relu_clamp = 6.0f32;
        let codes = [CODE_FQ1P5, CODE_FQ1P75, CODE_FQ2, CODE_FQ2P5];
        let mut up_slabs = Vec::with_capacity(n_pool);
        let mut dn_slabs = Vec::with_capacity(n_pool);
        for e in 0..n_pool {
            let cid = codes[e % codes.len()];
            up_slabs.push(build_test_slab(cid, d_ff, lat, 128, 128, 0xA000 ^ e as u64, false));
            dn_slabs.push(build_test_slab(cid, lat, d_ff, 128, 128, 0xB000 ^ e as u64, false));
        }
        let up_views: Vec<Fitq2View<'_>> = up_slabs.iter().map(|s| Fitq2View::parse(s).unwrap()).collect();
        let dn_views: Vec<Fitq2View<'_>> = dn_slabs.iter().map(|s| Fitq2View::parse(s).unwrap()).collect();
        for e in 0..n_pool {
            kernels::hip::prewarm_fitq2_slab(&up_views[e]).unwrap();
            kernels::hip::prewarm_fitq2_slab(&dn_views[e]).unwrap();
        }
        let _ = kernels::hip::prof_summary_and_reset();

        println!("m_tok,mode,med_ms,min_ms,max_ms,cpu_s_per_call,cos,max_err,prof");
        for &m_tok in &[1usize, 2, 4, 8, 16, 64, 256, 1024] {
            let x: Vec<f32> = (0..m_tok * lat).map(|i| (((i * 29 + 13) % 97) as f32 / 48.0) - 1.0).collect();
            let mut per_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_pool];
            for t in 0..m_tok {
                for slot in 0..k_top {
                    let e = (t * 7 + slot * 3) % n_pool;
                    let w = (slot + 1) as f32 / ((k_top * (k_top + 1)) as f32 * 0.5);
                    per_exp[e].push((t, w));
                }
            }
            let active: Vec<(Fitq2View<'_>, Fitq2View<'_>, &[(usize, f32)])> = (0..n_pool)
                .filter(|&e| !per_exp[e].is_empty())
                .map(|e| (up_views[e], dn_views[e], per_exp[e].as_slice()))
                .collect();

            // Scalar reference for small M.
            let y_ref = if m_tok <= 4 {
                let mut yr = vec![0.0f32; m_tok * lat];
                for &(uv, dv, items) in &active {
                    let m_e = items.len();
                    let mut x_e = vec![0.0f32; m_e * lat];
                    for (j, &(t, _)) in items.iter().enumerate() {
                        x_e[j * lat..(j + 1) * lat].copy_from_slice(&x[t * lat..(t + 1) * lat]);
                    }
                    let mut a8u = Fitq2A8::default();
                    a8u.prepare_from_f32(&x_e, lat, m_e, lat, uv.rot_in, uv.suh_bits, m_e >= 2);
                    let mut h = vec![0.0f32; m_e * d_ff];
                    fitq2_matmul_range_scalar(&uv, &a8u, &mut h, d_ff, 0, d_ff / 16);
                    for v in &mut h {
                        if *v <= 0.0 {
                            *v = 0.0;
                        } else {
                            let t = relu_clamp * (*v / relu_clamp).tanh();
                            *v = t * t;
                        }
                    }
                    let mut a8d = Fitq2A8::default();
                    a8d.prepare_from_f32(&h, d_ff, m_e, d_ff, dv.rot_in, dv.suh_bits, m_e >= 2);
                    let mut yo = vec![0.0f32; m_e * lat];
                    fitq2_matmul_range_scalar(&dv, &a8d, &mut yo, lat, 0, lat / 16);
                    for (j, &(t, wt)) in items.iter().enumerate() {
                        for c in 0..lat {
                            yr[t * lat + c] += wt * yo[j * lat + c];
                        }
                    }
                }
                Some(yr)
            } else {
                None
            };

            let mut outs = [vec![0.0f32; m_tok * lat], vec![0.0f32; m_tok * lat]];
            let reps = if m_tok <= 16 { 5 } else { 3 };
            for (mi, &(mname, use_a16)) in [("hip_a8", false), ("hip_a16", true)].iter().enumerate() {
                // Warmup
                kernels::hip::fitq2_hip_moe_layer_with_mode(use_a16, &x, lat, d_ff, m_tok, relu_clamp, &active, &mut outs[mi]).unwrap();
                let _ = kernels::hip::prof_summary_and_reset();
                let mut samples = Vec::with_capacity(reps);
                let c0 = cpu_time_s();
                for _ in 0..reps {
                    let t0 = Instant::now();
                    kernels::hip::fitq2_hip_moe_layer_with_mode(use_a16, &x, lat, d_ff, m_tok, relu_clamp, &active, &mut outs[mi]).unwrap();
                    samples.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                let cpu_s = (cpu_time_s() - c0) / reps as f64;
                let prof = kernels::hip::prof_summary_and_reset().unwrap_or_else(|| "off".to_string());
                let (med, mn, mx) = median_and_spread(&mut samples);
                let (cs, me) = if let Some(ref yr) = y_ref {
                    let me = outs[mi].iter().zip(yr).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    (cosine(&outs[mi], yr), me)
                } else {
                    let me = outs[mi].iter().zip(&outs[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    (cosine(&outs[mi], &outs[0]), me)
                };
                println!("{m_tok},{mname},{med:.4},{mn:.4},{mx:.4},{cpu_s:.6},{cs:.6},{me:.2e},\"{prof}\"");
            }
        }
        kernels::hip::clear_weight_cache();
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn print_row(label: &str, dt_s: f64, weight_bytes: f64, ops: f64, cs: f64, max_err: f32) {
    let gbs = (weight_bytes / 1e9) / dt_s;
    let tflops = (ops / 1e12) / dt_s;
    println!(
        "  {label:<22} {:>8.3} ms  {:>7.2} GB/s  {:>6.2} TFLOP/s  cos={cs:.6}  max_err={max_err:.2e}",
        dt_s * 1000.0,
        gbs,
        tflops
    );
}

fn bench_cpu(
    label: &str,
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    y_ref: &[f32],
    iters: usize,
    mut run: impl FnMut(&mut [f32]),
) {
    let mut y = vec![0.0f32; a8.m * view.rows_n];
    run(&mut y);
    let max_err = y_ref.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let cs = cosine(&y, y_ref);
    let t0 = Instant::now();
    for _ in 0..iters {
        run(&mut y);
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let weight_bytes = view.tiles_bytes.len() as f64 + (view.srow_f32.len() * 4) as f64;
    let ops = 2.0 * a8.m as f64 * view.rows_n as f64 * view.cols_k as f64;
    print_row(label, dt, weight_bytes, ops, cs, max_err);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let info = backend_info();
    if args.iter().any(|a| a == "--crossover") {
        eprintln!(
            "FITQ2 active_backend={} compiled_hip={} hip_available={} hip_arch={:?}",
            info.selected.name(), info.compiled_hip, info.hip_available, info.hip_arch
        );
        run_crossover();
        return;
    }
    if args.iter().any(|a| a == "--moe-block") {
        eprintln!(
            "FITQ2 active_backend={} compiled_hip={} hip_available={} hip_arch={:?}",
            info.selected.name(), info.compiled_hip, info.hip_available, info.hip_arch
        );
        run_moe_block();
        return;
    }
    println!(
        "FITQ2 active_backend={} compiled_hip={} hip_available={} hip_arch={:?} fallback={:?}",
        info.selected.name(),
        info.compiled_hip,
        info.hip_available,
        info.hip_arch,
        info.fallback_reason
    );

    let full = std::env::var("FITQ2_BENCH_FULL").as_deref() == Ok("1");
    let shapes: &[(usize, usize)] = &[(4096, 768), (768, 4096), (4096, 4096), (14336, 4096)];
    let codes: &[(&str, i32)] = if full {
        &[
            ("fq1p5", CODE_FQ1P5),
            ("fq1p75", CODE_FQ1P75),
            ("fq2", CODE_FQ2),
            ("fq2p5", CODE_FQ2P5),
            ("fq3", CODE_FQ3),
            ("fq3p5", CODE_FQ3P5),
            ("fq4", CODE_FQ4),
            ("fq6", CODE_FQ6),
            ("plain8", CODE_PLAIN8),
        ]
    } else {
        &[
            ("fq1p5", CODE_FQ1P5),
            ("fq1p75", CODE_FQ1P75),
            ("fq2", CODE_FQ2),
            ("fq2p5", CODE_FQ2P5),
            ("fq3p5", CODE_FQ3P5),
            ("plain8", CODE_PLAIN8),
        ]
    };
    let ms: &[usize] = &[1, 2, 4, 8, 16, 32, 64, 128, 256];

    for &(n, k) in shapes {
        for &(cname, cid) in codes {
            // Keep sweep fast: run full M grid on representative shapes/codes.
            let m_list: &[usize] = if n == 14336 && !full && !matches!(cname, "fq3p5" | "fq2p5" | "plain8") {
                continue;
            } else {
                ms
            };
            let slab = build_test_slab(cid, n, k, 128, 128, 0x1357_9BDF ^ (n as u64) ^ (k as u64), false);
            let view = Fitq2View::parse(&slab).expect("valid slab");
            // Compute exact f64 reference only on small M (fast) to avoid spending minutes in CPU f64 matmul.
            let do_f64_ref = n <= 4096;
            let w_f64 = if do_f64_ref {
                let mut w = vec![0.0f64; n * k];
                fitq2_dequantize_f64(&view, &mut w);
                Some(w)
            } else {
                None
            };
            let weight_bytes = view.tiles_bytes.len() as f64 + (view.srow_f32.len() * 4) as f64;

            for &m in m_list {
                let x: Vec<f32> = (0..m * k).map(|i| (((i * 31 + 7) % 101) as f32 / 50.0) - 1.0).collect();
                let mut a8 = Fitq2A8::default();
                a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, m >= 2);
                let ops = 2.0 * m as f64 * n as f64 * k as f64;
                let mut y_ref_a8 = vec![0.0f32; m * n];
                let check_a8 = m <= 8 && n <= 4096;
                if check_a8 {
                    fitq2_matmul_range_scalar(&view, &a8, &mut y_ref_a8, n, 0, n / 16);
                }
                let y_ref_f64 = if let Some(ref w) = w_f64 {
                    if m <= 4 {
                        let mut yr = vec![0.0f32; m * n];
                        for mi in 0..m {
                            for r in 0..n {
                                let mut acc = 0.0f64;
                                for c in 0..k {
                                    acc += w[r * k + c] * x[mi * k + c] as f64;
                                }
                                yr[mi * n + r] = acc as f32;
                            }
                        }
                        Some(yr)
                    } else {
                        None
                    }
                } else {
                    None
                };

                let iters = if m <= 8 { 16 } else if m <= 64 { 8 } else { 4 };
                println!(
                    "\nshape={n}x{k} code={cname} M={m} ({:.2} MiB tiles):",
                    view.tiles_bytes.len() as f64 / (1024.0 * 1024.0)
                );

                #[cfg(target_arch = "x86_64")]
                if n == 4096 && k == 4096 && matches!(m, 1 | 4 | 32) {
                    let ref_slice = if check_a8 { &y_ref_a8[..] } else { &[][..] };
                    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                        if check_a8 {
                            bench_cpu("x86-avx2", &view, &a8, ref_slice, 3, |y| {
                                unsafe { kernels::x86_fitq2::fitq2_avx2_range(&view, &a8, y, n, 0, n / 16) };
                            });
                        }
                        if std::arch::is_x86_feature_detected!("avxvnni") && check_a8 {
                            bench_cpu("x86-avx-vnni", &view, &a8, ref_slice, 3, |y| {
                                unsafe { kernels::x86_fitq2::fitq2_avxvnni_range(&view, &a8, y, n, 0, n / 16) };
                            });
                        }
                    }
                    if std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                        && std::arch::is_x86_feature_detected!("avx512vl")
                        && std::arch::is_x86_feature_detected!("avx512vnni")
                        && check_a8
                    {
                        bench_cpu("x86-avx512-vnni", &view, &a8, ref_slice, 3, |y| {
                            unsafe { kernels::x86_fitq2::fitq2_avx512vnni_range(&view, &a8, y, n, 0, n / 16) };
                        });
                    }
                }

                #[cfg(fitq2_hip)]
                {
                    let mut y_a8g = vec![0.0f32; m * n];
                    let mut y_a8w = vec![0.0f32; m * n];
                    let mut y_a16g = vec![0.0f32; m * n];
                    let mut y_a16w = vec![0.0f32; m * n];
                    let ns_a8g = kernels::hip::fitq2_hip_matmul_a8_resident(&view, &a8, &mut y_a8g, 1, iters).unwrap();
                    let ns_a8w = kernels::hip::fitq2_hip_matmul_a8_resident(&view, &a8, &mut y_a8w, 2, iters).unwrap();
                    let ns_a16g = kernels::hip::fitq2_hip_matmul_f32_resident(&view, &x, m, &mut y_a16g, 1, iters).unwrap();
                    let ns_a16w = kernels::hip::fitq2_hip_matmul_f32_resident(&view, &x, m, &mut y_a16w, 2, iters).unwrap();
                    let (cs_a8g, err_a8g) = if check_a8 {
                        (cosine(&y_a8g, &y_ref_a8), y_a8g.iter().zip(&y_ref_a8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max))
                    } else { (1.0, 0.0) };
                    let (cs_a8w, err_a8w) = if check_a8 {
                        (cosine(&y_a8w, &y_ref_a8), y_a8w.iter().zip(&y_ref_a8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max))
                    } else { (1.0, 0.0) };
                    let (cs_a16g, err_a16g) = if let Some(ref yr) = y_ref_f64 {
                        (cosine(&y_a16g, yr), y_a16g.iter().zip(yr).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max))
                    } else { (cosine(&y_a16g, &y_a16w), y_a16g.iter().zip(&y_a16w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)) };
                    let (cs_a16w, err_a16w) = if let Some(ref yr) = y_ref_f64 {
                        (cosine(&y_a16w, yr), y_a16w.iter().zip(yr).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max))
                    } else { (1.0, 0.0) };

                    print_row("hip-a8-gemv(dev)", ns_a8g as f64 / 1e9, weight_bytes, ops, cs_a8g, err_a8g);
                    print_row("hip-a8-wmma(dev)", ns_a8w as f64 / 1e9, weight_bytes, ops, cs_a8w, err_a8w);
                    print_row("hip-a16-gemv(dev)", ns_a16g as f64 / 1e9, weight_bytes, ops, cs_a16g, err_a16g);
                    print_row("hip-a16-wmma(dev)", ns_a16w as f64 / 1e9, weight_bytes, ops, cs_a16w, err_a16w);

                    // Also print end-to-end wall timing (including H2D+D2H) at M=1, 32, 128
                    if matches!(m, 1 | 32 | 128) && n == 4096 && k == 4096 {
                        let t0 = Instant::now();
                        for _ in 0..4 {
                            kernels::hip::fitq2_hip_matmul_f32_mode(&view, &x, k, m, &mut y_a16w, n, 0, n / 16, 0).unwrap();
                        }
                        let dt_wall = t0.elapsed().as_secs_f64() / 4.0;
                        print_row("hip-a16-auto(wall)", dt_wall, weight_bytes, ops, cs_a16w, err_a16w);
                    }
                }
            }
        }
    }
    #[cfg(fitq2_hip)]
    kernels::hip::clear_weight_cache();
}
