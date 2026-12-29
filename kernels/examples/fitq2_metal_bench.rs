//! Section 3 benchmark: Direct packed (A) vs Exact lossless byte expansion (B) vs Tiled FP (C) vs CPU NEON
//! on real Qwen3.5-2B & LFM3-1.7B projection shapes across M = 1, 2, 4, 8, 16, 32, 64, 128.

use kernels::fitq2::{
    CODE_FQ3P5, CODE_FQ4, CODE_FQ4P5, CODE_PLAIN8, CODE_TABLE, Fitq2A8, Fitq2View, code_index,
    fitq2_matmul_range_scalar,
};
use std::time::Instant;

fn build_synthetic_slab(code_id: i32, n: usize, k: usize) -> Vec<u8> {
    let ci = code_index(code_id).unwrap();
    let meta = CODE_TABLE[ci];
    let w = meta.words_u32 as usize;
    let nt = n / 16;
    let kt = k / 16;
    let suh_words = k.div_ceil(32);
    let svh_words = n.div_ceil(32);
    let off_suh = 64usize;
    let off_svh = off_suh + suh_words * 4;
    let off_srow = off_svh + svh_words * 4;
    let off_tiles = (off_srow + n * 4 + 63) & !63;
    let tile_bytes = nt * kt * w * 4;
    let total = off_tiles + tile_bytes;
    let mut buf = vec![0u8; total];
    buf[0..4].copy_from_slice(&0x3251_5446u32.to_le_bytes());
    buf[4..6].copy_from_slice(&2u16.to_le_bytes());
    buf[6..8].copy_from_slice(&1u16.to_le_bytes());
    buf[8..12].copy_from_slice(&code_id.to_le_bytes());
    buf[12..16].copy_from_slice(&(n as u32).to_le_bytes());
    buf[16..20].copy_from_slice(&(k as u32).to_le_bytes());
    buf[20..22].copy_from_slice(&(w as u16).to_le_bytes());
    buf[22..24].copy_from_slice(&meta.centre_x2.to_le_bytes());
    buf[24..28].copy_from_slice(&meta.unit_bits.to_le_bytes());
    buf[28..30].copy_from_slice(&128u16.to_le_bytes());
    buf[30..32].copy_from_slice(&128u16.to_le_bytes());
    buf[32..36].copy_from_slice(&(off_suh as u32).to_le_bytes());
    buf[36..40].copy_from_slice(&(off_svh as u32).to_le_bytes());
    buf[40..44].copy_from_slice(&0u32.to_le_bytes());
    buf[44..48].copy_from_slice(&(off_srow as u32).to_le_bytes());
    buf[48..52].copy_from_slice(&(off_tiles as u32).to_le_bytes());
    buf[52..56].copy_from_slice(&(total as u32).to_le_bytes());
    for i in 0..n {
        let s = 0.02f32 + 0.001 * ((i % 17) as f32);
        buf[off_srow + i * 4..off_srow + (i + 1) * 4].copy_from_slice(&s.to_le_bytes());
    }
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for chunk in buf[off_tiles..].chunks_exact_mut(4) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let v = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32;
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    buf
}

fn main() {
    #[cfg(not(fitq2_metal))]
    {
        eprintln!("Built without --features metal");
        std::process::exit(1);
    }
    #[cfg(fitq2_metal)]
    {
        let info = kernels::metal::device_info().expect("Metal init");
        println!(
            "Metal device: {} | unified={} | recommendedMaxWorkingSet={:.2} GiB",
            info.name,
            info.unified_memory,
            info.recommended_max_working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        let shapes = [
            ("qwen35_gate_qkv", 6144usize, 2048usize, CODE_FQ4),
            ("qwen35_gate_fq4p5", 6144usize, 2048usize, CODE_FQ4P5),
            ("qwen35_down_fq4p5", 2048usize, 6144usize, CODE_FQ4P5),
            ("qwen35_proj_fq3p5", 2048usize, 2048usize, CODE_FQ3P5),
            ("qwen35_plain8_ctrl", 6144usize, 2048usize, CODE_PLAIN8),
        ];
        let ms = [1usize, 2, 4, 8, 16, 32, 64, 128];

        for &(label, n, k, code_id) in &shapes {
            let slab = build_synthetic_slab(code_id, n, k);
            let view = Fitq2View::parse(&slab).unwrap();
            let packed_mib = view.tiles_bytes.len() as f64 / (1024.0 * 1024.0);
            let exp_mib = (n * k) as f64 / (1024.0 * 1024.0);
            println!("\n=== {label} ({n}x{k}) code={} packed={packed_mib:.2} MiB expanded={exp_mib:.2} MiB ===", CODE_TABLE[view.code_idx].name);
            println!("{:>4} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>9}",
                "M", "CPU_1T_ms", "MetA_pk_ms", "MetB_ex_ms", "MetC_fp16", "A_GB/s", "B_GB/s");

            // Measure one-time expand cost
            let x1: Vec<f32> = (0..k).map(|i| ((i % 97) as f32 / 48.0) - 1.0).collect();
            let mut a8_1 = Fitq2A8::default();
            a8_1.prepare_from_f32(&x1, k, 1, k, view.rot_in, view.suh_bits, false);
            let mut y1 = vec![0.0f32; n];
            // Warmup upload + packed
            kernels::metal::matmul_range_mode(&view, &a8_1, &mut y1, n, 0, n / 16, false).unwrap();
            let t_exp = Instant::now();
            kernels::metal::matmul_range_mode(&view, &a8_1, &mut y1, n, 0, n / 16, true).unwrap();
            let expand_plus_1_ms = t_exp.elapsed().as_secs_f64() * 1e3;
            println!("  (one-time expand + first B call: {expand_plus_1_ms:.3} ms)");

            for &m in &ms {
                let x: Vec<f32> = (0..m * k).map(|i| (((i * 31) % 251) as f32 / 125.0) - 1.0).collect();
                let mut a8 = Fitq2A8::default();
                a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, false);
                let mut y_cpu = vec![0.0f32; m * n];
                let mut y_a = vec![0.0f32; m * n];
                let mut y_b = vec![0.0f32; m * n];
                let mut y_c = vec![0.0f32; m * n];

                let iters = if m <= 8 { 20 } else if m <= 32 { 10 } else { 5 };

                // CPU 1T (neon-dotprod)
                let t0 = Instant::now();
                for _ in 0..iters.min(5) {
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        kernels::neon_fitq2::fitq2_dotprod_range(&view, &a8, &mut y_cpu, n, 0, n / 16);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    fitq2_matmul_range_scalar(&view, &a8, &mut y_cpu, n, 0, n / 16);
                }
                let cpu_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters.min(5) as f64);

                // Metal A (direct packed)
                kernels::metal::matmul_range_mode(&view, &a8, &mut y_a, n, 0, n / 16, false).unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    kernels::metal::matmul_range_mode(&view, &a8, &mut y_a, n, 0, n / 16, false).unwrap();
                }
                let a_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);

                // Metal B (exact byte expanded)
                kernels::metal::matmul_range_mode(&view, &a8, &mut y_b, n, 0, n / 16, true).unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    kernels::metal::matmul_range_mode(&view, &a8, &mut y_b, n, 0, n / 16, true).unwrap();
                }
                let b_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);

                // Metal C (tiled FP16)
                kernels::metal::matmul_tiled_fp(&view, &x, m, &mut y_c, n, true).unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    kernels::metal::matmul_tiled_fp(&view, &x, m, &mut y_c, n, true).unwrap();
                }
                let c_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);

                let a_gbs = (view.tiles_bytes.len() as f64 / 1e9) / (a_ms / 1e3);
                let b_gbs = ((n * k) as f64 / 1e9) / (b_ms / 1e3);
                println!(
                    "{:>4} | {:>10.3} | {:>10.3} | {:>10.3} | {:>10.3} | {:>10.1} | {:>9.1}",
                    m, cpu_ms, a_ms, b_ms, c_ms, a_gbs, b_gbs
                );
            }
        }
        let st = kernels::metal::stats();
        println!(
            "\nMetal stats: dispatches={} cmd_buffers={} expands={} bytes_read={:.2} GiB",
            st.dispatches,
            st.cmd_buffers,
            st.expand_dispatches,
            st.bytes_read as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
}
