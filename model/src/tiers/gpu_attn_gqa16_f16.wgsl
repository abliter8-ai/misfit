enable f16;

// gpu.rs's FP16-accelerated attention over a prompt block: query heads in groups of 16 per KV head, head dim 128,
// int8 K/V with per-row scales (e.g. MiniCPM5-15B-A2.5B on Adreno X1-45, double-rate FP16 ALU).
//
// Key design points for Adreno X1 (32 KiB LDS, double-rate FP16, compute bypasses 2 KiB L1):
// 1. Q (64 rows x 128 dims = 16 KiB in f16) is row-normalized to [-1, 1] and preloaded ONCE into LDS (`sq`) before
//    the key-tile loop, eliminating all per-tile global Q traffic and halving score-loop barriers (DC = 32 -> 4 chunks).
// 2. Every LDS write to `vec4<f16>` arrays (`sq`, `skv`, `pt`) is a whole 64-bit `vec4<f16>` owned by one thread
//    (zero 16-bit sub-word races).
// 3. Score dot products accumulate in `f16` per 32-dim chunk (`|sum| <= 32 * 127 = 4064`, zero overflow) and fold
//    into `f32` `s0..s3`; value weighted sums scale `e * (vs / vs_max)` in `[0, 1]`, accumulate in `f16` over the
//    64-key tile (`|sum| <= 64 * 127 = 8128`, zero overflow), and fold into `f32` `a00..a31`.
// 4. All 256 threads compute `exp()` in parallel during softmax (4x SFU throughput).

struct Params { n: u32, pos0: u32, cap: u32, scale: f32, nh: u32, ns: u32, tps: u32, _p2: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;       // [n][nh][32]
@group(0) @binding(2) var<storage, read> k: array<u32>;             // [n_head_kv][cap][32], 4 int8 a word
@group(0) @binding(3) var<storage, read> v: array<u32>;             // [n_head_kv][cap][32]
@group(0) @binding(4) var<storage, read> ks: array<f32>;            // [n_head_kv][cap]
@group(0) @binding(5) var<storage, read> vs: array<f32>;            // [n_head_kv][cap]
@group(0) @binding(6) var<storage, read_write> o: array<vec4<f32>>; // [ns][n][nh][32]
@group(0) @binding(7) var<storage, read_write> ml: array<vec2<f32>>; // [ns][n][nh]: max, sum (ns > 1)
@group(0) @binding(8) var<storage, read_write> fo: array<vec4<f32>>; // [n][nh][32], combine's output

const G: u32 = 16u;
const TQ: u32 = 4u;
const TK: u32 = 64u;
const HV: u32 = 32u;
const DC: u32 = 32u;   // dims per score chunk (4 chunks per 128-dim head)
const VC: u32 = 16u;   // keys per value chunk (4 chunks per 64-key tile)

// Preloaded Q transposed: [128 dims][16 row groups] (16,384 B)
var<workgroup> sq: array<vec4<f16>, 2048>;
// K chunk [32 dims][16 key groups] or V chunk [16 keys][32 col vec4s] or softmax partial sums (4,096 B)
var<workgroup> skv: array<vec4<f16>, 512>;
// Scores then scaled weights transposed: [64 keys][16 row groups] (8,192 B)
var<workgroup> pt: array<vec4<f16>, 1024>;
var<workgroup> rm: array<f32, 64>;
var<workgroup> rl: array<f32, 64>;
var<workgroup> ra: array<f32, 64>;
var<workgroup> qs: array<f32, 64>;
// Scratch: Q inv-max during preload, then tile vs[0..64] during kt loop (256 B)
var<workgroup> tv: array<f32, 64>;
var<workgroup> s_vsmax: f32;
var<workgroup> s_inv_vs: f32;

fn i8x4_h(w: u32) -> vec4<f16> {
    let x = bitcast<i32>(w);
    return vec4<f16>(
        f16(extractBits(x, 0u, 8u)),
        f16(extractBits(x, 8u, 8u)),
        f16(extractBits(x, 16u, 8u)),
        f16(extractBits(x, 24u, 8u))
    );
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let g = wg.y;
    let j0 = wg.x * TQ;
    let ty = li / 16u;
    let tx = li % 16u;
    var a00 = vec4<f32>(0.0); var a01 = vec4<f32>(0.0);
    var a10 = vec4<f32>(0.0); var a11 = vec4<f32>(0.0);
    var a20 = vec4<f32>(0.0); var a21 = vec4<f32>(0.0);
    var a30 = vec4<f32>(0.0); var a31 = vec4<f32>(0.0);

    // 1. Preload Q once per workgroup into `sq` as row-normalized f16 in [-1, 1].
    if (li < 64u) {
        rm[li] = -1e30;
        rl[li] = 0.0;
        let lj = j0 + li / G;
        var rmax = 0.0;
        if (lj < p.n) {
            let base_q = (lj * p.nh + g * G + li % G) * HV;
            for (var c = 0u; c < HV; c++) {
                let av = abs(q[base_q + c]);
                rmax = max(rmax, max(max(av.x, av.y), max(av.z, av.w)));
            }
        }
        qs[li] = rmax * p.scale;
        tv[li] = select(0.0, 1.0 / rmax, rmax > 0.0);
    }
    workgroupBarrier();
    // 256 threads = 16 row-groups (rg = ty) x 16 dim-pairs of 8 dims (dc = tx): whole vec4<f16> writes.
    {
        let rg = ty;
        let dc = tx;
        let r0 = rg * 4u;
        let lj = j0 + rg / 4u;
        let h0 = g * G + (rg % 4u) * 4u;
        let inv0 = tv[r0];
        let inv1 = tv[r0 + 1u];
        let inv2 = tv[r0 + 2u];
        let inv3 = tv[r0 + 3u];
        for (var u = 0u; u < 2u; u++) {
            let cv = dc * 2u + u;
            var q0 = vec4<f32>(0.0);
            var q1 = vec4<f32>(0.0);
            var q2 = vec4<f32>(0.0);
            var q3 = vec4<f32>(0.0);
            if (lj < p.n) {
                let b = (lj * p.nh + h0) * HV + cv;
                q0 = q[b] * inv0;
                q1 = q[b + HV] * inv1;
                q2 = q[b + 2u * HV] * inv2;
                q3 = q[b + 3u * HV] * inv3;
            }
            let d = cv * 4u;
            sq[d * 16u + rg] = vec4<f16>(f16(q0.x), f16(q1.x), f16(q2.x), f16(q3.x));
            sq[(d + 1u) * 16u + rg] = vec4<f16>(f16(q0.y), f16(q1.y), f16(q2.y), f16(q3.y));
            sq[(d + 2u) * 16u + rg] = vec4<f16>(f16(q0.z), f16(q1.z), f16(q2.z), f16(q3.z));
            sq[(d + 3u) * 16u + rg] = vec4<f16>(f16(q0.w), f16(q1.w), f16(q2.w), f16(q3.w));
        }
    }
    workgroupBarrier();

    let last = p.pos0 + min(j0 + TQ, p.n);
    let ntile = (last + TK - 1u) / TK;
    let t_lo = min(wg.z * p.tps, ntile);
    let t_hi = min(t_lo + p.tps, ntile);
    let kb = g * p.cap;
    let my_pos = p.pos0 + j0 + ty / 4u;
    let qs4 = vec4<f32>(qs[ty * 4u], qs[ty * 4u + 1u], qs[ty * 4u + 2u], qs[ty * 4u + 3u]);

    for (var kt = t_lo; kt < t_hi; kt++) {
        let k0 = kt * TK;
        var s0 = vec4<f32>(0.0); var s1 = vec4<f32>(0.0); var s2 = vec4<f32>(0.0); var s3 = vec4<f32>(0.0);
        for (var d0 = 0u; d0 < 128u; d0 += DC) {
            workgroupBarrier();
            // 128 threads load 16 key-groups x 8 u32 words (64 keys x 32 dims) with whole vec4<f16> writes.
            if (li < 128u) {
                let kg = li / 8u;
                let kd = li % 8u;
                let t0 = k0 + kg * 4u;
                let dw = d0 / 4u + kd;
                var k0v = vec4<f16>(f16(0.0));
                var k1v = vec4<f16>(f16(0.0));
                var k2v = vec4<f16>(f16(0.0));
                var k3v = vec4<f16>(f16(0.0));
                if (t0 < last) { k0v = i8x4_h(k[(kb + t0) * HV + dw]); }
                if (t0 + 1u < last) { k1v = i8x4_h(k[(kb + t0 + 1u) * HV + dw]); }
                if (t0 + 2u < last) { k2v = i8x4_h(k[(kb + t0 + 2u) * HV + dw]); }
                if (t0 + 3u < last) { k3v = i8x4_h(k[(kb + t0 + 3u) * HV + dw]); }
                let dd = kd * 4u;
                skv[dd * 16u + kg] = vec4<f16>(k0v.x, k1v.x, k2v.x, k3v.x);
                skv[(dd + 1u) * 16u + kg] = vec4<f16>(k0v.y, k1v.y, k2v.y, k3v.y);
                skv[(dd + 2u) * 16u + kg] = vec4<f16>(k0v.z, k1v.z, k2v.z, k3v.z);
                skv[(dd + 3u) * 16u + kg] = vec4<f16>(k0v.w, k1v.w, k2v.w, k3v.w);
            }
            workgroupBarrier();
            var h0 = vec4<f16>(f16(0.0)); var h1 = vec4<f16>(f16(0.0));
            var h2 = vec4<f16>(f16(0.0)); var h3 = vec4<f16>(f16(0.0));
            for (var d = 0u; d < DC; d++) {
                let qq = sq[(d0 + d) * 16u + ty];
                let kk = skv[d * 16u + tx];
                h0 += qq.x * kk;
                h1 += qq.y * kk;
                h2 += qq.z * kk;
                h3 += qq.w * kk;
            }
            s0 += vec4<f32>(h0);
            s1 += vec4<f32>(h1);
            s2 += vec4<f32>(h2);
            s3 += vec4<f32>(h3);
        }

        // Load tile value scales into tv[0..64] and write causal-masked scores into pt (whole vec4<f16>).
        if (li < 64u) {
            let t = k0 + li;
            tv[li] = select(0.0, vs[kb + t], t < last);
        }
        for (var c = 0u; c < 4u; c++) {
            let t = k0 + tx * 4u + c;
            var r = vec4<f16>(f16(-65000.0));
            if (t < last && t <= my_pos) {
                let vsc = vec4<f32>(s0[c], s1[c], s2[c], s3[c]) * (qs4 * ks[kb + t]);
                r = vec4<f16>(clamp(vsc, vec4<f32>(-60000.0), vec4<f32>(60000.0)));
            }
            pt[(tx * 4u + c) * 16u + ty] = r;
        }
        workgroupBarrier();

        // Phase A of softmax: 64 threads find per-row max and rescale factor; thread 0 computes tile vs_max.
        if (li < 64u) {
            let rg = li / 4u;
            let rc = li % 4u;
            let old = rm[li];
            var mx = old;
            for (var c = 0u; c < TK; c++) {
                mx = max(mx, f32(pt[c * 16u + rg][rc]));
            }
            let a = exp(old - mx);
            rm[li] = mx;
            ra[li] = a;
            if (li == 0u) {
                var vmax = 0.0;
                for (var c = 0u; c < TK; c++) { vmax = max(vmax, tv[c]); }
                s_vsmax = vmax;
                s_inv_vs = select(0.0, 1.0 / vmax, vmax > 0.0);
            }
        }
        workgroupBarrier();

        // Phase B of softmax: ALL 256 threads compute exp() in parallel and write whole vec4<f16> weights.
        {
            let mx4 = vec4<f32>(rm[ty * 4u], rm[ty * 4u + 1u], rm[ty * 4u + 2u], rm[ty * 4u + 3u]);
            let inv_vs = s_inv_vs;
            var lsum = vec4<f32>(0.0);
            for (var c = 0u; c < 4u; c++) {
                let kidx = tx * 4u + c;
                let x = vec4<f32>(pt[kidx * 16u + ty]);
                let live = x > vec4<f32>(-64000.0);
                let e = select(vec4<f32>(0.0), exp(x - mx4), live);
                lsum += e;
                let vs_norm = tv[kidx] * inv_vs;
                pt[kidx * 16u + ty] = vec4<f16>(e * vs_norm);
            }
            skv[ty * 16u + tx] = vec4<f16>(lsum);
        }
        workgroupBarrier();

        // Phase C of softmax: 64 threads sum the 16 partial sums per row into rl[li].
        if (li < 64u) {
            let rg = li / 4u;
            let rc = li % 4u;
            var s = 0.0;
            for (var x = 0u; x < 16u; x++) {
                s += f32(skv[rg * 16u + x][rc]);
            }
            rl[li] = rl[li] * ra[li] + s;
        }

        // Rescale FP32 output accumulators and run FP16 value pass over 4 chunks of VC=16 keys.
        let r0 = ra[ty * 4u]; let r1 = ra[ty * 4u + 1u]; let r2 = ra[ty * 4u + 2u]; let r3 = ra[ty * 4u + 3u];
        a00 *= r0; a01 *= r0;
        a10 *= r1; a11 *= r1;
        a20 *= r2; a21 *= r2;
        a30 *= r3; a31 *= r3;
        var t00 = vec4<f16>(f16(0.0)); var t01 = vec4<f16>(f16(0.0));
        var t10 = vec4<f16>(f16(0.0)); var t11 = vec4<f16>(f16(0.0));
        var t20 = vec4<f16>(f16(0.0)); var t21 = vec4<f16>(f16(0.0));
        var t30 = vec4<f16>(f16(0.0)); var t31 = vec4<f16>(f16(0.0));
        for (var kc = 0u; kc < TK; kc += VC) {
            workgroupBarrier();
            for (var e = 0u; e < 2u; e++) {
                let i = li + 256u * e;
                let kk = i / HV;
                let w = i % HV;
                let t = k0 + kc + kk;
                var u = vec4<f16>(f16(0.0));
                if (t < last) { u = i8x4_h(v[(kb + t) * HV + w]); }
                skv[i] = u;
            }
            workgroupBarrier();
            for (var kk = 0u; kk < VC; kk++) {
                let pv = pt[(kc + kk) * 16u + ty];
                let v0 = skv[kk * HV + tx];
                let v1 = skv[kk * HV + tx + 16u];
                t00 += pv.x * v0; t01 += pv.x * v1;
                t10 += pv.y * v0; t11 += pv.y * v1;
                t20 += pv.z * v0; t21 += pv.z * v1;
                t30 += pv.w * v0; t31 += pv.w * v1;
            }
        }
        let vm = s_vsmax;
        a00 += vec4<f32>(t00) * vm; a01 += vec4<f32>(t01) * vm;
        a10 += vec4<f32>(t10) * vm; a11 += vec4<f32>(t11) * vm;
        a20 += vec4<f32>(t20) * vm; a21 += vec4<f32>(t21) * vm;
        a30 += vec4<f32>(t30) * vm; a31 += vec4<f32>(t31) * vm;
    }
    workgroupBarrier();
    let j = j0 + ty / 4u;
    if (j < p.n) {
        let row = j * p.nh + g * G + (ty % 4u) * 4u;
        if (p.ns == 1u) {
            let hb = row * HV + tx;
            let i0 = 1.0 / rl[ty * 4u]; let i1 = 1.0 / rl[ty * 4u + 1u];
            let i2 = 1.0 / rl[ty * 4u + 2u]; let i3 = 1.0 / rl[ty * 4u + 3u];
            o[hb] = a00 * i0; o[hb + 16u] = a01 * i0;
            o[hb + 32u] = a10 * i1; o[hb + 48u] = a11 * i1;
            o[hb + 64u] = a20 * i2; o[hb + 80u] = a21 * i2;
            o[hb + 96u] = a30 * i3; o[hb + 112u] = a31 * i3;
        } else {
            let rows = p.n * p.nh;
            let hb = (wg.z * rows + row) * HV + tx;
            o[hb] = a00; o[hb + 16u] = a01;
            o[hb + 32u] = a10; o[hb + 48u] = a11;
            o[hb + 64u] = a20; o[hb + 80u] = a21;
            o[hb + 96u] = a30; o[hb + 112u] = a31;
            if (tx < 4u) { ml[wg.z * rows + row + tx] = vec2<f32>(rm[ty * 4u + tx], rl[ty * 4u + tx]); }
        }
    }
}

@compute @workgroup_size(256)
fn combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rows = p.n * p.nh;
    let i = gid.x;
    if (i >= rows * HV) { return; }
    let row = i / HV;
    var mx = -1e30;
    for (var s = 0u; s < p.ns; s++) { mx = max(mx, ml[s * rows + row].x); }
    var acc = vec4<f32>(0.0);
    var l = 0.0;
    for (var s = 0u; s < p.ns; s++) {
        let w = ml[s * rows + row];
        if (w.y > 0.0) {
            let f = exp(w.x - mx);
            acc += o[s * rows * HV + i] * f;
            l += w.y * f;
        }
    }
    fo[i] = acc / l;
}
