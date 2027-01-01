/* Minimal optional CPU host helper for tools/xdna/minicpm_vit_xdna.py.
 *
 * Eliminates Python/NumPy allocation and OpenBLAS thread-spawn overhead on the
 * small host-side ops that run between XDNA 2 AIE2P NPU calls:
 *   - fused LayerNorm (FP32 stats) -> optional FP32 out + BF16 out (RNE)
 *   - AVX-512 multi-head bidirectional attention (post-merger M=264 and merger M=4)
 *   - tanh-approx GELU (merger) and exact erf GELU (resampler)
 *   - AVX-512 FP32 score Softmax -> BF16 (for --npu-attn gemm_only comparison)
 *
 * Pure standard C + OpenMP + libm (+ AVX-512F on Zen 5). Zero external or faf deps.
 * Build: gcc -O3 -march=native -fno-math-errno -shared -fPIC -fopenmp vit_cpu_ops.c -lm -o libvit_cpu_ops.so
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static inline float fast_expf_neg_scalar(float x) {
    if (x < -88.0f) return 0.0f;
    float z = x * 1.4426950408889634f;
    float fi = nearbyintf(z);
    float f = z - fi;
    int32_t i = (int32_t)fi;
    float p = 0.00133335581f;
    p = p * f + 0.00961812911f;
    p = p * f + 0.05550410866f;
    p = p * f + 0.24022650696f;
    p = p * f + 0.69314718056f;
    p = p * f + 1.0f;
    uint32_t e = ((uint32_t)(i + 127)) << 23;
    float s;
    memcpy(&s, &e, 4);
    return p * s;
}

#if defined(__AVX512F__)
static inline __m512 fast_exp_neg_ps512(__m512 x) {
    const __m512 vmin = _mm512_set1_ps(-88.0f);
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 c5 = _mm512_set1_ps(0.00133335581f);
    const __m512 c4 = _mm512_set1_ps(0.00961812911f);
    const __m512 c3 = _mm512_set1_ps(0.05550410866f);
    const __m512 c2 = _mm512_set1_ps(0.24022650696f);
    const __m512 c1 = _mm512_set1_ps(0.69314718056f);
    const __m512 c0 = _mm512_set1_ps(1.0f);

    __m512 xc = _mm512_max_ps(x, vmin);
    __m512 z = _mm512_mul_ps(xc, log2e);
    __m512 fi = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_sub_ps(z, fi);
    __m512i i = _mm512_cvtps_epi32(fi);
    __m512i e = _mm512_slli_epi32(_mm512_add_epi32(i, _mm512_set1_epi32(127)), 23);
    __m512 s = _mm512_castsi512_ps(e);
    __m512 p = _mm512_fmadd_ps(c5, f, c4);
    p = _mm512_fmadd_ps(p, f, c3);
    p = _mm512_fmadd_ps(p, f, c2);
    p = _mm512_fmadd_ps(p, f, c1);
    p = _mm512_fmadd_ps(p, f, c0);
    return _mm512_mul_ps(p, s);
}

static inline __m256i f32x16_to_bf16_rne(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb);
    __m512i r = _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
    return _mm512_cvtepi32_epi16(r);
}
#endif

void vit_f32_to_bf16(const float *x, uint16_t *out, int64_t n) {
#if defined(__AVX512F__)
    #pragma omp parallel for schedule(static) if(n >= 131072)
    for (int64_t i = 0; i < (n & ~15LL); i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        _mm256_storeu_si256((__m256i *)(out + i), f32x16_to_bf16_rne(v));
    }
    for (int64_t i = (n & ~15LL); i < n; ++i) out[i] = f32_to_bf16_rne(x[i]);
#else
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rne(x[i]);
#endif
}

void vit_layernorm_f32_bf16(
    const float *x,
    const uint16_t *w_bf16,
    const uint16_t *b_bf16,
    float *out_f32,     /* nullable */
    uint16_t *out_bf16, /* nullable */
    int rows,
    int cols,
    float eps
) {
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const float *xr = x + (int64_t)r * cols;
        float sum = 0.0f;
#if defined(__AVX512F__)
        __m512 vsum = _mm512_setzero_ps();
        int c = 0;
        for (; c + 16 <= cols; c += 16) vsum = _mm512_add_ps(vsum, _mm512_loadu_ps(xr + c));
        sum = _mm512_reduce_add_ps(vsum);
        for (; c < cols; ++c) sum += xr[c];
        float mean = sum / (float)cols;
        __m512 vmean = _mm512_set1_ps(mean);
        __m512 vvar = _mm512_setzero_ps();
        for (c = 0; c + 16 <= cols; c += 16) {
            __m512 d = _mm512_sub_ps(_mm512_loadu_ps(xr + c), vmean);
            vvar = _mm512_fmadd_ps(d, d, vvar);
        }
        float var_sum = _mm512_reduce_add_ps(vvar);
        for (; c < cols; ++c) {
            float d = xr[c] - mean;
            var_sum += d * d;
        }
        float inv_std = 1.0f / sqrtf(var_sum / (float)cols + eps);
        __m512 vinv = _mm512_set1_ps(inv_std);
        float *of = out_f32 ? (out_f32 + (int64_t)r * cols) : NULL;
        uint16_t *ob = out_bf16 ? (out_bf16 + (int64_t)r * cols) : NULL;
        for (c = 0; c + 16 <= cols; c += 16) {
            __m512 d = _mm512_sub_ps(_mm512_loadu_ps(xr + c), vmean);
            __m256i wb = _mm256_loadu_si256((const __m256i *)(w_bf16 + c));
            __m256i bb = _mm256_loadu_si256((const __m256i *)(b_bf16 + c));
            __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(wb), 16));
            __m512 b = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bb), 16));
            __m512 v = _mm512_fmadd_ps(_mm512_mul_ps(d, vinv), w, b);
            if (of) _mm512_storeu_ps(of + c, v);
            if (ob) _mm256_storeu_si256((__m256i *)(ob + c), f32x16_to_bf16_rne(v));
        }
        for (; c < cols; ++c) {
            float v = (xr[c] - mean) * inv_std * bf16_to_f32(w_bf16[c]) + bf16_to_f32(b_bf16[c]);
            if (of) of[c] = v;
            if (ob) ob[c] = f32_to_bf16_rne(v);
        }
#else
        for (int c = 0; c < cols; ++c) sum += xr[c];
        float mean = sum / (float)cols;
        float var_sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float d = xr[c] - mean;
            var_sum += d * d;
        }
        float inv_std = 1.0f / sqrtf(var_sum / (float)cols + eps);
        float *of = out_f32 ? (out_f32 + (int64_t)r * cols) : NULL;
        uint16_t *ob = out_bf16 ? (out_bf16 + (int64_t)r * cols) : NULL;
        for (int c = 0; c < cols; ++c) {
            float v = (xr[c] - mean) * inv_std * bf16_to_f32(w_bf16[c]) + bf16_to_f32(b_bf16[c]);
            if (of) of[c] = v;
            if (ob) ob[c] = f32_to_bf16_rne(v);
        }
#endif
    }
}

void vit_gelu_tanh_f32(const float *x, float *out_f32, int64_t n) {
    const float c0 = 0.7978845608f;
    const float c1 = 0.044715f;
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        float xf = x[i];
        float inner = c0 * (xf + c1 * xf * xf * xf);
        out_f32[i] = 0.5f * xf * (1.0f + tanhf(inner));
    }
}

void vit_gelu_exact_f32(const float *x, float *out_f32, int64_t n) {
    const float inv_sqrt2 = 0.7071067811865476f;
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        float xf = x[i];
        out_f32[i] = 0.5f * xf * (1.0f + erff(xf * inv_sqrt2));
    }
}

void vit_softmax_rows_f32_to_bf16(
    const float *scores,
    uint16_t *probs_bf16,
    int rows,
    int cols
) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float *sr = scores + (int64_t)r * cols;
        uint16_t *pr = probs_bf16 + (int64_t)r * cols;
#if defined(__AVX512F__)
        __m512 vmx = _mm512_set1_ps(-1e30f);
        int c = 0;
        for (; c + 16 <= cols; c += 16) vmx = _mm512_max_ps(vmx, _mm512_loadu_ps(sr + c));
        float mx = _mm512_reduce_max_ps(vmx);
        for (; c < cols; ++c) if (sr[c] > mx) mx = sr[c];
        vmx = _mm512_set1_ps(mx);

        float tmp_stack[2048];
        float *tmp = (cols <= 2048) ? tmp_stack : (float *)__builtin_alloca((size_t)cols * 4);
        __m512 vsum = _mm512_setzero_ps();
        for (c = 0; c + 16 <= cols; c += 16) {
            __m512 e = fast_exp_neg_ps512(_mm512_sub_ps(_mm512_loadu_ps(sr + c), vmx));
            _mm512_storeu_ps(tmp + c, e);
            vsum = _mm512_add_ps(vsum, e);
        }
        float sum = _mm512_reduce_add_ps(vsum);
        for (; c < cols; ++c) {
            float e = fast_expf_neg_scalar(sr[c] - mx);
            tmp[c] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        __m512 vinv = _mm512_set1_ps(inv);
        for (c = 0; c + 16 <= cols; c += 16) {
            __m512 p = _mm512_mul_ps(_mm512_loadu_ps(tmp + c), vinv);
            _mm256_storeu_si256((__m256i *)(pr + c), f32x16_to_bf16_rne(p));
        }
        for (; c < cols; ++c) pr[c] = f32_to_bf16_rne(tmp[c] * inv);
#else
        float mx = sr[0];
        for (int c = 1; c < cols; ++c) if (sr[c] > mx) mx = sr[c];
        float sum = 0.0f;
        float tmp_stack[2048];
        float *tmp = (cols <= 2048) ? tmp_stack : (float *)__builtin_alloca((size_t)cols * 4);
        for (int c = 0; c < cols; ++c) {
            float e = fast_expf_neg_scalar(sr[c] - mx);
            tmp[c] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int c = 0; c < cols; ++c) pr[c] = f32_to_bf16_rne(tmp[c] * inv);
#endif
    }
}

/* Bidirectional MHA on contiguous [n_win, seq, 3, nh, hd] FP32 qkv -> [n_win*seq, nh*hd] FP32.
 * Uses per-head contiguous Q/K/V scratch + 4-row-blocked AVX-512 FMA kernels (specialized fast
 * path for hd=72, seq<=512) to stay L1/L2-resident and hit high Zen 5 throughput.
 */
void vit_attn_f32(
    const float *qkv,
    float *out,
    int n_win,
    int seq,
    int nh,
    int hd
) {
    const float scale = 1.0f / sqrtf((float)hd);
    const int d = nh * hd;
    const int qkv_stride_seq = 3 * d;
    const int qkv_stride_win = seq * qkv_stride_seq;
    const int total_wh = n_win * nh;
    const int hd_pad = (hd + 15) & ~15;

    #pragma omp parallel for schedule(static) if(total_wh >= 8)
    for (int wh = 0; wh < total_wh; ++wh) {
        int w = wh / nh;
        int h = wh % nh;
        const float *base = qkv + (int64_t)w * qkv_stride_win + h * hd;
        size_t mat_sz = (size_t)seq * hd_pad;
        float q_stack[320 * 80], k_stack[320 * 80], v_stack[320 * 80], s_stack[320 * 4];
        float *ql = (mat_sz <= sizeof(q_stack)/4) ? q_stack : (float *)__builtin_alloca(mat_sz * 4);
        float *kl = (mat_sz <= sizeof(k_stack)/4) ? k_stack : (float *)__builtin_alloca(mat_sz * 4);
        float *vl = (mat_sz <= sizeof(v_stack)/4) ? v_stack : (float *)__builtin_alloca(mat_sz * 4);
        float *scores4 = (seq <= 320) ? s_stack : (float *)__builtin_alloca((size_t)seq * 16);

        for (int i = 0; i < seq; ++i) {
            const float *row = base + (int64_t)i * qkv_stride_seq;
            float *qr = ql + (int64_t)i * hd_pad;
            float *kr = kl + (int64_t)i * hd_pad;
            float *vr = vl + (int64_t)i * hd_pad;
            for (int k = 0; k < hd; ++k) {
                qr[k] = row[k] * scale;
                kr[k] = row[d + k];
                vr[k] = row[2 * d + k];
            }
            for (int k = hd; k < hd_pad; ++k) {
                qr[k] = 0.0f; kr[k] = 0.0f; vr[k] = 0.0f;
            }
        }

#if defined(__AVX512F__)
        if (hd_pad == 80) {
            /* Fast 4-query-row x 5-ZMM (hd=72->80) register-blocked AVX-512 path. */
            int i = 0;
            for (; i + 4 <= seq; i += 4) {
                const float *q0 = ql + (int64_t)(i + 0) * 80;
                const float *q1 = ql + (int64_t)(i + 1) * 80;
                const float *q2 = ql + (int64_t)(i + 2) * 80;
                const float *q3 = ql + (int64_t)(i + 3) * 80;
                __m512 q0_0 = _mm512_loadu_ps(q0), q0_1 = _mm512_loadu_ps(q0+16), q0_2 = _mm512_loadu_ps(q0+32), q0_3 = _mm512_loadu_ps(q0+48), q0_4 = _mm512_loadu_ps(q0+64);
                __m512 q1_0 = _mm512_loadu_ps(q1), q1_1 = _mm512_loadu_ps(q1+16), q1_2 = _mm512_loadu_ps(q1+32), q1_3 = _mm512_loadu_ps(q1+48), q1_4 = _mm512_loadu_ps(q1+64);
                __m512 q2_0 = _mm512_loadu_ps(q2), q2_1 = _mm512_loadu_ps(q2+16), q2_2 = _mm512_loadu_ps(q2+32), q2_3 = _mm512_loadu_ps(q2+48), q2_4 = _mm512_loadu_ps(q2+64);
                __m512 q3_0 = _mm512_loadu_ps(q3), q3_1 = _mm512_loadu_ps(q3+16), q3_2 = _mm512_loadu_ps(q3+32), q3_3 = _mm512_loadu_ps(q3+48), q3_4 = _mm512_loadu_ps(q3+64);

                float *sc0 = scores4, *sc1 = scores4 + seq, *sc2 = scores4 + 2*seq, *sc3 = scores4 + 3*seq;
                __m512 mx0 = _mm512_set1_ps(-1e30f), mx1 = mx0, mx2 = mx0, mx3 = mx0;
                float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
                for (int j = 0; j < seq; ++j) {
                    const float *kj = kl + (int64_t)j * 80;
                    __m512 k0 = _mm512_loadu_ps(kj), k1 = _mm512_loadu_ps(kj+16), k2 = _mm512_loadu_ps(kj+32), k3 = _mm512_loadu_ps(kj+48), k4 = _mm512_loadu_ps(kj+64);
                    __m512 d0 = _mm512_fmadd_ps(q0_4, k4, _mm512_fmadd_ps(q0_3, k3, _mm512_fmadd_ps(q0_2, k2, _mm512_fmadd_ps(q0_1, k1, _mm512_mul_ps(q0_0, k0)))));
                    __m512 d1 = _mm512_fmadd_ps(q1_4, k4, _mm512_fmadd_ps(q1_3, k3, _mm512_fmadd_ps(q1_2, k2, _mm512_fmadd_ps(q1_1, k1, _mm512_mul_ps(q1_0, k0)))));
                    __m512 d2 = _mm512_fmadd_ps(q2_4, k4, _mm512_fmadd_ps(q2_3, k3, _mm512_fmadd_ps(q2_2, k2, _mm512_fmadd_ps(q2_1, k1, _mm512_mul_ps(q2_0, k0)))));
                    __m512 d3 = _mm512_fmadd_ps(q3_4, k4, _mm512_fmadd_ps(q3_3, k3, _mm512_fmadd_ps(q3_2, k2, _mm512_fmadd_ps(q3_1, k1, _mm512_mul_ps(q3_0, k0)))));
                    float s0 = _mm512_reduce_add_ps(d0), s1 = _mm512_reduce_add_ps(d1), s2 = _mm512_reduce_add_ps(d2), s3 = _mm512_reduce_add_ps(d3);
                    sc0[j] = s0; sc1[j] = s1; sc2[j] = s2; sc3[j] = s3;
                    if (s0 > m0) m0 = s0;
                    if (s1 > m1) m1 = s1;
                    if (s2 > m2) m2 = s2;
                    if (s3 > m3) m3 = s3;
                }
                (void)mx0; (void)mx1; (void)mx2; (void)mx3;
                float ms[4] = {m0, m1, m2, m3};
                for (int r = 0; r < 4; ++r) {
                    float *sc = scores4 + r * seq;
                    __m512 vm = _mm512_set1_ps(ms[r]);
                    __m512 vs = _mm512_setzero_ps();
                    int j = 0;
                    for (; j + 16 <= seq; j += 16) {
                        __m512 e = fast_exp_neg_ps512(_mm512_sub_ps(_mm512_loadu_ps(sc + j), vm));
                        _mm512_storeu_ps(sc + j, e);
                        vs = _mm512_add_ps(vs, e);
                    }
                    float sum = _mm512_reduce_add_ps(vs);
                    for (; j < seq; ++j) {
                        float e = fast_expf_neg_scalar(sc[j] - ms[r]);
                        sc[j] = e; sum += e;
                    }
                    float inv = 1.0f / sum;
                    __m512 vinv = _mm512_set1_ps(inv);
                    for (j = 0; j + 16 <= seq; j += 16) _mm512_storeu_ps(sc + j, _mm512_mul_ps(_mm512_loadu_ps(sc + j), vinv));
                    for (; j < seq; ++j) sc[j] *= inv;
                }
                __m512 a0_0=_mm512_setzero_ps(), a0_1=a0_0, a0_2=a0_0, a0_3=a0_0, a0_4=a0_0;
                __m512 a1_0=a0_0, a1_1=a0_0, a1_2=a0_0, a1_3=a0_0, a1_4=a0_0;
                __m512 a2_0=a0_0, a2_1=a0_0, a2_2=a0_0, a2_3=a0_0, a2_4=a0_0;
                __m512 a3_0=a0_0, a3_1=a0_0, a3_2=a0_0, a3_3=a0_0, a3_4=a0_0;
                for (int j = 0; j < seq; ++j) {
                    const float *vj = vl + (int64_t)j * 80;
                    __m512 v0 = _mm512_loadu_ps(vj), v1 = _mm512_loadu_ps(vj+16), v2 = _mm512_loadu_ps(vj+32), v3 = _mm512_loadu_ps(vj+48), v4 = _mm512_loadu_ps(vj+64);
                    __m512 p0 = _mm512_set1_ps(sc0[j]), p1 = _mm512_set1_ps(sc1[j]), p2 = _mm512_set1_ps(sc2[j]), p3 = _mm512_set1_ps(sc3[j]);
                    a0_0=_mm512_fmadd_ps(p0,v0,a0_0); a0_1=_mm512_fmadd_ps(p0,v1,a0_1); a0_2=_mm512_fmadd_ps(p0,v2,a0_2); a0_3=_mm512_fmadd_ps(p0,v3,a0_3); a0_4=_mm512_fmadd_ps(p0,v4,a0_4);
                    a1_0=_mm512_fmadd_ps(p1,v0,a1_0); a1_1=_mm512_fmadd_ps(p1,v1,a1_1); a1_2=_mm512_fmadd_ps(p1,v2,a1_2); a1_3=_mm512_fmadd_ps(p1,v3,a1_3); a1_4=_mm512_fmadd_ps(p1,v4,a1_4);
                    a2_0=_mm512_fmadd_ps(p2,v0,a2_0); a2_1=_mm512_fmadd_ps(p2,v1,a2_1); a2_2=_mm512_fmadd_ps(p2,v2,a2_2); a2_3=_mm512_fmadd_ps(p2,v3,a2_3); a2_4=_mm512_fmadd_ps(p2,v4,a2_4);
                    a3_0=_mm512_fmadd_ps(p3,v0,a3_0); a3_1=_mm512_fmadd_ps(p3,v1,a3_1); a3_2=_mm512_fmadd_ps(p3,v2,a3_2); a3_3=_mm512_fmadd_ps(p3,v3,a3_3); a3_4=_mm512_fmadd_ps(p3,v4,a3_4);
                }
                float tmp80[80];
                __m512 *as[4][5] = {{&a0_0,&a0_1,&a0_2,&a0_3,&a0_4},{&a1_0,&a1_1,&a1_2,&a1_3,&a1_4},{&a2_0,&a2_1,&a2_2,&a2_3,&a2_4},{&a3_0,&a3_1,&a3_2,&a3_3,&a3_4}};
                for (int r = 0; r < 4; ++r) {
                    _mm512_storeu_ps(tmp80,    *as[r][0]);
                    _mm512_storeu_ps(tmp80+16, *as[r][1]);
                    _mm512_storeu_ps(tmp80+32, *as[r][2]);
                    _mm512_storeu_ps(tmp80+48, *as[r][3]);
                    _mm512_storeu_ps(tmp80+64, *as[r][4]);
                    float *oi = out + ((int64_t)w * seq + i + r) * d + h * hd;
                    memcpy(oi, tmp80, (size_t)hd * 4);
                }
            }
            for (; i < seq; ++i) {
                const float *qi = ql + (int64_t)i * 80;
                float mx = -1e30f;
                for (int j = 0; j < seq; ++j) {
                    const float *kj = kl + (int64_t)j * 80;
                    float dot = 0.0f;
                    for (int k = 0; k < hd; ++k) dot += qi[k] * kj[k];
                    scores4[j] = dot;
                    if (dot > mx) mx = dot;
                }
                float sum = 0.0f;
                for (int j = 0; j < seq; ++j) {
                    float e = fast_expf_neg_scalar(scores4[j] - mx);
                    scores4[j] = e; sum += e;
                }
                float inv = 1.0f / sum;
                float *oi = out + ((int64_t)w * seq + i) * d + h * hd;
                for (int k = 0; k < hd; ++k) oi[k] = 0.0f;
                for (int j = 0; j < seq; ++j) {
                    float p = scores4[j] * inv;
                    const float *vj = vl + (int64_t)j * 80;
                    for (int k = 0; k < hd; ++k) oi[k] += p * vj[k];
                }
            }
            continue;
        }
#endif
        for (int i = 0; i < seq; ++i) {
            const float *qi = ql + (int64_t)i * hd_pad;
            float mx = -1e30f;
            for (int j = 0; j < seq; ++j) {
                const float *kj = kl + (int64_t)j * hd_pad;
                float dot = 0.0f;
                for (int k = 0; k < hd; ++k) dot += qi[k] * kj[k];
                scores4[j] = dot;
                if (dot > mx) mx = dot;
            }
            float sum = 0.0f;
            for (int j = 0; j < seq; ++j) {
                float e = fast_expf_neg_scalar(scores4[j] - mx);
                scores4[j] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            float *oi = out + ((int64_t)w * seq + i) * d + h * hd;
            for (int k = 0; k < hd; ++k) oi[k] = 0.0f;
            for (int j = 0; j < seq; ++j) {
                float p = scores4[j] * inv;
                const float *vj = vl + (int64_t)j * hd_pad;
                for (int k = 0; k < hd; ++k) oi[k] += p * vj[k];
            }
        }
    }
}

void vit_set_threads(int n) {
    if (n > 0) omp_set_num_threads(n);
}
