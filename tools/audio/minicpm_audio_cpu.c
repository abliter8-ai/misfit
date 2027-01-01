/* Standalone streaming MiniCPM-o 5.5 audio encoder (Whisper-medium + projector + AvgPool1d).
 *
 * Independent implementation against OpenBMB's public config.json, modeling_minicpmo.py, and
 * llama.cpp-omni audition.cpp (rev 2a346dfb9cfb4e173d2292b2b0af7e40d1228d3b).
 * Zero faf/faf-live dependency, zero external BLAS dependency, weights remain BF16 resident.
 *
 * Build: gcc -O3 -march=native -fno-math-errno -shared -fPIC -fopenmp minicpm_audio_cpu.c -lm -o libminicpm_audio_cpu.so
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <omp.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#define AUD_SR 16000
#define AUD_N_FFT 400
#define AUD_N_FREQ 201 /* 1 + N_FFT / 2 */
#define AUD_HOP 160
#define AUD_HALF_WIN 200
#define AUD_N_MEL 80
#define AUD_CHUNK_FRAMES 100
#define AUD_REDUNDANCY 2
#define AUD_FIRST_REQUIRED 16560 /* 1035 * 16000 / 1000 */
#define AUD_FIRST_CHUNK 16480    /* floor(16560 / 160) * 160 */
#define AUD_D_MODEL 1024
#define AUD_N_LAYERS 24
#define AUD_N_HEADS 16
#define AUD_HEAD_DIM 64
#define AUD_FFN_DIM 4096
#define AUD_OUT_DIM 2048
#define AUD_MAX_CTX 1500
#define AUD_POOL_STEP 5
#define AUD_LN_EPS 1e-5f

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            u = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &u, 4); return f;
#endif
}

static inline uint16_t f32_to_fp16(float x) {
#if defined(__F16C__)
    return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
#endif
}

typedef struct {
    const uint16_t *w; /* [N, K] BF16 */
    const uint16_t *b; /* [N] BF16 or NULL */
    int n, k;
} Bf16Mat;

typedef struct {
    const uint16_t *ln1_w, *ln1_b;
    Bf16Mat q, k, v, out;
    const uint16_t *ln2_w, *ln2_b;
    Bf16Mat fc1, fc2;
} AudioLayerW;

typedef struct {
    /* Borrowed immutable BF16 pointers (owner keeps backing mmap/buffer alive). */
    const uint16_t *conv1_w; /* [1024, 80, 3] */
    const uint16_t *conv1_b; /* [1024] */
    const uint16_t *conv2_w; /* [1024, 1024, 3] */
    const uint16_t *conv2_b; /* [1024] */
    const uint16_t *pos_emb; /* [1500, 1024] */
    AudioLayerW layers[AUD_N_LAYERS];
    const uint16_t *final_ln_w, *final_ln_b;
    Bf16Mat proj1, proj2;

    /* Precomputed mel frontend tables (immutable across sessions). */
    float hann[AUD_N_FFT];
    float dft_cos[AUD_N_FREQ * AUD_N_FFT];
    float dft_sin[AUD_N_FREQ * AUD_N_FFT];
    float mel_filters[AUD_N_MEL * AUD_N_FREQ];
    int n_threads;
    int kv_f16; /* 1 = F16 KV cache (matches OpenBMB audition.cpp), 0 = F32 */
} AudioModel;

typedef struct {
    /* PCM streaming buffers (separate from attention KV cache!). */
    float *pending;
    size_t pending_len, pending_cap;
    float *buffer;
    size_t buffer_len, buffer_cap;
    int64_t base_T;
    int64_t last_emitted_T;
    int prefix_frames;
    double prefix_peak;
    int chunk_idx;

    /* Per-session encoder KV cache (max AUD_MAX_CTX=1500 tokens). */
    int kv_iter;
    int kv_len;
    float *k_f32[AUD_N_LAYERS];    /* [1500, 1024] if kv_f16==0 */
    float *v_f32[AUD_N_LAYERS];
    uint16_t *k_f16[AUD_N_LAYERS]; /* [1500, 1024] if kv_f16==1 */
    uint16_t *v_f16[AUD_N_LAYERS];

    /* Event counters for trace auditing. */
    int pcm_rollovers;
    int kv_clears;
    int last_mel_len;
    int last_n_conv;
    int last_trim_pre;
    int last_trim_suf;
    int last_pos_offset;
    int last_kv_before;
    int last_kv_after;
    int last_fixed_floor;
    int last_pcm_rolled;
    int last_kv_cleared;
} AudioSession;

static void build_slaney_mel_filters(float *filters) {
    /* Exact OpenAI Whisper / librosa Slaney mel filterbank (80 bins, 0..8000 Hz, n_fft=400, sr=16000). */
    const double f_min = 0.0, f_max = 8000.0;
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = (min_log_hz - f_min) / f_sp;
    const double logstep = log(6.4) / 27.0;

    double mel_min = f_min / f_sp;
    double mel_max = min_log_mel + log(f_max / min_log_hz) / logstep;
    double mels[AUD_N_MEL + 2];
    double freqs[AUD_N_MEL + 2];
    for (int i = 0; i < AUD_N_MEL + 2; ++i) {
        mels[i] = mel_min + (mel_max - mel_min) * (double)i / (double)(AUD_N_MEL + 1);
        if (mels[i] >= min_log_mel) freqs[i] = min_log_hz * exp(logstep * (mels[i] - min_log_mel));
        else freqs[i] = f_min + f_sp * mels[i];
    }
    double fftfreqs[AUD_N_FREQ];
    for (int k = 0; k < AUD_N_FREQ; ++k) fftfreqs[k] = ((double)k * (AUD_SR / 2.0)) / (double)(AUD_N_FREQ - 1);
    memset(filters, 0, sizeof(float) * AUD_N_MEL * AUD_N_FREQ);
    for (int m = 0; m < AUD_N_MEL; ++m) {
        double f0 = freqs[m], f1 = freqs[m + 1], f2 = freqs[m + 2];
        double enorm = 2.0 / (f2 - f0);
        for (int k = 0; k < AUD_N_FREQ; ++k) {
            double lower = (fftfreqs[k] - f0) / (f1 - f0);
            double upper = (f2 - fftfreqs[k]) / (f2 - f1);
            double v = fmin(lower, upper);
            if (v > 0.0) filters[m * AUD_N_FREQ + k] = (float)(v * enorm);
        }
    }
}

void audio_model_init_tables(AudioModel *m, int n_threads, int kv_f16) {
    m->n_threads = n_threads > 0 ? n_threads : 4;
    m->kv_f16 = kv_f16 ? 1 : 0;
    const double two_pi = 6.28318530717958647692;
    for (int i = 0; i < AUD_N_FFT; ++i) {
        m->hann[i] = (float)(0.5 * (1.0 - cos(two_pi * (double)i / (double)AUD_N_FFT)));
    }
    for (int k = 0; k < AUD_N_FREQ; ++k) {
        for (int n = 0; n < AUD_N_FFT; ++n) {
            double ang = two_pi * (double)k * (double)n / (double)AUD_N_FFT;
            m->dft_cos[k * AUD_N_FFT + n] = (float)cos(ang);
            m->dft_sin[k * AUD_N_FFT + n] = (float)(-sin(ang));
        }
    }
    build_slaney_mel_filters(m->mel_filters);
}

void audio_model_set_mel_filters(AudioModel *m, const float *filters_80x201) {
    memcpy(m->mel_filters, filters_80x201, sizeof(float) * AUD_N_MEL * AUD_N_FREQ);
}

AudioModel *audio_model_create(int n_threads, int kv_f16) {
    AudioModel *m = (AudioModel *)calloc(1, sizeof(AudioModel));
    audio_model_init_tables(m, n_threads, kv_f16);
    return m;
}

void audio_model_destroy(AudioModel *m) { free(m); }

void audio_model_set_threads(AudioModel *m, int n_threads) {
    if (m && n_threads > 0) m->n_threads = n_threads;
}

void audio_model_set_global_weights(
    AudioModel *m,
    const uint16_t *conv1_w, const uint16_t *conv1_b,
    const uint16_t *conv2_w, const uint16_t *conv2_b,
    const uint16_t *pos_emb,
    const uint16_t *final_ln_w, const uint16_t *final_ln_b,
    const uint16_t *proj1_w, const uint16_t *proj1_b,
    const uint16_t *proj2_w, const uint16_t *proj2_b
) {
    m->conv1_w = conv1_w; m->conv1_b = conv1_b;
    m->conv2_w = conv2_w; m->conv2_b = conv2_b;
    m->pos_emb = pos_emb;
    m->final_ln_w = final_ln_w; m->final_ln_b = final_ln_b;
    m->proj1 = (Bf16Mat){proj1_w, proj1_b, AUD_OUT_DIM, AUD_D_MODEL};
    m->proj2 = (Bf16Mat){proj2_w, proj2_b, AUD_OUT_DIM, AUD_OUT_DIM};
}

void audio_model_set_layer_weights(
    AudioModel *m, int l,
    const uint16_t *ln1_w, const uint16_t *ln1_b,
    const uint16_t *q_w, const uint16_t *q_b,
    const uint16_t *k_w,
    const uint16_t *v_w, const uint16_t *v_b,
    const uint16_t *o_w, const uint16_t *o_b,
    const uint16_t *ln2_w, const uint16_t *ln2_b,
    const uint16_t *fc1_w, const uint16_t *fc1_b,
    const uint16_t *fc2_w, const uint16_t *fc2_b
) {
    if (l < 0 || l >= AUD_N_LAYERS) return;
    AudioLayerW *lw = &m->layers[l];
    lw->ln1_w = ln1_w; lw->ln1_b = ln1_b;
    lw->q = (Bf16Mat){q_w, q_b, AUD_D_MODEL, AUD_D_MODEL};
    lw->k = (Bf16Mat){k_w, NULL, AUD_D_MODEL, AUD_D_MODEL};
    lw->v = (Bf16Mat){v_w, v_b, AUD_D_MODEL, AUD_D_MODEL};
    lw->out = (Bf16Mat){o_w, o_b, AUD_D_MODEL, AUD_D_MODEL};
    lw->ln2_w = ln2_w; lw->ln2_b = ln2_b;
    lw->fc1 = (Bf16Mat){fc1_w, fc1_b, AUD_FFN_DIM, AUD_D_MODEL};
    lw->fc2 = (Bf16Mat){fc2_w, fc2_b, AUD_D_MODEL, AUD_FFN_DIM};
}

AudioSession *audio_session_create(const AudioModel *m) {
    AudioSession *s = (AudioSession *)calloc(1, sizeof(AudioSession));
    s->pending_cap = 32768;
    s->pending = (float *)malloc(s->pending_cap * sizeof(float));
    s->buffer_cap = 32 * AUD_SR;
    s->buffer = (float *)malloc(s->buffer_cap * sizeof(float));
    size_t kv_elems = (size_t)AUD_MAX_CTX * AUD_D_MODEL;
    for (int l = 0; l < AUD_N_LAYERS; ++l) {
        if (m->kv_f16) {
            s->k_f16[l] = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
            s->v_f16[l] = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
        } else {
            s->k_f32[l] = (float *)calloc(kv_elems, sizeof(float));
            s->v_f32[l] = (float *)calloc(kv_elems, sizeof(float));
        }
    }
    s->prefix_peak = -1e20;
    return s;
}

void audio_session_clear_kv(AudioSession *s) {
    s->kv_iter = 0;
    s->kv_len = 0;
}

void audio_session_reset(AudioSession *s) {
    s->pending_len = 0;
    s->buffer_len = 0;
    s->base_T = 0;
    s->last_emitted_T = 0;
    s->prefix_frames = 0;
    s->prefix_peak = -1e20;
    s->chunk_idx = 0;
    audio_session_clear_kv(s);
    s->pcm_rollovers = 0;
    s->kv_clears = 0;
}

void audio_session_destroy(AudioSession *s) {
    if (!s) return;
    free(s->pending);
    free(s->buffer);
    for (int l = 0; l < AUD_N_LAYERS; ++l) {
        free(s->k_f32[l]); free(s->v_f32[l]);
        free(s->k_f16[l]); free(s->v_f16[l]);
    }
    free(s);
}

static void vec_ensure(float **buf, size_t *cap, size_t need) {
    if (need <= *cap) return;
    size_t nc = *cap ? *cap * 2 : 16384;
    while (nc < need) nc *= 2;
    *buf = (float *)realloc(*buf, nc * sizeof(float));
    *cap = nc;
}

/* Exact OpenBMB audition.cpp log_mel_spectrogram with prefix peak tracking. */
static int compute_mel_window(
    const AudioModel *m,
    const float *pcm, size_t n_samples,
    int fixed_floor, int64_t f0, int64_t f1,
    int *prefix_frames, double *prefix_peak,
    float *out_mel /* [80, f1-f0] */
) {
    int first_frame = (int)((f0 > 0 && *prefix_frames > 0) ? ((*prefix_frames < f0) ? *prefix_frames : f0) : 0);
    int64_t first_sample = (int64_t)first_frame * AUD_HOP - AUD_N_FFT / 2;
    int64_t available = (int64_t)n_samples - first_sample;
    float *reflected = NULL;
    const float *input = NULL;
    if (first_sample < 0) {
        int left = (int)(-first_sample);
        reflected = (float *)malloc((size_t)available * sizeof(float));
        int reflect_cnt = (int)((left < (int64_t)n_samples - 1) ? left : (int64_t)n_samples - 1);
        for (int i = 0; i < left - reflect_cnt; ++i) reflected[i] = 0.0f;
        for (int i = 0; i < reflect_cnt; ++i) reflected[left - 1 - i] = pcm[1 + i];
        memcpy(reflected + left, pcm, n_samples * sizeof(float));
        input = reflected;
    } else {
        input = pcm + first_sample;
    }
    int n_len = (int)(n_samples / AUD_HOP) - first_frame;
    int n_len_org = 1 + (int)((n_samples - AUD_N_FFT / 2) / AUD_HOP) - first_frame;
    int out_nx = (int)(f1 - f0);
    float *full = (float *)malloc((size_t)AUD_N_MEL * n_len * sizeof(float));

    int max_valid = (int)(available / AUD_HOP + 1);
    if (max_valid > n_len) max_valid = n_len;

    #pragma omp parallel for schedule(static) num_threads(m->n_threads)
    for (int i = 0; i < n_len; ++i) {
        if (i >= max_valid) {
            float floor_v = -10.0f;
            for (int j = 0; j < AUD_N_MEL; ++j) full[(size_t)j * n_len + i] = floor_v;
            continue;
        }
        int64_t off = (int64_t)i * AUD_HOP;
        int64_t take = available - off;
        if (take > AUD_N_FFT) take = AUD_N_FFT;
        float wframe[AUD_N_FFT];
        for (int n = 0; n < take; ++n) wframe[n] = m->hann[n] * input[off + n];
        for (int n = (int)take; n < AUD_N_FFT; ++n) wframe[n] = 0.0f;

        float pow_spec[AUD_N_FREQ];
        for (int k = 0; k < AUD_N_FREQ; ++k) {
            const float *cr = m->dft_cos + k * AUD_N_FFT;
            const float *sr = m->dft_sin + k * AUD_N_FFT;
            float re = 0.0f, im = 0.0f;
#if defined(__AVX512F__)
            __m512 vre = _mm512_setzero_ps(), vim = _mm512_setzero_ps();
            for (int n = 0; n < AUD_N_FFT; n += 16) {
                __m512 wf = _mm512_loadu_ps(wframe + n);
                vre = _mm512_fmadd_ps(wf, _mm512_loadu_ps(cr + n), vre);
                vim = _mm512_fmadd_ps(wf, _mm512_loadu_ps(sr + n), vim);
            }
            re = _mm512_reduce_add_ps(vre);
            im = _mm512_reduce_add_ps(vim);
#else
            for (int n = 0; n < AUD_N_FFT; ++n) { re += wframe[n] * cr[n]; im += wframe[n] * sr[n]; }
#endif
            pow_spec[k] = re * re + im * im;
        }
        for (int j = 0; j < AUD_N_MEL; ++j) {
            const float *fr = m->mel_filters + j * AUD_N_FREQ;
            double sum = 0.0;
            for (int k = 0; k < AUD_N_FREQ; ++k) sum += (double)pow_spec[k] * (double)fr[k];
            full[(size_t)j * n_len + i] = (float)log10(sum > 1e-10 ? sum : 1e-10);
        }
    }
    free(reflected);

    int stable = n_len_org;
    if (stable < 0) stable = 0;
    if (stable > n_len) stable = n_len;
    double peak = *prefix_peak;
    for (int b = 0; b < AUD_N_MEL; ++b) {
        const float *row = full + (size_t)b * n_len;
        for (int fi = 0; fi < stable; ++fi) if ((double)row[fi] > peak) peak = (double)row[fi];
    }
    *prefix_frames = first_frame + stable;
    *prefix_peak = peak;
    double mmax = peak;
    for (int b = 0; b < AUD_N_MEL; ++b) {
        const float *row = full + (size_t)b * n_len;
        for (int fi = stable; fi < n_len; ++fi) if ((double)row[fi] > mmax) mmax = (double)row[fi];
    }
    mmax = fixed_floor ? -10.0 : (mmax - 8.0);
    float fmax_floor = (float)mmax;

    int s0 = (int)(f0 - first_frame);
    int s1 = (int)(f1 - first_frame);
    if (s0 < 0) s0 = 0;
    if (s1 > n_len) s1 = n_len;
    int got = s1 - s0;
    for (int b = 0; b < AUD_N_MEL; ++b) {
        const float *src = full + (size_t)b * n_len + s0;
        float *dst = out_mel + (size_t)b * out_nx;
        for (int fi = 0; fi < got; ++fi) {
            float v = src[fi] < fmax_floor ? fmax_floor : src[fi];
            dst[fi] = (v + 4.0f) * 0.25f;
        }
    }
    free(full);
    return got;
}

static void layernorm_f32(
    const float *x, const uint16_t *w, const uint16_t *b, float *out, int rows, int cols, float eps
) {
    for (int r = 0; r < rows; ++r) {
        const float *xr = x + (int64_t)r * cols;
        float *orow = out + (int64_t)r * cols;
#if defined(__AVX512F__)
        __m512 vs = _mm512_setzero_ps();
        for (int c = 0; c < cols; c += 16) vs = _mm512_add_ps(vs, _mm512_loadu_ps(xr + c));
        float mean = _mm512_reduce_add_ps(vs) / (float)cols;
        __m512 vm = _mm512_set1_ps(mean), vv = _mm512_setzero_ps();
        for (int c = 0; c < cols; c += 16) {
            __m512 d = _mm512_sub_ps(_mm512_loadu_ps(xr + c), vm);
            vv = _mm512_fmadd_ps(d, d, vv);
        }
        __m512 vi = _mm512_set1_ps(1.0f / sqrtf(_mm512_reduce_add_ps(vv) / (float)cols + eps));
        for (int c = 0; c < cols; c += 16) {
            __m512 d = _mm512_sub_ps(_mm512_loadu_ps(xr + c), vm);
            __m512 ww = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w + c))), 16));
            __m512 bb = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(b + c))), 16));
            _mm512_storeu_ps(orow + c, _mm512_fmadd_ps(_mm512_mul_ps(d, vi), ww, bb));
        }
#else
        float sum = 0.0f; for (int c = 0; c < cols; ++c) sum += xr[c];
        float mean = sum / (float)cols, var = 0.0f;
        for (int c = 0; c < cols; ++c) { float d = xr[c] - mean; var += d * d; }
        float inv = 1.0f / sqrtf(var / (float)cols + eps);
        for (int c = 0; c < cols; ++c) orow[c] = (xr[c] - mean) * inv * bf16_to_f32(w[c]) + bf16_to_f32(b[c]);
#endif
    }
}

/* BF16 weights [N, K] x F32 activations [M, K] -> F32 [M, N], zero weight expansion.
 * Uses AVX-512BF16 or F32-promoted FMA (4-row x 16-col? Better: M-tiled dot products over N with
 * AVX-512 load+shift BF16->F32 so every weight row is read ONCE per M block!).
 */
static void gemm_f32_bf16(
    const float *a, const Bf16Mat *mat, float *c, int m, int n_threads
) {
    const int n = mat->n;
    const int k = mat->k;
    const uint16_t *w = mat->w;
    const uint16_t *b = mat->b;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    /* Convert activation tile [M, K] F32 -> BF16 once, then use Zen 5 hardware VDPBF16PS (2x throughput!). */
    uint16_t *a_bf16 = (uint16_t *)malloc((size_t)m * k * sizeof(uint16_t));
    #pragma omp parallel for schedule(static) num_threads(n_threads) if(m * k >= 32768)
    for (int r = 0; r < m; ++r) {
        const float *ar = a + (int64_t)r * k;
        uint16_t *ab = a_bf16 + (int64_t)r * k;
        for (int kk = 0; kk < k; kk += 32) {
            __m512 lo = _mm512_loadu_ps(ar + kk);
            __m512 hi = _mm512_loadu_ps(ar + kk + 16);
            __m512bh v = _mm512_cvtne2ps_pbh(hi, lo);
            _mm512_storeu_si512((__m512i *)(ab + kk), (__m512i)v);
        }
    }
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int j = 0; j < n; ++j) {
        const __m512bh *wj = (const __m512bh *)(w + (int64_t)j * k);
        float bj = b ? bf16_to_f32(b[j]) : 0.0f;
        int i = 0;
        for (; i + 5 <= m; i += 5) {
            const __m512bh *a0 = (const __m512bh *)(a_bf16 + (int64_t)(i + 0) * k);
            const __m512bh *a1 = (const __m512bh *)(a_bf16 + (int64_t)(i + 1) * k);
            const __m512bh *a2 = (const __m512bh *)(a_bf16 + (int64_t)(i + 2) * k);
            const __m512bh *a3 = (const __m512bh *)(a_bf16 + (int64_t)(i + 3) * k);
            const __m512bh *a4 = (const __m512bh *)(a_bf16 + (int64_t)(i + 4) * k);
            __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0;
            int nvec = k / 32;
            for (int v = 0; v < nvec; ++v) {
                __m512bh wv = (__m512bh)_mm512_loadu_si512((const __m512i *)(wj + v));
                s0 = _mm512_dpbf16_ps(s0, (__m512bh)_mm512_loadu_si512((const __m512i *)(a0 + v)), wv);
                s1 = _mm512_dpbf16_ps(s1, (__m512bh)_mm512_loadu_si512((const __m512i *)(a1 + v)), wv);
                s2 = _mm512_dpbf16_ps(s2, (__m512bh)_mm512_loadu_si512((const __m512i *)(a2 + v)), wv);
                s3 = _mm512_dpbf16_ps(s3, (__m512bh)_mm512_loadu_si512((const __m512i *)(a3 + v)), wv);
                s4 = _mm512_dpbf16_ps(s4, (__m512bh)_mm512_loadu_si512((const __m512i *)(a4 + v)), wv);
            }
            c[(int64_t)(i + 0) * n + j] = _mm512_reduce_add_ps(s0) + bj;
            c[(int64_t)(i + 1) * n + j] = _mm512_reduce_add_ps(s1) + bj;
            c[(int64_t)(i + 2) * n + j] = _mm512_reduce_add_ps(s2) + bj;
            c[(int64_t)(i + 3) * n + j] = _mm512_reduce_add_ps(s3) + bj;
            c[(int64_t)(i + 4) * n + j] = _mm512_reduce_add_ps(s4) + bj;
        }
        for (; i < m; ++i) {
            const __m512bh *ai = (const __m512bh *)(a_bf16 + (int64_t)i * k);
            __m512 s = _mm512_setzero_ps();
            int nvec = k / 32;
            for (int v = 0; v < nvec; ++v) {
                s = _mm512_dpbf16_ps(s, (__m512bh)_mm512_loadu_si512((const __m512i *)(ai + v)), (__m512bh)_mm512_loadu_si512((const __m512i *)(wj + v)));
            }
            c[(int64_t)i * n + j] = _mm512_reduce_add_ps(s) + bj;
        }
    }
    free(a_bf16);
    return;
#endif
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int j = 0; j < n; ++j) {
        const uint16_t *wj = w + (int64_t)j * k;
        float bj = b ? bf16_to_f32(b[j]) : 0.0f;
        /* Process 5 rows of A at a time (exact divisor of M=50 -> reads each BF16 weight row 10x less!). */
        int i = 0;
#if defined(__AVX512F__)
        for (; i + 5 <= m; i += 5) {
            const float *a0 = a + (int64_t)(i + 0) * k;
            const float *a1 = a + (int64_t)(i + 1) * k;
            const float *a2 = a + (int64_t)(i + 2) * k;
            const float *a3 = a + (int64_t)(i + 3) * k;
            const float *a4 = a + (int64_t)(i + 4) * k;
            __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0;
            for (int kk = 0; kk < k; kk += 16) {
                __m256i wb = _mm256_loadu_si256((const __m256i *)(wj + kk));
                __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(wb), 16));
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + kk), wf, s0);
                s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1 + kk), wf, s1);
                s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2 + kk), wf, s2);
                s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3 + kk), wf, s3);
                s4 = _mm512_fmadd_ps(_mm512_loadu_ps(a4 + kk), wf, s4);
            }
            c[(int64_t)(i + 0) * n + j] = _mm512_reduce_add_ps(s0) + bj;
            c[(int64_t)(i + 1) * n + j] = _mm512_reduce_add_ps(s1) + bj;
            c[(int64_t)(i + 2) * n + j] = _mm512_reduce_add_ps(s2) + bj;
            c[(int64_t)(i + 3) * n + j] = _mm512_reduce_add_ps(s3) + bj;
            c[(int64_t)(i + 4) * n + j] = _mm512_reduce_add_ps(s4) + bj;
        }
        for (; i < m; ++i) {
            const float *ai = a + (int64_t)i * k;
            __m512 s = _mm512_setzero_ps();
            for (int kk = 0; kk < k; kk += 16) {
                __m256i wb = _mm256_loadu_si256((const __m256i *)(wj + kk));
                __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(wb), 16));
                s = _mm512_fmadd_ps(_mm512_loadu_ps(ai + kk), wf, s);
            }
            c[(int64_t)i * n + j] = _mm512_reduce_add_ps(s) + bj;
        }
#else
        for (; i < m; ++i) {
            const float *ai = a + (int64_t)i * k;
            float s = bj;
            for (int kk = 0; kk < k; ++kk) s += ai[kk] * bf16_to_f32(wj[kk]);
            c[(int64_t)i * n + j] = s;
        }
#endif
    }
}

static void gelu_exact_inplace(float *x, int n) {
    const float inv_sqrt2 = 0.7071067811865476f;
    for (int i = 0; i < n; ++i) x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * inv_sqrt2));
}

static void conv1d_bf16(
    const float *x, int cin, int len,
    const uint16_t *w, const uint16_t *b, int cout, int stride,
    float *out, int out_len, int n_threads
) {
    /* x: [cin, len], w: [cout, cin, 3], out: [cout, out_len], pad=1, exact erf GELU. */
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int oc = 0; oc < cout; ++oc) {
        float bo = bf16_to_f32(b[oc]);
        const uint16_t *wo = w + (int64_t)oc * cin * 3;
        float *oo = out + (int64_t)oc * out_len;
        for (int t = 0; t < out_len; ++t) {
            float acc = bo;
            int base = t * stride - 1;
            for (int k = 0; k < 3; ++k) {
                int pos = base + k;
                if (pos < 0 || pos >= len) continue;
                for (int ic = 0; ic < cin; ++ic) {
                    acc += x[(int64_t)ic * len + pos] * bf16_to_f32(wo[ic * 3 + k]);
                }
            }
            const float inv_sqrt2 = 0.7071067811865476f;
            oo[t] = 0.5f * acc * (1.0f + erff(acc * inv_sqrt2));
        }
    }
}

/* Encode a mel window [80, mel_len] using current session KV cache; writes optional checkpoints. */
int audio_encode_mel(
    const AudioModel *m,
    AudioSession *s,
    const float *mel, int mel_len,
    int trim_prefix, int trim_suffix,
    float *out_pooled_f32,          /* [n_out, 2048] */
    float *ck_conv2_trimmed,        /* optional [50, 1024] */
    float *ck_layer0,               /* optional [50, 1024] */
    float *ck_layer12,              /* optional [50, 1024] */
    float *ck_layer23,              /* optional [50, 1024] */
    float *ck_final_ln,             /* optional [50, 1024] */
    float *ck_proj,                 /* optional [50, 2048] */
    double *stage_ms_out            /* optional [6]: conv, qkvo, attn, ffn, ln, proj */
) {
    double t0 = 0, t1 = 0;
    double ms_conv = 0, ms_qkvo = 0, ms_attn = 0, ms_ffn = 0, ms_ln = 0, ms_proj = 0;
    int n_conv = (mel_len - 1) / 2 + 1;
    int n_tok = n_conv - trim_prefix - trim_suffix;
    if (n_tok <= 0) return -1;

    /* Separate KV cache clear rule matching audition_encode_window(). */
    int n_cached = s->kv_len;
    s->last_kv_cleared = 0;
    s->last_kv_before = n_cached;
    if (n_cached + n_conv >= AUD_MAX_CTX) {
        audio_session_clear_kv(s);
        s->kv_clears++;
        s->last_kv_cleared = 1;
        n_cached = 0;
    }
    int pos_off = s->kv_iter * n_tok;
    if (pos_off + n_tok > AUD_MAX_CTX) {
        audio_session_clear_kv(s);
        s->kv_clears++;
        s->last_kv_cleared = 1;
        pos_off = 0;
        n_cached = 0;
    }
    s->last_mel_len = mel_len;
    s->last_n_conv = n_conv;
    s->last_trim_pre = trim_prefix;
    s->last_trim_suf = trim_suffix;
    s->last_pos_offset = pos_off;

    t0 = omp_get_wtime();
    float *c1 = (float *)malloc((size_t)AUD_D_MODEL * mel_len * sizeof(float));
    float *c2 = (float *)malloc((size_t)AUD_D_MODEL * n_conv * sizeof(float));
    conv1d_bf16(mel, AUD_N_MEL, mel_len, m->conv1_w, m->conv1_b, AUD_D_MODEL, 1, c1, mel_len, m->n_threads);
    conv1d_bf16(c1, AUD_D_MODEL, mel_len, m->conv2_w, m->conv2_b, AUD_D_MODEL, 2, c2, n_conv, m->n_threads);
    free(c1);

    float *x = (float *)malloc((size_t)n_tok * AUD_D_MODEL * sizeof(float));
    for (int t = 0; t < n_tok; ++t) {
        for (int d = 0; d < AUD_D_MODEL; ++d) {
            x[(int64_t)t * AUD_D_MODEL + d] = c2[(int64_t)d * n_conv + (t + trim_prefix)];
        }
    }
    free(c2);
    if (ck_conv2_trimmed) memcpy(ck_conv2_trimmed, x, (size_t)n_tok * AUD_D_MODEL * sizeof(float));

    for (int t = 0; t < n_tok; ++t) {
        const uint16_t *pe = m->pos_emb + (int64_t)(pos_off + t) * AUD_D_MODEL;
        float *xr = x + (int64_t)t * AUD_D_MODEL;
        for (int d = 0; d < AUD_D_MODEL; ++d) xr[d] += bf16_to_f32(pe[d]);
    }
    t1 = omp_get_wtime(); ms_conv = (t1 - t0) * 1e3;

    float *ln = (float *)malloc((size_t)n_tok * AUD_D_MODEL * sizeof(float));
    float *q = (float *)malloc((size_t)n_tok * AUD_D_MODEL * sizeof(float));
    float *k = (float *)malloc((size_t)n_tok * AUD_D_MODEL * sizeof(float));
    float *v = (float *)malloc((size_t)n_tok * AUD_D_MODEL * sizeof(float));
    float *att = (float *)malloc((size_t)n_tok * AUD_D_MODEL * sizeof(float));
    float *proj = (float *)malloc((size_t)n_tok * AUD_D_MODEL * sizeof(float));
    float *ff = (float *)malloc((size_t)n_tok * AUD_FFN_DIM * sizeof(float));

    const float scale = 1.0f / sqrtf((float)AUD_HEAD_DIM);
    int total_kv = n_cached + n_tok;

    for (int l = 0; l < AUD_N_LAYERS; ++l) {
        const AudioLayerW *lw = &m->layers[l];
        t0 = omp_get_wtime();
        layernorm_f32(x, lw->ln1_w, lw->ln1_b, ln, n_tok, AUD_D_MODEL, AUD_LN_EPS);
        t1 = omp_get_wtime(); ms_ln += (t1 - t0) * 1e3;

        t0 = omp_get_wtime();
        gemm_f32_bf16(ln, &lw->q, q, n_tok, m->n_threads);
        gemm_f32_bf16(ln, &lw->k, k, n_tok, m->n_threads);
        gemm_f32_bf16(ln, &lw->v, v, n_tok, m->n_threads);
        t1 = omp_get_wtime(); ms_qkvo += (t1 - t0) * 1e3;

        /* Append current chunk K, V to per-session KV cache. */
        t0 = omp_get_wtime();
        if (m->kv_f16) {
            uint16_t *kc = s->k_f16[l] + (int64_t)n_cached * AUD_D_MODEL;
            uint16_t *vc = s->v_f16[l] + (int64_t)n_cached * AUD_D_MODEL;
            for (int i = 0; i < n_tok * AUD_D_MODEL; ++i) {
                kc[i] = f32_to_fp16(k[i]);
                vc[i] = f32_to_fp16(v[i]);
            }
        } else {
            memcpy(s->k_f32[l] + (int64_t)n_cached * AUD_D_MODEL, k, (size_t)n_tok * AUD_D_MODEL * sizeof(float));
            memcpy(s->v_f32[l] + (int64_t)n_cached * AUD_D_MODEL, v, (size_t)n_tok * AUD_D_MODEL * sizeof(float));
        }

        /* Bidirectional attention: [n_tok] queries attend to all [total_kv] cached+current tokens. */
        #pragma omp parallel for schedule(static) num_threads(m->n_threads)
        for (int h = 0; h < AUD_N_HEADS; ++h) {
            int ho = h * AUD_HEAD_DIM;
            float scores[AUD_MAX_CTX];
            for (int qi = 0; qi < n_tok; ++qi) {
                const float *qh = q + (int64_t)qi * AUD_D_MODEL + ho;
                float mx = -1e30f;
                for (int ki = 0; ki < total_kv; ++ki) {
                    float dot = 0.0f;
                    if (m->kv_f16) {
                        const uint16_t *kh = s->k_f16[l] + (int64_t)ki * AUD_D_MODEL + ho;
#if defined(__AVX512F__)
                        __m512 vd = _mm512_setzero_ps();
                        for (int d = 0; d < AUD_HEAD_DIM; d += 16) {
                            __m512 kf = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(kh + d)));
                            vd = _mm512_fmadd_ps(_mm512_loadu_ps(qh + d), kf, vd);
                        }
                        dot = _mm512_reduce_add_ps(vd);
#else
                        for (int d = 0; d < AUD_HEAD_DIM; ++d) dot += qh[d] * fp16_to_f32(kh[d]);
#endif
                    } else {
                        const float *kh = s->k_f32[l] + (int64_t)ki * AUD_D_MODEL + ho;
#if defined(__AVX512F__)
                        __m512 vd = _mm512_setzero_ps();
                        for (int d = 0; d < AUD_HEAD_DIM; d += 16) vd = _mm512_fmadd_ps(_mm512_loadu_ps(qh+d), _mm512_loadu_ps(kh+d), vd);
                        dot = _mm512_reduce_add_ps(vd);
#else
                        for (int d = 0; d < AUD_HEAD_DIM; ++d) dot += qh[d] * kh[d];
#endif
                    }
                    float sc = dot * scale;
                    scores[ki] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (int ki = 0; ki < total_kv; ++ki) { float e = expf(scores[ki] - mx); scores[ki] = e; sum += e; }
                float inv = 1.0f / sum;
#if defined(__AVX512F__)
                __m512 a0=_mm512_setzero_ps(), a1=a0, a2=a0, a3=a0;
                for (int ki = 0; ki < total_kv; ++ki) {
                    __m512 vp = _mm512_set1_ps(scores[ki] * inv);
                    if (m->kv_f16) {
                        const uint16_t *vh = s->v_f16[l] + (int64_t)ki * AUD_D_MODEL + ho;
                        a0 = _mm512_fmadd_ps(vp, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vh+0))), a0);
                        a1 = _mm512_fmadd_ps(vp, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vh+16))), a1);
                        a2 = _mm512_fmadd_ps(vp, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vh+32))), a2);
                        a3 = _mm512_fmadd_ps(vp, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vh+48))), a3);
                    } else {
                        const float *vh = s->v_f32[l] + (int64_t)ki * AUD_D_MODEL + ho;
                        a0 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vh+0), a0);
                        a1 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vh+16), a1);
                        a2 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vh+32), a2);
                        a3 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vh+48), a3);
                    }
                }
                float *ao = att + (int64_t)qi * AUD_D_MODEL + ho;
                _mm512_storeu_ps(ao+0, a0); _mm512_storeu_ps(ao+16, a1);
                _mm512_storeu_ps(ao+32, a2); _mm512_storeu_ps(ao+48, a3);
#else
                float acc[AUD_HEAD_DIM];
                memset(acc, 0, sizeof(acc));
                for (int ki = 0; ki < total_kv; ++ki) {
                    float p = scores[ki] * inv;
                    if (m->kv_f16) {
                        const uint16_t *vh = s->v_f16[l] + (int64_t)ki * AUD_D_MODEL + ho;
                        for (int d = 0; d < AUD_HEAD_DIM; ++d) acc[d] += p * fp16_to_f32(vh[d]);
                    } else {
                        const float *vh = s->v_f32[l] + (int64_t)ki * AUD_D_MODEL + ho;
                        for (int d = 0; d < AUD_HEAD_DIM; ++d) acc[d] += p * vh[d];
                    }
                }
                memcpy(att + (int64_t)qi * AUD_D_MODEL + ho, acc, sizeof(acc));
#endif
            }
        }
        t1 = omp_get_wtime(); ms_attn += (t1 - t0) * 1e3;

        t0 = omp_get_wtime();
        gemm_f32_bf16(att, &lw->out, proj, n_tok, m->n_threads);
        for (int i = 0; i < n_tok * AUD_D_MODEL; ++i) x[i] += proj[i];
        t1 = omp_get_wtime(); ms_qkvo += (t1 - t0) * 1e3;

        t0 = omp_get_wtime();
        layernorm_f32(x, lw->ln2_w, lw->ln2_b, ln, n_tok, AUD_D_MODEL, AUD_LN_EPS);
        t1 = omp_get_wtime(); ms_ln += (t1 - t0) * 1e3;

        t0 = omp_get_wtime();
        gemm_f32_bf16(ln, &lw->fc1, ff, n_tok, m->n_threads);
        gelu_exact_inplace(ff, n_tok * AUD_FFN_DIM);
        gemm_f32_bf16(ff, &lw->fc2, proj, n_tok, m->n_threads);
        for (int i = 0; i < n_tok * AUD_D_MODEL; ++i) x[i] += proj[i];
        t1 = omp_get_wtime(); ms_ffn += (t1 - t0) * 1e3;

        if (l == 0 && ck_layer0) memcpy(ck_layer0, x, (size_t)n_tok * AUD_D_MODEL * sizeof(float));
        if (l == 12 && ck_layer12) memcpy(ck_layer12, x, (size_t)n_tok * AUD_D_MODEL * sizeof(float));
        if (l == 23 && ck_layer23) memcpy(ck_layer23, x, (size_t)n_tok * AUD_D_MODEL * sizeof(float));
    }

    s->kv_iter += 1;
    s->kv_len = total_kv;
    s->last_kv_after = total_kv;

    t0 = omp_get_wtime();
    layernorm_f32(x, m->final_ln_w, m->final_ln_b, ln, n_tok, AUD_D_MODEL, AUD_LN_EPS);
    if (ck_final_ln) memcpy(ck_final_ln, ln, (size_t)n_tok * AUD_D_MODEL * sizeof(float));
    t1 = omp_get_wtime(); ms_ln += (t1 - t0) * 1e3;

    t0 = omp_get_wtime();
    float *p1 = (float *)malloc((size_t)n_tok * AUD_OUT_DIM * sizeof(float));
    float *p2 = (float *)malloc((size_t)n_tok * AUD_OUT_DIM * sizeof(float));
    gemm_f32_bf16(ln, &m->proj1, p1, n_tok, m->n_threads);
    for (int i = 0; i < n_tok * AUD_OUT_DIM; ++i) if (p1[i] < 0.0f) p1[i] = 0.0f;
    gemm_f32_bf16(p1, &m->proj2, p2, n_tok, m->n_threads);
    if (ck_proj) memcpy(ck_proj, p2, (size_t)n_tok * AUD_OUT_DIM * sizeof(float));

    int n_out = (n_tok - AUD_POOL_STEP) / AUD_POOL_STEP + 1;
    for (int o = 0; o < n_out; ++o) {
        float *dst = out_pooled_f32 + (int64_t)o * AUD_OUT_DIM;
        for (int d = 0; d < AUD_OUT_DIM; ++d) {
            float sum = 0.0f;
            for (int k = 0; k < AUD_POOL_STEP; ++k) sum += p2[(int64_t)(o * AUD_POOL_STEP + k) * AUD_OUT_DIM + d];
            dst[d] = sum * (1.0f / (float)AUD_POOL_STEP);
        }
    }
    free(p1); free(p2);
    t1 = omp_get_wtime(); ms_proj = (t1 - t0) * 1e3;

    free(x); free(ln); free(q); free(k); free(v); free(att); free(proj); free(ff);
    if (stage_ms_out) {
        stage_ms_out[0] = ms_conv; stage_ms_out[1] = ms_qkvo; stage_ms_out[2] = ms_attn;
        stage_ms_out[3] = ms_ffn;  stage_ms_out[4] = ms_ln;   stage_ms_out[5] = ms_proj;
    }
    return n_out;
}

/* Extract one streaming mel window from arbitrary-sized PCM packets.
 * Buffers until at least AUD_SR (16,000) raw samples are present on chunk 0 before applying
 * leading zero-padding, so packet splitting (e.g. 50x320, 2x8000, 1x16000) yields identical
 * chunk-0 state and pending=80.
 *
 * Returns:  1 = mel window emitted into out_mel (contiguous [80, mel_len_out]),
 *           0 = buffered / waiting for more samples (outputs & encoder state untouched),
 *          <0 = error.
 */
int audio_stream_extract_mel(
    const AudioModel *m, AudioSession *s,
    const float *pcm, size_t n_samples,
    float *out_mel, int max_mel_len,
    int *mel_len_out, int *trim_pre_out, int *trim_suf_out,
    int *seq_id_out, int *fixed_floor_out, int *pcm_rolled_out,
    double *mel_ms_out
) {
    int is_first = (s->chunk_idx == 0);
    if (n_samples > 0 && pcm) {
        vec_ensure(&s->pending, &s->pending_cap, s->pending_len + n_samples);
        memcpy(s->pending + s->pending_len, pcm, n_samples * sizeof(float));
        s->pending_len += n_samples;
    }
    /* Hold raw samples until a full 1-second unit arrives on the first chunk; never pad early. */
    if (is_first && s->pending_len < AUD_SR) {
        return 0;
    }
    size_t need = is_first ? AUD_FIRST_CHUNK : AUD_SR;
    if (!is_first && s->pending_len < need) {
        return 0;
    }
    if (is_first && s->pending_len < AUD_FIRST_REQUIRED) {
        size_t pad = AUD_FIRST_REQUIRED - s->pending_len;
        vec_ensure(&s->pending, &s->pending_cap, AUD_FIRST_REQUIRED);
        memmove(s->pending + pad, s->pending, s->pending_len * sizeof(float));
        memset(s->pending, 0, pad * sizeof(float));
        s->pending_len = AUD_FIRST_REQUIRED;
    }
    if (s->pending_len < need) {
        return 0;
    }

    int pcm_rolled = 0;
    vec_ensure(&s->buffer, &s->buffer_cap, s->buffer_len + need);
    memcpy(s->buffer + s->buffer_len, s->pending, need * sizeof(float));
    s->buffer_len += need;
    memmove(s->pending, s->pending + need, (s->pending_len - need) * sizeof(float));
    s->pending_len -= need;

    /* Separate PCM rollover at L >= 30s (drops 10s, resets mel_prefix). */
    if (s->buffer_len >= (size_t)30 * AUD_SR) {
        size_t drop = (size_t)10 * AUD_SR;
        size_t guard = ((size_t)AUD_SR < s->buffer_len - drop) ? (size_t)AUD_SR : (s->buffer_len - drop);
        if (drop > s->buffer_len - guard) drop = s->buffer_len - guard;
        drop = (drop / AUD_HOP) * AUD_HOP;
        if (drop > 0) {
            memmove(s->buffer, s->buffer + drop, (s->buffer_len - drop) * sizeof(float));
            s->buffer_len -= drop;
            s->base_T += (int64_t)(drop / AUD_HOP);
            s->prefix_frames = 0;
            s->prefix_peak = -1e20;
            s->pcm_rollovers++;
            pcm_rolled = 1;
        }
    }

    size_t L = s->buffer_len;
    int64_t T_full = (int64_t)(L / AUD_HOP);
    int64_t stable_T = (L < AUD_HALF_WIN) ? 0 : (int64_t)((L - AUD_HALF_WIN) / AUD_HOP + 1);
    if (stable_T > T_full) stable_T = T_full;
    int64_t core_start = s->last_emitted_T;
    int64_t core_end = core_start + AUD_CHUNK_FRAMES;
    if (s->base_T + stable_T < core_end + AUD_REDUNDANCY) return 0;

    int64_t emit_start = ((core_start - AUD_REDUNDANCY) > 0 ? (core_start - AUD_REDUNDANCY) : 0) - s->base_T;
    int64_t emit_end = core_end + AUD_REDUNDANCY - s->base_T;
    int mel_len = (int)(emit_end - emit_start);
    if (mel_len <= 0 || mel_len > max_mel_len) return -2;

    s->last_emitted_T = core_end;
    int fixed_floor = (L < (size_t)5 * AUD_SR) ? 1 : 0;
    s->last_fixed_floor = fixed_floor;
    s->last_pcm_rolled = pcm_rolled;

    double tm0 = omp_get_wtime();
    float *mel_buf = out_mel ? out_mel : (float *)malloc((size_t)AUD_N_MEL * mel_len * sizeof(float));
    int got = compute_mel_window(m, s->buffer, L, fixed_floor, emit_start, emit_end,
                                 &s->prefix_frames, &s->prefix_peak, mel_buf);
    double ms_mel = (omp_get_wtime() - tm0) * 1e3;
    if (!out_mel) free(mel_buf);
    if (got <= 0) return -1;

    int prefix_frames_trim = is_first ? 0 : AUD_REDUNDANCY;
    int trim_pre = prefix_frames_trim > 0 ? (prefix_frames_trim + 1) / 2 : 0;
    int trim_suf = (AUD_REDUNDANCY + 1) / 2;
    int seq_id = s->chunk_idx;

    s->last_mel_len = got;
    s->last_n_conv = (got - 1) / 2 + 1;
    s->last_trim_pre = trim_pre;
    s->last_trim_suf = trim_suf;
    s->chunk_idx++;

    if (mel_len_out) *mel_len_out = got;
    if (trim_pre_out) *trim_pre_out = trim_pre;
    if (trim_suf_out) *trim_suf_out = trim_suf;
    if (seq_id_out) *seq_id_out = seq_id;
    if (fixed_floor_out) *fixed_floor_out = fixed_floor;
    if (pcm_rolled_out) *pcm_rolled_out = pcm_rolled;
    if (mel_ms_out) *mel_ms_out = ms_mel;
    return 1;
}

/* Exact OpenBMB audition_stream_encode() contract.
 * Returns: >0 = number of pooled output rows written (10 for regular 1-s unit),
 *           0 = buffered / waiting for more samples (output untouched!),
 *          <0 = error.
 */
int audio_stream_encode(
    const AudioModel *m, AudioSession *s,
    const float *pcm, size_t n_samples,
    float *out_pooled_f32,
    float *ck_mel_out, int *ck_mel_len_out,
    float *ck_conv2, float *ck_l0, float *ck_l12, float *ck_l23,
    float *ck_final_ln, float *ck_proj,
    double *stage_ms_out /* [7]: mel, conv, qkvo, attn, ffn, ln, proj */
) {
    float mel_buf[AUD_N_MEL * 104];
    int got = 0, trim_pre = 0, trim_suf = 0, seq_id = 0, fixed_floor = 0, pcm_rolled = 0;
    double ms_mel = 0.0;
    int rc = audio_stream_extract_mel(
        m, s, pcm, n_samples, mel_buf, 104,
        &got, &trim_pre, &trim_suf, &seq_id, &fixed_floor, &pcm_rolled, &ms_mel
    );
    if (rc <= 0) return rc;
    (void)seq_id; (void)fixed_floor; (void)pcm_rolled;
    if (ck_mel_out && got > 0) memcpy(ck_mel_out, mel_buf, (size_t)AUD_N_MEL * got * sizeof(float));
    if (ck_mel_len_out) *ck_mel_len_out = got;

    double enc_ms[6] = {0};
    int n_out = audio_encode_mel(
        m, s, mel_buf, got, trim_pre, trim_suf, out_pooled_f32,
        ck_conv2, ck_l0, ck_l12, ck_l23, ck_final_ln, ck_proj, enc_ms
    );
    if (stage_ms_out) {
        stage_ms_out[0] = ms_mel;
        for (int i = 0; i < 6; ++i) stage_ms_out[i + 1] = enc_ms[i];
    }
    return n_out;
}

void audio_gelu_exact_f32(float *x, int n) {
    const float inv_sqrt2 = 0.7071067811865476f;
    #pragma omp parallel for schedule(static) if(n >= 32768)
    for (int i = 0; i < n; ++i) x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * inv_sqrt2));
}

void audio_session_get_trace(const AudioSession *s, int *out14) {
    out14[0] = s->chunk_idx;
    out14[1] = (int)s->pending_len;
    out14[2] = (int)s->buffer_len;
    out14[3] = (int)s->base_T;
    out14[4] = s->last_mel_len;
    out14[5] = s->last_n_conv;
    out14[6] = s->last_trim_pre;
    out14[7] = s->last_trim_suf;
    out14[8] = s->last_pos_offset;
    out14[9] = s->last_kv_before;
    out14[10] = s->last_kv_after;
    out14[11] = s->last_fixed_floor;
    out14[12] = s->last_pcm_rolled;
    out14[13] = s->last_kv_cleared;
}
