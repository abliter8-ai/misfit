// npu_qwen35_rabitq.cpp
// Pure Hexagon v73 (HTP0-only) Qwen3.5-2B-pure-Q4_0 inference + Subspace-Deflated Split-RaBitQ.
//
// Guarantees:
// - Links ONLY libggml-hexagon + libggml-base (NO libggml-cpu, NO libggml, NO libllama).
// - Registers ONLY ggml_backend_hexagon_reg() -> single device HTP0.
// - Every weight tensor, KV/DeltaNet state, Split-RaBitQ table (P_q8 in Q8_0, code1 in true 1-bit Q1_0,
//   code2_delta in true 1-bit Q1_0, U/H_32/H_64/rot_s1/scales/sigmas/norms in F32), and compute node
//   runs via ggml_backend_graph_compute(htp, graph) exclusively on HTP0.
// - Split-RaBitQ 2nd-bit decomposition (exact, lossless):
//     s1 in {-1, +1}               (stored in true 1-bit GGML_TYPE_Q1_0, d=1.0)
//     d2 = s1 * (2*b2 - 1) in {-1,+1} (stored in true 1-bit GGML_TYPE_Q1_0, d=1.0)
//     q2 = 2 * s1 + d2 in {-3, -1, +1, +3}  (mathematically identical to MISFIT rabitq_head.rs)
// - Orthogonal WHT rotation (D=2048 = 32 * 64):
//     H_2048(s1 * v) = H_32 @ (H_64 @ (s1 * v))^T  (exact normalized Kronecker WHT on HTP0)

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

extern "C" ggml_backend_reg_t ggml_backend_hexagon_reg(void);

static constexpr double kLift = 64.0; // HTP FP16 recurrence lift (matches kernels/src/platform/npu/split/rec.rs)
static constexpr float kLiftF = 64.0f;
static constexpr int64_t kDM = 2048;
static constexpr int64_t kFF = 6144;
static constexpr int64_t kNLayers = 24;
static constexpr int64_t kNHead = 8;
static constexpr int64_t kNKV = 2;
static constexpr int64_t kHD = 256;
static constexpr int64_t kRopeDim = 64;
static constexpr float kRopeBase = 10000000.0f;
static constexpr float kEps = 1e-6f;
static constexpr int64_t kConvK = 4;
static constexpr int64_t kDS = 128;
static constexpr int64_t kNG = 16; // group_count == time_step_rank == 16
static constexpr int64_t kInner = 2048;
static constexpr int64_t kQKVCh = 6144; // 16*128 (Q) + 16*128 (K) + 16*128 (V)
static constexpr int64_t kVocab = 248320;
static constexpr int64_t kRank = 128;

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static uint64_t xorshift64(uint64_t& s) {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
}

static void wht_pow2_inplace_f32(std::vector<float>& v) {
    const size_t n = v.size();
    for (size_t h = 1; h < n; h <<= 1) {
        const size_t step = h << 1;
        for (size_t i = 0; i < n; i += step) {
            for (size_t j = 0; j < h; ++j) {
                float a = v[i + j];
                float b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt((float)n);
    for (float& x : v) x *= inv;
}

static std::vector<float> make_norm_wht_mat(int n) {
    std::vector<float> M(n * n, 0.0f);
    for (int col = 0; col < n; ++col) {
        std::vector<float> e(n, 0.0f);
        e[col] = 1.0f;
        wht_pow2_inplace_f32(e);
        // Symmetric: M[row * n + col] = e[row]
        for (int row = 0; row < n; ++row) M[row * n + col] = e[row];
    }
    return M;
}

static std::vector<float> build_rot_s1(int dm, uint64_t seed) {
    std::vector<float> s(dm);
    for (int i = 0; i < dm; ++i) {
        s[i] = (xorshift64(seed) & 1ULL) ? -1.0f : 1.0f;
    }
    return s;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 reader (zero external deps, mmap/seek backed)
// ---------------------------------------------------------------------------
struct GgufTensorInfo {
    std::string name;
    std::vector<int64_t> dims;
    ggml_type ty = GGML_TYPE_F32;
    uint64_t offset = 0;
};

struct GgufFile {
    FILE* fp = nullptr;
    uint64_t data_offset = 0;
    std::map<std::string, GgufTensorInfo> tensors;
    std::vector<std::string> vocab;
    int32_t eos_id = 248046;

    ~GgufFile() { if (fp) fclose(fp); }

    uint64_t r_u64() { uint64_t v; if (fread(&v, 8, 1, fp) != 1) abort(); return v; }
    uint32_t r_u32() { uint32_t v; if (fread(&v, 4, 1, fp) != 1) abort(); return v; }
    std::string r_str() {
        uint64_t n = r_u64();
        std::string s(n, '\0');
        if (n && fread(&s[0], 1, n, fp) != n) abort();
        return s;
    }
    void skip_scalar(uint32_t vt) {
        size_t sz = 0;
        switch (vt) {
            case 0: case 1: case 7: sz = 1; break;
            case 2: case 3: sz = 2; break;
            case 4: case 5: case 6: sz = 4; break;
            case 10: case 11: case 12: sz = 8; break;
            case 8: (void)r_str(); return;
            default: fprintf(stderr, "unsupported gguf vt=%u\n", vt); abort();
        }
        if (fseek(fp, (long)sz, SEEK_CUR) != 0) abort();
    }
    void open(const std::string& path) {
        fp = fopen(path.c_str(), "rb");
        if (!fp) { fprintf(stderr, "cannot open %s\n", path.c_str()); abort(); }
        char magic[4];
        if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "GGUF", 4) != 0) abort();
        uint32_t ver = r_u32();
        if (ver != 3) { fprintf(stderr, "expected GGUF v3 got %u\n", ver); abort(); }
        uint64_t nt = r_u64();
        uint64_t nkv = r_u64();
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = r_str();
            uint32_t vt = r_u32();
            if (k == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = r_u32();
                uint64_t ln = r_u64();
                assert(et == 8);
                vocab.reserve(ln);
                for (uint64_t j = 0; j < ln; ++j) vocab.push_back(r_str());
            } else if (k == "tokenizer.ggml.eos_token_id" && vt == 4) {
                eos_id = (int32_t)r_u32();
            } else if (vt == 9) {
                uint32_t et = r_u32();
                uint64_t ln = r_u64();
                for (uint64_t j = 0; j < ln; ++j) skip_scalar(et);
            } else {
                skip_scalar(vt);
            }
        }
        for (uint64_t i = 0; i < nt; ++i) {
            GgufTensorInfo ti;
            ti.name = r_str();
            uint32_t nd = r_u32();
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) ti.dims[d] = (int64_t)r_u64();
            ti.ty = (ggml_type)r_u32();
            ti.offset = r_u64();
            tensors[ti.name] = ti;
        }
        long pos = ftell(fp);
        data_offset = (uint64_t)((pos + 31) & ~31L);
    }
    const GgufTensorInfo& need(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "missing tensor: %s\n", name.c_str());
            abort();
        }
        return it->second;
    }
    std::vector<uint8_t> read_raw(const GgufTensorInfo& ti) {
        size_t nb = ggml_row_size(ti.ty, ti.dims[0]);
        for (size_t d = 1; d < ti.dims.size(); ++d) nb *= (size_t)ti.dims[d];
        std::vector<uint8_t> buf(nb);
        if (fseek(fp, (long)(data_offset + ti.offset), SEEK_SET) != 0) abort();
        if (fread(buf.data(), 1, nb, fp) != nb) abort();
        return buf;
    }
};

static std::string gpt2_unescape_token(const std::string& tok) {
    // Decode GPT-2 byte-level BPE unicode chars back to raw bytes.
    static bool init = false;
    static std::map<uint32_t, uint8_t> map_b;
    if (!init) {
        init = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            uint32_t ch = keep ? (uint32_t)b : (uint32_t)(256 + extra++);
            map_b[ch] = (uint8_t)b;
        }
    }
    std::string out;
    for (size_t i = 0; i < tok.size();) {
        unsigned char c = (unsigned char)tok[i];
        uint32_t cp = 0;
        size_t adv = 1;
        if ((c & 0x80) == 0) { cp = c; adv = 1; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < tok.size()) {
            cp = ((c & 0x1F) << 6) | ((unsigned char)tok[i+1] & 0x3F); adv = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < tok.size()) {
            cp = ((c & 0x0F) << 12) | (((unsigned char)tok[i+1] & 0x3F) << 6) | ((unsigned char)tok[i+2] & 0x3F); adv = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < tok.size()) {
            cp = ((c & 0x07) << 18) | (((unsigned char)tok[i+1] & 0x3F) << 12) | (((unsigned char)tok[i+2] & 0x3F) << 6) | ((unsigned char)tok[i+3] & 0x3F); adv = 4;
        } else {
            out.push_back((char)c); i += 1; continue;
        }
        auto it = map_b.find(cp);
        if (it != map_b.end()) out.push_back((char)it->second);
        else out.append(tok, i, adv);
        i += adv;
    }
    return out;
}

// ---------------------------------------------------------------------------
// HTP0-only Qwen3.5-2B model + persistent state
// ---------------------------------------------------------------------------
struct LayerWeights {
    bool is_rec = false;
    ggml_tensor* attn_norm = nullptr;
    ggml_tensor* post_norm = nullptr;
    ggml_tensor* ffn_gate = nullptr;
    ggml_tensor* ffn_up = nullptr;
    ggml_tensor* ffn_down = nullptr;
    // DeltaNet
    ggml_tensor* attn_qkv = nullptr;
    ggml_tensor* attn_gate = nullptr;
    ggml_tensor* ssm_alpha = nullptr;
    ggml_tensor* ssm_beta = nullptr;
    ggml_tensor* ssm_conv1d = nullptr;
    ggml_tensor* ssm_dt_bias = nullptr;
    ggml_tensor* ssm_a = nullptr;
    ggml_tensor* ssm_norm = nullptr;
    ggml_tensor* ssm_out = nullptr;
    // Full GQA Attention
    ggml_tensor* attn_q = nullptr;
    ggml_tensor* attn_k = nullptr;
    ggml_tensor* attn_v = nullptr;
    ggml_tensor* attn_q_norm = nullptr;
    ggml_tensor* attn_k_norm = nullptr;
    ggml_tensor* attn_output = nullptr;
    // Persistent state on HTP0
    ggml_tensor* conv_state = nullptr; // [conv_k-1, qkv_ch] F32
    ggml_tensor* ssm_state = nullptr;  // [ds, ds, ng] F32
    ggml_tensor* k_cache = nullptr;    // [hd, max_ctx, n_kv] F16
    ggml_tensor* v_cache = nullptr;    // [hd, max_ctx, n_kv] F16
};

struct Qwen35Htp {
    ggml_backend_t htp = nullptr;
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    ggml_context* wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_context* sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;

    ggml_tensor* token_embd = nullptr; // tied with output.weight ([2048, 248320] Q4_0)
    ggml_tensor* output_norm = nullptr;
    ggml_tensor* x_cur = nullptr;      // persistent [2048] F32 normalized hidden state on HTP0
    std::array<LayerWeights, kNLayers> L;
    int64_t max_ctx = 2048;
    size_t wbytes = 0, sbytes = 0;

    // Persistent scratch for input token_id / pos / mask
    void reset_state() {
        for (int l = 0; l < kNLayers; ++l) {
            if (L[l].is_rec) {
                std::vector<float> zc((kConvK - 1) * kQKVCh, 0.0f);
                std::vector<float> zs(kDS * kDS * kNG, 0.0f);
                ggml_backend_tensor_set(L[l].conv_state, zc.data(), 0, zc.size() * sizeof(float));
                ggml_backend_tensor_set(L[l].ssm_state, zs.data(), 0, zs.size() * sizeof(float));
            } else {
                ggml_backend_buffer_clear(sbuf, 0);
                break;
            }
        }
        // Always zero entire state buffer cleanly
        ggml_backend_buffer_clear(sbuf, 0);
    }

    ggml_tensor* reg_t(GgufFile& gf, const std::string& name, std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>>& uploads) {
        const auto& ti = gf.need(name);
        ggml_tensor* t = nullptr;
        if (ti.dims.size() == 1) t = ggml_new_tensor_1d(wctx, ti.ty, ti.dims[0]);
        else if (ti.dims.size() == 2) t = ggml_new_tensor_2d(wctx, ti.ty, ti.dims[0], ti.dims[1]);
        else if (ti.dims.size() == 3) t = ggml_new_tensor_3d(wctx, ti.ty, ti.dims[0], ti.dims[1], ti.dims[2]);
        else abort();
        ggml_set_name(t, name.c_str());
        uploads.push_back({t, gf.read_raw(ti)});
        return t;
    }

    void load(GgufFile& gf, int64_t ctx_len) {
        max_ctx = ctx_len;
        ggml_backend_reg_t reg = ggml_backend_hexagon_reg();
        size_t nd = ggml_backend_reg_dev_count(reg);
        if (nd < 1) { fprintf(stderr, "no HTP devices\n"); abort(); }
        dev = ggml_backend_reg_dev_get(reg, 0);
        printf("HTP device: %s (ndev=%zu, ZERO CPU backend loaded)\n", ggml_backend_dev_name(dev), nd);
        htp = ggml_backend_dev_init(dev, nullptr);
        if (!htp) { fprintf(stderr, "HTP init failed\n"); abort(); }
        buft = ggml_backend_dev_buffer_type(dev);

        struct ggml_init_params wp = { 16 * 1024 * 1024, nullptr, true };
        wctx = ggml_init(wp);
        std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>> uploads;
        token_embd = reg_t(gf, "token_embd.weight", uploads);
        output_norm = reg_t(gf, "output_norm.weight", uploads);

        for (int l = 0; l < kNLayers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            L[l].is_rec = ((l + 1) % 4 != 0);
            L[l].attn_norm = reg_t(gf, p + "attn_norm.weight", uploads);
            L[l].post_norm = reg_t(gf, p + "post_attention_norm.weight", uploads);
            L[l].ffn_gate = reg_t(gf, p + "ffn_gate.weight", uploads);
            L[l].ffn_up = reg_t(gf, p + "ffn_up.weight", uploads);
            L[l].ffn_down = reg_t(gf, p + "ffn_down.weight", uploads);
            if (L[l].is_rec) {
                L[l].attn_qkv = reg_t(gf, p + "attn_qkv.weight", uploads);
                L[l].attn_gate = reg_t(gf, p + "attn_gate.weight", uploads);
                L[l].ssm_alpha = reg_t(gf, p + "ssm_alpha.weight", uploads);
                L[l].ssm_beta = reg_t(gf, p + "ssm_beta.weight", uploads);
                L[l].ssm_conv1d = reg_t(gf, p + "ssm_conv1d.weight", uploads);
                L[l].ssm_dt_bias = reg_t(gf, p + "ssm_dt.bias", uploads);
                L[l].ssm_a = reg_t(gf, p + "ssm_a", uploads);
                L[l].ssm_norm = reg_t(gf, p + "ssm_norm.weight", uploads);
                L[l].ssm_out = reg_t(gf, p + "ssm_out.weight", uploads);
            } else {
                L[l].attn_q = reg_t(gf, p + "attn_q.weight", uploads);
                L[l].attn_k = reg_t(gf, p + "attn_k.weight", uploads);
                L[l].attn_v = reg_t(gf, p + "attn_v.weight", uploads);
                L[l].attn_q_norm = reg_t(gf, p + "attn_q_norm.weight", uploads);
                L[l].attn_k_norm = reg_t(gf, p + "attn_k_norm.weight", uploads);
                L[l].attn_output = reg_t(gf, p + "attn_output.weight", uploads);
            }
        }
        wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
        if (!wbuf) { fprintf(stderr, "wbuf HTP alloc failed\n"); abort(); }
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        wbytes = ggml_backend_buffer_get_size(wbuf);
        for (auto& up : uploads) {
            ggml_backend_tensor_set(up.first, up.second.data(), 0, up.second.size());
        }
        uploads.clear();
        uploads.shrink_to_fit();

        // Persistent state buffer on HTP0 (zeroed before each sequence)
        struct ggml_init_params sp = { 4 * 1024 * 1024, nullptr, true };
        sctx = ggml_init(sp);
        x_cur = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, kDM, 1);
        for (int l = 0; l < kNLayers; ++l) {
            if (L[l].is_rec) {
                L[l].conv_state = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, kConvK - 1, kQKVCh);
                L[l].ssm_state = ggml_new_tensor_4d(sctx, GGML_TYPE_F32, kDS, kDS, kNG, 1);
            } else {
                L[l].k_cache = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, kHD, max_ctx, kNKV);
                L[l].v_cache = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, kHD, max_ctx, kNKV);
            }
        }
        sbuf = ggml_backend_alloc_ctx_tensors_from_buft(sctx, buft);
        if (!sbuf) { fprintf(stderr, "sbuf HTP alloc failed\n"); abort(); }
        sbytes = ggml_backend_buffer_get_size(sbuf);
        ggml_backend_buffer_clear(sbuf, 0);
        printf("HTP trunk loaded: weights=%.2f MiB, state(ctx=%ld)=%.2f MiB\n",
               wbytes / 1048576.0, (long)max_ctx, sbytes / 1048576.0);
    }

    // Run 1 token strictly on HTP0; writes normalized hidden state into persistent `x_cur` on HTP0.
    // Returns host wall ms. If `x_out != nullptr`, copies `x_cur` out for calibration/logging.
    double step_token(int32_t tok_id, int32_t pos_id, float* x_out = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        // Mask length rounded up to multiple of 64 (minimum 64) for clean FlashAttention tiling.
        const int64_t kv_len = std::min<int64_t>(max_ctx, std::max<int64_t>(64, ((pos_id + 1 + 63) / 64) * 64));

        const size_t max_nodes = 2048;
        struct ggml_init_params gp = { max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false) + 4 * 1024 * 1024, nullptr, true };
        ggml_context* ctx = ggml_init(gp);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, max_nodes, false);

        ggml_tensor* tok_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(tok_t);
        ggml_tensor* pos_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(pos_t);
        ggml_tensor* row_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        ggml_set_input(row_idx);
        ggml_tensor* mask_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_len, 1, 1);
        ggml_set_input(mask_t);

        ggml_tensor* cur = ggml_get_rows(ctx, token_embd, tok_t); // [2048, 1] F32

        for (int l = 0; l < kNLayers; ++l) {
            auto& ly = L[l];
            ggml_tensor* xn = ggml_mul(ctx, ggml_rms_norm(ctx, cur, kEps), ly.attn_norm);
            ggml_tensor* attn_y = nullptr;

            if (ly.is_rec) {
                ggml_tensor* qkv = ggml_mul_mat(ctx, ly.attn_qkv, xn);   // [6144, 1]
                ggml_tensor* z   = ggml_mul_mat(ctx, ly.attn_gate, xn);  // [2048, 1]
                ggml_tensor* beta = ggml_sigmoid(ctx, ggml_mul_mat(ctx, ly.ssm_beta, xn)); // [16, 1]
                beta = ggml_reshape_4d(ctx, beta, 1, kNG, 1, 1);
                ggml_tensor* alpha = ggml_mul_mat(ctx, ly.ssm_alpha, xn); // [16, 1]
                ggml_tensor* sp = ggml_softplus(ctx, ggml_add(ctx, alpha, ly.ssm_dt_bias));
                ggml_tensor* g = ggml_reshape_4d(ctx, ggml_mul(ctx, sp, ly.ssm_a), 1, kNG, 1, 1);

                // conv window update: seq = concat(conv_state [3, 6144], transpose(qkv) [1, 6144], dim=0) -> [4, 6144]
                ggml_tensor* seq = ggml_concat(ctx, ly.conv_state, ggml_transpose(ctx, qkv), 0);
                // new conv state = seq[1..4, :]
                ggml_tensor* new_conv = ggml_cont(ctx, ggml_view_2d(ctx, seq, kConvK - 1, kQKVCh, seq->nb[1], sizeof(float)));
                ggml_tensor* cpy_conv = ggml_cpy(ctx, new_conv, ly.conv_state);
                ggml_build_forward_expand(gf, cpy_conv);

                ggml_tensor* cv = ggml_silu(ctx, ggml_ssm_conv(ctx, seq, ly.ssm_conv1d)); // [6144, 1]
                const size_t head_b = kDS * sizeof(float);
                auto l2n = [&](ggml_tensor* t) {
                    return ggml_scale(ctx, ggml_rms_norm(ctx, t, kEps / (float)kDS), 1.0f / std::sqrt((float)kDS));
                };
                ggml_tensor* q = l2n(ggml_view_4d(ctx, cv, kDS, kNG, 1, 1, head_b, kQKVCh * sizeof(float), kQKVCh * sizeof(float), 0));
                ggml_tensor* k = l2n(ggml_view_4d(ctx, cv, kDS, kNG, 1, 1, head_b, kQKVCh * sizeof(float), kQKVCh * sizeof(float), kNG * head_b));
                ggml_tensor* v = ggml_scale(ctx, ggml_view_4d(ctx, cv, kDS, kNG, 1, 1, head_b, kQKVCh * sizeof(float), kQKVCh * sizeof(float), 2 * kNG * head_b), kLiftF);

                ggml_tensor* r = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, ly.ssm_state, nullptr, nullptr, nullptr, nullptr, false);
                ggml_tensor* att = ggml_view_4d(ctx, r, kDS, kNG, 1, 1, head_b, head_b * kNG, head_b * kNG, 0);
                ggml_tensor* new_s = ggml_view_4d(ctx, r, kDS, kDS, kNG, 1, head_b, head_b * kDS, head_b * kDS * kDS, head_b * kNG);
                ggml_tensor* cpy_s = ggml_cpy(ctx, ggml_cont(ctx, new_s), ly.ssm_state);
                ggml_build_forward_expand(gf, cpy_s);

                // Qwen3.5 gated RMSNorm uses SiLU(z) (verified vs model/src/layers/rec.rs line 1379)
                ggml_tensor* o = ggml_mul(ctx, ggml_rms_norm(ctx, att, kEps * kLiftF * kLiftF), ly.ssm_norm);
                ggml_tensor* zg = ggml_silu(ctx, ggml_reshape_4d(ctx, z, kDS, kNG, 1, 1));
                o = ggml_reshape_2d(ctx, ggml_mul(ctx, o, zg), kInner, 1);
                attn_y = ggml_mul_mat(ctx, ly.ssm_out, o);
            } else {
                // Full GQA Attention with interleaved [Q(256), gate(256)] * 8 heads
                ggml_tensor* qg = ggml_mul_mat(ctx, ly.attn_q, xn); // [4096, 1]
                qg = ggml_reshape_3d(ctx, qg, 2 * kHD, kNHead, 1);
                ggml_tensor* q_raw = ggml_cont(ctx, ggml_view_3d(ctx, qg, kHD, kNHead, 1, qg->nb[1], qg->nb[2], 0));
                ggml_tensor* gate  = ggml_cont(ctx, ggml_view_3d(ctx, qg, kHD, kNHead, 1, qg->nb[1], qg->nb[2], kHD * sizeof(float)));
                ggml_tensor* k_raw = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ly.attn_k, xn), kHD, kNKV, 1);
                ggml_tensor* v_raw = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ly.attn_v, xn), kHD, kNKV, 1);

                ggml_tensor* q_n = ggml_mul(ctx, ggml_rms_norm(ctx, q_raw, kEps), ly.attn_q_norm);
                ggml_tensor* k_n = ggml_mul(ctx, ggml_rms_norm(ctx, k_raw, kEps), ly.attn_k_norm);
                // Text-only MRoPE == NeoX RoPE on first 64 dims
                ggml_tensor* q_r = ggml_rope_ext(ctx, q_n, pos_t, nullptr, kRopeDim, GGML_ROPE_TYPE_NEOX, 0, kRopeBase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor* k_r = ggml_rope_ext(ctx, k_n, pos_t, nullptr, kRopeDim, GGML_ROPE_TYPE_NEOX, 0, kRopeBase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

                // Write K, V for this position into persistent F16 KV cache on HTP0
                for (int h = 0; h < kNKV; ++h) {
                    ggml_tensor* kc_h = ggml_view_2d(ctx, ly.k_cache, kHD, max_ctx, ly.k_cache->nb[1], h * ly.k_cache->nb[2]);
                    ggml_tensor* vc_h = ggml_view_2d(ctx, ly.v_cache, kHD, max_ctx, ly.v_cache->nb[1], h * ly.v_cache->nb[2]);
                    ggml_tensor* kr_h = ggml_view_2d(ctx, k_r, kHD, 1, k_r->nb[1], h * k_r->nb[1]);
                    ggml_tensor* vr_h = ggml_view_2d(ctx, v_raw, kHD, 1, v_raw->nb[1], h * v_raw->nb[1]);
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc_h, ggml_cont(ctx, kr_h), row_idx));
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc_h, ggml_cont(ctx, vr_h), row_idx));
                }

                ggml_tensor* kc_v = ggml_view_3d(ctx, ly.k_cache, kHD, kv_len, kNKV, ly.k_cache->nb[1], ly.k_cache->nb[2], 0);
                ggml_tensor* vc_v = ggml_view_3d(ctx, ly.v_cache, kHD, kv_len, kNKV, ly.v_cache->nb[1], ly.v_cache->nb[2], 0);
                ggml_tensor* q_fa = ggml_permute(ctx, q_r, 0, 2, 1, 3); // [256, 1, 8]
                ggml_tensor* fa = ggml_flash_attn_ext(ctx, q_fa, kc_v, vc_v, mask_t, 1.0f / std::sqrt((float)kHD), 0.0f, 0.0f);
                // fa output is [256, 8, 1]
                ggml_tensor* gated = ggml_mul(ctx, fa, ggml_sigmoid(ctx, gate));
                gated = ggml_reshape_2d(ctx, ggml_cont(ctx, gated), kNHead * kHD, 1);
                attn_y = ggml_mul_mat(ctx, ly.attn_output, gated);
            }

            cur = ggml_add(ctx, cur, attn_y);
            ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, cur, kEps), ly.post_norm);
            ggml_tensor* fg = ggml_mul_mat(ctx, ly.ffn_gate, fn);
            ggml_tensor* fu = ggml_mul_mat(ctx, ly.ffn_up, fn);
            ggml_tensor* ffn_y = ggml_mul_mat(ctx, ly.ffn_down, ggml_swiglu_split(ctx, fg, fu));
            cur = ggml_add(ctx, cur, ffn_y);
        }

        ggml_tensor* x_norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, kEps), output_norm);
        ggml_tensor* cpy_x = ggml_cpy(ctx, x_norm, x_cur);
        ggml_set_output(x_norm);
        ggml_build_forward_expand(gf, cpy_x);
        ggml_build_forward_expand(gf, x_norm);

        ggml_backend_buffer_t abuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!abuf) { fprintf(stderr, "trunk graph alloc failed (pos=%d)\n", pos_id); abort(); }

        int64_t ridx = (int64_t)pos_id;
        std::vector<ggml_fp16_t> mask(kv_len);
        for (int64_t i = 0; i < kv_len; ++i) {
            mask[i] = ggml_fp32_to_fp16(i <= pos_id ? 0.0f : -INFINITY);
        }
        ggml_backend_tensor_set(tok_t, &tok_id, 0, sizeof(int32_t));
        ggml_backend_tensor_set(pos_t, &pos_id, 0, sizeof(int32_t));
        ggml_backend_tensor_set(row_idx, &ridx, 0, sizeof(int64_t));
        ggml_backend_tensor_set(mask_t, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

        ggml_status st = ggml_backend_graph_compute(htp, gf);
        if (st != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "HTP trunk compute failed st=%d pos=%d\n", (int)st, pos_id);
            abort();
        }
        if (x_out) ggml_backend_tensor_get(x_cur, x_out, 0, kDM * sizeof(float));

        ggml_backend_buffer_free(abuf);
        ggml_free(ctx);
        return ms_since(t0);
    }

    // Full exact Q4_0 output.weight @ x_cur -> logits (optional) + argmax on HTP0.
    double full_head(int32_t* out_id, float* out_val, float* out_logits = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
        ggml_context* ctx = ggml_init(gp);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_tensor* logits = ggml_mul_mat(ctx, token_embd, x_cur); // [248320, 1]
        ggml_tensor* am = ggml_argmax(ctx, logits);                 // [1] I32
        ggml_tensor* val = ggml_get_rows(ctx, ggml_reshape_2d(ctx, logits, 1, kVocab), am);
        ggml_set_output(am);
        ggml_set_output(val);
        ggml_build_forward_expand(gf, am);
        ggml_build_forward_expand(gf, val);
        if (out_logits) ggml_set_output(logits);

        ggml_backend_buffer_t abuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!abuf) { fprintf(stderr, "full_head alloc failed\n"); abort(); }
        ggml_status st = ggml_backend_graph_compute(htp, gf);
        if (st != GGML_STATUS_SUCCESS) { fprintf(stderr, "full_head compute failed st=%d\n", (int)st); abort(); }
        ggml_backend_tensor_get(am, out_id, 0, sizeof(int32_t));
        ggml_backend_tensor_get(val, out_val, 0, sizeof(float));
        if (out_logits) ggml_backend_tensor_get(logits, out_logits, 0, kVocab * sizeof(float));
        ggml_backend_buffer_free(abuf);
        ggml_free(ctx);
        return ms_since(t0);
    }

    void close() {
        if (sbuf) { ggml_backend_buffer_free(sbuf); sbuf = nullptr; }
        if (sctx) { ggml_free(sctx); sctx = nullptr; }
        if (wbuf) { ggml_backend_buffer_free(wbuf); wbuf = nullptr; }
        if (wctx) { ggml_free(wctx); wctx = nullptr; }
        if (htp)  { ggml_backend_free(htp); htp = nullptr; }
    }
};

// ---------------------------------------------------------------------------
// HTP0-resident Split-RaBitQ Index (TRUE 1-bit Q1_0 code1 + Q1_0 code2_delta)
// ---------------------------------------------------------------------------
struct SplitRabitqHtp {
    ggml_context* rctx = nullptr;
    ggml_backend_buffer_t rbuf = nullptr;
    ggml_context* actx = nullptr; // persistent S1->S2->S3 activation tensors on HTP0
    ggml_backend_buffer_t abuf = nullptr;

    ggml_tensor* U = nullptr;          // [kDM, kRank] F32 (rows = basis vectors u_k)
    ggml_tensor* U_tr = nullptr;       // [kRank, kDM] F32 pre-transposed (avoids HTP0 transpose bug on WEIGHTS)
    ggml_tensor* H32 = nullptr;        // [32, 32] F32 normalized WHT
    ggml_tensor* H64 = nullptr;        // [64, 64] F32 normalized WHT
    ggml_tensor* rot_s1 = nullptr;     // [kDM] F32 (+-1)
    ggml_tensor* p_q8 = nullptr;       // [kRank, kVocab] Q8_0 (32.21 MiB)
    ggml_tensor* code1 = nullptr;      // [kDM, kVocab] Q1_0 (68.20 MiB, TRUE 1-BIT!)
    ggml_tensor* code2_d = nullptr;    // [kDM, kVocab] Q1_0 (68.20 MiB, TRUE 1-BIT delta: q2 = 2*s1 + d2!)
    ggml_tensor* scale1 = nullptr;     // [kVocab] F32
    ggml_tensor* sigma1 = nullptr;     // [kVocab] F32
    ggml_tensor* scale2 = nullptr;     // [kVocab] F32
    ggml_tensor* sigma2 = nullptr;     // [kVocab] F32
    ggml_tensor* e_pq = nullptr;       // [kVocab] F32
    ggml_tensor* w_norm = nullptr;     // [kVocab] F32
    ggml_tensor* norm_perp = nullptr;  // [kVocab] F32

    // Persistent S1->S2->S3 handoff tensors on HTP0 (zero host math)
    ggml_tensor* y_rot = nullptr;      // [kDM] F32
    ggml_tensor* s_par = nullptr;      // [kVocab] F32
    ggml_tensor* dot1 = nullptr;       // [kVocab] F32
    ggml_tensor* nx_perp = nullptr;    // [1] F32
    ggml_tensor* nx_par = nullptr;     // [1] F32
    ggml_tensor* err_act = nullptr;    // [1] F32
    ggml_tensor* L_val = nullptr;      // [1] F32
    ggml_tensor* k0_idx = nullptr;     // [k0] I32
    ggml_tensor* k0_exact = nullptr;   // [k0] F32
    ggml_tensor* s1_idx = nullptr;     // [m1] I32
    ggml_tensor* s2_idx = nullptr;     // [m2] I32

    int k0 = 32, m1 = 512, m2 = 64;
    float z = 8.5f;
    float err_act_frac = 0.002f; // F32 HTP rounding slack (no Q8_0 act mismatch)
    size_t rbytes = 0;

    void build_and_upload(Qwen35Htp& model, GgufFile& gf, const std::string& basis_path,
                          int k0_, int m1_, int m2_, float z_, const std::string& cache_path = "") {
        k0 = k0_; m1 = m1_; m2 = m2_; z = z_;
        auto t0 = std::chrono::steady_clock::now();

        // 1. Verify WHT Kronecker identity (H_32 x H_64 == wht_pow2_inplace_f32(2048))
        auto h32 = make_norm_wht_mat(32);
        auto h64 = make_norm_wht_mat(64);
        auto s1_vec = build_rot_s1(kDM, (uint64_t)kVocab ^ ((uint64_t)kDM << 32));
        {
            std::vector<float> test_v(kDM);
            for (int i = 0; i < kDM; ++i) test_v[i] = std::sin(0.13f * i) * s1_vec[i];
            std::vector<float> ref_v = test_v;
            wht_pow2_inplace_f32(ref_v);
            // Kronecker: reshape test_v as [64 cols, 32 rows] -> apply H64 along cols, then H32 along rows
            std::vector<float> tmp(kDM, 0.0f), got(kDM, 0.0f);
            for (int r = 0; r < 32; ++r)
                for (int c = 0; c < 64; ++c)
                    for (int k = 0; k < 64; ++k) tmp[r * 64 + c] += h64[c * 64 + k] * test_v[r * 64 + k];
            for (int r = 0; r < 32; ++r)
                for (int c = 0; c < 64; ++c)
                    for (int k = 0; k < 32; ++k) got[r * 64 + c] += h32[r * 32 + k] * tmp[k * 64 + c];
            float me = 0.0f;
            for (int i = 0; i < kDM; ++i) me = std::max(me, std::fabs(got[i] - ref_v[i]));
            printf("Split-RaBitQ WHT Kronecker check (32x64 vs 2048): max_err=%.2e\n", me);
            if (me > 1e-5f) { fprintf(stderr, "WHT mismatch!\n"); abort(); }
        }

        // 2. Load & MGS-orthonormalize Act-PCA basis U[kRank, kDM]
        std::vector<float> u_host(kRank * kDM, 0.0f);
        {
            std::ifstream bf(basis_path, std::ios::binary);
            if (!bf) { fprintf(stderr, "cannot open basis file %s\n", basis_path.c_str()); abort(); }
            bf.read(reinterpret_cast<char*>(u_host.data()), u_host.size() * sizeof(float));
            if ((size_t)bf.gcount() != u_host.size() * sizeof(float)) {
                fprintf(stderr, "basis file too short: %s\n", basis_path.c_str()); abort();
            }
            for (int k = 0; k < kRank; ++k) {
                float* uk = &u_host[k * kDM];
                for (int j = 0; j < k; ++j) {
                    const float* uj = &u_host[j * kDM];
                    double d = 0.0;
                    for (int i = 0; i < kDM; ++i) d += (double)uk[i] * uj[i];
                    for (int i = 0; i < kDM; ++i) uk[i] -= (float)(d * uj[i]);
                }
                double n2 = 0.0;
                for (int i = 0; i < kDM; ++i) n2 += (double)uk[i] * uk[i];
                double inv = 1.0 / std::sqrt(n2);
                for (int i = 0; i < kDM; ++i) uk[i] = (float)(uk[i] * inv);
            }
        }

        std::vector<float> u_tr_host(kRank * kDM);
        for (int i = 0; i < kDM; ++i)
            for (int k = 0; k < kRank; ++k)
                u_tr_host[i * kRank + k] = u_host[k * kDM + i];

        // 3. Read output.weight (Q4_0) and encode exact MISFIT Split-RaBitQ tables offline (or load cache)
        const auto& winfo = gf.need("token_embd.weight");
        assert(winfo.ty == GGML_TYPE_Q4_0 && winfo.dims[0] == kDM && winfo.dims[1] == kVocab);
        auto w_raw = gf.read_raw(winfo);
        const size_t w_rb = ggml_row_size(GGML_TYPE_Q4_0, kDM);
        const size_t p_rb = ggml_row_size(GGML_TYPE_Q8_0, kRank);
        const size_t q1_rb = ggml_row_size(GGML_TYPE_Q1_0, kDM);
        const auto* tr_q4 = ggml_get_type_traits(GGML_TYPE_Q4_0);
        const auto* tr_q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
        const auto* tr_q1 = ggml_get_type_traits(GGML_TYPE_Q1_0);

        std::vector<uint8_t> pq_host(kVocab * p_rb);
        std::vector<uint8_t> c1_host(kVocab * q1_rb);
        std::vector<uint8_t> c2d_host(kVocab * q1_rb);
        std::vector<float> sc1(kVocab, 0.0f), sg1(kVocab, 0.0f);
        std::vector<float> sc2(kVocab, 0.0f), sg2(kVocab, 0.0f);
        std::vector<float> epq(kVocab, 0.0f), wn(kVocab, 0.0f), np_v(kVocab, 0.0f);

        const float inv_sqrt_d = 1.0f / std::sqrt((float)kDM);
        const float inv_sqrt_dm1 = 1.0f / std::sqrt((float)(kDM - 1));
        const float tau2 = 0.9816f * inv_sqrt_d;

        std::vector<float> w_row(kDM), p_row(kRank), p_hat(kRank), w_perp(kDM), c1f(kDM), c2df(kDM), q1chk(kDM), q2chk(kDM);
        float max_q2_decomp_err = 0.0f;
        bool loaded_cache = false;
        if (!cache_path.empty()) {
            std::ifstream cf(cache_path, std::ios::binary);
            if (cf) {
                uint32_t magic = 0;
                cf.read((char*)&magic, 4);
                if (magic == 0x52425131U) {
                    cf.read((char*)pq_host.data(), pq_host.size());
                    cf.read((char*)c1_host.data(), c1_host.size());
                    cf.read((char*)c2d_host.data(), c2d_host.size());
                    cf.read((char*)sc1.data(), sc1.size() * 4);
                    cf.read((char*)sg1.data(), sg1.size() * 4);
                    cf.read((char*)sc2.data(), sc2.size() * 4);
                    cf.read((char*)sg2.data(), sg2.size() * 4);
                    cf.read((char*)epq.data(), epq.size() * 4);
                    cf.read((char*)wn.data(), wn.size() * 4);
                    cf.read((char*)np_v.data(), np_v.size() * 4);
                    if (cf.good()) { loaded_cache = true; printf("Loaded cached Split-RaBitQ index from %s\n", cache_path.c_str()); }
                }
            }
        }
        if (!loaded_cache) for (int64_t r = 0; r < kVocab; ++r) {
            tr_q4->to_float(w_raw.data() + r * w_rb, w_row.data(), kDM);
            double nw2 = 0.0;
            for (int i = 0; i < kDM; ++i) nw2 += (double)w_row[i] * w_row[i];
            wn[r] = (float)std::sqrt(nw2);

            memcpy(w_perp.data(), w_row.data(), kDM * sizeof(float));
            for (int k = 0; k < kRank; ++k) {
                const float* uk = &u_host[k * kDM];
                double d = 0.0;
                for (int i = 0; i < kDM; ++i) d += (double)w_row[i] * uk[i];
                p_row[k] = (float)d;
                for (int i = 0; i < kDM; ++i) w_perp[i] -= p_row[k] * uk[i];
            }
            tr_q8->from_float_ref(p_row.data(), pq_host.data() + r * p_rb, kRank);
            tr_q8->to_float(pq_host.data() + r * p_rb, p_hat.data(), kRank);
            double dq2 = 0.0;
            for (int k = 0; k < kRank; ++k) {
                double e = (double)p_row[k] - p_hat[k];
                dq2 += e * e;
            }
            epq[r] = (float)std::sqrt(dq2);

            double np2 = 0.0;
            for (int i = 0; i < kDM; ++i) np2 += (double)w_perp[i] * w_perp[i];
            float np = (float)std::sqrt(np2);
            np_v[r] = np;
            if (np > 1e-12f) {
                float inv_np = 1.0f / np;
                for (int i = 0; i < kDM; ++i) w_perp[i] = w_perp[i] * inv_np * s1_vec[i];
                wht_pow2_inplace_f32(w_perp);

                double dot1_v = 0.0, dot2_v = 0.0, q2_n2 = 0.0;
                for (int i = 0; i < kDM; ++i) {
                    float v = w_perp[i];
                    float s1 = (v >= 0.0f) ? 1.0f : -1.0f;
                    float av = std::fabs(v);
                    float b2 = (av >= tau2) ? 1.0f : 0.0f;
                    float mag = 1.0f + 2.0f * b2; // {1, 3}
                    float d2 = s1 * (2.0f * b2 - 1.0f); // {-1, +1} => exact 2*s1 + d2 == s1 * mag in {-3,-1,+1,+3}
                    c1f[i] = s1;
                    c2df[i] = d2;
                    dot1_v += av;
                    dot2_v += av * mag;
                    q2_n2 += (double)mag * mag;
                }
                tr_q1->from_float_ref(c1f.data(), c1_host.data() + r * q1_rb, kDM);
                tr_q1->from_float_ref(c2df.data(), c2d_host.data() + r * q1_rb, kDM);
                if (r < 64) {
                    tr_q1->to_float(c1_host.data() + r * q1_rb, q1chk.data(), kDM);
                    tr_q1->to_float(c2d_host.data() + r * q1_rb, q2chk.data(), kDM);
                    for (int i = 0; i < kDM; ++i) {
                        float recon = 2.0f * q1chk[i] + q2chk[i];
                        float want = 2.0f * c1f[i] + c2df[i];
                        max_q2_decomp_err = std::max(max_q2_decomp_err, std::fabs(recon - want));
                    }
                }
                float c1 = std::clamp((float)(dot1_v * inv_sqrt_d), 1e-4f, 1.0f);
                float q2n = (float)std::sqrt(q2_n2);
                float c2 = std::clamp((float)(dot2_v / q2n), 1e-4f, 1.0f);
                float e1 = std::sqrt(std::max(0.0f, 1.0f - c1 * c1));
                float e2 = std::sqrt(std::max(0.0f, 1.0f - c2 * c2));
                sc1[r] = np * inv_sqrt_d / c1;
                sg1[r] = np * (e1 / c1) * inv_sqrt_dm1;
                sc2[r] = np / (q2n * c2);
                sg2[r] = np * (e2 / c2) * inv_sqrt_dm1;
            }
        }
        if (!loaded_cache && !cache_path.empty()) {
            std::ofstream cf(cache_path, std::ios::binary);
            uint32_t magic = 0x52425131U;
            cf.write((const char*)&magic, 4);
            cf.write((const char*)pq_host.data(), pq_host.size());
            cf.write((const char*)c1_host.data(), c1_host.size());
            cf.write((const char*)c2d_host.data(), c2d_host.size());
            cf.write((const char*)sc1.data(), sc1.size() * 4);
            cf.write((const char*)sg1.data(), sg1.size() * 4);
            cf.write((const char*)sc2.data(), sc2.size() * 4);
            cf.write((const char*)sg2.data(), sg2.size() * 4);
            cf.write((const char*)epq.data(), epq.size() * 4);
            cf.write((const char*)wn.data(), wn.size() * 4);
            cf.write((const char*)np_v.data(), np_v.size() * 4);
            printf("Saved Split-RaBitQ index cache to %s\n", cache_path.c_str());
        }
        printf("Split-RaBitQ Q1_0 1-bit + 2nd-bit decomposition check (rows 0..64): max_err=%.6f\n", max_q2_decomp_err);
        if (max_q2_decomp_err > 0.0f) { fprintf(stderr, "Q1_0 exactness check failed!\n"); abort(); }

        // 4. Upload ALL Split-RaBitQ tables to HTP0
        struct ggml_init_params rp = { 4 * 1024 * 1024, nullptr, true };
        rctx = ggml_init(rp);
        U = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, kDM, kRank);
        U_tr = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, kRank, kDM);
        H32 = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, 32, 32);
        H64 = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, 64, 64);
        rot_s1 = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, kDM);
        p_q8 = ggml_new_tensor_2d(rctx, GGML_TYPE_Q8_0, kRank, kVocab);
        code1 = ggml_new_tensor_2d(rctx, GGML_TYPE_Q1_0, kDM, kVocab);
        code2_d = ggml_new_tensor_2d(rctx, GGML_TYPE_Q1_0, kDM, kVocab);
        scale1 = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, kVocab);
        sigma1 = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, kVocab);
        scale2 = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, kVocab);
        sigma2 = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, kVocab);
        e_pq = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, kVocab);
        w_norm = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, kVocab);
        norm_perp = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, kVocab);

        rbuf = ggml_backend_alloc_ctx_tensors_from_buft(rctx, model.buft);
        if (!rbuf) { fprintf(stderr, "rbuf HTP alloc failed\n"); abort(); }
        ggml_backend_buffer_set_usage(rbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        rbytes = ggml_backend_buffer_get_size(rbuf);

        ggml_backend_tensor_set(U, u_host.data(), 0, u_host.size() * 4);
        ggml_backend_tensor_set(U_tr, u_tr_host.data(), 0, u_tr_host.size() * 4);
        ggml_backend_tensor_set(H32, h32.data(), 0, h32.size() * 4);
        ggml_backend_tensor_set(H64, h64.data(), 0, h64.size() * 4);
        ggml_backend_tensor_set(rot_s1, s1_vec.data(), 0, s1_vec.size() * 4);
        ggml_backend_tensor_set(p_q8, pq_host.data(), 0, pq_host.size());
        ggml_backend_tensor_set(code1, c1_host.data(), 0, c1_host.size());
        ggml_backend_tensor_set(code2_d, c2d_host.data(), 0, c2d_host.size());
        ggml_backend_tensor_set(scale1, sc1.data(), 0, sc1.size() * 4);
        ggml_backend_tensor_set(sigma1, sg1.data(), 0, sg1.size() * 4);
        ggml_backend_tensor_set(scale2, sc2.data(), 0, sc2.size() * 4);
        ggml_backend_tensor_set(sigma2, sg2.data(), 0, sg2.size() * 4);
        ggml_backend_tensor_set(e_pq, epq.data(), 0, epq.size() * 4);
        ggml_backend_tensor_set(w_norm, wn.data(), 0, wn.size() * 4);
        ggml_backend_tensor_set(norm_perp, np_v.data(), 0, np_v.size() * 4);

        // Persistent S1->S2->S3 handoff tensors on HTP0
        struct ggml_init_params ap = { 4 * 1024 * 1024, nullptr, true };
        actx = ggml_init(ap);
        y_rot = ggml_new_tensor_1d(actx, GGML_TYPE_F32, kDM);
        s_par = ggml_new_tensor_1d(actx, GGML_TYPE_F32, kVocab);
        dot1 = ggml_new_tensor_1d(actx, GGML_TYPE_F32, kVocab);
        nx_perp = ggml_new_tensor_1d(actx, GGML_TYPE_F32, 1);
        nx_par = ggml_new_tensor_1d(actx, GGML_TYPE_F32, 1);
        err_act = ggml_new_tensor_1d(actx, GGML_TYPE_F32, 1);
        L_val = ggml_new_tensor_1d(actx, GGML_TYPE_F32, 1);
        k0_idx = ggml_new_tensor_1d(actx, GGML_TYPE_I32, k0);
        k0_exact = ggml_new_tensor_1d(actx, GGML_TYPE_F32, k0);
        s1_idx = ggml_new_tensor_1d(actx, GGML_TYPE_I32, m1);
        s2_idx = ggml_new_tensor_1d(actx, GGML_TYPE_I32, m2);
        abuf = ggml_backend_alloc_ctx_tensors_from_buft(actx, model.buft);
        if (!abuf) { fprintf(stderr, "rabitq handoff abuf alloc failed\n"); abort(); }

        printf("Split-RaBitQ HTP0 index built & uploaded in %.2f s: %.2f MiB (p_q8=%.2f, code1_Q1_0=%.2f, code2d_Q1_0=%.2f MiB)\n",
               ms_since(t0) / 1000.0, rbytes / 1048576.0,
               pq_host.size() / 1048576.0, c1_host.size() / 1048576.0, c2d_host.size() / 1048576.0);
    }

    struct Stats {
        int32_t id = 0;
        float val = 0.0f;
        int32_t s1_count = 0;
        int32_t s2_count = 0;
        int32_t s1_overflow = 0;
        int32_t s2_overflow = 0;
        int32_t fallback = 0;
        float nx = 0.0f;
        float nx_perp = 0.0f;
        float L = 0.0f;
        double s1_ms = 0.0, s2_ms = 0.0, s3_ms = 0.0, fb_ms = 0.0;
    };

    // Execute Stage 1 -> Stage 2 -> Stage 3 (plus HTP0 full-head fallback on overflow) strictly on HTP0.
    Stats eval_argmax(Qwen35Htp& model) {
        Stats st;
        ggml_tensor* x1d = nullptr; // alias inside each graph

        // ==================== STAGE 1 (1-bit Q1_0 + Q8_0 subspace) ====================
        {
            auto t0 = std::chrono::steady_clock::now();
            struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
            ggml_context* ctx = ggml_init(gp);
            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);

            x1d = ggml_reshape_1d(ctx, model.x_cur, kDM);
            // z = U @ x  [kRank]
            ggml_tensor* zt = ggml_mul_mat(ctx, U, model.x_cur); // [kRank, 1]
            // x_par = U_tr @ z  [kDM] (pre-transposed to avoid HTP0 transpose bug on WEIGHTS buffer)
            ggml_tensor* x_par = ggml_mul_mat(ctx, U_tr, zt); // [kDM, 1]
            ggml_tensor* x_perp = ggml_sub(ctx, model.x_cur, x_par); // [kDM, 1]

            // Norms on HTP0
            ggml_tensor* nx2_t = ggml_sum_rows(ctx, ggml_sqr(ctx, ggml_reshape_2d(ctx, x1d, kDM, 1)));
            ggml_tensor* nxp2_t = ggml_sum_rows(ctx, ggml_sqr(ctx, ggml_reshape_2d(ctx, x_par, kDM, 1)));
            ggml_tensor* nxperp2_t = ggml_sum_rows(ctx, ggml_sqr(ctx, ggml_reshape_2d(ctx, x_perp, kDM, 1)));
            ggml_tensor* nx_t = ggml_sqrt(ctx, ggml_reshape_1d(ctx, nx2_t, 1));
            ggml_tensor* nxpar_t = ggml_sqrt(ctx, ggml_reshape_1d(ctx, nxp2_t, 1));
            ggml_tensor* nxperp_t = ggml_sqrt(ctx, ggml_reshape_1d(ctx, nxperp2_t, 1));
            ggml_tensor* err_t = ggml_scale(ctx, ggml_add(ctx, nx_t, nxpar_t), err_act_frac);

            // Orthogonal Kronecker WHT rotation: y = H_32 @ (H_64 @ (rot_s1 * x_perp))
            ggml_tensor* xs = ggml_mul(ctx, ggml_reshape_1d(ctx, x_perp, kDM), rot_s1);
            ggml_tensor* xs_mat = ggml_reshape_2d(ctx, xs, 64, 32); // 32 rows of 64
            ggml_tensor* t1 = ggml_mul_mat(ctx, H64, xs_mat);        // [64, 32]
            ggml_tensor* t1_tr = ggml_cont(ctx, ggml_transpose(ctx, t1)); // [32, 64]
            ggml_tensor* t2 = ggml_mul_mat(ctx, H32, t1_tr);         // [32, 64]
            ggml_tensor* yt = ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_transpose(ctx, t2)), kDM);

            // Stage-1 subspace projection (Q8_0) + 1-bit sign code dot (Q1_0)
            ggml_tensor* sp = ggml_reshape_1d(ctx, ggml_mul_mat(ctx, p_q8, zt), kVocab);
            ggml_tensor* d1 = ggml_reshape_1d(ctx, ggml_mul_mat(ctx, code1, ggml_reshape_2d(ctx, yt, kDM, 1)), kVocab);
            ggml_tensor* est1 = ggml_add(ctx, sp, ggml_mul(ctx, d1, scale1));
            ggml_tensor* ub1 = ggml_add(ctx, est1,
                                        ggml_add(ctx, ggml_mul(ctx, sigma1, ggml_scale(ctx, ggml_repeat(ctx, nxperp_t, sigma1), z)),
                                                 ggml_add(ctx, ggml_mul(ctx, e_pq, ggml_repeat(ctx, nxpar_t, e_pq)),
                                                          ggml_mul(ctx, w_norm, ggml_repeat(ctx, err_t, w_norm)))));

            // Top-k0 shortlist by est1 -> exact Q4_0 rows -> exact lower bound L
            ggml_tensor* k0i = ggml_top_k(ctx, est1, k0); // [k0] I32 (unordered, ~500x faster than argsort_top_k)
            ggml_tensor* wk0 = ggml_get_rows(ctx, model.token_embd, k0i); // [kDM, k0] F32
            ggml_tensor* x_rep = ggml_repeat(ctx, ggml_reshape_2d(ctx, x1d, kDM, 1), wk0);
            ggml_tensor* ex_k0 = ggml_reshape_1d(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, wk0, x_rep)), k0);
            ggml_tensor* best_k0_i = ggml_argmax(ctx, ex_k0);
            ggml_tensor* Lt = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, ex_k0, 1, k0), best_k0_i), 1);

            // Top-m1 Stage-1 survivors by ub1 + exact count(ub1 >= L) + order-independent overflow check
            ggml_tensor* s1i = ggml_top_k(ctx, ub1, m1); // [m1] I32
            ggml_tensor* s1_cnt = ggml_sum_rows(ctx, ggml_reshape_2d(ctx, ggml_step(ctx, ggml_sub(ctx, ub1, ggml_repeat(ctx, Lt, ub1))), kVocab, 1));
            ggml_tensor* ub1_s1 = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, ub1, 1, kVocab), s1i), m1);
            ggml_tensor* min_p1 = ggml_argmax(ctx, ggml_scale(ctx, ub1_s1, -1.0f));
            ggml_tensor* min_ub1 = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, ub1_s1, 1, m1), min_p1), 1);
            ggml_tensor* s1_ov = ggml_step(ctx, ggml_sub(ctx, min_ub1, Lt)); // 1.0 if min(top-m1) > L (overflow)

            ggml_build_forward_expand(gf, ggml_cpy(ctx, yt, y_rot));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, sp, s_par));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, d1, dot1));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, nxperp_t, nx_perp));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, nxpar_t, nx_par));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, err_t, err_act));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, Lt, L_val));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, k0i, k0_idx));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ex_k0, k0_exact));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, s1i, s1_idx));
            ggml_set_output(nx_t);
            ggml_set_output(s1_cnt);
            ggml_set_output(s1_ov);
            ggml_build_forward_expand(gf, nx_t);
            ggml_build_forward_expand(gf, s1_cnt);
            ggml_build_forward_expand(gf, s1_ov);

            ggml_backend_buffer_t tmp = ggml_backend_alloc_ctx_tensors_from_buft(ctx, model.buft);
            if (!tmp) { fprintf(stderr, "S1 alloc failed\n"); abort(); }
            if (ggml_backend_graph_compute(model.htp, gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "S1 compute failed\n"); abort();
            }
            float cnt_f = 0.0f, ov_f = 0.0f;
            ggml_backend_tensor_get(nx_t, &st.nx, 0, sizeof(float));
            ggml_backend_tensor_get(nx_perp, &st.nx_perp, 0, sizeof(float));
            ggml_backend_tensor_get(L_val, &st.L, 0, sizeof(float));
            ggml_backend_tensor_get(s1_cnt, &cnt_f, 0, sizeof(float));
            ggml_backend_tensor_get(s1_ov, &ov_f, 0, sizeof(float));
            st.s1_count = (int32_t)std::lround(cnt_f);
            st.s1_overflow = (ov_f > 0.5f || st.s1_count > m1) ? 1 : 0;
            ggml_backend_buffer_free(tmp);
            ggml_free(ctx);
            st.s1_ms = ms_since(t0);
        }

        // ==================== STAGE 2 (2nd-bit Q1_0 refinement on S1 survivors ONLY) ====================
        if (!st.s1_overflow) {
            auto t0 = std::chrono::steady_clock::now();
            struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
            ggml_context* ctx = ggml_init(gp);
            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);

            // Gather ONLY m1 rows of true 1-bit code2_delta (Q1_0)!
            ggml_tensor* c2r = ggml_get_rows(ctx, code2_d, s1_idx); // [kDM, m1] F32
            ggml_tensor* y_rep = ggml_repeat(ctx, ggml_reshape_2d(ctx, y_rot, kDM, 1), c2r);
            ggml_tensor* d2d = ggml_reshape_1d(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, c2r, y_rep)), m1);
            // Exact q2 . y = 2 * dot1 + dot2_delta
            ggml_tensor* d1_s = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, dot1, 1, kVocab), s1_idx), m1);
            ggml_tensor* sp_s = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, s_par, 1, kVocab), s1_idx), m1);
            ggml_tensor* sc2_s = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, scale2, 1, kVocab), s1_idx), m1);
            ggml_tensor* sg2_s = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, sigma2, 1, kVocab), s1_idx), m1);
            ggml_tensor* epq_s = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, e_pq, 1, kVocab), s1_idx), m1);
            ggml_tensor* wn_s  = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, w_norm, 1, kVocab), s1_idx), m1);

            ggml_tensor* dot2 = ggml_add(ctx, ggml_scale(ctx, d1_s, 2.0f), d2d);
            ggml_tensor* est2 = ggml_add(ctx, sp_s, ggml_mul(ctx, dot2, sc2_s));
            ggml_tensor* ub2  = ggml_add(ctx, est2,
                                         ggml_add(ctx, ggml_mul(ctx, sg2_s, ggml_scale(ctx, ggml_repeat(ctx, nx_perp, sg2_s), z)),
                                                  ggml_add(ctx, ggml_mul(ctx, epq_s, ggml_repeat(ctx, nx_par, epq_s)),
                                                           ggml_mul(ctx, wn_s, ggml_repeat(ctx, err_act, wn_s)))));

            ggml_tensor* pos2 = ggml_top_k(ctx, ub2, m2); // [m2] I32 into s1_idx
            // Cast back to I32? get_rows outputs F32 -> safer to pass pos2 into host? NO: use f32->i32 or read/gather via matmul?
            ggml_tensor* s2_cnt = ggml_sum_rows(ctx, ggml_reshape_2d(ctx, ggml_step(ctx, ggml_sub(ctx, ub2, ggml_repeat(ctx, L_val, ub2))), m1, 1));
            ggml_tensor* ub2_s2 = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, ub2, 1, m1), pos2), m2);
            ggml_tensor* min_p2 = ggml_argmax(ctx, ggml_scale(ctx, ub2_s2, -1.0f));
            ggml_tensor* min_ub2 = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, ub2_s2, 1, m2), min_p2), 1);
            ggml_tensor* s2_ov = ggml_step(ctx, ggml_sub(ctx, min_ub2, L_val));

            ggml_set_output(pos2);
            ggml_set_output(s2_cnt);
            ggml_set_output(s2_ov);
            ggml_build_forward_expand(gf, pos2);
            ggml_build_forward_expand(gf, s2_cnt);
            ggml_build_forward_expand(gf, s2_ov);

            ggml_backend_buffer_t tmp = ggml_backend_alloc_ctx_tensors_from_buft(ctx, model.buft);
            if (!tmp) { fprintf(stderr, "S2 alloc failed\n"); abort(); }
            if (ggml_backend_graph_compute(model.htp, gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "S2 compute failed\n"); abort();
            }
            float cnt_f = 0.0f, ov_f = 0.0f;
            ggml_backend_tensor_get(s2_cnt, &cnt_f, 0, sizeof(float));
            ggml_backend_tensor_get(s2_ov, &ov_f, 0, sizeof(float));
            st.s2_count = (int32_t)std::lround(cnt_f);
            st.s2_overflow = (ov_f > 0.5f || st.s2_count > m2) ? 1 : 0;
            // Pure index permutation copy (zero math on host: s2_ids = s1_idx[pos2])
            std::vector<int32_t> h_s1(m1), h_p2(m2), h_s2(m2);
            ggml_backend_tensor_get(s1_idx, h_s1.data(), 0, m1 * sizeof(int32_t));
            ggml_backend_tensor_get(pos2, h_p2.data(), 0, m2 * sizeof(int32_t));
            for (int j = 0; j < m2; ++j) h_s2[j] = h_s1[h_p2[j]];
            ggml_backend_tensor_set(s2_idx, h_s2.data(), 0, m2 * sizeof(int32_t));
            ggml_backend_buffer_free(tmp);
            ggml_free(ctx);
            st.s2_ms = ms_since(t0);
        }

        // ==================== STAGE 3 (Exact Q4_0 rescore on k0 U S2 survivors) ====================
        if (!st.s1_overflow && !st.s2_overflow) {
            auto t0 = std::chrono::steady_clock::now();
            struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
            ggml_context* ctx = ggml_init(gp);
            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);

            ggml_tensor* x2d = ggml_reshape_2d(ctx, model.x_cur, kDM, 1);
            ggml_tensor* ws2 = ggml_get_rows(ctx, model.token_embd, s2_idx); // [kDM, m2] F32
            ggml_tensor* x_rep = ggml_repeat(ctx, x2d, ws2);
            ggml_tensor* ex_s2 = ggml_reshape_1d(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, ws2, x_rep)), m2);

            ggml_tensor* ex_all = ggml_concat(ctx, k0_exact, ex_s2, 0); // [k0 + m2] F32
            ggml_tensor* win_pos = ggml_argmax(ctx, ex_all);
            ggml_tensor* win_val = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, ex_all, 1, k0 + m2), win_pos), 1);

            ggml_set_output(win_pos);
            ggml_set_output(win_val);
            ggml_build_forward_expand(gf, win_pos);
            ggml_build_forward_expand(gf, win_val);

            ggml_backend_buffer_t tmp = ggml_backend_alloc_ctx_tensors_from_buft(ctx, model.buft);
            if (!tmp) { fprintf(stderr, "S3 alloc failed\n"); abort(); }
            if (ggml_backend_graph_compute(model.htp, gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "S3 compute failed\n"); abort();
            }
            int32_t wp = 0;
            ggml_backend_tensor_get(win_pos, &wp, 0, sizeof(int32_t));
            ggml_backend_tensor_get(win_val, &st.val, 0, sizeof(float));
            if (wp < k0) ggml_backend_tensor_get(k0_idx, &st.id, (size_t)wp * sizeof(int32_t), sizeof(int32_t));
            else ggml_backend_tensor_get(s2_idx, &st.id, (size_t)(wp - k0) * sizeof(int32_t), sizeof(int32_t));
            ggml_backend_buffer_free(tmp);
            ggml_free(ctx);
            st.s3_ms = ms_since(t0);
        } else {
            // Overflow fallback — still 100% on HTP0!
            st.fallback = 1;
            st.fb_ms = model.full_head(&st.id, &st.val, nullptr);
        }
        return st;
    }

    void close() {
        if (abuf) { ggml_backend_buffer_free(abuf); abuf = nullptr; }
        if (actx) { ggml_free(actx); actx = nullptr; }
        if (rbuf) { ggml_backend_buffer_free(rbuf); rbuf = nullptr; }
        if (rctx) { ggml_free(rctx); rctx = nullptr; }
    }
};

// ---------------------------------------------------------------------------
// Offline Activation-PCA (Jacobi / orthonormalized subspace iteration, zero deps)
// ---------------------------------------------------------------------------
static void build_pca_basis(const std::string& x_path, const std::string& out_path, int rank) {
    auto t0 = std::chrono::steady_clock::now();
    std::ifstream f(x_path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", x_path.c_str()); abort(); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    size_t n_floats = sz / sizeof(float);
    size_t n_tok = n_floats / kDM;
    printf("PCA: reading %zu tokens (%zu x %ld)\n", n_tok, n_tok, (long)kDM);
    std::vector<float> X(n_tok * kDM);
    f.read(reinterpret_cast<char*>(X.data()), n_tok * kDM * sizeof(float));

    // Subspace iteration on symmetric X^T X without ever storing 2048x2048 explicitly (O(N * D * R) per iter!)
    std::vector<float> U(rank * kDM);
    uint64_t seed = 0xD1B54A32D192ED03ULL;
    float inv_s = 1.0f / std::sqrt((float)kDM);
    for (float& v : U) v = (xorshift64(seed) & 1ULL) ? inv_s : -inv_s;

    auto mgs = [&](std::vector<float>& M) {
        for (int k = 0; k < rank; ++k) {
            float* uk = &M[k * kDM];
            for (int j = 0; j < k; ++j) {
                const float* uj = &M[j * kDM];
                double d = 0.0;
                for (int i = 0; i < kDM; ++i) d += (double)uk[i] * uj[i];
                for (int i = 0; i < kDM; ++i) uk[i] -= (float)(d * uj[i]);
            }
            double n2 = 0.0;
            for (int i = 0; i < kDM; ++i) n2 += (double)uk[i] * uk[i];
            double inv = (n2 > 1e-20) ? 1.0 / std::sqrt(n2) : 0.0;
            for (int i = 0; i < kDM; ++i) uk[i] = (float)(uk[i] * inv);
        }
    };
    mgs(U);
    std::vector<float> Z(n_tok * rank), Un(rank * kDM);
    for (int it = 0; it < 10; ++it) {
        std::fill(Z.begin(), Z.end(), 0.0f);
        for (size_t t = 0; t < n_tok; ++t) {
            const float* xt = &X[t * kDM];
            for (int k = 0; k < rank; ++k) {
                const float* uk = &U[k * kDM];
                double d = 0.0;
                for (int i = 0; i < kDM; ++i) d += (double)xt[i] * uk[i];
                Z[t * rank + k] = (float)d;
            }
        }
        std::fill(Un.begin(), Un.end(), 0.0f);
        for (size_t t = 0; t < n_tok; ++t) {
            const float* xt = &X[t * kDM];
            for (int k = 0; k < rank; ++k) {
                float z = Z[t * rank + k];
                float* uk = &Un[k * kDM];
                for (int i = 0; i < kDM; ++i) uk[i] += z * xt[i];
            }
        }
        mgs(Un);
        U.swap(Un);
    }
    // Report explained variance ratio on calibration set
    double tot_e = 0.0, cap_e = 0.0;
    for (size_t t = 0; t < n_tok; ++t) {
        const float* xt = &X[t * kDM];
        for (int i = 0; i < kDM; ++i) tot_e += (double)xt[i] * xt[i];
        for (int k = 0; k < rank; ++k) {
            const float* uk = &U[k * kDM];
            double d = 0.0;
            for (int i = 0; i < kDM; ++i) d += (double)xt[i] * uk[i];
            cap_e += d * d;
        }
    }
    double perp_ratio = std::sqrt(std::max(0.0, 1.0 - cap_e / std::max(tot_e, 1e-20)));
    printf("PCA done in %.2f s: rank=%d, explained=%.2f%%, avg_perp_ratio=%.4f\n",
           ms_since(t0) / 1000.0, rank, 100.0 * cap_e / std::max(tot_e, 1e-20), perp_ratio);
    std::ofstream of(out_path, std::ios::binary);
    of.write(reinterpret_cast<const char*>(U.data()), U.size() * sizeof(float));
}

static std::vector<int32_t> read_i32_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); abort(); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<int32_t> v(sz / 4);
    f.read(reinterpret_cast<char*>(v.data()), v.size() * 4);
    return v;
}

static void print_mem_status(const char* tag) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return;
    printf("=== MEM %s ===\n", tag);
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmPeak:", 7) == 0 || strncmp(line, "VmHWM:", 6) == 0 ||
            strncmp(line, "VmRSS:", 6) == 0 || strncmp(line, "VmSwap:", 7) == 0) {
            printf("  %s", line);
        }
    }
    fclose(f);
}

int main(int argc, char** argv) {
    std::string mode, model_path, ids_path, ref_path, out_path, basis_path, prompts_path, out_dir, cache_path;
    std::string head_mode = "rabitq";
    int k0 = 32, m1 = 512, m2 = 64, max_new = 64, ctx_len = 2048, audit = 1;
    float z = 8.5f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) abort(); return argv[++i]; };
        if (a == "--mode") mode = next();
        else if (a == "--model") model_path = next();
        else if (a == "--ids") ids_path = next();
        else if (a == "--ref") ref_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--basis") basis_path = next();
        else if (a == "--cache") cache_path = next();
        else if (a == "--prompts") prompts_path = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--head") head_mode = next();
        else if (a == "--k0") k0 = std::stoi(next());
        else if (a == "--m1") m1 = std::stoi(next());
        else if (a == "--m2") m2 = std::stoi(next());
        else if (a == "--z") z = std::stof(next());
        else if (a == "--max-new") max_new = std::stoi(next());
        else if (a == "--ctx") ctx_len = std::stoi(next());
        else if (a == "--audit") audit = std::stoi(next());
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 1; }
    }

    if (mode == "pca") {
        build_pca_basis(ids_path, out_path, (int)kRank);
        return 0;
    }

    GgufFile gf;
    gf.open(model_path);
    Qwen35Htp model;
    model.load(gf, ctx_len);

    if (mode == "check-trunk") {
        auto ids = read_i32_file(ids_path);
        std::ifstream rf(ref_path, std::ios::binary);
        if (!rf) { fprintf(stderr, "cannot open ref %s\n", ref_path.c_str()); abort(); }
        std::vector<float> ref_row(kVocab), got_row(kVocab);
        int top1_ok = 0;
        double max_abs = 0.0, sum_mae = 0.0;
        double tot_t = 0.0, tot_h = 0.0;
        std::ofstream xf;
        if (!out_path.empty()) xf.open(out_path, std::ios::binary);
        std::vector<float> xbuf(kDM);
        model.reset_state();
        for (size_t i = 0; i < ids.size(); ++i) {
            tot_t += model.step_token(ids[i], (int32_t)i, out_path.empty() ? nullptr : xbuf.data());
            if (xf) xf.write(reinterpret_cast<const char*>(xbuf.data()), kDM * sizeof(float));
            int32_t gid = 0; float gval = 0.0f;
            tot_h += model.full_head(&gid, &gval, got_row.data());
            rf.read(reinterpret_cast<char*>(ref_row.data()), kVocab * sizeof(float));
            int32_t rid = 0; float rval = -INFINITY;
            double mae = 0.0;
            for (int64_t v = 0; v < kVocab; ++v) {
                if (ref_row[v] > rval) { rval = ref_row[v]; rid = (int32_t)v; }
                double d = std::fabs((double)got_row[v] - ref_row[v]);
                if (d > max_abs) max_abs = d;
                mae += d;
            }
            mae /= kVocab;
            sum_mae += mae;
            if (gid == rid) top1_ok++;
            if (i < 8 || i + 2 >= ids.size() || gid != rid) {
                printf("  pos=%3zu tok=%6d htp_top1=%6d(%.3f) ref_top1=%6d(%.3f) mae=%.4f\n",
                       i, ids[i], gid, gval, rid, rval, mae);
            }
        }
        printf("TRUNK PARITY: top1=%d/%zu (%.2f%%) max_abs=%.4f avg_mae=%.4f avg_trunk=%.2fms avg_head=%.2fms\n",
               top1_ok, ids.size(), 100.0 * top1_ok / ids.size(), max_abs, sum_mae / ids.size(),
               tot_t / ids.size(), tot_h / ids.size());
        print_mem_status("after-check-trunk");
        model.close();
        return 0;
    }

    if (mode == "dump-x") {
        // ids file holds: [n_prompts][len_0, tok..., len_1, tok..., ...]
        auto raw = read_i32_file(ids_path);
        std::ofstream xf(out_path, std::ios::binary);
        std::vector<float> xbuf(kDM);
        size_t off = 0, np = (size_t)raw[off++], ntot = 0;
        for (size_t p = 0; p < np; ++p) {
            int len = raw[off++];
            model.reset_state();
            for (int t = 0; t < len; ++t) {
                model.step_token(raw[off++], t, xbuf.data());
                xf.write(reinterpret_cast<const char*>(xbuf.data()), kDM * sizeof(float));
                ntot++;
            }
        }
        printf("DUMPED %zu hidden states across %zu calibration prompts to %s\n", ntot, np, out_path.c_str());
        model.close();
        return 0;
    }

    if (mode == "run") {
        SplitRabitqHtp rq;
        if (head_mode == "rabitq") {
            rq.build_and_upload(model, gf, basis_path, k0, m1, m2, z, cache_path);
        }
        // Prompt file format (binary i32): [n_prompts], then for each: [domain_id][len][tok_0..tok_{len-1}]
        // domain_id mapped to code/prose/math/json_tools/multilingual/parity
        static const char* kDomains[] = {"code", "prose", "math", "json_tools", "multilingual", "parity"};
        auto raw = read_i32_file(prompts_path);
        size_t off = 0;
        int n_prompts = raw[off++];

        std::string jsonl_path = out_dir + "/tokens.jsonl";
        std::string text_path  = out_dir + "/outputs.txt";
        std::string sum_path   = out_dir + "/summary.json";
        FILE* jf = fopen(jsonl_path.c_str(), "w");
        FILE* tf = fopen(text_path.c_str(), "w");
        if (!jf || !tf) { fprintf(stderr, "cannot open output files in %s\n", out_dir.c_str()); abort(); }

        uint64_t total_gen = 0, audit_ok = 0, audit_miss = 0, fallbacks = 0;
        uint64_t sum_s1 = 0, sum_s2 = 0, total_prefill = 0;
        double sum_trunk_ms = 0.0, sum_prefill_ms = 0.0;
        double sum_s1_ms = 0.0, sum_s2_ms = 0.0, sum_s3_ms = 0.0, sum_fb_ms = 0.0, sum_full_ms = 0.0;
        double sum_perp_ratio = 0.0, max_miss_diff = 0.0;

        for (int p = 0; p < n_prompts; ++p) {
            int dom_id = raw[off++];
            int plen = raw[off++];
            const char* dom = (dom_id >= 0 && dom_id < 6) ? kDomains[dom_id] : "other";
            std::vector<int32_t> pids(raw.begin() + off, raw.begin() + off + plen);
            off += plen;

            model.reset_state();
            double p_ms = 0.0;
            for (int t = 0; t < plen; ++t) {
                p_ms += model.step_token(pids[t], t, nullptr);
            }
            total_prefill += plen;
            sum_prefill_ms += p_ms;

            fprintf(tf, "\n=== PROMPT %d (%s, prompt_toks=%d, prefill_ms=%.2f) ===\n", p, dom, plen, p_ms);
            std::string gen_text;
            int32_t pos = plen;
            for (int step = 0; step < max_new; ++step) {
                int32_t chosen_id = 0;
                float chosen_val = 0.0f;
                int32_t full_id = -1;
                float full_val = 0.0f;
                double full_ms = 0.0;
                SplitRabitqHtp::Stats rs;

                if (head_mode == "rabitq") {
                    rs = rq.eval_argmax(model);
                    chosen_id = rs.id;
                    chosen_val = rs.val;
                    sum_s1 += rs.s1_count;
                    sum_s2 += rs.s2_count;
                    sum_s1_ms += rs.s1_ms;
                    sum_s2_ms += rs.s2_ms;
                    sum_s3_ms += rs.s3_ms;
                    sum_fb_ms += rs.fb_ms;
                    sum_perp_ratio += (rs.nx > 1e-12f) ? (rs.nx_perp / rs.nx) : 0.0;
                    if (rs.fallback) fallbacks++;
                    if (audit) {
                        full_ms = model.full_head(&full_id, &full_val, nullptr);
                        sum_full_ms += full_ms;
                        if (chosen_id == full_id) audit_ok++;
                        else {
                            audit_miss++;
                            max_miss_diff = std::max(max_miss_diff, (double)std::fabs(full_val - chosen_val));
                        }
                    }
                } else {
                    full_ms = model.full_head(&chosen_id, &chosen_val, nullptr);
                    full_id = chosen_id;
                    full_val = chosen_val;
                    sum_full_ms += full_ms;
                }

                std::string piece = (chosen_id >= 0 && (size_t)chosen_id < gf.vocab.size())
                                    ? gpt2_unescape_token(gf.vocab[chosen_id]) : "";
                gen_text += piece;
                double pr = (rs.nx > 1e-12f) ? (rs.nx_perp / rs.nx) : 0.0;
                int amatch = (!audit || head_mode != "rabitq") ? 1 : (chosen_id == full_id ? 1 : 0);
                double diff = (!audit || head_mode != "rabitq") ? 0.0 : (double)(full_val - chosen_val);
                fprintf(jf,
                    "{\"prompt\":%d,\"domain\":\"%s\",\"head\":\"%s\",\"step\":%d,\"pos\":%d,"
                    "\"token_id\":%d,\"token_text\":\"%s\",\"chosen_val\":%.6f,"
                    "\"full_id\":%d,\"full_val\":%.6f,\"audit_match\":%d,\"diff\":%.6f,"
                    "\"s1_count\":%d,\"s2_count\":%d,\"s1_ov\":%d,\"s2_ov\":%d,\"fallback\":%d,"
                    "\"nx\":%.5f,\"nx_perp\":%.5f,\"perp_ratio\":%.5f,\"L\":%.5f,"
                    "\"s1_ms\":%.3f,\"s2_ms\":%.3f,\"s3_ms\":%.3f,\"fb_ms\":%.3f,\"full_ms\":%.3f}\n",
                    p, dom, head_mode.c_str(), step, pos,
                    chosen_id, json_escape(piece).c_str(), chosen_val,
                    full_id, full_val, amatch, diff,
                    rs.s1_count, rs.s2_count, rs.s1_overflow, rs.s2_overflow, rs.fallback,
                    rs.nx, rs.nx_perp, pr, rs.L,
                    rs.s1_ms, rs.s2_ms, rs.s3_ms, rs.fb_ms, full_ms);

                total_gen++;
                if (chosen_id == gf.eos_id && step > 0) {
                    fprintf(tf, "[EOS at step %d]\n", step);
                    break;
                }
                if (step + 1 < max_new) {
                    double t_ms = model.step_token(chosen_id, pos, nullptr);
                    sum_trunk_ms += t_ms;
                    pos++;
                }
            }
            fprintf(tf, "%s\n", gen_text.c_str());
            fflush(tf);
            fflush(jf);
            printf("Prompt %d (%s): prefill=%d tok in %.1f ms (%.2f tok/s), gen_done (total_gen=%llu, audit_ok=%llu, miss=%llu, fb=%llu)\n",
                   p, dom, plen, p_ms, plen / (p_ms / 1000.0),
                   (unsigned long long)total_gen, (unsigned long long)audit_ok,
                   (unsigned long long)audit_miss, (unsigned long long)fallbacks);
        }

        fclose(jf);
        fclose(tf);

        double gen_head_ms = (head_mode == "rabitq") ? (sum_s1_ms + sum_s2_ms + sum_s3_ms + sum_fb_ms) : sum_full_ms;
        double gen_no_audit_ms = sum_trunk_ms + gen_head_ms;
        double avg_s1 = total_gen ? (double)sum_s1 / total_gen : 0.0;
        double avg_s2 = total_gen ? (double)sum_s2 / total_gen : 0.0;
        double avg_perp = total_gen ? sum_perp_ratio / total_gen : 0.0;
        double avg_head = total_gen ? gen_head_ms / total_gen : 0.0;
        double avg_trunk = total_gen ? sum_trunk_ms / std::max<uint64_t>(1, total_gen - n_prompts) : 0.0;
        double avg_full = total_gen ? sum_full_ms / total_gen : 0.0;

        FILE* sf = fopen(sum_path.c_str(), "w");
        fprintf(sf,
            "{\n"
            "  \"backend\": \"HTP0-only (zero libggml-cpu)\",\n"
            "  \"model\": \"%s\",\n"
            "  \"head_mode\": \"%s\",\n"
            "  \"basis\": \"%s\",\n"
            "  \"rank\": %ld, \"k0\": %d, \"m1\": %d, \"m2\": %d, \"z\": %.2f, \"audit\": %d,\n"
            "  \"trunk_weights_bytes\": %zu, \"state_bytes\": %zu, \"rabitq_bytes\": %zu,\n"
            "  \"prompts\": %d, \"total_prefill_tokens\": %llu, \"prefill_ms\": %.2f, \"prefill_tok_s\": %.3f,\n"
            "  \"total_gen_tokens\": %llu, \"gen_trunk_ms\": %.2f, \"gen_head_ms\": %.2f,\n"
            "  \"avg_trunk_ms\": %.3f, \"avg_head_ms\": %.3f, \"avg_s1_ms\": %.3f, \"avg_s2_ms\": %.3f, \"avg_s3_ms\": %.3f, \"avg_full_ms\": %.3f,\n"
            "  \"decode_tok_s_no_audit\": %.3f,\n"
            "  \"s1_avg\": %.2f, \"s2_avg\": %.2f, \"fallbacks\": %llu, \"fallback_pct\": %.3f,\n"
            "  \"audit_ok\": %llu, \"audit_miss\": %llu, \"max_miss_diff\": %.6f, \"avg_perp_ratio\": %.4f\n"
            "}\n",
            json_escape(model_path).c_str(), head_mode.c_str(), json_escape(basis_path).c_str(),
            (long)kRank, k0, m1, m2, z, audit,
            model.wbytes, model.sbytes, (head_mode == "rabitq" ? rq.rbytes : 0),
            n_prompts, (unsigned long long)total_prefill, sum_prefill_ms,
            total_prefill / std::max(1e-9, sum_prefill_ms / 1000.0),
            (unsigned long long)total_gen, sum_trunk_ms, gen_head_ms,
            avg_trunk, avg_head,
            total_gen ? sum_s1_ms / total_gen : 0.0,
            total_gen ? sum_s2_ms / total_gen : 0.0,
            total_gen ? sum_s3_ms / total_gen : 0.0,
            avg_full,
            total_gen / std::max(1e-9, gen_no_audit_ms / 1000.0),
            avg_s1, avg_s2, (unsigned long long)fallbacks,
            total_gen ? 100.0 * fallbacks / total_gen : 0.0,
            (unsigned long long)audit_ok, (unsigned long long)audit_miss, max_miss_diff, avg_perp);
        fclose(sf);
        print_mem_status("after-run");
        if (head_mode == "rabitq") rq.close();
        model.close();
        return 0;
    }

    fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 1;
}
