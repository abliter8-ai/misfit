#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include "ggml.h"
#include "ggml-backend.h"
extern "C" ggml_backend_reg_t ggml_backend_hexagon_reg(void);

static double ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void bench_type(ggml_backend_t htp, ggml_backend_buffer_type_t buft, ggml_type ty, int64_t D, int64_t V, const char* name) {
    size_t rb = ggml_row_size(ty, D);
    size_t bytes = (size_t)V * rb;
    auto wc = ggml_init({4*1024*1024, nullptr, true});
    auto w = ggml_new_tensor_2d(wc, ty, D, V);
    auto wb = ggml_backend_alloc_ctx_tensors_from_buft(wc, buft);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(wb, 0x3c);

    // Measure graph with K=1 and K=9 chained (using distinct input x each step so optimizer cannot CSE)
    double t_k[2] = {0, 0};
    int ks[2] = {1, 9};
    for (int ci = 0; ci < 2; ++ci) {
        int K = ks[ci];
        auto gc = ggml_init({8*1024*1024, nullptr, true});
        auto gf = ggml_new_graph_custom(gc, 512, false);
        auto x = ggml_new_tensor_2d(gc, GGML_TYPE_F32, D, 1);
        ggml_set_input(x);
        ggml_tensor* cur = x;
        for (int k = 0; k < K; ++k) {
            auto y = ggml_mul_mat(gc, w, cur); // [V, 1]
            ggml_set_output(y);
            ggml_build_forward_expand(gf, y);
            // Tiny feedback view (first D elements) so next matmul depends sequentially on y
            cur = ggml_reshape_2d(gc, ggml_view_1d(gc, y, D, 0), D, 1);
        }
        auto ab = ggml_backend_alloc_ctx_tensors_from_buft(gc, buft);
        std::vector<float> xf(D, 0.01f);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size()*4);
        for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(htp, gf);
        auto t0 = std::chrono::steady_clock::now();
        const int N = 15;
        for (int i = 0; i < N; ++i) ggml_backend_graph_compute(htp, gf);
        t_k[ci] = ms(t0) / N;
        ggml_backend_buffer_free(ab);
        ggml_free(gc);
    }
    double slope_ms = (t_k[1] - t_k[0]) / 8.0;
    double overhead_ms = t_k[0] - slope_ms;
    double gbs = (bytes / (slope_ms * 1e6));
    printf("BW %-8s [%ldx%ld] %.2f MiB | K=1: %.3fms | K=9: %.3fms | dsp_per_op=%.3fms | fastrpc_ovh=%.3fms | sustained_BW=%.2f GB/s\n",
           name, (long)V, (long)D, bytes/1048576.0, t_k[0], t_k[1], slope_ms, overhead_ms, gbs);
    ggml_backend_buffer_free(wb);
    ggml_free(wc);
}

int main() { setvbuf(stdout, nullptr, _IONBF, 0);
    auto reg = ggml_backend_hexagon_reg();
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    auto htp = ggml_backend_dev_init(dev, nullptr);
    auto buft = ggml_backend_dev_buffer_type(dev);
    bench_type(htp, buft, GGML_TYPE_Q1_0, 2048, 248320, "Q1_0");
    bench_type(htp, buft, GGML_TYPE_Q2_K, 2048, 248320, "Q2_K");
    bench_type(htp, buft, GGML_TYPE_Q4_0, 2048, 248320, "Q4_0");
    bench_type(htp, buft, GGML_TYPE_Q8_0, 128,  248320, "Q8_0_R");
    ggml_backend_free(htp);
    return 0;
}
