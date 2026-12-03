// ggml_conv_1d precision probe: F16 kernel x F32 activation vs an exact float64
// reference, for the dot lengths used by the YuE2 Oobleck decoder.
//
// On Apple Silicon (and any aarch64 with fp16 vector arithmetic) ggml's
// ggml_vec_dot_f16 accumulates in fp16 lanes (GGML_F16_VEC = float16x8 /
// vfmaq_f16 in ggml-cpu/simd-mappings.h), so conv outputs carry ~f16-level
// error that grows with the dot length. Measured on M1 Pro:
//   dot_len  448 -> 63.1 dB       dot_len 7168 -> 53.0 dB
// That 53 dB floor is what scripts/yue2_ref/compare_yue2_vae.py sees for the
// full decoder, i.e. the C++ VAE matches PyTorch as closely as ggml allows.
//
// Build (from the repo root, after building the project):
//   c++ -std=c++17 -O2 -I ggml/include -I ggml/src scripts/yue2_ref/conv1d_precision_probe.cpp \
//       -o /tmp/conv1d_prec -L build/ggml/src -lggml -lggml-base -lggml-cpu \
//       -Wl,-rpath,$PWD/build/ggml/src && /tmp/conv1d_prec
// Precision probe: ggml_conv_1d (F16 kernel x F32 input) vs an exact float64 reference.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>

static double snr(const std::vector<double>& ref, const std::vector<float>& got) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) { num += ref[i]*ref[i]; den += (ref[i]-got[i])*(ref[i]-got[i]); }
    return 10.0 * log10(num / (den + 1e-300));
}

int main() {
    struct { int K, IC, OC, T; } cases[] = {{7, 64, 2048, 32}, {7, 1024, 1024, 96}, {1, 64, 64, 61376/1920}};
    for (auto c : cases) {
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_init_params params = {(size_t)(8192 * ggml_tensor_overhead()), nullptr, true};
        ggml_context* ctx = ggml_init(params);
        ggml_cgraph* gf = ggml_new_graph(ctx);

        ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.K, c.IC, c.OC);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.T, c.IC, 1);
        ggml_set_input(w); ggml_set_input(x);
        ggml_tensor* y = ggml_conv_1d(ctx, w, x, 1, c.K / 2, 1);
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(alloc, gf);

        std::mt19937 rng(0);
        std::normal_distribution<float> nd(0.f, 0.3f);
        // fill in ggml memory order: x(t,ic) at t + T*ic, w(k,ic,oc) at k + K*(ic + IC*oc)
        std::vector<float> wf(c.K*c.IC*c.OC), xf(c.T*c.IC);
        for (int oc = 0; oc < c.OC; ++oc)
          for (int ic = 0; ic < c.IC; ++ic)
            for (int k = 0; k < c.K; ++k) wf[k + c.K*(ic + c.IC*oc)] = nd(rng) * 0.05f;
        for (int ic = 0; ic < c.IC; ++ic)
          for (int t = 0; t < c.T; ++t) xf[t + c.T*ic] = nd(rng);
        std::vector<ggml_fp16_t> wh(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) wh[i] = ggml_fp32_to_fp16(wf[i]);
        ggml_backend_tensor_set(w, wh.data(), 0, wh.size()*sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size()*sizeof(float));
        ggml_backend_graph_compute(backend, gf);
        fflush(stdout);

        printf("   y ne = [%lld, %lld, %lld, %lld]\n", (long long)y->ne[0], (long long)y->ne[1], (long long)y->ne[2], (long long)y->ne[3]);
        const int64_t T_out = (y->ne[0] == c.T) ? y->ne[0] : y->ne[1];
        const bool t_first = (y->ne[0] == c.T);
        std::vector<float> got((size_t)ggml_nbytes(y) / sizeof(float));
        ggml_backend_tensor_get(y, got.data(), 0, got.size()*sizeof(float));

        // fp64 reference: out[t,oc] = sum_{ic,k} x[t+k-pad, ic] * w[ic,oc,k]
        std::vector<double> ref(T_out * c.OC, 0.0);
        for (int t = 0; t < T_out; ++t)
            for (int oc = 0; oc < c.OC; ++oc) {
                double s = 0;
                for (int k = 0; k < c.K; ++k) {
                    int ti = t + k - c.K/2;
                    if (ti < 0 || ti >= c.T) continue;
                    for (int ic = 0; ic < c.IC; ++ic)
                        s += (double)xf[ti + c.T*ic] * (double)wf[k + c.K*(ic + c.IC*oc)];
                }
                ref[t_first ? (t + T_out*oc) : (oc + c.OC*t)] = s;
            }
        printf("K=%d IC=%d OC=%d T=%d  dot_len=%-6d  SNR vs fp64: %6.2f dB  maxabs %.3e\n",
               c.K, c.IC, c.OC, c.T, c.K*c.IC, snr(ref, got),
               [&]{ double m = 0; for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, fabs(ref[i]-got[i])); return m; }());
        ggml_gallocr_free(alloc); ggml_free(ctx); ggml_backend_free(backend);
    }
    return 0;
}
