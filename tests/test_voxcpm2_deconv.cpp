#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static struct ggml_tensor *deconv_gemm(struct ggml_context *ctx,
                                       struct ggml_tensor *weight,
                                       struct ggml_tensor *value,
                                       int in_channels, int out_channels,
                                       int kernel, int stride)
{
    const int input_frames = static_cast<int>(value->ne[0]);
    const int frames = input_frames * stride;
    struct ggml_tensor *weight_rows = ggml_reshape_2d(
        ctx, weight, kernel * out_channels, in_channels);
    struct ggml_tensor *weight_mat = ggml_cont(
        ctx, ggml_transpose(ctx, weight_rows));
    struct ggml_tensor *input_mat = ggml_cont(
        ctx, ggml_transpose(ctx, value));
    struct ggml_tensor *projected = ggml_mul_mat(
        ctx, weight_mat, input_mat);
    projected = ggml_reshape_3d(
        ctx, projected, kernel, out_channels, input_frames);

    struct ggml_tensor *current = ggml_view_3d(
        ctx, projected, stride, out_channels, input_frames,
        projected->nb[1], projected->nb[2], 0);
    current = ggml_cont(ctx, ggml_permute(ctx, current, 0, 2, 1, 3));
    current = ggml_reshape_2d(ctx, current, frames, out_channels);

    struct ggml_tensor *previous = ggml_view_3d(
        ctx, projected, stride, out_channels, input_frames - 1,
        projected->nb[1], projected->nb[2],
        static_cast<size_t>(stride) * projected->nb[0]);
    previous = ggml_cont(ctx, ggml_permute(ctx, previous, 0, 2, 1, 3));
    previous = ggml_reshape_2d(
        ctx, previous, frames - stride, out_channels);
    struct ggml_tensor *leading_zeros = ggml_scale(
        ctx, ggml_view_2d(ctx, current, stride, out_channels,
                          current->nb[1], 0), 0.0f);
    previous = ggml_concat(ctx, leading_zeros, previous, 0);
    return ggml_add(ctx, current, previous);
}

int main()
{
    constexpr int frames = 5;
    constexpr int in_channels = 7;
    constexpr int out_channels = 4;
    constexpr int stride = 3;
    constexpr int kernel = 2 * stride;
    constexpr int out_frames = frames * stride;

    struct ggml_init_params params = {
        .mem_size = 8 * 1024 * 1024,
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    struct ggml_context *ctx = ggml_init(params);
    struct ggml_tensor *weight = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F16, kernel, out_channels, in_channels);
    struct ggml_tensor *input = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, frames, in_channels);
    ggml_set_input(weight);
    ggml_set_input(input);
    struct ggml_tensor *output = deconv_gemm(
        ctx, weight, input, in_channels, out_channels, kernel, stride);
    ggml_set_output(output);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);

    ggml_backend_t backend = nullptr;
#ifdef GGML_USE_METAL
    backend = ggml_backend_metal_init();
    if (backend) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const auto *node = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(backend, node)) {
                std::printf("Metal does not support %s on this device. Using CPU.\n",
                            ggml_op_name(node->op));
                ggml_backend_free(backend);
                backend = nullptr;
                break;
            }
        }
    }
#endif
    if (!backend) {
        backend = ggml_backend_cpu_init();
    }
    if (!backend) {
        std::fprintf(stderr, "failed to initialize ggml backend\n");
        ggml_free(ctx);
        return 1;
    }

    ggml_gallocr_t allocator = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(allocator, graph))
    {
        std::fprintf(stderr, "failed to allocate graph\n");
        return 1;
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> normal(0.0f, 0.2f);
    std::vector<ggml_fp16_t> weight_data(
        static_cast<size_t>(kernel) * out_channels * in_channels);
    std::vector<float> input_data(static_cast<size_t>(frames) * in_channels);
    for (ggml_fp16_t &value : weight_data)
    {
        value = ggml_fp32_to_fp16(normal(rng));
    }
    for (float &value : input_data)
    {
        value = normal(rng);
    }
    ggml_backend_tensor_set(weight, weight_data.data(), 0,
                            weight_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(input, input_data.data(), 0,
                            input_data.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "graph compute failed\n");
        return 1;
    }

    std::vector<float> actual(static_cast<size_t>(out_frames) * out_channels);
    ggml_backend_tensor_get(output, actual.data(), 0,
                            actual.size() * sizeof(float));
    std::vector<float> expected(actual.size(), 0.0f);
    for (int ic = 0; ic < in_channels; ++ic)
    {
        for (int t = 0; t < frames; ++t)
        {
            const float x = input_data[static_cast<size_t>(ic) * frames + t];
            for (int oc = 0; oc < out_channels; ++oc)
            {
                for (int k = 0; k < kernel; ++k)
                {
                    const int ot = t * stride + k;
                    if (ot >= out_frames)
                    {
                        continue;
                    }
                    const size_t widx = static_cast<size_t>(ic) *
                        out_channels * kernel + oc * kernel + k;
                    expected[static_cast<size_t>(oc) * out_frames + ot] +=
                        x * ggml_fp16_to_fp32(weight_data[widx]);
                }
            }
        }
    }

    float max_diff = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i)
    {
        max_diff = std::max(max_diff, std::fabs(actual[i] - expected[i]));
    }
    std::printf("VoxCPM2 GEMM deconv max diff: %.8f\n", max_diff);

    ggml_gallocr_free(allocator);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return max_diff <= 1e-4f ? 0 : 1;
}
