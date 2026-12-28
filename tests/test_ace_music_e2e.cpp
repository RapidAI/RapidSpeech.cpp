// Run with RS_ACE_MUSIC_MODEL pointing at the converted Flash GGUF.
#include "rapidspeech.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

int main()
{
    const char *path = std::getenv("RS_ACE_MUSIC_MODEL");
    if (!path || !*path) {
        std::fprintf(stderr, "Set RS_ACE_MUSIC_MODEL to run the Flash integration test.\n");
        return 77;
    }
    auto init = rs_default_params();
    init.task_type = RS_TASK_T2M;
    init.model_path = path;
    init.use_gpu = !std::getenv("RS_ACE_MUSIC_TEST_CPU");
    std::unique_ptr<rs_context_t, decltype(&rs_free)> ctx(rs_init_from_file(init), rs_free);
    if (!ctx) {
        std::fprintf(stderr, "%s\n", rs_get_last_error().message);
        return 1;
    }
    auto meta = rs_get_model_meta(ctx.get());
    if (std::strcmp(meta.arch_name, "ace-music-v1-flash") || meta.audio_channels != 2 ||
        meta.audio_sample_rate != 48000)
        return 2;

    auto params = rs_default_music_params();
    params.seed = 42;
    params.max_tokens = 25;
    params.ode_steps = 2;
    if (rs_set_music_params(ctx.get(), &params) != RS_OK ||
        rs_push_music_input(ctx.get(), "Warm jazz piano with upright bass, soft brushed drums, instrumental",
                            nullptr) != RS_OK ||
        rs_generate_music(ctx.get()) != RS_OK) {
        std::fprintf(stderr, "%s\n", rs_get_last_error().message);
        return 3;
    }
    float *pcm = nullptr;
    const int samples = rs_get_audio_output(ctx.get(), &pcm);
    if (!pcm || samples < 2 * 3840 || samples > params.max_tokens * 3840 || samples % 3840)
        return 4;
    double energy[2] = {}, difference = 0;
    for (int i = 0; i < samples; ++i) {
        if (!std::isfinite(pcm[i]))
            return 5;
        energy[i % 2] += pcm[i] * pcm[i];
        if (i % 2)
            difference += std::abs(pcm[i] - pcm[i - 1]);
    }
    if (energy[0] < 1e-6 || energy[1] < 1e-6 || difference < 1e-6)
        return 6;
    if (rs_get_audio_output(ctx.get(), &pcm) != 0)
        return 7;
    return 0;
}
