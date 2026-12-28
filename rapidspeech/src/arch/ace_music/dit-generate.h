#pragma once
// Adapted from ACE-Music/ACE-Music-V1-Flash (Apache-2.0), src/cpp/src/dit-generate.h.
// RapidSpeech changes: staged GGUF loading, shared scheduler and graph lifetimes.
// See LICENSE.apache and LICENSE.acestep in this directory.
// dit-generate.h: seeded noise, the flow solver and one DiT generation
//
// Reference: acemusic/backend/pytorch/dit_noise.py (noise), dit_sampling.py (solver)
// and dit.py (AceMusicFlashDiT.generate). The solver keeps the state as the pair (x0, eps)
// whose model input is (1 - t) * x0 + t * eps, in float32, with times in double.

#include "dit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <functional>

namespace ace_music
{

// PyTorch's float32 erfinv (aten/src/ATen/native/Math.h, calc_erfinv): a rational
// approximation refined by two Newton steps.
static float dit_erfinv(float y)
{
    static const float a[4] = {0.886226899f, -1.645349621f, 0.914624893f, -0.140543331f};
    static const float b[4] = {-2.118377725f, 1.442710462f, -0.329097515f, 0.012229801f};
    static const float c[4] = {-1.970840454f, -1.624906493f, 3.429567803f, 1.641345311f};
    static const float d[2] = {3.543889200f, 1.637067800f};
    const float size = std::fabs(y);
    float x, z, num, dem;
    if (size <= 0.7f) {
        z = y * y;
        num = (((a[3] * z + a[2]) * z + a[1]) * z + a[0]);
        dem = ((((b[3] * z + b[2]) * z + b[1]) * z + b[0]) * z + 1.0f);
        x = y * num / dem;
    } else {
        z = std::sqrt(-std::log((1.0f - size) / 2.0f));
        num = ((c[3] * z + c[2]) * z + c[1]) * z + c[0];
        dem = (d[1] * z + d[0]) * z + 1.0f;
        x = std::copysign(num, y) / dem;
    }
    const float slope = 2.0f / (float)std::sqrt(std::acos(-1.0));
    x = x - (std::erf(x) - y) / (slope * std::exp(-x * x));
    x = x - (std::erf(x) - y) / (slope * std::exp(-x * x));
    return x;
}

// MLX's float32 normal noise for a seed: Threefry2x32-20 on a split counter, then the
// uniform-to-normal transform. Returns [frames, 128].
static std::vector<float> dit_seeded_noise(int frames, uint64_t seed)
{
    const uint32_t half = (uint32_t)frames * 128 / 2;
    const uint32_t key_hi = (uint32_t)(seed >> 32), key_lo = (uint32_t)seed;
    const uint32_t keys[3] = {key_hi, key_lo, key_hi ^ key_lo ^ 0x1bd11bdaU};
    static const int rotations[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
    const float upper = std::nextafter(1.0f, 0.0f);
    const float root_two = (float)std::sqrt(2.0);
    std::vector<float> noise((size_t)half * 2);
    for (uint32_t i = 0; i < half; i++) {
        uint32_t pair[2] = {i + key_hi, half + i + key_lo};
        for (int block = 0; block < 5; block++) {
            for (int shift : rotations[block % 2]) {
                pair[0] += pair[1];
                pair[1] = pair[0] ^ ((pair[1] << shift) | (pair[1] >> (32 - shift)));
            }
            pair[0] += keys[(block + 1) % 3];
            pair[1] += keys[(block + 2) % 3] + (uint32_t)block + 1;
        }
        for (int side = 0; side < 2; side++) {
            float uniform = (float)pair[side] * 0x1p-32f;
            uniform = std::fmin(uniform, upper);
            uniform = uniform * 2.0f - upper;
            noise[(size_t)side * half + i] = dit_erfinv(uniform) * root_two;
        }
    }
    return noise;
}

// torch.linspace(1, 0, steps + 1) in float32, then the time shift.
static std::vector<double> flow_times(int steps, float shift)
{
    std::vector<double> times(steps + 1);
    const float step = (0.0f - 1.0f) / (float)steps;
    for (int i = 0; i <= steps; i++) {
        const float u = i < (steps + 1) / 2 ? 1.0f + step * (float)i : 0.0f - step * (float)(steps - i);
        times[i] = (double)(shift * u / (1.0f + (shift - 1.0f) * u));
    }
    return times;
}

using FlowState = std::vector<float>;

// Flash uses two velocity evaluations per midpoint interval. Represent the
// interpolant by its clean/noise endpoints to keep locked frames on trajectory.
template <typename Predict>
static FlowState flow_sample(const Predict &predict, const FlowState &noise, int intervals, float shift)
{
    const auto times = flow_times(intervals, shift);
    const size_t n = noise.size();
    FlowState x0(n, 0.0f), eps = noise, state(n), a(n), b(n);
    for (int index = 0; index < intervals; ++index) {
        const double time = times[index], step = time - times[index + 1];
        const float keep = float(1 - time), mix = float(time);
        auto velocity = predict(x0, eps, time);
        for (size_t i = 0; i < n; ++i) {
            state[i] = keep * x0[i] + mix * eps[i];
            a[i] = state[i] - mix * velocity[i];
            b[i] = state[i] + keep * velocity[i];
        }
        auto increment = predict(a, b, time - step / 2);
        for (size_t i = 0; i < n; ++i) {
            x0[i] = state[i] - mix * increment[i];
            eps[i] = state[i] + keep * increment[i];
        }
    }
    return x0;
}

struct DitRequest
{
    std::vector<int32_t> music_tokens; // one token per frame
    std::vector<float> prompt, lyric;  // encoder outputs
    std::vector<float> reference;      // [rows, 128]: latents of the frames already generated
    std::function<void()> checkpoint;
    uint64_t seed;
    int redo, steps; // steps counts solver intervals
};

// Denoise one music-token sequence: [frames, 128].
static std::vector<float> dit_generate(Dit *m, const DitRequest &r)
{
    const int frames = (int)r.music_tokens.size(), window = 768;
    const int reference = (int)(r.reference.size() / 128), locked = reference - r.redo;

    DitCondition c;
    c.prompt = r.prompt;
    c.lyric = r.lyric;
    c.frames = frames;
    c.source.resize((size_t)frames * 128);
    c.mask.resize(frames);
    c.marks.resize(frames);
    c.codes.resize(frames);
    for (int i = 0; i < frames; i++) {
        std::copy_n(m->silence.data() + (size_t)(i % m->silence_rows) * 128, 128,
                    c.source.begin() + (size_t)i * 128);
        c.mask[i] = 1;
        // Time ids mark every fifth frame.
        c.marks[i] = i % 5 == 0 ? std::min(i / 5 + 1, m->time_marks - 1) : 0;
        c.codes[i] = r.music_tokens[i];
    }

    auto noise = dit_seeded_noise(window, r.seed);
    noise.resize((size_t)frames * 128);
    FlowState value(noise.size());
    auto predict = [&](const FlowState &x0, const FlowState &eps, double time) {
        const float keep = (float)(1 - time), mix = (float)time;
        for (size_t i = 0; i < value.size(); i++) {
            const bool held = i < (size_t)locked * 128;
            value[i] = keep * (held ? r.reference[i] : x0[i]) + mix * (held ? noise[i] : eps[i]);
        }
        FlowState velocity(value.size());
        if (r.checkpoint) r.checkpoint();
        dit_velocity(m, c, value.data(), (float)time, velocity.data());
        return velocity;
    };

    FlowState result = flow_sample(predict, noise, r.steps, m->shift);
    std::copy_n(r.reference.begin(), (size_t)locked * 128, result.begin());
    // The redone frames fade from the previous window's latents into the new ones.
    for (int row = 0; row < r.redo; row++) {
        const float blend = r.redo > 1 ? (float)row / (float)(r.redo - 1) : 0.0f;
        for (int i = 0; i < 128; i++) {
            const size_t at = (size_t)(locked + row) * 128 + i;
            result[at] = r.reference[at] + blend * (result[at] - r.reference[at]);
        }
    }
    return result;
}

} // namespace ace_music
