// Simple YuE2 music generation test
#include "rapidspeech.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

static bool write_wav(const char* path, const float* samples, int n_samples, int sample_rate) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;

    // WAV header
    int byte_rate = sample_rate * 2 * 2; // 16-bit stereo
    int block_align = 4;
    int bits_per_sample = 16;
    int data_size = n_samples * 2;

    fwrite("RIFF", 1, 4, f);
    int chunk_size = 36 + data_size;
    fwrite(&chunk_size, 4, 1, f);
    fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f);
    int fmt_size = 16;
    fwrite(&fmt_size, 4, 1, f);
    short fmt = 1;
    fwrite(&fmt, 2, 1, f);
    short channels = 2;
    fwrite(&channels, 2, 1, f);
    fwrite(&sample_rate, 4, 1, f);
    fwrite(&byte_rate, 4, 1, f);
    fwrite(&block_align, 2, 1, f);
    fwrite(&bits_per_sample, 2, 1, f);
    fwrite("data", 1, 4, f);
    fwrite(&data_size, 4, 1, f);

    // Convert float to int16
    for (int i = 0; i < n_samples; ++i) {
        short s = (short)(samples[i] * 32767.0f);
        fwrite(&s, 2, 1, f);
    }

    fclose(f);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: %s <model.gguf> <output.wav> [text]\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    const char* output_path = argv[2];
    const char* text = (argc > 3) ? argv[3] : "style: romantic piano | lyrics: Hello World";

    printf("YuE2 Music Generation Test\n");
    printf("Model: %s\n", model_path);
    printf("Text: %s\n", text);

    // Initialize
    rs_init_params_t params = rs_default_params();
    params.model_path = model_path;
    params.use_gpu = true;
    params.n_threads = 4;
    params.task_type = RS_TASK_TTS_OFFLINE;

    rs_context_t* ctx = rs_init_from_file(params);
    if (!ctx) {
        rs_error_info_t err = rs_get_last_error();
        printf("Error: Failed to initialize: %s\n", err.message);
        return 1;
    }

    // Get model info
    rs_model_meta_t meta = rs_get_model_meta(ctx);
    printf("Architecture: %s\n", meta.arch_name);
    printf("Sample rate: %d Hz\n", meta.audio_sample_rate);

    // Push text
    if (rs_push_text(ctx, text) != RS_OK) {
        rs_error_info_t err = rs_get_last_error();
        printf("Error: rs_push_text failed: %s\n", err.message);
        rs_free(ctx);
        return 1;
    }

    // Generate music
    printf("Generating music...\n");
    if (rs_generate_music(ctx) != RS_OK) {
        rs_error_info_t err = rs_get_last_error();
        printf("Error: rs_generate_music failed: %s\n", err.message);
        rs_free(ctx);
        return 1;
    }

    // Get audio output
    float* audio = nullptr;
    int n_samples = rs_get_audio_output(ctx, &audio);
    if (n_samples <= 0 || !audio) {
        printf("Error: No audio generated\n");
        rs_free(ctx);
        return 1;
    }

    printf("Generated %d samples (%.2f seconds)\n",
           n_samples, (float)n_samples / meta.audio_sample_rate);

    // Write WAV
    if (!write_wav(output_path, audio, n_samples, meta.audio_sample_rate)) {
        printf("Error: Failed to write WAV file\n");
        rs_free(ctx);
        return 1;
    }

    printf("Success! Written to %s\n", output_path);

    rs_free(ctx);
    return 0;
}
