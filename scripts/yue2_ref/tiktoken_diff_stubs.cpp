// Link-only stubs for the standalone tiktoken diff harness.
//
// `tokenizer_parity.py` compiles tiktoken_bpe.cpp directly (not the library) so
// the pre-split + BPE can be diffed against tiktoken without loading a 7 GB
// model. That TU also *references* the GGUF loader, which needs the gguf_*
// symbols even though the harness never calls it — hence these no-op
// definitions. Signatures mirror ggml/include/gguf.h.
#include <cstddef>
#include <cstdint>

struct gguf_context;

extern "C" {
int64_t gguf_find_key(const struct gguf_context *, const char *) { return -1; }
uint32_t gguf_get_val_u32(const struct gguf_context *, int64_t) { return 0; }
size_t gguf_get_arr_n(const struct gguf_context *, int64_t) { return 0; }
const char *gguf_get_arr_str(const struct gguf_context *, int64_t, size_t) { return ""; }
}
