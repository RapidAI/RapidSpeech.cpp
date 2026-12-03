// Standalone driver for rs::Utf8NormalizeNfc, used by run_nfc_parity.py to
// compare the C++ normalizer against Python's unicodedata.
//
//   clang++ -std=c++17 -O2 -I rapidspeech/src/frontend \
//           scripts/yue2_ref/nfc_parity.cpp rapidspeech/src/frontend/rs_nfc.cpp \
//           -o /tmp/rs_nfc_parity
//   /tmp/rs_nfc_parity <corpus.bin> <out.bin>
//
// Both files use the same framing: [uint32 LE length][bytes] per string.

#include "rs_nfc.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

bool ReadAll(const char *path, std::vector<uint8_t> &out)
{
    FILE *f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize((size_t)size);
    const size_t got = size > 0 ? std::fread(out.data(), 1, (size_t)size, f) : 0;
    std::fclose(f);
    return got == (size_t)size;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <corpus.bin> <out.bin>\n", argv[0]);
        return 2;
    }
    std::vector<uint8_t> in;
    if (!ReadAll(argv[1], in)) {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 2;
    }
    FILE *out = std::fopen(argv[2], "wb");
    if (!out) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 2;
    }

    size_t pos = 0;
    while (pos + 4 <= in.size()) {
        uint32_t len = (uint32_t)in[pos] | ((uint32_t)in[pos + 1] << 8) |
                       ((uint32_t)in[pos + 2] << 16) | ((uint32_t)in[pos + 3] << 24);
        pos += 4;
        if (pos + len > in.size()) break;
        const std::string text((const char *)in.data() + pos, len);
        pos += len;

        const std::string norm = rs::Utf8NormalizeNfc(text);
        const uint32_t n = (uint32_t)norm.size();
        const uint8_t header[4] = {(uint8_t)(n & 0xFF), (uint8_t)((n >> 8) & 0xFF),
                                   (uint8_t)((n >> 16) & 0xFF), (uint8_t)((n >> 24) & 0xFF)};
        std::fwrite(header, 1, 4, out);
        if (n) std::fwrite(norm.data(), 1, n, out);
    }
    std::fclose(out);
    return 0;
}
