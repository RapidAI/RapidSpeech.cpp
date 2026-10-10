// Diff harness for the C++ tiktoken pre-split + BPE against the reference
// encoder. Driven by scripts/yue2_ref/tokenizer_parity.py, which writes
// `cases.bin` (`<byte length>\n<raw bytes>\n` per case) and the expected
// `ref.ids`, then runs this program.
//
//   tiktoken_diff <merge-file> <cases.bin> <out.ids> [qwen|whisper][+nfc]
//
// Output: one line per case, `idx:id,id,...`.
#include "frontend/tiktoken_bpe.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <merge-file> <cases.bin> <out.ids> [qwen|whisper][+nfc]\n", argv[0]);
        return 1;
    }
    std::string pattern = argc > 4 ? argv[4] : "qwen";
    const bool nfc = pattern.find("+nfc") != std::string::npos;
    if (nfc) pattern.erase(pattern.find("+nfc"));

    rstk::TiktokenTokenizer tok;
    tok.pattern = (pattern == "whisper") ? rstk::TiktokenPattern::Whisper
                                         : rstk::TiktokenPattern::Qwen;
    tok.nfc_normalize = nfc;
    if (!tok.load_from_tiktoken_file(argv[1])) return 1;

    std::ifstream in(argv[2], std::ios::binary);
    std::ofstream out(argv[3]);
    if (!in || !out) {
        fprintf(stderr, "cannot open %s / %s\n", argv[2], argv[3]);
        return 1;
    }

    std::string line;
    int idx = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const size_t len = (size_t)strtoull(line.c_str(), nullptr, 10);
        std::string text(len, '\0');
        in.read(&text[0], (std::streamsize)len);
        in.get();  // trailing newline
        const std::vector<int32_t> ids = tok.encode(text);
        out << idx++ << ":";
        for (size_t i = 0; i < ids.size(); ++i) out << (i ? "," : "") << ids[i];
        out << "\n";
    }
    return 0;
}
