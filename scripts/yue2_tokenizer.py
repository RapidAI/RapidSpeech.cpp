"""
YuE2 Tiktoken Tokenizer Wrapper

This module provides a Python wrapper for tiktoken tokenizer used by YuE2.
We'll use this to generate token files for C++ to load.
"""

import tiktoken
import numpy as np
import json
import struct


class YuE2Tokenizer:
    """YuE2 uses tiktoken cl100k_base encoding for ABC notation"""

    def __init__(self):
        # YuE2 uses cl100k_base encoding (GPT-4)
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.vocab_size = self.encoding.n_vocab

    def encode(self, text):
        """Encode text to tokens"""
        return self.encoding.encode(text)

    def decode(self, tokens):
        """Decode tokens to text"""
        return self.encoding.decode(tokens)

    def export_vocab(self, output_path):
        """Export vocabulary for C++ usage"""
        # Get all tokens
        vocab = {}
        for i in range(self.vocab_size):
            try:
                token_bytes = self.encoding.decode_single_token_bytes(i)
                token_str = token_bytes.decode('utf-8', errors='replace')
                vocab[i] = token_str
            except:
                vocab[i] = f"<unk_{i}>"

        # Save as JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({
                'vocab_size': self.vocab_size,
                'tokens': vocab
            }, f, ensure_ascii=False, indent=2)

        print(f"Exported {self.vocab_size} tokens to {output_path}")


def test_tokenizer():
    """Test the tokenizer"""
    tokenizer = YuE2Tokenizer()

    # Test ABC notation
    abc_sample = """X:1
T:Test Song
M:4/4
L:1/8
K:C
|: C2 D2 E2 F2 | G2 A2 B2 c2 :|"""

    tokens = tokenizer.encode(abc_sample)
    decoded = tokenizer.decode(tokens)

    print(f"Original: {abc_sample}")
    print(f"Tokens: {tokens}")
    print(f"Decoded: {decoded}")
    print(f"Match: {abc_sample == decoded}")


if __name__ == "__main__":
    tokenizer = YuE2Tokenizer()
    tokenizer.export_vocab("yue2_vocab.json")
    test_tokenizer()
