#!/usr/bin/env python3
"""
Run MeloTTS TextEncoder forward pass on PyTorch checkpoint to get reference
values for m_p and logs_p. Compare against C++ implementation.
"""
import math, os, sys
import torch
import torch.nn as nn
from torch.nn import functional as F

# ============================================================
# Minimal reimplementation of MeloTTS modules (self-contained)
# ============================================================

def convert_pad_shape(pad_shape):
    layer = pad_shape[::-1]
    return [item for sublist in layer for item in sublist]

class LayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))
    def forward(self, x):
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)

class FFN(nn.Module):
    def __init__(self, in_channels, out_channels, filter_channels, kernel_size,
                 p_dropout=0.0):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size)
        self.drop = nn.Dropout(p_dropout)
    def _same_padding(self, x):
        if self.kernel_size == 1:
            return x
        pad_l = (self.kernel_size - 1) // 2
        pad_r = self.kernel_size // 2
        x = F.pad(x, convert_pad_shape([[0, 0], [0, 0], [pad_l, pad_r]]))
        return x
    def forward(self, x, x_mask):
        x = self.conv_1(self._same_padding(x * x_mask))
        x = torch.relu(x)
        x = self.drop(x)
        x = self.conv_2(self._same_padding(x * x_mask))
        return x * x_mask

class MultiHeadAttention(nn.Module):
    def __init__(self, channels, out_channels, n_heads, window_size=4,
                 heads_share=True, p_dropout=0.0):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.k_channels = channels // n_heads
        self.window_size = window_size
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        self.drop = nn.Dropout(p_dropout)

        if window_size is not None:
            n_heads_rel = 1 if heads_share else n_heads
            rel_stddev = self.k_channels ** -0.5
            self.emb_rel_k = nn.Parameter(
                torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels)
                * rel_stddev)
            self.emb_rel_v = nn.Parameter(
                torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels)
                * rel_stddev)

    def _get_relative_embeddings(self, relative_embeddings, length):
        max_relative_position = 2 * self.window_size + 1
        pad_length = max(length - (self.window_size + 1), 0)
        slice_start = max((self.window_size + 1) - length, 0)
        slice_end = slice_start + 2 * length - 1
        if pad_length > 0:
            padded_relative_embeddings = F.pad(
                relative_embeddings,
                convert_pad_shape([[0, 0], [pad_length, pad_length], [0, 0]]))
        else:
            padded_relative_embeddings = relative_embeddings
        used_relative_embeddings = padded_relative_embeddings[:, slice_start:slice_end]
        return used_relative_embeddings

    def _relative_position_to_absolute_position(self, x):
        batch, heads, length, _ = x.size()
        x = F.pad(x, convert_pad_shape([[0,0],[0,0],[0,0],[0,length-1]]))
        x_flat = x.view([batch, heads, length**2 + length*(length-1)])
        x_flat = F.pad(x_flat, convert_pad_shape([[0,0],[0,0],[length,0]]))
        x_final = x_flat.view([batch, heads, length, 2*length])[:,:,:,1:]
        return x_final

    def _matmul_with_relative_keys(self, x, y):
        return torch.matmul(x, y.unsqueeze(0).transpose(-2, -1))

    def forward(self, x, c, attn_mask=None):
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)
        x, _ = self.attention(q, k, v, mask=attn_mask)
        x = self.conv_o(x)
        return x

    def attention(self, query, key, value, mask=None):
        b, d, t_s, t_t = (*key.size(), query.size(2))
        query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        key   = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

        scores = torch.matmul(query / math.sqrt(self.k_channels), key.transpose(-2,-1))
        if self.window_size is not None:
            key_rel = self._get_relative_embeddings(self.emb_rel_k, t_s)
            rel_logits = self._matmul_with_relative_keys(
                query / math.sqrt(self.k_channels), key_rel)
            scores_local = self._relative_position_to_absolute_position(rel_logits)
            scores = scores + scores_local
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)

        p_attn = torch.softmax(scores, dim=-1)
        p_attn = self.drop(p_attn)

        # v is [b, n_heads, t_s, k_channels]
        out = torch.matmul(p_attn, value)
        out = out.transpose(2,3).contiguous().view(b, d, t_t)
        return out, p_attn

class Encoder(nn.Module):
    def __init__(self, hidden_channels, filter_channels, n_heads, n_layers,
                 kernel_size=1, p_dropout=0.0, window_size=4):
        super().__init__()
        self.n_layers = n_layers
        self.drop = nn.Dropout(p_dropout)
        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        for i in range(n_layers):
            self.attn_layers.append(
                MultiHeadAttention(hidden_channels, hidden_channels, n_heads,
                                   p_dropout=p_dropout, window_size=window_size))
            self.norm_layers_1.append(LayerNorm(hidden_channels))
            self.ffn_layers.append(
                FFN(hidden_channels, hidden_channels, filter_channels, kernel_size,
                    p_dropout=p_dropout))
            self.norm_layers_2.append(LayerNorm(hidden_channels))

    def forward(self, x, x_mask):
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask
        for i in range(self.n_layers):
            y = self.attn_layers[i](x, x, attn_mask)
            y = self.drop(y)
            x = self.norm_layers_1[i](x + y)
            y = self.ffn_layers[i](x, x_mask)
            y = self.drop(y)
            x = self.norm_layers_2[i](x + y)
        x = x * x_mask
        return x

class TextEncoder(nn.Module):
    def __init__(self, n_vocab, out_channels, hidden_channels, filter_channels,
                 n_heads, n_layers, kernel_size, p_dropout,
                 num_languages=4, num_tones=11):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels**-0.5)
        self.tone_emb = nn.Embedding(num_tones, hidden_channels)
        nn.init.normal_(self.tone_emb.weight, 0.0, hidden_channels**-0.5)
        self.language_emb = nn.Embedding(num_languages, hidden_channels)
        nn.init.normal_(self.language_emb.weight, 0.0, hidden_channels**-0.5)
        self.encoder = Encoder(hidden_channels, filter_channels, n_heads, n_layers,
                               kernel_size, p_dropout, window_size=4)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, tone, language):
        x = (self.emb(x) + self.tone_emb(tone) + self.language_emb(language)
             ) * math.sqrt(self.hidden_channels)  # [b, t, h]
        x = torch.transpose(x, 1, -1)  # [b, h, t]
        x_mask = torch.unsqueeze(
            torch.ones(x.size(0), x.size(2), device=x.device), 1).to(x.dtype)

        x = self.encoder(x * x_mask, x_mask)
        stats = self.proj(x) * x_mask

        m, logs = torch.split(stats, self.hidden_channels, dim=1)
        return x, m, logs, x_mask


# ============================================================
# Main test
# ============================================================

def main():
    checkpoint_dir = os.path.expanduser(
        "~/.cache/huggingface/hub/models--myshell-ai--MeloTTS-Chinese/"
        "snapshots/af5d207a364ea4208c6f589c89f57f88414bdd16")
    checkpoint_path = os.path.join(checkpoint_dir, "checkpoint.pth")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
    else:
        state_dict = checkpoint

    print(f"Loaded {len(state_dict)} tensors from checkpoint")

    # Build model with same config as checkpoint
    n_vocab = 182  # from config: 182 symbols
    hidden_channels = 192
    out_channels = 192
    filter_channels = 768
    n_heads = 2
    n_layers = 6
    kernel_size = 3
    p_dropout = 0.1

    model = TextEncoder(n_vocab, out_channels, hidden_channels,
                         filter_channels, n_heads, n_layers,
                         kernel_size, p_dropout)

    # Map state_dict keys to our model
    model_state = {}
    for k, v in state_dict.items():
        model_state[k] = v
    model.load_state_dict(model_state, strict=False)
    model.eval()

    # Get phonemes for "你好世界" from our C++ text frontend
    # The phoneme IDs we use in C++ should be available from text_frontend
    # For now, manually encode the phonemes:
    # "你好世界" -> ni3 hao3 shi4 jie4
    # Chinese phonemes from the symbols list in config.json:
    symbols = [
        "_", "AA", "E", "EE", "En", "N", "OO", "V",
        "a", "a:", "aa", "ae", "ah", "ai", "an", "ang", "ao", "aw", "ay",
        "b", "by", "c", "ch", "d", "dh", "dy",
        "e", "e:", "eh", "ei", "en", "eng", "er", "ey",
        "f", "g", "gy", "h", "hh", "hy",
        "i", "i0", "i:", "ia", "ian", "iang", "iao", "ie", "ih", "in", "ing",
        "iong", "ir", "iu", "iy",
        "j", "jh", "k", "ky", "l", "m", "my",
        "n", "ng", "ny",
        "o", "o:", "ong", "ou", "ow", "oy",
        "p", "py", "q", "r", "ry",
        "s", "sh", "t", "th", "ts", "ty",
        "u", "u:", "ua", "uai", "uan", "uang", "uh", "ui", "un", "uo", "uw",
        "v", "van", "ve", "vn",
        "w", "x", "y", "z", "zh", "zy",
        "!", "?", "…", ",", ".", "'", "-", "SP", "UNK"
    ]
    sym_to_id = {s: i for i, s in enumerate(symbols)}

    # "你好世界" phonemes (from pypinyin/g2pM):
    # This is approximate - we need the exact phonemes from our C++ frontend
    phoneme_list = ["n", "i", "h", "ao", "sh", "i", "j", "ie"]
    # With intersperse of blank "_"
    # MeloTTS inserts blank between phonemes: _ p1 _ p2 _ p3 ...
    interspersed = ["_"]
    for p in phoneme_list:
        interspersed.append(p)
        interspersed.append("_")

    phoneme_ids = [sym_to_id.get(p, 0) for p in interspersed]
    T = len(phoneme_ids)
    print(f"Phonemes: {interspersed}")
    print(f"Phoneme IDs: {phoneme_ids}")
    print(f"T = {T}")

    # Tone IDs: each Chinese character has a tone (1-5, or 0 for blank)
    # "你"=3, "好"=3, "世"=4, "界"=4
    # Each character maps to 2 phonemes, interspersed with blanks (tone 0)
    # _ n _ i _ h _ ao _ sh _ i _ j _ ie _
    # 0 3 0 3 0 3 0 3  0 4  0 4 0 4 0 4  0
    char_tones = [3, 3, 4, 4]
    idx = 0
    tone_list = [0]  # initial blank
    for c in range(4):
        # 2 phonemes per character (approximate)
        tone_list.append(char_tones[c])
        tone_list.append(0)  # blank
        tone_list.append(char_tones[c])
        tone_list.append(0)  # blank

    # Language ID: Chinese = 0
    lang_id = 0
    lang_list = [lang_id] * T

    x = torch.LongTensor([phoneme_ids])
    tone = torch.LongTensor([tone_list])
    lang = torch.LongTensor([lang_list])
    x_len = torch.LongTensor([T])

    with torch.no_grad():
        hidden, m, logs, x_mask = model(x, x_len, tone, lang)

    print(f"\n=== PyTorch Reference Values ===")
    print(f"Input T = {T}")
    print(f"Hidden shape: {hidden.shape}")  # [1, 192, T]
    print(f"m shape: {m.shape}")            # [1, 192, T]
    print(f"logs shape: {logs.shape}")      # [1, 192, T]

    h = hidden[0]
    m_p = m[0]
    logs_p = logs[0]

    for layer_name, tensor in [("hidden", h), ("m_p", m_p), ("logs_p", logs_p)]:
        vals = tensor.numpy()
        t_min, t_max = vals.min(), vals.max()
        t_mean = vals.mean()
        print(f"\n{layer_name}: [{t_min:.4f}, {t_max:.4f}] mean={t_mean:.4f}")
        # Print first 10 values and some non-zero positions
        flat = vals.ravel()
        print(f"  first10: {flat[:10]}")

        # For m_p/logs_p, also check extreme values
        if "logs" in layer_name:
            n_extreme = (flat > 10).sum()
            n_very_extreme = (flat > 50).sum()
            n_inf_like = (flat > 80).sum()
            print(f"  >10: {n_extreme}, >50: {n_very_extreme}, >80: {n_inf_like}")
            if n_extreme > 0:
                extreme_vals = flat[flat > 10][:10]
                print(f"  extreme sample (>10): {extreme_vals}")

    # Print per-channel stats for m_p and logs_p
    print("\n=== Per-channel analysis ===")
    for ch in range(0, 192, 16):
        m_ch = m_p[ch].numpy()
        lp_ch = logs_p[ch].numpy()
        print(f"  ch{ch:3d}: m_p[{m_ch.min():.2f},{m_ch.max():.2f}] logs_p[{lp_ch.min():.2f},{lp_ch.max():.2f}]")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
