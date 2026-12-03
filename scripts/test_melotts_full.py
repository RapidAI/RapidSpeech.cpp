#!/usr/bin/env python3
"""
Run the full MeloTTS pipeline (TextEncoder → DurationPredictor → FlowDecoder → Vocoder)
with the exact same input as the C++ code to get reference values.
"""
import math, os, sys
import torch
import torch.nn as nn
from torch.nn import functional as F

# ============================================================
# Minimal reimplementation of MeloTTS modules (self-contained)
# Reusing the PyTorch checkpoint state_dict directly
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
    def __init__(self, in_channels, out_channels, filter_channels, kernel_size, p_dropout=0.0):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size)
        self.drop = nn.Dropout(p_dropout)
    def _same_padding(self, x):
        if self.kernel_size == 1: return x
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
    def __init__(self, channels, out_channels, n_heads, window_size=4, heads_share=True, p_dropout=0.0):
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
            self.emb_rel_k = nn.Parameter(torch.randn(n_heads_rel, window_size*2+1, self.k_channels) * rel_stddev)
            self.emb_rel_v = nn.Parameter(torch.randn(n_heads_rel, window_size*2+1, self.k_channels) * rel_stddev)
    def _get_relative_embeddings(self, relative_embeddings, length):
        pad_length = max(length - (self.window_size + 1), 0)
        slice_start = max((self.window_size + 1) - length, 0)
        slice_end = slice_start + 2 * length - 1
        if pad_length > 0:
            padded = F.pad(relative_embeddings, convert_pad_shape([[0,0],[pad_length,pad_length],[0,0]]))
        else:
            padded = relative_embeddings
        return padded[:, slice_start:slice_end]
    def _relative_position_to_absolute_position(self, x):
        batch, heads, length, _ = x.size()
        x = F.pad(x, convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, 1]]))
        x_flat = x.view([batch, heads, length * 2 * length])
        x_flat = F.pad(x_flat, convert_pad_shape([[0, 0], [0, 0], [0, length - 1]]))
        x_final = x_flat.view([batch, heads, length + 1, 2 * length - 1])[:, :, :length, length - 1:]
        return x_final
    def _absolute_position_to_relative_position(self, x):
        batch, heads, length, _ = x.size()
        x = F.pad(x, convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, length - 1]]))
        x_flat = x.view([batch, heads, length**2 + length * (length - 1)])
        x_flat = F.pad(x_flat, convert_pad_shape([[0, 0], [0, 0], [length, 0]]))
        x_final = x_flat.view([batch, heads, length, 2 * length])[:, :, :, 1:]
        return x_final
    def _matmul_with_relative_values(self, x, y):
        return torch.matmul(x, y.unsqueeze(0))
    def _matmul_with_relative_keys(self, x, y):
        return torch.matmul(x, y.unsqueeze(0).transpose(-2, -1))
    def forward(self, x, c, attn_mask=None):
        q = self.conv_q(x); k = self.conv_k(c); v = self.conv_v(c)
        x, _ = self.attention(q, k, v, mask=attn_mask)
        x = self.conv_o(x)
        return x
    def attention(self, query, key, value, mask=None):
        b, d, t_s, t_t = (*key.size(), query.size(2))
        query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        scores = torch.matmul(query / math.sqrt(self.k_channels), key.transpose(-2,-1))
        if self.window_size is not None:
            key_rel = self._get_relative_embeddings(self.emb_rel_k, t_s)
            rel_logits = self._matmul_with_relative_keys(query / math.sqrt(self.k_channels), key_rel)
            scores_local = self._relative_position_to_absolute_position(rel_logits)
            scores = scores + scores_local
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        p_attn = torch.softmax(scores, dim=-1)
        p_attn = self.drop(p_attn)
        out = torch.matmul(p_attn, value)
        if self.window_size is not None:
            relative_weights = self._absolute_position_to_relative_position(p_attn)
            value_relative_embeddings = self._get_relative_embeddings(self.emb_rel_v, t_s)
            out = out + self._matmul_with_relative_values(relative_weights, value_relative_embeddings)
        out = out.transpose(2,3).contiguous().view(b, d, t_t)
        return out, p_attn

class Encoder(nn.Module):
    def __init__(self, hidden_channels, filter_channels, n_heads, n_layers, kernel_size=1, p_dropout=0.0, window_size=4):
        super().__init__()
        self.n_layers = n_layers
        self.drop = nn.Dropout(p_dropout)
        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        for i in range(n_layers):
            self.attn_layers.append(MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout, window_size=window_size))
            self.norm_layers_1.append(LayerNorm(hidden_channels))
            self.ffn_layers.append(FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout=p_dropout))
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
    def __init__(self, n_vocab, out_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, num_languages=4, num_tones=11):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels**-0.5)
        self.tone_emb = nn.Embedding(num_tones, hidden_channels)
        nn.init.normal_(self.tone_emb.weight, 0.0, hidden_channels**-0.5)
        self.language_emb = nn.Embedding(num_languages, hidden_channels)
        nn.init.normal_(self.language_emb.weight, 0.0, hidden_channels**-0.5)
        self.bert_proj = nn.Conv1d(1024, hidden_channels, 1)
        self.ja_bert_proj = nn.Conv1d(768, hidden_channels, 1)
        self.encoder = Encoder(hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, window_size=4)
        self.encoder.spk_emb_linear = nn.Linear(256, hidden_channels)  # unused during inference w/o g
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)
    def forward(self, x, x_lengths, tone, language, bert=None, ja_bert=None):
        bert_emb = 0
        ja_bert_emb = 0
        x = (self.emb(x) + self.tone_emb(tone) + self.language_emb(language)) * math.sqrt(self.hidden_channels)
        x = torch.transpose(x, 1, -1)
        x_mask = torch.unsqueeze(torch.ones(x.size(0), x.size(2), device=x.device), 1).to(x.dtype)
        x = self.encoder(x * x_mask, x_mask)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.hidden_channels, dim=1)
        return x, m, logs, x_mask

class DurationPredictor(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, gin_channels=0):
        super().__init__()
        self.in_channels = in_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_1 = LayerNorm(filter_channels)
        self.conv_2 = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_2 = LayerNorm(filter_channels)
        self.proj = nn.Conv1d(filter_channels, 1, 1)
    def forward(self, x, x_mask):
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.norm_1(x)
        x = self.conv_2(x * x_mask)
        x = torch.relu(x)
        x = self.norm_2(x)
        x = self.proj(x * x_mask)
        x = x * x_mask
        return x

# ============================================================
# Flow Decoder (TransformerCouplingBlock + TransformerCouplingLayer)
# ============================================================

class FlowEncoder(nn.Module):
    """Same as Encoder but with POST-norm and spk_emb_linear"""
    def __init__(self, hidden_channels, filter_channels, n_heads, n_layers, kernel_size=1, p_dropout=0.0, window_size=4):
        super().__init__()
        self.n_layers = n_layers
        self.drop = nn.Dropout(p_dropout)
        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        self.spk_emb_linear = nn.Linear(256, hidden_channels)  # unused without g
        for i in range(n_layers):
            self.attn_layers.append(MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout, window_size=window_size))
            self.norm_layers_1.append(LayerNorm(hidden_channels))
            self.ffn_layers.append(FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout=p_dropout))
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

class TransformerCouplingLayer(nn.Module):
    def __init__(self, channels, hidden_channels, kernel_size, n_layers, n_heads, filter_channels, p_dropout=0.0, mean_only=True):
        super().__init__()
        self.channels = channels
        self.half_channels = channels // 2
        self.mean_only = mean_only
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = FlowEncoder(hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, window_size=4)
        self.post = nn.Conv1d(hidden_channels, self.half_channels * (2 - mean_only), 1)
        self.post.weight.data.zero_()
        self.post.bias.data.zero_()
    def forward(self, x, x_mask, reverse=False):
        x0, x1 = torch.split(x, [self.half_channels] * 2, 1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask)
        stats = self.post(h) * x_mask
        if self.mean_only:
            m = stats
            logs = torch.zeros_like(m)
        else:
            m, logs = torch.split(stats, [self.half_channels] * 2, 1)
        if not reverse:
            x1 = m + x1 * torch.exp(logs) * x_mask
            x = torch.cat([x0, x1], 1)
            return x, torch.sum(logs)
        else:
            x1 = (x1 - m) * torch.exp(-logs) * x_mask
            x = torch.cat([x0, x1], 1)
            return x

class Flip(nn.Module):
    def forward(self, x, *args, reverse=False, **kwargs):
        x = torch.flip(x, [1])
        if not reverse:
            logdet = torch.zeros(x.size(0)).to(x.device)
            return x, logdet
        else:
            return x

class TransformerCouplingBlock(nn.Module):
    def __init__(self, channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, n_flows=4):
        super().__init__()
        self.flows = nn.ModuleList()
        for i in range(n_flows):
            self.flows.append(TransformerCouplingLayer(channels, hidden_channels, kernel_size, n_layers, n_heads, filter_channels, p_dropout, mean_only=True))
            self.flows.append(Flip())
    def forward(self, x, x_mask, reverse=False):
        if not reverse:
            for flow in self.flows:
                x, _ = flow(x, x_mask, reverse=False)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, reverse=True)
        return x


LRELU_SLOPE = 0.1

class ResBlock1(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size, 1, dilation=d[0], padding=(kernel_size-1)//2*d[0])
            for d in [dilation] * 3
        ])
        self.convs2 = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=(kernel_size-1)//2)
            for _ in range(3)
        ])
    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x

class HifiGanGenerator(nn.Module):
    def __init__(self, initial_channel, upsample_rates, upsample_kernel_sizes, upsample_initial_channel, resblock_kernel_sizes, resblock_dilation_sizes):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(nn.ConvTranspose1d(upsample_initial_channel // (2**i), upsample_initial_channel // (2**(i+1)), k, u, padding=(k-u)//2))
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock1(ch, k, d))
        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)
    def forward(self, x):
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                if xs is None: xs = self.resblocks[i*self.num_kernels + j](x)
                else: xs += self.resblocks[i*self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x


# ============================================================
# Main: Compare C++ vs PyTorch
# ============================================================

def main():
    torch.manual_seed(42)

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

    # Config
    import json
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        config = json.load(f)
    symbols = config.get("symbols", [])
    print(f"Symbols: {len(symbols)}")

    n_vocab = len(symbols)
    hidden_channels = 192
    filter_channels = 768
    n_heads = 2
    n_layers = 6
    n_flow_layers_trans = 3
    n_flow_layer = 4
    kernel_size = 3
    p_dropout = 0.1
    num_tones = 11
    num_languages = 4
    upsample_rates = [8, 8, 2, 2, 2]
    upsample_kernel_sizes = [16, 16, 8, 2, 2]
    upsample_initial_channel = 512
    resblock_kernel_sizes = [3, 7, 11]
    resblock_dilation_sizes = [[1, 3, 5], [1, 3, 5], [1, 3, 5]]

    # Build models
    text_enc = TextEncoder(n_vocab, hidden_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, num_languages=num_languages, num_tones=num_tones)
    dur_pred = DurationPredictor(hidden_channels, 256, 3, 0.5)
    flow_dec = TransformerCouplingBlock(hidden_channels, hidden_channels, filter_channels, n_heads, n_flow_layers_trans, 5, p_dropout, n_flows=n_flow_layer)
    vocoder = HifiGanGenerator(hidden_channels, upsample_rates, upsample_kernel_sizes, upsample_initial_channel, resblock_kernel_sizes, resblock_dilation_sizes)

    # Map state_dict to our modules
    def map_state(prefix, module, strict=True):
        own = {}
        for k, v in state_dict.items():
            if k.startswith(prefix):
                own[k[len(prefix):]] = v
        if own:
            module.load_state_dict(own, strict=strict)
        return len(own)

    n1 = map_state("enc_p.", text_enc, strict=False)
    n2 = map_state("dp.", dur_pred, strict=False)
    n3 = map_state("flow.", flow_dec, strict=False)
    # Skip vocoder for now - weight_norm keys don't match plain Conv1d
    # n4 = map_state("dec.", vocoder, strict=False)

    print(f"Mapped: text_enc={n1}, dur_pred={n2}, flow_dec={n3}")

    text_enc.eval(); dur_pred.eval(); flow_dec.eval(); vocoder.eval()

    # Exact C++ input (from debug output)
    phoneme_ids = [0, 62, 0, 40, 0, 37, 0, 16, 0, 77, 0, 52, 0, 55, 0, 47, 0]
    T = len(phoneme_ids)
    tone_list = [0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 4, 0]
    lang_list = [0] * T

    x = torch.LongTensor([phoneme_ids])
    tone = torch.LongTensor([tone_list])
    lang = torch.LongTensor([lang_list])
    x_len = torch.LongTensor([T])

    with torch.no_grad():
        # 1. Text Encoder
        hidden, m_p, logs_p, x_mask = text_enc(x, x_len, tone, lang)

        print(f"\n=== Text Encoder ===")
        print(f"m_p: [{m_p.min():.4f}, {m_p.max():.4f}] mean={m_p.mean():.4f}")
        print(f"logs_p: [{logs_p.min():.4f}, {logs_p.max():.4f}] mean={logs_p.mean():.4f}")

        # 2. Duration Predictor
        logw = dur_pred(hidden, x_mask)
        w = torch.exp(logw) * x_mask
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_mask = torch.unsqueeze(torch.ones(1, y_lengths[0].item(), device=x.device), 1).to(x.dtype)

        # Expand m_p/logs_p by durations (using alignment path)
        attn = torch.zeros(1, 1, int(y_lengths[0].item()), T, device=x.device)
        pos = 0
        for t in range(T):
            d = int(w_ceil[0, 0, t].item())
            for j in range(min(d, int(y_lengths[0].item()) - pos)):
                attn[0, 0, pos + j, t] = 1.0
            pos += d
            if pos >= y_lengths[0].item(): break

        m_p_exp = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p_exp = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        print(f"\n=== Duration Predictor ===")
        durations = [int(w_ceil[0, 0, t].item()) for t in range(T)]
        print(f"Durations: {durations}")
        print(f"Total mel frames: {int(y_lengths[0].item())}")

        # 3. Sample z_p (noise_scale=0.667)
        noise_scale = 0.667
        z_p = m_p_exp + torch.randn_like(m_p_exp) * torch.exp(logs_p_exp) * noise_scale
        print(f"\n=== z_p ===")
        print(f"z_p: [{z_p.min():.4f}, {z_p.max():.4f}] mean={z_p.mean():.4f}")

        # 4. Flow Decoder (reverse)
        z = flow_dec(z_p, y_mask, reverse=True)
        print(f"\n=== Flow Decoder ===")
        print(f"z (mel): [{z.min():.4f}, {z.max():.4f}] mean={z.mean():.4f}")

        # 5. Vocoder (skip - weight_norm not implemented in this script)
        # o = vocoder(z * y_mask)
        print(f"\n=== Reference values (no vocoder) ===")
        print(f"m_p: [{m_p.min():.4f}, {m_p.max():.4f}]")
        print(f"m_p std: {m_p.std():.4f}")
        print(f"z_p: [{z_p.min():.4f}, {z_p.max():.4f}]")
        print(f"z_p std: {z_p.std():.4f}")
        print(f"mel (z): [{z.min():.4f}, {z.max():.4f}]")
        print(f"mel std: {z.std():.4f}")
        print(f"Done")


if __name__ == "__main__":
    main()
