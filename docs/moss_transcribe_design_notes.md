# MOSS-Transcribe-Diarize 集成设计笔记 (2026-07-19)

## 模型来源
- HF: OpenMOSS-Team/MOSS-Transcribe-Diarize (hf-mirror 下载)
- 本地: /Volumes/z5_picture/resource/MOSS-Transcribe-Diarize/ (safetensors 1.82 GB, bf16)
- 单文件 model-00000-of-00001.safetensors

## 结构 (config.json + modeling)
- **audio encoder**: HF WhisperEncoder, Whisper-Medium 配置:
  n_mels=80, d_model=1024, 24 层, 16 头, ffn=4096, GELU(默认 erf? HF "gelu" activation → gelu 精确版), pre-LN,
  conv1 (80→1024, k3 s1 p1) → GELU → conv2 (1024→1024, k3 s2 p1) → GELU → +embed_positions(1500 learned) → 24×block → final layer_norm
  max_source_positions=1500 (30s), scale_embedding=false
- **时间合并**: encoder 输出 (T,1024) 截断到 4 的倍数 → reshape (T/4, 4096)
- **vq_adaptor**: Linear(4096→1024,bias) → SiLU → Linear(1024→1024,bias) → LayerNorm(1024, eps=1e-6, bias)
  张量名 model.vq_adaptor.layers.{0,2,3}.{weight,bias}
- **LLM**: Qwen3-0.6B: vocab 151936, hidden 1024, 28 层, 16Q/8KV 头, head_dim 128, ffn 3072,
  q_norm/k_norm, rope_theta 1e6, rms_eps 1e-6, **tie_word_embeddings=true** (lm_head = embed_tokens)
- 权重名前缀: model.language_model.*, model.whisper_encoder.*, model.vq_adaptor.*
  注意 whisper self_attn: k_proj **无 bias**, q/v/out 有 bias (Whisper 惯例)

## 前端 (WhisperFeatureExtractor)
- 16 kHz, n_fft=400, hop=160, 80 mel, chunk 30s (480000 样本, 3000 帧), dither=0
- 标准 Whisper log-mel: hann, |stft|^2, mel(slaney? HF whisper 用 librosa slaney norm), log10, clamp(max-8), (x+4)/4
- 每 30s 一个 chunk,不足 30s 补零到 30s;encoder 输出后按 token_len*4 截断有效帧再拼接
- 每 chunk 音频 token 数 = (num_samples-1)//(160*2*4)+1  (12.5 tok/s)

## Prompt 构造
ChatML (Qwen 模板):
```
<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
<|im_start|>user\n<|audio_start|>{AUDIO_SPAN}<|audio_end|>\n{PROMPT_TEXT}<|im_end|>\n
<|im_start|>assistant\n
```
- 默认 PROMPT_TEXT (中文): "请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。"
- AUDIO_SPAN = N 个 <|audio_pad|>(151671),但每 5 秒插入 **时间锚点数字 token**:
  tokens_per_marker = int(12.5*5)=62; duration=N/12.5;
  for sec in range(5, int(duration)+1, 5): pos=(sec//5)*62; 在 pos 处插入 str(sec) 的数字 token(每位数字单 token),其前补齐 audio_pad;结尾补 remainder 个 audio_pad
  (时间锚点是文本 token,不被 audio embedding 替换;audio embedding 只 scatter 到 ==151671 的位置,数量必须等于全部 audio token 数)
- 特殊 token: audio_start 151669, audio_end 151670, audio_pad 151671; im_start 151644, im_end 151645(=eos), pad/endoftext 151643
- generation: greedy (do_sample=False), max_new_tokens 5120, eos 151645

## 输出格式
`[start][Sxx]text[end]` 连续拼接,时间秒。解析:扫描 [数字] → [Sxx] → 文本 → [数字];段尾 end 由下一段 start 或流结束确认。

## 计划 GGUF 约定 (仿 convert_qwen3_asr_to_gguf.py)
- general.architecture = "MossTranscribe" (待定,与 C++ 端一致)
- 布局: ravel().reshape(*reversed(shape)) — ne0-fastest
- f16 权重矩阵 / f32 norm+bias
- tokenizer: Qwen BPE vocab+merges 嵌入 GGUF (同 qwen3_asr)

## 验证音频
- 本机现有 wav 可先用 65个字_16k.wav 单说话人冒烟;多说话人找 AISHELL-4 样本或自行拼接
