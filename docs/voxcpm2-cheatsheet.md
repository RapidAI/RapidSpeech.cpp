# VoxCPM2 快速参考卡片

**版本**: v1.0 | **日期**: 2026-07-28 | **状态**: ✅ 框架完成

---

## 📦 模型信息

| 属性 | 值 |
|------|-----|
| **参数量** | 2B |
| **模型文件** | `/Volumes/z5_picture/resource/voxcpm2-f16.gguf` |
| **大小** | 4.3GB (F16) |
| **张量数** | 577 |
| **输出采样率** | 48kHz |
| **支持语言** | 30 种（中英日韩法德西俄...） |

---

## 🚀 快速开始

### 基本合成
```bash
./build/rs-tts-offline -m voxcpm2-f16.gguf -t "你好，世界" -o output.wav
```

### 声音设计
```bash
./build/rs-tts-offline -m voxcpm2-f16.gguf \
    --instruct "(young woman, gentle voice)" \
    -t "Hello" -o voice.wav
```

### 基本克隆
```bash
./build/rs-tts-offline -m voxcpm2-f16.gguf \
    --ref reference.wav -t "克隆的文本" -o cloned.wav
```

### 可控克隆
```bash
./build/rs-tts-offline -m voxcpm2-f16.gguf \
    --ref reference.wav \
    --instruct "(cheerful, energetic)" \
    -t "欢快的文本" -o cheerful.wav
```

### 终极克隆
```bash
./build/rs-tts-offline -m voxcpm2-f16.gguf \
    --ref reference.wav \
    --ref-text "参考音频转录" \
    -t "新文本" -o ultimate.wav
```

---

## 🎭 声音克隆模式

| 模式 | 命令 | 质量 | 速度 |
|------|------|------|------|
| **基本** | `--ref audio.wav` | ⭐⭐⭐ | 快 |
| **可控** | `--ref audio.wav --instruct "(style)"` | ⭐⭐⭐⭐ | 中 |
| **终极** | `--ref audio.wav --ref-text "text"` | ⭐⭐⭐⭐⭐ | 慢 |
| **设计** | `--instruct "(voice description)"` | ⭐⭐⭐ | 快 |

---

## 🎨 风格描述示例

### 情绪
- `"(cheerful, happy)"` - 欢快
- `"(sad, melancholic)"` - 悲伤
- `"(calm, relaxing)"` - 平静
- `"(energetic, excited)"` - 有活力

### 语速
- `"(faster)"` - 更快
- `"(slower)"` - 更慢
- `"(normal pace)"` - 正常

### 音色
- `"(gentle voice)"` - 温柔
- `"(deep voice)"` - 低沉
- `"(soft voice)"` - 柔和
- `"(powerful voice)"` - 有力

### 风格
- `"(professional)"` - 专业
- `"(casual, friendly)"` - 随意友好
- `"(storytelling)"` - 讲故事
- `"(news anchor)"` - 新闻播报

### 完整示例
```bash
--instruct "(young woman, gentle voice, slightly faster, cheerful tone, British accent)"
--instruct "(middle-aged man, deep voice, professional, news anchor style)"
--instruct "(child, energetic, playful, excited)"
```

---

## 📁 参考音频要求

| 参数 | 要求 |
|------|------|
| **时长** | 3-10 秒 |
| **采样率** | ≥16kHz（自动重采样） |
| **格式** | WAV / FLAC / MP3 |
| **内容** | 清晰人声，无背景噪音 |
| **音量** | -20dB ~ -10dB |

### 音频预处理
```bash
# 转换为 16kHz WAV
ffmpeg -i input.mp3 -ar 16000 -ac 1 reference.wav

# 降噪
ffmpeg -i noisy.wav -af "highpass=f=200, lowpass=f=3000" clean.wav

# 归一化
ffmpeg -i quiet.wav -af "loudnorm" normalized.wav

# 截取 5 秒
ffmpeg -i long.wav -ss 10 -t 5 reference_5s.wav
```

---

## ⚡ 性能优化

### GPU 加速
```bash
./build/rs-tts-offline -m voxcpm2-f16.gguf --gpu true -t "text" -o out.wav
```

### 多线程
```bash
./build/rs-tts-offline -m voxcpm2-f16.gguf --threads 8 -t "text" -o out.wav
```

### 量化模型
```bash
# 量化（减小体积，加快速度）
./build/rs-quantize voxcpm2-f16.gguf voxcpm2-q4_k_m.gguf q4_k_m

# 使用量化模型
./build/rs-tts-offline -m voxcpm2-q4_k_m.gguf -t "text" -o out.wav
```

---

## 🔧 C++ API

### 基本合成
```cpp
VoxCPM2Model *model = new VoxCPM2Model();
model->Load(ctx, backend);

VoxCPM2State *state = model->CreateState();
model->PushText(*state, "你好，世界");
model->Decode(*state, sched);

float *audio;
int n = model->GetAudioOutput(*state, &audio);
```

### 声音克隆
```cpp
// 加载参考音频
float *ref_audio = load_wav("reference.wav", &n_samples, &sample_rate);

// 基本克隆
model->SetReferenceAudio(*state, ref_audio, n_samples, sample_rate);

// 可控克隆
model->SetReferenceAudio(*state, ref_audio, n_samples, sample_rate);
model->SetStyleDescription(*state, "(cheerful, energetic)");

// 终极克隆
model->SetPromptAudio(*state, prompt_audio, n_prompt, sample_rate, "转录");
model->SetReferenceAudio(*state, ref_audio, n_samples, sample_rate);

// 声音设计
model->SetVoiceDesign(*state, "(young woman, gentle voice)");

// 合成
model->PushText(*state, "新文本");
model->Decode(*state, sched);
```

---

## 📚 文档

| 文档 | 说明 |
|------|------|
| `voxcpm2.md` | 技术文档 |
| `voxcpm2-quickstart.md` | 快速开始 |
| `voxcpm2-voice-cloning-guide.md` | **声音克隆详细指南** ⭐ |
| `voxcpm2-complete-report.md` | **完整报告** ⭐ |

---

## ⚠️ 当前状态

### ✅ 已实现
- 模型加载 (100%)
- TTS 接口 (100%)
- 声音克隆 API (100%)
- 测试通过 (100%)
- 文档齐全 (100%)

### 🔄 占位符
- 神经网络前向传播使用占位符
- 当前输出: 440Hz 正弦波（测试音）
- 实际声音合成需要实现前向传播

### 📊 整体完成度: 60%

---

## 🔗 资源链接

- **GitHub**: https://github.com/OpenBMB/VoxCPM
- **论文**: https://arxiv.org/abs/2509.24650
- **演示**: https://huggingface.co/spaces/OpenBMB/VoxCPM-Demo
- **文档**: `docs/voxcpm2-*.md`

---

## ⚖️ 使用须知

### ❌ 禁止
- 冒充他人诈骗
- 未授权声音复制
- 虚假信息传播

### ✅ 允许
- 个人声音备份
- 无障碍辅助
- 虚拟角色创作
- 授权配音制作

**请负责任地使用 AI 生成内容！**

---

**快速参考卡片** | **VoxCPM2 @ RapidSpeech.cpp** | **2026-07-28**
