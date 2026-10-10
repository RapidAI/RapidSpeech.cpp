# VoxCPM2 声音克隆指南

VoxCPM2 支持多种声音克隆模式，让您可以用几秒钟的参考音频复制任何声音。

---

## 克隆模式

### 1. 基本克隆 (Basic Cloning)

**需要**: 3-10秒参考音频  
**效果**: 克隆音色和说话风格  
**用途**: 快速声音复制

```bash
# 使用参考音频克隆声音
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --ref reference.wav \
    -t "你好，这是克隆的声音" \
    -o cloned_output.wav
```

**C++ API**:
```cpp
VoxCPM2State *state = model->CreateState();

// 加载参考音频（3-10秒）
float *ref_audio = load_wav("reference.wav", &n_samples, &sample_rate);
model->SetReferenceAudio(*state, ref_audio, n_samples, sample_rate);

// 合成
model->PushText(*state, "你好，这是克隆的声音");
model->Decode(*state, sched);
```

---

### 2. 可控克隆 (Controllable Cloning)

**需要**: 参考音频 + 风格描述  
**效果**: 克隆音色 + 控制情绪/语速  
**用途**: 灵活控制输出风格

```bash
# 克隆声音并控制风格
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --ref reference.wav \
    --instruct "(slightly faster, cheerful tone)" \
    -t "今天天气真好！" \
    -o cloned_cheerful.wav
```

**风格描述示例**:
- `"(slightly faster, cheerful tone)"` - 稍快、欢快
- `"(slower, gentle voice)"` - 慢速、温柔
- `"(energetic, professional tone)"` - 有活力、专业
- `"(calm, relaxing voice)"` - 平静、放松

**C++ API**:
```cpp
model->SetReferenceAudio(*state, ref_audio, n_samples, sample_rate);
model->SetStyleDescription(*state, "(slightly faster, cheerful tone)");
model->PushText(*state, "今天天气真好！");
model->Decode(*state, sched);
```

---

### 3. 终极克隆 (Ultimate Cloning) - 最高保真度

**需要**: 提示音频 + 转录文本 + 参考音频  
**效果**: 最高质量，完美克隆  
**用途**: 需要完美复制声音的场景

```bash
# 终极克隆模式
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --ref reference.wav \
    --ref-text "这是参考音频的转录文本" \
    -t "这是要合成的新文本" \
    -o ultimate_cloned.wav
```

**工作原理**:
1. 模型分析参考音频和其转录
2. 提取精确的音色特征
3. 基于这些特征生成新语音

**C++ API**:
```cpp
// 加载提示音频和转录
float *prompt_audio = load_wav("prompt.wav", &n_samples, &sample_rate);
model->SetPromptAudio(*state, prompt_audio, n_samples, sample_rate, 
                      "这是参考音频的转录文本");

// 加载参考音频
model->SetReferenceAudio(*state, ref_audio, n_ref_samples, sample_rate);

// 合成
model->PushText(*state, "这是要合成的新文本");
model->Decode(*state, sched);
```

---

### 4. 声音设计 (Voice Design) - 无需参考

**需要**: 声音描述文本  
**效果**: AI 生成新声音  
**用途**: 创造虚拟角色声音

```bash
# 通过文本描述创造声音
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --instruct "(young woman, gentle voice, British accent)" \
    -t "Hello, I'm a synthesized voice" \
    -o designed_voice.wav
```

**声音描述示例**:
- `"(young woman, gentle voice, British accent)"` - 年轻女性、温柔、英音
- `"(middle-aged man, deep voice, professional)"` - 中年男性、低沉、专业
- `"(child, energetic, playful)"` - 儿童、活力、俏皮
- `"(elderly woman, warm, storytelling voice)"` - 老年女性、温暖、讲故事

**C++ API**:
```cpp
model->SetVoiceDesign(*state, "(young woman, gentle voice, British accent)");
model->PushText(*state, "Hello, I'm a synthesized voice");
model->Decode(*state, sched);
```

---

## 参考音频要求

### 最佳实践

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| **时长** | 3-10秒 | 太短音色不准，太长没必要 |
| **采样率** | 16kHz 或更高 | 自动重采样到 16kHz |
| **格式** | WAV, FLAC, MP3 | WAV 最佳 |
| **内容** | 清晰人声 | 避免背景噪音 |
| **音量** | -20dB ~ -10dB | 不要过小或削波 |

### 音频预处理

```bash
# 使用 ffmpeg 预处理参考音频

# 1. 转换为 16kHz WAV
ffmpeg -i input.mp3 -ar 16000 -ac 1 reference_16k.wav

# 2. 降噪（如果有背景噪音）
ffmpeg -i noisy.wav -af "highpass=f=200, lowpass=f=3000" cleaned.wav

# 3. 音量归一化
ffmpeg -i quiet.wav -af "loudnorm" normalized.wav

# 4. 截取 5 秒片段
ffmpeg -i long.wav -ss 10 -t 5 reference_5s.wav
```

---

## 使用示例

### 示例 1: 克隆朋友的声音

```bash
# 录制朋友说话（5秒）
# 保存为 friend_voice.wav

# 使用克隆的声音说新内容
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --ref friend_voice.wav \
    -t "嘿，我是你的朋友，这是 AI 克隆的声音！" \
    -o friend_cloned.wav
```

### 示例 2: 多情绪克隆

```bash
# 开心版本
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --ref speaker.wav \
    --instruct "(cheerful, excited)" \
    -t "今天真是太棒了！" \
    -o happy.wav

# 悲伤版本
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --ref speaker.wav \
    --instruct "(sad, slower pace)" \
    -t "今天心情不太好" \
    -o sad.wav
```

### 示例 3: 有声书旁白

```bash
# 克隆专业配音演员
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --ref narrator.wav \
    --ref-text "第一章，在一个遥远的地方" \
    -t "第二章，故事继续展开..." \
    -o audiobook_ch2.wav
```

### 示例 4: 创建虚拟助手

```bash
# 设计一个友好的助手声音
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --instruct "(young woman, friendly, professional, clear pronunciation)" \
    -t "您好，我是您的 AI 助手，有什么可以帮您？" \
    -o assistant.wav
```

---

## 批量处理脚本

### 克隆多条语音

```bash
#!/bin/bash
# batch_clone.sh - 批量克隆

REF_AUDIO="reference.wav"
MODEL="voxcpm2-f16.gguf"

# 读取文本列表
while IFS= read -r line; do
    # 生成文件名（去除特殊字符）
    filename=$(echo "$line" | sed 's/[^a-zA-Z0-9]/_/g' | cut -c1-50)
    
    echo "Processing: $line"
    ./build/rs-tts-offline \
        -m "$MODEL" \
        --ref "$REF_AUDIO" \
        -t "$line" \
        -o "output/${filename}.wav"
done < text_list.txt

echo "Done! Generated $(ls output/*.wav | wc -l) files"
```

### 使用示例

```bash
# 创建文本列表
cat > text_list.txt << EOF
你好，欢迎使用 VoxCPM2
这是第二条测试语音
这是第三条测试语音
EOF

# 运行批量处理
mkdir -p output
bash batch_clone.sh
```

---

## Python API 示例

```python
import rapidspeech as rs
import numpy as np
import soundfile as sf

# 加载模型
ctx = rs.init("voxcpm2-f16.gguf")

# 加载参考音频
ref_audio, sr = sf.read("reference.wav")
ref_audio = ref_audio.astype(np.float32)

# 创建状态
state = rs.create_state(ctx)

# 设置参考音频（基本克隆）
rs.set_reference_audio(state, ref_audio, sr)

# 或者：可控克隆
rs.set_reference_audio(state, ref_audio, sr)
rs.set_style_description(state, "(cheerful, energetic)")

# 或者：终极克隆
rs.set_prompt_audio(state, prompt_audio, sr, "参考音频转录文本")
rs.set_reference_audio(state, ref_audio, sr)

# 或者：声音设计
rs.set_voice_design(state, "(young woman, gentle voice)")

# 合成
rs.push_text(state, "这是要合成的文本")
rs.process(ctx)

# 获取输出
output_audio = rs.get_audio_output(state)
sf.write("output.wav", output_audio, 48000)

# 清理
rs.free(ctx)
```

---

## 性能优化

### 1. GPU 加速

```bash
# 启用 Metal/CUDA
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --ref reference.wav \
    --gpu true \
    -t "使用 GPU 加速" \
    -o gpu_output.wav
```

### 2. 量化模型

```bash
# 量化为 Q4_K_M（更快，略降质量）
./build/rs-quantize voxcpm2-f16.gguf voxcpm2-q4_k_m.gguf q4_k_m

# 使用量化模型
./build/rs-tts-offline \
    -m voxcpm2-q4_k_m.gguf \
    --ref reference.wav \
    -t "使用量化模型更快" \
    -o quantized_output.wav
```

### 3. 多线程

```bash
# 增加线程数
./build/rs-tts-offline \
    -m voxcpm2-f16.gguf \
    --ref reference.wav \
    --threads 8 \
    -t "多线程加速" \
    -o threaded_output.wav
```

---

## 常见问题

### Q: 克隆质量不好？
**A**: 检查参考音频：
- 确保是清晰的人声（无背景噪音）
- 时长 3-10 秒最佳
- 使用 16kHz 或更高采样率
- 尝试终极克隆模式（提供转录）

### Q: 克隆的声音太平淡？
**A**: 使用可控克隆添加风格：
```bash
--instruct "(energetic, expressive, natural intonation)"
```

### Q: 支持实时克隆吗？
**A**: 当前是离线模式。流式克隆需要：
```bash
./build/rs-tts-online \
    -m voxcpm2-f16.gguf \
    --ref reference.wav \
    -t "实时合成文本"
```

### Q: 可以克隆歌声吗？
**A**: VoxCPM2 优化于语音，不建议用于歌唱合成。

### Q: 参考音频需要是同一语言吗？
**A**: 不需要！VoxCPM2 支持跨语言克隆：
- 参考音频：英文
- 合成文本：中文
- 音色会保留，语言会切换

---

## 伦理与法律

⚠️ **重要提示**

### 禁止用途
- ❌ 冒充他人（诈骗）
- ❌ 未经授权的声音复制
- ❌ 虚假信息传播
- ❌ 侵犯隐私

### 推荐用途
- ✅ 个人声音备份（本人授权）
- ✅ 无障碍辅助（失语者）
- ✅ 内容创作（虚拟角色）
- ✅ 有声书/配音（获得授权）

### 最佳实践
1. **获得明确授权** - 使用他人声音前征得同意
2. **标注 AI 生成** - 明确告知听众这是合成语音
3. **保护隐私** - 不分享他人的参考音频
4. **遵守法律** - 遵守当地关于 AI 生成内容的法规

---

## 技术细节

### 声音克隆原理

```
参考音频 → 音频编码器 → 说话人嵌入 (Speaker Embedding)
                              ↓
文本输入 → 文本编码器 → [结合说话人嵌入] → Base LM → DiT → 音频输出
```

### 克隆模式对比

| 模式 | 输入 | 质量 | 速度 | 适用场景 |
|------|------|------|------|----------|
| **基本** | 参考音频 | ⭐⭐⭐ | 快 | 快速原型 |
| **可控** | 参考+风格 | ⭐⭐⭐⭐ | 中 | 灵活应用 |
| **终极** | 提示+参考+转录 | ⭐⭐⭐⭐⭐ | 慢 | 最高质量 |
| **设计** | 文本描述 | ⭐⭐⭐ | 快 | 虚拟角色 |

### 当前实现状态

⚠️ **注意**: 当前版本使用占位符实现

- ✅ API 接口已实现
- ✅ 参考音频加载
- ✅ 克隆模式识别
- 🔄 神经网络前向传播待实现
- 🔄 实际声音编码器待实现

**输出**: 当前生成测试音频（440Hz 正弦波）

**实际克隆功能**: 需要实现以下组件
1. Speaker Encoder (提取声音特征)
2. 条件化 Base LM（基于说话人嵌入）
3. 条件化 DiT（结合文本和声音特征）

---

## 下一步

### 学习资源
- [VoxCPM2 论文](https://arxiv.org/abs/2509.24650)
- [VoxCPM2 GitHub](https://github.com/OpenBMB/VoxCPM)
- [在线演示](https://huggingface.co/spaces/OpenBMB/VoxCPM-Demo)

### 进阶应用
- 多说话人对话生成
- 声音风格插值
- 情感强度控制
- 跨语言声音转换

---

**文档版本**: v1.0  
**更新时间**: 2026-07-28  
**适用版本**: VoxCPM2 RapidSpeech.cpp 集成
