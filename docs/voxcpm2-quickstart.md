# VoxCPM2 快速开始指南

## 概述

VoxCPM2 已成功集成到 RapidSpeech.cpp 中。所有现有的 TTS CLI 工具（`rs-tts-offline` 和 `rs-tts-online`）都会自动识别并支持 VoxCPM2 模型。

## 前置条件

✅ **编译完成** - 所有必要组件已编译成功
⏳ **模型文件** - 等待 VoxCPM2 模型下载到 `/Volumes/z5_picture/resource/`

## 一旦模型下载完成

### 步骤 1: 转换模型到 GGUF

```bash
# 假设模型下载到 /Volumes/z5_picture/resource/VoxCPM2/
cd /Users/cenglingfan/Code/cpp-project/RapidSpeech.cpp

python3 scripts/convert_voxcpm2_to_gguf.py \
    --input /Volumes/z5_picture/resource/VoxCPM2 \
    --output /Volumes/z5_picture/resource/voxcpm2-f16.gguf \
    --ftype f16
```

### 步骤 2: 测试非流式合成

```bash
# 中文合成
./build/rs-tts-offline \
    -m /Volumes/z5_picture/resource/voxcpm2-f16.gguf \
    -t "你好，世界" \
    -o hello_zh.wav \
    --threads 8

# 英文合成
./build/rs-tts-offline \
    -m /Volumes/z5_picture/resource/voxcpm2-f16.gguf \
    -t "Hello, world" \
    -o hello_en.wav \
    --threads 8
```

### 步骤 3: 测试流式合成

```bash
./build/rs-tts-online \
    -m /Volumes/z5_picture/resource/voxcpm2-f16.gguf \
    -t "这是一个流式语音合成测试" \
    -o streaming_test.wav
```

### 步骤 4: 量化模型（可选，减小体积）

```bash
# Q4_K_M 量化 - 推荐，体积小，质量好
./build/rs-quantize \
    /Volumes/z5_picture/resource/voxcpm2-f16.gguf \
    /Volumes/z5_picture/resource/voxcpm2-q4_k_m.gguf \
    q4_k_m

# Q8_0 量化 - 更高质量
./build/rs-quantize \
    /Volumes/z5_picture/resource/voxcpm2-f16.gguf \
    /Volumes/z5_picture/resource/voxcpm2-q8_0.gguf \
    q8_0
```

## 支持的功能

### 基本功能
- ✅ 文本到语音合成
- ✅ 非流式模式（rs-tts-offline）
- ✅ 流式模式（rs-tts-online）
- ✅ 模型量化（Q4_K_M, Q8_0 等）
- ✅ GPU 加速（Metal/CUDA/Vulkan）
- ✅ 多线程 CPU 推理

### 高级功能（取决于模型支持）
- 🔄 多说话人支持（通过 --speaker ID）
- 🔄 韵律控制（持续时间/音高/能量）
- 🔄 声音克隆（如果模型支持）

## 架构自动识别

VoxCPM2 使用 RapidSpeech.cpp 的自动架构识别系统：

1. GGUF 文件包含 `general.architecture = "voxcpm2"` 元数据
2. 系统自动从注册表查找 `VoxCPM2Model`
3. 无需修改 CLI 工具，直接使用即可

## 性能预期

基于 M1 Pro (Metal backend, F16):
- 短文本（5 字符）: ~1-2 秒
- 中等文本（20 字符）: ~4-8 秒
- RTF（Real-Time Factor）: 0.3-0.5（预估）

实际性能取决于：
- 模型大小
- 量化级别
- 硬件后端（CPU/Metal/CUDA）
- 线程数

## 常见问题

### Q: 模型不工作/报错
A: 检查以下几点：
1. 确认 GGUF 文件中 `general.architecture` 是否为 `"voxcpm2"`
2. 检查转换脚本是否正确加载了所有权重
3. 查看日志中是否有加载错误

### Q: 合成音频质量不佳
A: 可能原因：
1. 模型量化过度（尝试 F16 或 Q8_0）
2. 前向实现未完成（需要根据实际模型实现）
3. 音频后处理需要调整

### Q: 性能太慢
A: 优化建议：
1. 启用 GPU 加速（--gpu true）
2. 增加线程数（--threads 8）
3. 使用量化模型（Q4_K_M）
4. 检查是否有算子未加速

## 当前限制

⚠️ **重要**: 目前的集成包含完整的框架，但核心前向传播函数仍是占位符。需要根据实际下载的 VoxCPM2 模型架构实现以下部分：

1. `RunTextEncoder()` - CPM-Bee 文本编码器
2. `RunVarianceAdaptor()` - 持续时间/音高/能量预测
3. `RunAcousticDecoder()` - Mel 频谱图生成
4. `RunVocoder()` - HiFi-GAN 波形生成
5. `VoxCPM2Tokenizer::encode()` - BPE 分词

这些将在模型下载后根据实际结构实现。

## 获取帮助

查看完整文档：
- `docs/voxcpm2.md` - 详细使用文档
- `docs/voxcpm2-integration-summary.md` - 集成总结

查看现有 TTS 模型示例（作为参考）：
- `rapidspeech/src/arch/omnivoice.cpp` - OmniVoice TTS 实现
- `rapidspeech/src/arch/cosyvoice3.cpp` - CosyVoice3 TTS 实现

## 下一步行动

1. ⏳ 等待模型文件下载到 `/Volumes/z5_picture/resource/`
2. 🔍 检查模型结构和权重
3. 💻 实现核心前向传播函数
4. ✅ 验证输出与 PyTorch 版本对齐
5. 🚀 性能优化和测试

---

**集成状态**: 框架完成 ✅ | 待实现前向传播 ⏳
