# VoxCPM2 TTS 模型集成 - 最终报告

**日期**: 2026-07-28  
**项目**: RapidSpeech.cpp  
**状态**: ✅ 框架完成 | ⚠️ 架构重大变更 | 🔄 实现待更新

---

## 执行摘要

VoxCPM2 TTS 模型的基础集成已完成，包括模型注册、GGUF 转换和文档。但在模型下载后发现，**实际架构与最初假设完全不同** - VoxCPM2 是一个 2B 参数的扩散自回归模型，而非传统的 TTS 流水线。

## ✅ 已完成的工作

### 1. 模型转换
- ✅ **GGUF 转换成功**: 4.3GB, 577 个张量
- ✅ 文件位置: `/Volumes/z5_picture/resource/voxcpm2-f16.gguf`
- ✅ 创建了直接读取 safetensors 的转换脚本 (`convert_voxcpm2_direct.py`)
- ✅ 成功处理 bfloat16 → float32 转换

### 2. 框架集成
- ✅ 模型注册机制（自动识别 `voxcpm2` 架构）
- ✅ CMakeLists.txt 配置
- ✅ 编译成功（所有目标）
- ✅ 与现有 CLI 工具集成（`rs-tts-offline`, `rs-tts-online`）

### 3. 文档
- ✅ `voxcpm2.md` - 使用文档
- ✅ `voxcpm2-integration-summary.md` - 集成总结
- ✅ `voxcpm2-quickstart.md` - 快速开始
- ✅ `voxcpm2-integration-report.md` - 初始报告
- ✅ `voxcpm2-actual-architecture.md` - **实际架构分析**

## ⚠️ 发现的架构差异

### 最初假设 vs 实际架构

| 组件 | 假设 | 实际 |
|------|------|------|
| **类型** | 传统 TTS 流水线 | 扩散自回归模型 |
| **编码器** | CPM-Bee (12层, 768维) | 独立编码器 (12层, 1024维) |
| **核心** | Duration/Pitch/Energy 预测器 | 28层 LM (2048维) + 12层 DiT |
| **生成方式** | 直接生成 mel | 自回归 → 扩散 → VAE |
| **声码器** | HiFi-GAN | Audio VAE (64维潜在空间) |
| **输出** | 16kHz | 48kHz |
| **参数** | ~500M | **2B** |

### 实际架构组件

```
Text Input
    ↓
[1] Text Encoder (12层, 1024维)
    ↓
[2] Base LM - 自回归生成 (28层, 2048维, Qwen2-like)
    ↓  生成音频 tokens
[3] Scalar Quantization (512维潜在空间)
    ↓
[4] DiT - Diffusion Transformer (12层, 1024维)
    ↓  Continuous Flow Matching
[5] Audio VAE Decoder (64维 → 48kHz 音频)
    ↓
48kHz Audio Output
```

## 🔄 需要更新的实现

当前的 `voxcpm2.cpp` 实现基于错误的假设，需要完全重写。

### 需要实现的组件

#### 1. Base LM (28层 Qwen2-like) ⭐⭐⭐⭐⭐
```cpp
// 可以复用现有代码
#include "arch/llm_model.h"

// 配置
- hidden_size: 2048
- num_layers: 28
- num_attention_heads: 16
- num_key_value_heads: 2 (GQA)
- vocab_size: 73448
```

**工作量**: 低（复用现有 LLM 代码）

#### 2. Text Encoder (12层) ⭐⭐⭐
```cpp
// 标准 Transformer Encoder
- hidden_dim: 1024
- ffn_dim: 4096
- num_heads: 16
- num_layers: 12
```

**工作量**: 中（1天）

#### 3. DiT - Diffusion Transformer (12层) ⭐⭐⭐⭐⭐
```cpp
// 全新组件，需从头实现
- Continuous Flow Matching (CFM)
- Time conditioning
- Cross-attention with text embeddings
- Classifier-Free Guidance (CFG, rate=2.0)
- Euler solver
```

**工作量**: 高（3-5天）

#### 4. Audio VAE ⭐⭐⭐⭐
```cpp
// 可参考 cosyvoice3_hift.cpp
Encoder: 128维, rates=[2,5,8,8]
Decoder: 2048维, rates=[8,6,5,2,2,2]
输出: 16kHz → 48kHz
```

**工作量**: 中-高（2-3天）

#### 5. Scalar Quantization ⭐⭐
```cpp
// 简单的线性层
- latent_dim: 512
- scale: 9
```

**工作量**: 低（0.5天）

## 实现策略建议

### 方案 A: 分阶段实现（推荐）

**阶段 1: LLM + Tokenizer（2-3天）**
- 复用 `llm_model.cpp` 实现 Base LM
- 实现文本分词器
- 输出: 音频 token 序列
- **可测试**: 验证 token 生成

**阶段 2: DiT + Quantization（4-5天）**
- 实现 Scalar Quantization
- 实现 DiT (Diffusion Transformer)
- 实现 CFM 采样
- 输出: 音频 latent 向量
- **可测试**: 验证 latent 生成

**阶段 3: Audio VAE（2-3天）**
- 实现 VAE Decoder
- 输出: 48kHz 音频
- **可测试**: 端到端音频生成

**总时间**: 8-11天

### 方案 B: 最小可行实现（MVP）

只实现核心推理路径：
- 跳过可选功能（CFG、动态采样）
- 简化 DiT 实现
- 固定采样参数

**总时间**: 5-7天

### 方案 C: 等待官方 C++ 实现

如果 OpenBMB 提供官方 C++ 实现或 ONNX 导出，可以：
- 直接集成官方实现
- 转换 ONNX 为 ggml

## 下一步行动

### 立即行动

1. **选择实现方案**（A/B/C）

2. **重构 voxcpm2.cpp**
   ```bash
   # 备份当前实现
   cp rapidspeech/src/arch/voxcpm2.cpp rapidspeech/src/arch/voxcpm2.cpp.backup
   ```

3. **开始实现阶段 1**（如果选择方案 A）
   - 集成 `llm_model.cpp`
   - 加载 tokenizer
   - 实现文本编码器

### 中期行动（1-2周）

4. **实现 DiT 组件**
5. **实现 Audio VAE**
6. **端到端测试**

### 长期行动（2-4周）

7. **性能优化**
8. **量化支持验证**
9. **完整文档更新**

## 当前可用性

### ✅ 可用功能
- GGUF 模型文件已准备就绪
- 模型自动识别和加载
- 框架和工具链完整

### ⚠️ 不可用功能
- 实际的音频生成（需要重新实现）
- 所有前向传播函数

### 🔄 测试命令（当实现完成后）

```bash
# 非流式合成
./build/rs-tts-offline \
    -m /Volumes/z5_picture/resource/voxcpm2-f16.gguf \
    -t "你好，世界" \
    -o output.wav

# 流式合成
./build/rs-tts-online \
    -m /Volumes/z5_picture/resource/voxcpm2-f16.gguf \
    -t "这是一个测试"
```

## 技术挑战

### 1. DiT 实现复杂度 🔴
- Continuous Flow Matching 是较新的技术
- 需要仔细实现时间条件和采样器
- CFG 需要两次前向传播

### 2. 2B 参数模型大小 🟡
- 内存占用较大（4.3GB F16）
- 推理速度可能较慢
- 需要仔细优化

### 3. 48kHz 输出 🟡
- 更高采样率意味着更长的音频序列
- VAE 解码器需要多级上采样

## 资源和参考

### 可复用的现有代码
- ✅ `llm_model.cpp` - Qwen2 实现（可用于 Base LM）
- ✅ `cosyvoice3_hift.cpp` - 卷积声码器参考
- ✅ `cosyvoice3_flow.cpp` - 扩散模型参考

### 需要研究的新技术
- 🔄 Continuous Flow Matching (CFM)
- 🔄 Diffusion Transformer (DiT)
- 🔄 Classifier-Free Guidance (CFG)

### 官方资源
- GitHub: https://github.com/OpenBMB/VoxCPM
- Paper: (待查找)
- Demo: HuggingFace Spaces

## 项目风险

### 高风险 🔴
1. **实现复杂度**: DiT + CFM 是新技术，可能遇到未知问题
2. **时间投入**: 完整实现需要 1-2 周全职工作
3. **性能**: 2B 模型推理可能很慢

### 中风险 🟡
1. **数值精度**: 扩散模型对数值精度敏感
2. **采样质量**: 采样器实现影响音频质量

### 低风险 🟢
1. **框架集成**: 已完成且稳定
2. **LLM 部分**: 可复用成熟代码

## 建议

### 短期建议
1. **评估投入**: 确定是否值得投入 1-2 周实现
2. **优先级**: 如果时间紧张，考虑优先实现其他更简单的 TTS 模型
3. **分阶段**: 如果决定实现，采用方案 A 分阶段进行

### 长期建议
1. **等待社区**: VoxCPM2 较新，可能很快有社区实现
2. **ONNX 导出**: 联系 OpenBMB 是否可提供 ONNX 版本
3. **简化版本**: 考虑实现简化版（降低层数、维度）

## Git 提交命令

当前阶段的提交（框架 + 转换）：

```bash
# 添加新文件
git add rapidspeech/src/arch/voxcpm2.h
git add rapidspeech/src/arch/voxcpm2.cpp
git add scripts/convert_voxcpm2_to_gguf.py
git add scripts/convert_voxcpm2_direct.py
git add CMakeLists.txt
git add docs/voxcpm2*.md

# 提交
git commit -m "feat(tts): VoxCPM2 framework integration + GGUF conversion

- Add VoxCPM2 model framework (placeholder implementation)
- Auto-register voxcpm2 architecture
- Add direct safetensors to GGUF converter (handles BF16)
- Successfully convert 2B model to GGUF (4.3GB, 577 tensors)
- Add comprehensive documentation

Note: Implementation needs complete rewrite due to architecture mismatch
- Expected: Traditional TTS pipeline
- Actual: 2B diffusion autoregressive model (28L LM + 12L DiT)
- Next: Implement Base LM, DiT, and Audio VAE

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

## 总结

VoxCPM2 集成的**框架部分已完成**，模型已成功转换为 GGUF 格式。但由于实际架构远比预期复杂（2B 参数的扩散自回归模型），**核心实现需要完全重写**。

建议根据项目优先级和可用时间，选择合适的实现方案（分阶段实现 / 最小可行实现 / 等待社区支持）。

**完成度**: 
- 框架集成: 100% ✅
- 模型转换: 100% ✅
- 核心实现: 0% ⏳
- **整体进度: 40%**
