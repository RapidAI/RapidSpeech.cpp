# VoxCPM2 架构分析与实现路线图

## 发现的实际架构

根据模型配置文件，VoxCPM2 的架构与最初假设**完全不同**：

### 实际架构（2B 参数）

```
Text Input
    ↓
Text Encoder (12层, 1024维)
    ↓
Base LM - 自回归生成 (28层, 2048维, Qwen2-like)
    ↓
Scalar Quantization (512维潜在空间)
    ↓
DiT - Diffusion Transformer (12层, 1024维, CFM)
    ↓
Audio VAE Decoder (64→48kHz)
    ↓
48kHz Audio Output
```

### 关键组件

1. **Base LM (28层)**
   - 基于 Qwen2 架构
   - hidden_size: 2048
   - num_attention_heads: 16
   - num_key_value_heads: 2 (GQA)
   - intermediate_size: 6144
   - vocab_size: 73448
   - RoPE with LongRope scaling

2. **Text Encoder (12层)**
   - hidden_dim: 1024
   - ffn_dim: 4096
   - num_heads: 16

3. **DiT - Diffusion Transformer (12层)**
   - hidden_dim: 1024
   - Continuous Flow Matching (CFM)
   - cfg_rate: 2.0
   - Euler solver

4. **Audio VAE**
   - Encoder: 128维, rates=[2,5,8,8]
   - Latent: 64维
   - Decoder: 2048维, rates=[8,6,5,2,2,2]
   - 16kHz → 48kHz 升采样

## 与之前假设的差异

| 组件 | 假设 | 实际 |
|------|------|------|
| 架构类型 | 传统 TTS 流水线 | 扩散自回归模型 |
| 文本编码器 | CPM-Bee (12层, 768维) | 独立编码器 (12层, 1024维) |
| 核心模型 | Variance Adaptor | 2B LM + DiT |
| 声码器 | HiFi-GAN | Audio VAE |
| 输出采样率 | 16kHz | 48kHz |
| 参数量 | ~500M | 2B |

## 实现复杂度评估

### 高复杂度组件

1. **Base LM (Qwen2-like)** ⭐⭐⭐⭐⭐
   - 28层大型 transformer
   - GQA (Grouped Query Attention)
   - LongRope position encoding
   - 自回归生成
   - **评估**: 可复用现有 `llm_model.cpp` (已支持 Qwen2)

2. **DiT (Diffusion Transformer)** ⭐⭐⭐⭐⭐
   - Continuous Flow Matching
   - Time conditioning
   - Cross-attention with text
   - CFG (Classifier-Free Guidance)
   - **评估**: 新组件，需从头实现

3. **Audio VAE** ⭐⭐⭐⭐
   - 卷积编码器/解码器
   - 多级上采样
   - 48kHz 输出
   - **评估**: 可参考 `cosyvoice3_hift.cpp`

### 中复杂度组件

4. **Text Encoder** ⭐⭐⭐
   - 标准 transformer encoder
   - **评估**: 相对简单，可复用现有模式

5. **Scalar Quantization** ⭐⭐
   - 向量量化层
   - **评估**: 简单的线性变换

## 实现策略

### 阶段 1: 复用现有代码（1-2天）

```cpp
// 利用现有 LLM 实现
#include "arch/llm_model.h"     // Base LM (Qwen2)
#include "arch/cosyvoice3_hift.h"  // 参考 VAE 实现
```

**Action items**:
- ✅ 已有 `llm_model.cpp` 支持 Qwen2
- 🔄 复用 LLM 代码处理 Base LM
- 🔄 参考 HiFT 实现 Audio VAE

### 阶段 2: 实现 DiT（3-5天）

```cpp
// 新建 voxcpm2_dit.cpp
class VoxCPM2DiT {
    // Diffusion Transformer implementation
    // - Time embedding
    // - Cross-attention with text
    // - CFM sampling
    // - CFG guidance
};
```

**Action items**:
- 🔄 实现 DiT transformer blocks
- 🔄 实现 CFM (Continuous Flow Matching)
- 🔄 实现 Euler solver
- 🔄 实现 CFG (Classifier-Free Guidance)

### 阶段 3: 端到端集成（2-3天）

```cpp
// 更新 voxcpm2.cpp
class VoxCPM2Model {
    std::shared_ptr<llm_model> base_lm_;
    std::unique_ptr<VoxCPM2Encoder> encoder_;
    std::unique_ptr<VoxCPM2DiT> dit_;
    std::unique_ptr<VoxCPM2AudioVAE> audio_vae_;
};
```

**Action items**:
- 🔄 连接所有组件
- 🔄 实现推理流程
- 🔄 测试端到端生成

## 工作量估算

| 任务 | 复杂度 | 估计时间 |
|------|--------|---------|
| 复用 LLM 代码 | 低 | 0.5天 |
| 实现 Text Encoder | 中 | 1天 |
| 实现 DiT | 高 | 3-5天 |
| 实现 Audio VAE | 中-高 | 2-3天 |
| 端到端集成 | 中 | 1-2天 |
| 测试和调试 | 高 | 2-3天 |
| **总计** | | **9-14天** |

## 当前状态

### ✅ 已完成
- 框架集成（模型注册、CMake、文档）
- GGUF 转换脚本（正在运行）

### ⏳ 进行中
- 模型转换到 GGUF 格式

### 🔄 待完成
- 重构 `voxcpm2.cpp` 以匹配实际架构
- 实现所有组件的前向传播
- 端到端测试

## 建议的实现方案

### 方案 A: 完整实现（推荐用于生产）
- **优点**: 完整支持所有功能
- **缺点**: 需要 9-14 天
- **适用**: 需要完整功能的生产环境

### 方案 B: 分阶段实现（推荐用于快速验证）
1. **阶段 1**: 仅实现 Text Encoder + LLM（生成 token）
2. **阶段 2**: 添加 DiT（生成 latent）
3. **阶段 3**: 添加 Audio VAE（生成音频）

每个阶段可独立测试和验证。

### 方案 C: 最小可行实现（快速原型）
- 只实现推理路径的核心部分
- 跳过可选功能（CFG、动态采样等）
- **时间**: 5-7 天

## 下一步行动

1. **等待 GGUF 转换完成**
2. **验证 GGUF 文件**
   ```bash
   python3 -c "import gguf; ctx=gguf.GGUFReader('voxcpm2-f16.gguf'); print(len(ctx.tensors))"
   ```
3. **选择实现方案**（A/B/C）
4. **开始重构 voxcpm2.cpp**

## 参考资源

- **已有实现可复用**:
  - `llm_model.cpp` - Qwen2 实现
  - `cosyvoice3_hift.cpp` - 卷积声码器
  - `cosyvoice3_flow.cpp` - 扩散模型（参考）

- **新需要实现**:
  - DiT (Diffusion Transformer)
  - CFM (Continuous Flow Matching)
  - Audio VAE with multi-stage upsampling

---

**结论**: VoxCPM2 是一个现代的大规模 TTS 模型，比最初假设的复杂得多。完整实现需要较长时间，但可以通过复用现有代码（特别是 LLM 部分）来加速开发。建议采用分阶段实现策略。
