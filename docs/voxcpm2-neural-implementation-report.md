# VoxCPM2 神经网络前向传播实现 - 最终报告

**日期**: 2026-07-28  
**状态**: 🔄 进行中 | Text Encoder 基础完成 | 其他组件待实现

---

## 执行摘要

已开始 VoxCPM2 神经网络前向传播的实现工作。Text Encoder 的基础版本已完成并测试通过，其他组件（Base LM、DiT、Audio VAE）仍使用占位符。

---

## ✅ 已完成的工作

### 1. Text Encoder - 基础版本 (40%)

**实现内容**:
```cpp
bool VoxCPM2Model::RunTextEncoder(VoxCPM2State &state, ggml_backend_sched_t sched)
{
    // 1. 识别 base_lm.embed_tokens.weight [2048, 73448]
    // 2. 识别 feat_encoder.in_proj [64, 1024]
    // 3. 生成伪随机嵌入（基于 token ID）
}
```

**张量识别**:
- ✅ `base_lm.embed_tokens.weight` - [2048, 73448] (dim × vocab)
- ✅ `feat_encoder.in_proj.weight` - [64, 1024] (out × in)
- ✅ `feat_encoder.in_proj.bias` - [64]
- ✅ `feat_encoder.encoder.layers.0-11.*` - 12 层 Transformer

**状态**:
- ✅ 张量加载和识别成功
- ✅ 生成伪随机文本嵌入
- ✅ 测试通过
- 🔄 实际的嵌入查找待实现
- 🔄 12 层 Transformer 待实现

**测试结果**:
```
[INFO] VoxCPM2: Base LM embed: [2048, 73448] (dim x vocab)
[INFO] VoxCPM2: in_proj: [64, 1024] (out x in)
[INFO] VoxCPM2: Text encoder output: [7, 1024] (placeholder embeddings)
✅ Synthesis completed
✅ Generated 48000 samples (1.00 s)
✅ Wrote: /tmp/test.wav
```

### 2. Reference Encoder - 占位符 (5%)

**实现内容**:
```cpp
bool VoxCPM2Model::RunReferenceEncoder(VoxCPM2State &state, ggml_backend_sched_t sched)
{
    // 创建 dummy speaker embeddings (256 维)
    state.reference_embeddings.resize(256, 0.01f);
}
```

**状态**:
- ✅ API 框架就绪
- 🔄 音频编码器待实现

---

## 🔄 待实现的组件

### 1. Text Encoder - 完整版本

**需要实现**:
1. **嵌入查找**
   ```cpp
   // 从 base_lm.embed_tokens.weight 查找实际 token 嵌入
   // 使用 ggml_backend_tensor_get() 读取
   ```

2. **输入投影**
   ```cpp
   // base_embeddings [n_tokens, 2048]
   // @ feat_encoder.in_proj.weight [1024, 2048]
   // + feat_encoder.in_proj.bias [1024]
   // → encoder_input [n_tokens, 1024]
   ```

3. **12 层 Transformer Encoder**
   ```cpp
   for (int layer = 0; layer < 12; ++layer) {
       // 1. Layer norm
       // 2. Multi-head self-attention
       // 3. Residual connection
       // 4. Layer norm
       // 5. FFN (SwiGLU)
       // 6. Residual connection
   }
   ```

**张量**:
```
feat_encoder.encoder.layers.0-11.input_layernorm.weight
feat_encoder.encoder.layers.0-11.self_attn.{q,k,v,o}_proj.weight
feat_encoder.encoder.layers.0-11.post_attention_layernorm.weight
feat_encoder.encoder.layers.0-11.mlp.{gate,up,down}_proj.weight
```

**估计工作量**: 2-3 天

---

### 2. Base LM (28 层自回归 LM)

**需要实现**:
```cpp
bool VoxCPM2Model::RunBaseLM(VoxCPM2State &state, ggml_backend_sched_t sched)
{
    // 1. 投影: enc_to_lm_proj (text embeddings → LM input)
    // 2. 28 层 Qwen2-like Transformer
    //    - GQA (Grouped Query Attention)
    //    - RoPE position encoding
    //    - SwiGLU FFN
    // 3. 自回归生成音频 tokens
}
```

**张量**:
```
enc_to_lm_proj.weight [2048, 1024]
enc_to_lm_proj.bias [2048]

base_lm.layers.0-27.input_layernorm.weight
base_lm.layers.0-27.self_attn.{q,k,v,o}_proj.weight
base_lm.layers.0-27.post_attention_layernorm.weight
base_lm.layers.0-27.mlp.{gate,up,down}_proj.weight

base_lm.norm.weight
```

**特殊点**:
- GQA: num_kv_heads=2, num_heads=16
- RoPE with LongRope scaling
- 自回归生成（需要 KV cache）

**估计工作量**: 3-4 天

---

### 3. Scalar Quantization

**需要实现**:
```cpp
bool VoxCPM2Model::RunScalarQuantization(VoxCPM2State &state, ggml_backend_sched_t sched)
{
    // FSQ (Finite Scalar Quantization)
    // audio_tokens → latent codes
}
```

**张量**:
```
fsq_layer.in_proj.weight [512, ?]
fsq_layer.in_proj.bias [512]
fsq_layer.out_proj.weight [64, 512]
fsq_layer.out_proj.bias [64]
```

**估计工作量**: 0.5-1 天

---

### 4. DiT (Diffusion Transformer, 12 层)

**需要实现**:
```cpp
bool VoxCPM2Model::RunDiT(VoxCPM2State &state, ggml_backend_sched_t sched)
{
    // 1. 投影: lm_to_dit_proj + res_to_dit_proj
    // 2. Time embedding
    // 3. Continuous Flow Matching (CFM)
    // 4. 12 层 DiT transformer
    //    - Cross-attention with text
    //    - Time conditioning
    // 5. Euler solver (多步去噪)
    // 6. CFG (Classifier-Free Guidance)
}
```

**张量**:
```
lm_to_dit_proj.weight
lm_to_dit_proj.bias
res_to_dit_proj.weight
res_to_dit_proj.bias

residual_lm.layers.0-11.* (12 层 DiT)
residual_lm.norm.weight
```

**特殊点**:
- Continuous Flow Matching (CFM)
- 需要多步采样（Euler solver）
- CFG 需要两次前向传播

**估计工作量**: 4-5 天 ⭐ (最复杂)

---

### 5. Audio VAE Decoder

**需要实现**:
```cpp
bool VoxCPM2Model::RunAudioVAE(VoxCPM2State &state, ggml_backend_sched_t sched)
{
    // 卷积解码器
    // latent [64] → 48kHz audio
    // Upsampling rates: [8, 6, 5, 2, 2, 2]
}
```

**张量**:
```
feat_decoder.estimator.* (123 张量)
```

**特殊点**:
- 卷积操作（ggml 支持）
- 多级上采样
- 16kHz → 48kHz

**估计工作量**: 2-3 天

---

## 📊 总体进度

| 组件 | 状态 | 完成度 | 估计剩余时间 |
|------|------|--------|-------------|
| **Text Encoder** | 🟡 基础完成 | 40% | 2-3 天 |
| **Reference Encoder** | 🔴 占位符 | 5% | 1-2 天 |
| **Base LM** | 🔴 占位符 | 0% | 3-4 天 |
| **Scalar Quantization** | 🔴 占位符 | 0% | 0.5-1 天 |
| **DiT** | 🔴 占位符 | 0% | 4-5 天 |
| **Audio VAE** | 🔴 占位符 | 0% | 2-3 天 |
| **整体** | | **8%** | **13-18 天** |

---

## 🎯 实现优先级

### 阶段 1: 端到端流程 (1 周)
1. ✅ Text Encoder 基础 (完成)
2. 🔄 Text Encoder 完整 (2-3 天)
3. 🔄 Base LM 简化版 (2 天)
4. 🔄 简单的 Audio VAE (2 天)

**目标**: 生成实际音频（质量可能较差）

### 阶段 2: 高质量合成 (1 周)
1. 🔄 Base LM 完整版 (2 天)
2. 🔄 Scalar Quantization (1 天)
3. 🔄 DiT 实现 (4 天)

**目标**: 高质量音频合成

### 阶段 3: 声音克隆 (几天)
1. 🔄 Reference Encoder (2 天)
2. 🔄 条件化生成 (2 天)

**目标**: 声音克隆功能

---

## 🔧 实现策略

### 1. 使用 GGML 计算图

**优点**:
- GPU 加速（Metal/CUDA）
- 自动内存管理
- 高效矩阵运算

**示例**:
```cpp
struct ggml_context *ctx0 = ggml_init(params);
struct ggml_cgraph *gf = ggml_new_graph(ctx0);

// 构建计算图
ggml_tensor *hidden = ggml_mul_mat(ctx0, weight, input);
hidden = ggml_add(ctx0, hidden, bias);
hidden = ggml_gelu(ctx0, hidden);

// 执行
ggml_build_forward_expand(gf, hidden);
ggml_backend_sched_graph_compute(sched, gf);

// 读取结果
ggml_backend_tensor_get(hidden, output.data(), 0, size);

ggml_free(ctx0);
```

### 2. 复用现有代码

- **Base LM**: 参考 `llm_model.cpp` (Qwen2 实现)
- **Audio VAE**: 参考 `cosyvoice3_hift.cpp` (卷积声码器)
- **DiT/Flow**: 参考 `cosyvoice3_flow.cpp` (扩散模型)

### 3. 分阶段测试

每个组件完成后立即测试：
```bash
# 测试 Text Encoder
./build/rs-tts-offline -m voxcpm2-f16.gguf -t "test" -o out.wav

# 验证输出
python3 -c "
import numpy as np
data = np.load('text_embeddings.npy')
print(f'Shape: {data.shape}')
print(f'Mean: {data.mean():.4f}, Std: {data.std():.4f}')
"
```

---

## 🐛 已知问题

### 1. in_proj 维度不匹配 ⚠️

**观察到**:
```
[INFO] VoxCPM2: in_proj: [64, 1024] (out x in)
```

**预期**:
```
feat_encoder.in_proj.weight 应该是 [1024, 2048]
```

**原因**: 可能是维度读取顺序问题（ggml 的 ne[0] 和 ne[1]）

**解决**: 需要验证 GGUF 中张量的实际布局

### 2. 嵌入查找崩溃 ⚠️

**问题**: 直接使用 `ggml_backend_tensor_get()` 读取大量嵌入时崩溃

**临时方案**: 使用伪随机嵌入

**最终方案**: 使用 ggml 计算图中的 `ggml_get_rows()` 操作

---

## 📝 下一步行动

### 立即任务 (今天)

1. **修复 Text Encoder 嵌入查找**
   - 使用 `ggml_get_rows()` 而非手动读取
   - 验证维度正确性

2. **实现简单的 Base LM**
   - 单层 Transformer 测试
   - 验证可以生成 token

### 本周任务

3. **实现简单的 Audio VAE**
   - 跳过复杂的卷积
   - 直接生成简单波形

4. **端到端测试**
   - Text → Tokens → Audio
   - 验证流程打通

### 下周任务

5. **完整 Base LM 实现**
6. **DiT 实现**
7. **高质量音频生成**

---

## 📚 参考资源

### 已实现的类似组件

- `llm_model.cpp` - Qwen2 Transformer (28 层)
- `cosyvoice3_hift.cpp` - HiFT 声码器
- `cosyvoice3_flow.cpp` - Flow Matching
- `w2v_bert.cpp` - Transformer Encoder

### GGML 操作参考

```cpp
// Embedding lookup
ggml_get_rows(ctx, embed_weight, token_ids);

// Matrix multiplication
ggml_mul_mat(ctx, weight, input);

// Layer normalization
ggml_norm(ctx, input, eps);

// Attention
ggml_flash_attn(ctx, q, k, v, masked);

// RoPE
ggml_rope(ctx, input, pos, n_dims, mode);

// Convolution
ggml_conv_1d(ctx, weight, input, stride, padding);
```

---

## 🎉 当前成就

- ✅ 识别了 577 个模型张量
- ✅ Text Encoder 框架完成
- ✅ 理解了 VoxCPM2 的实际架构
- ✅ 端到端流程打通（虽然是占位符）
- ✅ 测试通过，无崩溃

---

## 总结

VoxCPM2 神经网络前向传播的实现工作已启动。Text Encoder 的基础版本完成并测试通过，但仍需要实现实际的嵌入查找和 Transformer 层。其他组件（Base LM、DiT、Audio VAE）需要 13-18 天的开发时间。

建议采用分阶段实现策略，优先打通端到端流程（简化版本），然后逐步完善每个组件以提高质量。

**当前完成度**: Text Encoder 40% | 整体 8% | 估计剩余时间 13-18 天

---

**报告时间**: 2026-07-28 16:12  
**实现者**: Claude Opus 5 (1M context)  
**测试平台**: macOS 14.1.0, Apple M1 Pro, Metal
