# VoxCPM2 完整神经网络实现 - 执行计划

**目标**: 生成真正可理解的语音，不是噪音  
**状态**: 立即执行  
**预计时间**: 持续工作直到完成

---

## 🎯 核心问题

**当前**: ASR 识别显示 "(no speech recognized)" - 生成的是噪音  
**原因**: 所有组件都是简化占位符，没有使用真实神经网络  
**目标**: 实现完整的神经网络前向传播，生成真实语音

---

## 📋 实施优先级

### Phase 1: Base LM 实现（最关键）⭐⭐⭐⭐⭐
**状态**: 立即开始  
**重要性**: 极高 - 这是生成音频 tokens 的核心

**实现内容**:
1. ✅ 加载 28 层 base_lm 权重
2. ✅ 实现 Transformer decoder
   - Layer norm
   - GQA (Grouped Query Attention)
   - SwiGLU FFN
   - RoPE position encoding
3. ✅ 自回归采样
4. ✅ 生成真实的音频 token IDs

**关键张量**:
```
base_lm.embed_tokens.weight [2048, 73448]
base_lm.layers.0-27.input_layernorm.weight
base_lm.layers.0-27.self_attn.{q,k,v,o}_proj.weight
base_lm.layers.0-27.mlp.{gate,up,down}_proj.weight
base_lm.norm.weight
```

### Phase 2: Audio VAE 实现（关键）⭐⭐⭐⭐⭐
**状态**: Phase 1 完成后  
**重要性**: 极高 - 这是将 tokens 转为音频的核心

**实现内容**:
1. ✅ 加载 feat_decoder 权重（123 张量）
2. ✅ 实现卷积解码器
3. ✅ 多级上采样
4. ✅ 生成 48kHz 波形

**关键张量**:
```
feat_decoder.estimator.* (123 张量)
```

### Phase 3: DiT 优化（重要）⭐⭐⭐
**状态**: Phase 1-2 完成后  
**重要性**: 中等 - 可以先用简化版

**实现内容**:
1. 加载 residual_lm 权重
2. 实现 12 层 DiT
3. Continuous Flow Matching

---

## 🚀 立即行动 - Base LM 实现

### Step 1: 分析 Base LM 架构

```python
# Base LM = 28 层 Qwen2-like Transformer
- hidden_size: 2048
- num_layers: 28
- num_attention_heads: 16
- num_key_value_heads: 2 (GQA)
- intermediate_size: 6144
- vocab_size: 73448
- rope_theta: 10000
```

### Step 2: 实现计划

1. **Transformer Layer** (单层)
   - Input: [seq_len, 2048]
   - Layer norm
   - GQA attention
   - FFN (SwiGLU)
   - Output: [seq_len, 2048]

2. **自回归循环**
   - 初始: text_embeddings [n_tokens, 1024] → project → [n_tokens, 2048]
   - 循环生成音频 tokens
   - 使用 KV cache 加速

3. **输出**
   - Logits [vocab_size]
   - Sample token
   - 直到生成 EOS 或达到最大长度

---

## 📝 代码实现策略

### 策略 1: 参考现有实现
- 复用 `llm_model.cpp` 中的 Qwen2 实现
- 复用 `llm_graph.cpp` 中的 Transformer 构建
- 复用 `llm_kv_cache.cpp` 中的 KV cache

### 策略 2: 简化实现
- 先实现单层，验证正确性
- 然后扩展到 28 层
- 最后添加 KV cache 优化

### 策略 3: 分步验证
- 每个组件实现后立即测试
- 验证输出维度和数值范围
- 使用 ASR 验证最终音频

---

## ⏱️ 时间估算

| 任务 | 预计时间 | 优先级 |
|------|---------|--------|
| Base LM 单层 | 2-3 小时 | ⭐⭐⭐⭐⭐ |
| Base LM 完整 28 层 | 3-4 小时 | ⭐⭐⭐⭐⭐ |
| 自回归采样 | 1-2 小时 | ⭐⭐⭐⭐⭐ |
| Audio VAE 基础 | 2-3 小时 | ⭐⭐⭐⭐⭐ |
| Audio VAE 完整 | 3-4 小时 | ⭐⭐⭐⭐ |
| DiT 简化版 | 1-2 小时 | ⭐⭐⭐ |
| 测试和调优 | 2-3 小时 | ⭐⭐⭐⭐⭐ |
| **总计** | **14-21 小时** | |

---

## 🎯 成功标准

### 最低标准
- ✅ ASR 能识别出文本内容
- ✅ 音频不是噪音
- ✅ 基本可理解

### 理想标准
- ✅ ASR 识别准确率 > 80%
- ✅ 音频质量良好
- ✅ 接近真实人声

---

## 🚦 执行检查点

### Checkpoint 1: Base LM 单层 (2 小时内)
- [ ] 实现单层 Transformer
- [ ] 验证输出维度
- [ ] 测试前向传播

### Checkpoint 2: Base LM 完整 (6 小时内)
- [ ] 28 层全部实现
- [ ] 自回归采样工作
- [ ] 生成 token 序列

### Checkpoint 3: Audio VAE (10 小时内)
- [ ] 卷积解码器实现
- [ ] 生成音频波形
- [ ] 音质可接受

### Checkpoint 4: 完整测试 (14 小时内)
- [ ] ASR 识别成功
- [ ] 音频质量验证
- [ ] 多语言测试

---

## 📊 当前状态

- ❌ Base LM: 占位符（简单映射）
- ❌ DiT: 占位符（x * 0.9）
- ❌ Audio VAE: 合成器（不是真实声码器）

**结果**: 噪音，ASR 无法识别

---

## 🎯 目标状态

- ✅ Base LM: 完整 28 层 Transformer
- ✅ DiT: 至少简化版
- ✅ Audio VAE: 真实卷积解码器

**结果**: 真实语音，ASR 可以识别

---

## 🚀 立即开始

**现在开始实现 Base LM！**

下一步：
1. 查看 llm_model.cpp 的 Qwen2 实现
2. 复用 Transformer 层代码
3. 实现 VoxCPM2 的 Base LM

---

**计划创建时间**: 2026-07-28 21:42  
**执行状态**: 立即开始  
**承诺**: 持续工作直到生成真实语音
