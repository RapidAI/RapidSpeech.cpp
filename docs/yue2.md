# YuE2 使用说明（文本生成音乐 / Text-to-Music）

YuE2-3B 是 m-a-p 的**歌曲生成**模型：给一段风格描述 + 歌词，直接产出 48 kHz
立体声歌曲（人声 + 伴奏一起）。本文介绍怎么用 `rs-ttm-offline` / Python / C API
驱动它。

上游：<https://huggingface.co/m-a-p/YuE2-3B>、VAE：`m-a-p/YuE2-Vae`。
权重许可见模型目录内的 `LICENSE`（非商用）；本仓库代码 Apache-2.0。

## 流水线

四段，全部在一个 GGUF 里：

| 阶段 | 做什么 | 产出 |
|------|--------|------|
| 1. Plan（AR） | 生成 ABC 记谱（和弦 + 旋律） | ABC 文本 token |
| 2. Semantic（AR） | 生成语义 codec token | 25 fps codec token |
| 3. NAR（flow matching） | 32 步 midpoint ODE | 64 维 latent，25 fps |
| 4. Oobleck VAE | latent → 波形 | 48 kHz 立体声 PCM |

架构：28 层 Transformer（2048d / 16 heads / GQA 8 KV heads，RoPE θ=1e6），
vocab 184704；AR 走因果注意力、NAR 走双向，两段**共用同一份权重**。
音频长度 = `1920 × frames − 64` 采样点（1 frame = 40 ms）。

---

## 1. 准备

### 1.1 编译

```bash
cmake -B build && cmake --build build -j$(nproc)
# 产物：build/rs-ttm-offline

# 只编这一个：
cmake --build build --target rs-ttm-offline -j8
```

### 1.2 模型文件（GGUF）

| 文件 | 内容 | 必需 |
|------|------|------|
| `yue2-3b-f16.gguf` | 主模型（AR + NAR 28 层 + tokenizer） | 是 |
| `yue2-vae-f16.gguf` | Oobleck VAE 解码器（独立文件，调试用） | 否 |
| `yue2-3b-with-vae-f16-v2.gguf` | 上面两项合并后的单文件 | **推荐** |

从 PyTorch checkpoint 转换（先下载 `m-a-p/YuE2-3B`，VAE 在其 `YuE2-Vae/` 子目录）：

```bash
# 1) 主模型（不需要 torch，直接 memmap safetensors；f16 约 7.2 GB）
python scripts/convert_yue2_to_gguf.py \
    --input  /path/to/YuE2-3B \
    --outfile yue2-3b-f16.gguf

# 2) 把 VAE 解码器并进去
python scripts/merge_yue2_vae.py \
    --llm yue2-3b-f16.gguf \
    --vae /path/to/YuE2-3B/YuE2-Vae \
    --output yue2-3b-with-vae-f16.gguf

# 3) 补上转换器漏掉的两样东西（见下）
python scripts/patch_yue2_gguf.py \
    --input  yue2-3b-with-vae-f16.gguf \
    --model-dir /path/to/YuE2-3B \
    --output yue2-3b-with-vae-f16-v2.gguf
```

**第 3 步不能省。** 原始转换器漏了两个东西：

- `yue2.vae2llm.bias` —— NAR 的 latent→hidden 投影偏置，非零（|mean| ≈ 0.055），
  缺了 NAR 速度就是错的；
- tokenizer（`qwen.tiktoken`）—— 没有它运行时无法把风格/歌词转成 token。

（可选）单独导出一份 VAE GGUF，配 `YUE2_VAE_MODEL` 用：

```bash
python scripts/convert_yue2_vae_to_gguf.py \
    --vae /path/to/YuE2-3B/YuE2-Vae --output yue2-vae-f16.gguf
```

---

## 2. 命令行（rs-ttm-offline）

### 2.1 基本用法

```bash
./build/rs-ttm-offline \
    -m /path/to/yue2-3b-with-vae-f16-v2.gguf \
    -s "upbeat city pop, female vocal" \
    -l "Tonight we're awake, city lights on the lake" \
    -o song.wav
```

`-s` 和 `-l` 至少要给一个；只给 `-s` 就是纯器乐。

多行歌词走文件：

```bash
./build/rs-ttm-offline -m model.gguf \
    --lyrics-file lyrics.txt \
    -s "国风, 古筝, 女声" \
    -o guofeng.wav --seed 12300 --peak-norm 0.9
```

### 2.2 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `-m, --model <path>` | 必需 | YuE2 GGUF |
| `-l, --lyrics <text>` / `--lyrics-file <path>` | `""` | 歌词 |
| `-s, --style <text>` | `melodic instrumental` | 风格描述 |
| `-o, --output <path>` | `output.wav` | 输出 WAV |
| `--seed <n>` | 时间戳 | 负数 = 不确定 |
| `--max-tokens <n>` | 9000 | 打谱阶段 AR 上限（保险丝） |
| `--temperature <f>` | 1.0 | AR 采样温度 |
| `--top-p <f>` | 0.95 | nucleus 采样 |
| `--top-k <n>` | 100 | top-k；`<= 0` 关闭 |
| `--rep-penalty <f>` | 1.2 | 重复惩罚 |
| `--ode-steps <n>` | 32 | NAR flow-matching 步数 |
| `--peak-norm <f>` | 0（关） | 峰值归一化到该值 |
| `--gain <f>` | 1.0 | 后置增益 |
| `--threads <n>` | 4 | CPU 线程数 |
| `--gpu <true\|false>` | true | 关掉走纯 CPU |

### 2.3 输出

WAV / 48000 Hz / **2 声道** / 16-bit PCM，交错存储。

---

## 3. Python API

```python
import wave
import numpy as np
from rapidspeech import MusicGenerator

gen = MusicGenerator("yue2-3b-with-vae-f16-v2.gguf", n_threads=8, use_gpu=True)
gen.set_params(seed=12300, temperature=1.0, top_p=0.95, top_k=100,
               repetition_penalty=1.2, max_tokens=9000, ode_steps=32)

audio = gen.generate(style="upbeat city pop, female vocal",
                     lyrics="Tonight we're awake, city lights on the lake",
                     peak_norm=0.9)          # float32, [frames, channels]
sr = gen.get_sample_rate()                   # 48000

pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
with wave.open("song.wav", "wb") as wf:
    wf.setnchannels(audio.shape[1])
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(pcm.tobytes())            # 已是交错存储
```

- `generate()` 返回 `[frames, channels]` 二维 float32 数组（YuE2 是 `[N, 2]`），内存布局
  就是交错 PCM；要一维缓冲就传 `interleaved=True`。
  返回二维是为了避免下游把立体声当单声道播（会快一倍）。
- `peak_norm > 0` 把峰值拉到该值；`seed < 0` = 不确定。
- 其他方法：`get_sample_rate()`、`get_channels()`、`get_model_meta()`、
  `get_backend_name()`。

---

## 4. C API

```c
#include "rapidspeech.h"

rs_init_params_t p = rs_default_params();
p.model_path = "yue2-3b-with-vae-f16-v2.gguf";
p.n_threads  = 8;
p.task_type  = RS_TASK_T2M;      /* 文本生成音乐；架构不匹配会在 init 就报错 */
rs_context_t *ctx = rs_init_from_file(p);

rs_music_params_t mp = rs_default_music_params();   /* 字段全 0 非法，务必从这里起步 */
mp.seed = 12300;
mp.ode_steps = 32;
rs_set_music_params(ctx, &mp);

rs_push_music_input(ctx, "upbeat city pop, female vocal", "Tonight we're awake...");

/* 两种等价的驱动方式，二选一： */
rs_process(ctx);                 /* 返回 1 = 歌已经好了（阻塞，无中间态） */
/* 或 rs_generate_music(ctx);       返回 RS_OK */

float *pcm = NULL;
int32_t n = rs_get_audio_output(ctx, &pcm);         /* 交错，2 声道 */
int32_t frames = n / rs_get_model_meta(ctx).audio_channels;
```

- **`RS_TASK_T2M` 是必须的**：它声明"这个 context 用来生成音乐"。`rs_init_from_file()`
  在拿到非音乐模型（比如 VAD / ASR）却要求 T2M 时会直接失败并给出
  `RS_TASK_T2M needs a text-to-music model, got '<arch>'`；反过来，音乐模型若不按
  T2M 初始化，`rs_process()` 会拒绝执行并提示改用 `RS_TASK_T2M` 或
  `rs_generate_music()`。`rs_generate_music()` 本身对 task type 不敏感，老的直接调用方
  不用改初始化参数。
- 音乐模型上 `rs_process()` 是**一次阻塞调用**：整首歌算完才返回 1，没有
  "0 = 还没好"的中间态（因此也别放进轮询循环里）。
- `rs_push_music_input(style, lyrics)` 等价于
  `rs_push_text("style: <style> | lyrics: <lyrics>")`，但不依赖字符串格式。
- 返回的 PCM 是**交错**的，声道数取 `rs_get_model_meta(ctx).audio_channels`
  （YuE2 = 2）。按单声道写文件会让播放速度变 2 倍。
- 两个参数结构体都有 `rs_default_*` 构造函数，不要 memset 成 0 直接用。

---

## 5. Node / WASM

`node-api-example/` 里已有 TTM 入口（`-s/--style`、`-l/--lyrics`、`--ode-steps` …），
但默认的 WASM 构建**不含** YuE2 架构，要显式打开：

```bash
cd rapidspeech/wasm
RS_WASM_T2M=ON ./build-wasm.sh     # 需要 emsdk（emcc 在 PATH 里）
```

JS 侧的桥接不用改：`rapidspeech-bridge.js` 的 `initMusic()` 已经用
`RS_TASK.T2M` 初始化。

注意：f16 模型 7.3 GB，远超 wasm32 的 4 GB 地址空间上限，所以这条路径目前不实用
——真要在浏览器里跑，得先有量化版。

---

## 6. 输入文本

`style` 和 `lyrics` 会被填进固定模板：

```
{instruction}
[Tags]
{style}
[Lyrics]
{lyrics}
```

- **style**：自由文本标签，英文逗号分隔效果最稳，例如
  `upbeat city pop, female vocal`、`国风, 古筝, 女声`、`lo-fi R&B (acoustic)`、
  `romantic jazz with piano`。
- **lyrics**：可以用 `[Verse 1]` / `[Chorus]` 这类**段落标记**，模型见过这种格式；
  空行分段同样有效。中文/英文/日文都可以。
- **NFC 归一化**：文本在 tokenize 之前会做 Unicode NFC 归一化，和参考实现
  `unicodedata.normalize("NFC", text)` 一致。所以 NFD 写法的 `é`（`e` + U+0301）
  与预组合的 `é` 会得到完全相同的 token。这个开关只对 YuE2 打开
  （IndexTTS-2 的参考实现不做归一化）。
- 指令前缀（cot）默认 `"full"`（先出带和弦的 ABC 谱，再出音频），目前没有暴露成
  命令行开关。

---

## 7. 时长与调参

- **时长不是参数。** 由第二阶段 AR 自己决定何时输出结束符，随歌词长度大致增长但不严格；
  本机实测落在 30–90 s（40 s 与 91 s 各一例）。
  想要更长/更短，改歌词最直接；`--max-tokens` 只是打谱阶段的护栏。
- `--temperature` 默认 1.0（参考实现的值），是主要的口感旋钮；`--top-k 0` 关闭 top-k。
- `--ode-steps` 32 是参考默认值；数值上 2 步解与 32 步解的 latent 相关系数已达 0.989，
  说明这条 ODE 很稳，降到 16 步基本不影响结果。
- 音量偏小用 `--peak-norm 0.9`。本机几次生成的原始峰值都在 0.9 上下，没有削波。
- `--seed` 固定后：plan 阶段和 NAR 噪声是可复现的，但语义 AR 的采样 RNG 与
  PyTorch `torch.multinomial` 不逐位一致，所以**同 seed 不会和官方 demo 完全相同**。

---

## 8. 性能

本机实测（Apple M1 Pro / 16 GB，Metal，seed 12300，32 步 ODE）：
一首 91 s 的歌约 8.7 分钟（RTF ≈ 5.7），其中两段 AR 占大头，VAE 解码 RTF ≈ 0.76。

- macOS 默认走 Metal；`--gpu false` 回纯 CPU，`YUE2_VAE_CPU=1` 只把 VAE 压回 CPU。
- 内存：f16 模型本身 7.3 GB，KV cache 与中间张量另需 2–4 GB，建议留 12 GB 以上。

---

## 9. 故障排查

| 现象 | 原因 / 处理 |
|------|-------------|
| `[ttm] ERROR: Not a YuE2 model` | 用错了 GGUF（拿到 TTS 模型了）；确认 `general.architecture = yue2` |
| C API：`RS_TASK_T2M needs a text-to-music model, got '…'` | 拿 VAD/ASR/TTS 的 GGUF 去初始化音乐 context；换模型，或别用 `RS_TASK_T2M` |
| C API：`Model '…' is text-to-music: initialize with RS_TASK_T2M` | 音乐模型却按 ASR/TTS 初始化了；把 `rs_init_params_t.task_type` 改成 `RS_TASK_T2M` |
| 加载时报找不到 tensor | GGUF 由旧的合并脚本生成（张量 shape 被翻转 / dtype 写错），按 §1.2 重跑 |
| 出来的是一段噪音 / 静音 | 缺 `yue2.vae2llm.bias` 或 tokenizer；跑 `scripts/patch_yue2_gguf.py` |
| WAV 播放速度是 2 倍 | 按单声道写了交错的立体声；声道数用 `audio_channels` |
| `--lyrics-file` 读进来是乱码 | 文件必须是 UTF-8；非 UTF-8 字节会被原样送进 tokenizer（NFC 归一化对非法 UTF-8 直接跳过） |
| 显存/内存不足 | `--gpu false` 走 CPU，或减少 `--ode-steps` |

---

## 10. 调试与 parity 工具

怀疑数值有问题时，`scripts/yue2_ref/` 里有整套和 PyTorch 参考对拍的工具。
相关环境变量：

| 变量 | 作用 |
|------|------|
| `YUE2_LATENT_LOAD=<f32>` | 跳过 AR/NAR，直接喂 latent（`[T,64]` 行主序）只跑 VAE |
| `YUE2_SEMANTIC_LOAD=<ids>` | 跳过 AR，直接喂 codec token |
| `YUE2_NOISE_LOAD=<f32>` | 固定 NAR 的初始噪声 |
| `YUE2_PROBE_DIR=<dir>` | 导出 NAR 各阶段张量（配 `yue2_nar_probe.py` / `compare_yue2_nar.py`） |
| `YUE2_LATENT_DUMP=<f32>` | 导出 NAR 输出的 latent |
| `YUE2_VAE_MODEL=<gguf>` | 用独立 VAE GGUF（不合并也能跑） |
| `YUE2_VAE_CPU=1` | VAE 强制 CPU |
| `YUE2_VAE_DUMP=<prefix>` | 导出 VAE 每一级的输出 |
| `YUE2_KV_F32=1` | KV cache 用 f32（默认 f16） |
| `RS_YUE2_DUMP_LOGITS=<path>` | 导出 AR 的 top-20 logits 供对比 |

| 脚本 | 作用 |
|------|------|
| `scripts/yue2_ref/yue2_nar_ref.py` | PyTorch 参考：NAR latent |
| `scripts/yue2_ref/compare_yue2_nar.py` | corr / rel_rmse 对照表 |
| `scripts/yue2_ref/tokenizer_parity.py` | C++ tiktoken ↔ 官方 tiktoken（含 NFC 用例） |
| `scripts/yue2_ref/run_nfc_parity.py` | C++ NFC ↔ `unicodedata`（全码点 + 组合对 + 非法 UTF-8） |
| `scripts/yue2_ref/yue2_ar_logits_ref.py` | AR logits 对照 |

当前 parity 水平：同一组 codec token + 同一份噪声下，C++ 的 latent 与 PyTorch 参考
**corr +0.99990 / rel_rmse 1.44%**，即 f16-GGUF 与 bf16 参考之间的精度地板。
