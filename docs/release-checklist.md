# Release Checklist (WP6)

> 对应 `docs/PROJECT-REMEDIATION-CN.md` §6.7。节奏：约两周一个可用版本，
> 每个版本围绕**一个用户结果**（首次运行 / 流式延迟 / 平台支持 / 模型质量 /
> 贡献者体验），不追求每天打 tag。

## 发布门槛（全部通过才能发正式版）

安装与导入：

- [ ] Linux CPU wheel：`pip install` + `python -c "import rapidspeech"`
- [ ] Linux CUDA wheel：同上（无 CUDA 设备时至少验证安装与 CPU fallback）
- [ ] Windows CPU：安装 + import
- [ ] macOS Apple Silicon（Metal）：安装 + import
- [ ] 原生 CLI 静态包（`RS_STATIC_EXE=ON` 产物）smoke test：`--help` 与一次真实推理

功能（每个平台至少跑其一，macOS 全跑）：

- [ ] `rapidspeech doctor` 退出码 0
- [ ] `rapidspeech transcribe benchmarks/datasets/zh-news-15s.wav` 输出正确转写
- [ ] `rapidspeech speak "你好" -o /tmp/t.wav` 产出可播放 WAV
- [ ] VAD：`vad.detect_full` 在固定样本上返回非空段
- [ ] `rapidspeech pull silero-vad`：下载 + sha256 校验通过（注册表哈希测试）
- [ ] `python -m pytest tests/bindings/python/test_cli.py`（无网络单测）

数据一致性：

- [ ] `_registry.json` 中每个条目的 size/sha256 与 ModelScope/HF 实际发布件一致
- [ ] README 中的性能数字能追溯到 `benchmarks/results/` 的 JSON
- [ ] 中英 README 核心信息一致

## Release Notes 模板

```text
本版本解决的问题：
（一句话，用户视角）

用户现在可以：
- …

可测量变化：
- （附 benchmarks/results/ 文件名或复现命令）

兼容性变化：
- （API/GGUF 格式/默认行为；没有就写"无"）

已知问题：
- （具体到模型+后端+现象，禁用模糊的"可能不稳定"；
   例：kokoro-zh q4_k_m 在 Metal 上输出静音，请用默认 q8_0）

验证命令：
pip install rapidspeech==X.Y.Z && rapidspeech doctor && \
  rapidspeech transcribe sample.wav
```

规则：

- Release Notes 不用 commit 列表代替用户变化。
- 发布资产名称包含平台、后端和架构（如 `rs-cli-macos-arm64-metal.tar.gz`）。
- 已知问题公开写出，并链接 issue。
