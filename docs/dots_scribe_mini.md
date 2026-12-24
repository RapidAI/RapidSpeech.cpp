# dots.scribe-mini 离线多说话人转写

[官方推理代码](https://github.com/studio-dots-ai/dots.scribe/blob/main/src/dots_scribe/mini.py) · [模型](https://huggingface.co/dots-studio/dots.scribe-mini)

RapidSpeech 通过 `DotsScribeMini` 加载 Mini 的 GGUF，使用与 R2T2 共用的 Qwen3-ASR 音频编码器、独立的语言模型输出层、官方提示词和每两秒一个的时间标记。解码时使用原生 C++ 的紧凑 JSON 格式约束和文本重复惩罚。运行时无需 Python、网络、外接 VAD 或声纹模型。此入口仅支持 Mini 离线转写。

## 转换和运行

```bash
python -m pip install numpy gguf
python scripts/convert_dots_scribe_mini_to_gguf.py \
    --hf-dir /path/to/dots.scribe-mini \
    --output models/dots.scribe-mini-f16.gguf --f16

cmake -B build
cmake --build build --target rs-asr-offline -j8
./build/rs-asr-offline -m models/dots.scribe-mini-f16.gguf -w meeting.wav
```

转换脚本读取原始目录中的 `model.safetensors`、配置文件、`vocab.json` 和 `merges.txt`。如果后两个文件是 Git LFS 指针，可加 `--tokenizer-dir /path/to/local/files` 指定完整文件所在目录。脚本逐个核对指针中的 SHA-256，特殊词元始终来自 Mini 的 `tokenizer_config.json`。转换后只需保留 GGUF 即可推理。

## 结果与分段

CLI 在时间范围后显示 JSON。通过 C API 调用 `rs_push_audio`、`rs_process` 后，`rs_get_text_output` 返回 JSON 字符串。音频输入为 16 kHz 单声道，CLI 会自动重采样。时间戳单位为秒。以下为拼接的中英双说话人测试片段的输出。

```json
{
  "speaker_count": 2,
  "segments": [
    {"speaker":"speaker_0","start_s":0.25,"end_s":1.75,"text":"打开支付宝。"},
    {"speaker":"speaker_1","start_s":2.49,"end_s":4.83,"text":"The quick brown fox jumps over the lazy dog."},
    {"speaker":"speaker_0","start_s":5.22,"end_s":6.78,"text":"打开通讯录。"}
  ]
}
```

默认整段输入，单次上限为 40 分钟，实际可处理时长受内存和输出密度限制。输入和输出共用 81,920 个词元。长录音可用 `--max-segment-s 120` 等参数限制每段时长。启用切段或外部 VAD 后，每段独立生成 JSON，时间戳相对该段起点，跨段说话人编号不保证一致。若生成预算耗尽，程序报告失败，避免返回截断的 JSON。

## 测试

```bash
cmake -B build -DRS_BUILD_TESTS=ON
cmake --build build --target test_dots_scribe_mini
ctest --test-dir build -R dots_scribe_mini --output-on-failure
```

提示词来自 [Dots Studio](https://github.com/studio-dots-ai/dots.scribe/tree/main/src/dots_scribe/prompts)，时间标记和文本重复惩罚分别参考 `mini.py` 和 `mini_decoding.py`，按 Apache-2.0 许可在 C++ 中适配。
