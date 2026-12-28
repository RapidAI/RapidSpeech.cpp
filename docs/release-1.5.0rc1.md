# RapidSpeech.cpp v1.5.0rc1 · 让会议录音回答“谁在什么时候说了什么”

把一段多人会议录音交给 RapidSpeech，拿回带说话人标签、时间戳和正文的 JSON。你可以按发言人整理记录，也可以从一句话跳回原始录音。实验性的 [dots.scribe-mini](https://github.com/RapidAI/RapidSpeech.cpp/blob/v1.5.0rc1/docs/dots_scribe_mini.md) 在本地完成转写，音频无需上传。

**录音还没结束，也能开始判断。** [Qwen-Audio Jev Tiny](https://github.com/RapidAI/RapidSpeech.cpp/blob/v1.5.0rc1/docs/audio-jev.md) 支持整段和流式音频。给它几个候选语言，让它判断录音里说的是哪一种，或在麦克风输入时持续判断有没有人在说话。批量处理录音时，服务端可以将并发请求合并到同一批 CUDA 计算中。

**更多接入方式。** 新增原生 Rust 绑定和示例。语音合成新增 M5-TTS，音乐生成新增 YuE2，底层 ggml 升级至 1.1.1。

---

**RapidSpeech.cpp v1.5.0rc1 · Who spoke, when, and what did they say?**

Turn a meeting recording into timestamped JSON with speaker labels and text. With experimental dots.scribe-mini support, you can group remarks by speaker or jump back to a specific moment while keeping audio on your device.

Qwen-Audio Jev Tiny can classify a complete recording or make decisions as audio arrives. Try identifying the spoken language from a list of choices, or ask whether someone is speaking as microphone audio comes in. The server can batch concurrent offline requests on CUDA.

This release also adds native Rust bindings and examples, M5-TTS speech synthesis, and YuE2 music generation. The runtime now uses ggml 1.1.1.


### 验证范围 / Validation

候选版在 RTX 4090 Laptop 上完成测试。Python 36 项测试全部通过，另在 CUDA 上验证了 SenseVoice 转写、OmniVoice 合成和 Jev 离线及流式判断。跨平台安装包、多人转写和音乐生成仍待完整验证。

Tested on an RTX 4090 Laptop GPU with Python 3.9 and CUDA 12.4. All 36 Python tests passed. Additional CUDA smoke tests covered SenseVoice, OmniVoice and Jev. Cross-platform wheels, multi-speaker transcription and music generation still need end-to-end verification.

[Full changelog](https://github.com/RapidAI/RapidSpeech.cpp/compare/v1.4.3...v1.5.0rc1)
