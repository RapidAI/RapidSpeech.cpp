# AOQ 调研与本地实现路线

## 结论

文章里的 AOQ 指的是 Alibaba Cloud / Qwen Realtime 场景下的 **AI over QUIC**。公开资料把它描述为一套面向实时多模态交互的传输协议/SDK：在同一会话里承载文本、音频、视频、文件等数据，并针对弱网、高丢包、移动网络切换做优化。

目前能公开确认的是能力边界和 SDK 使用方式，不能确认完整 wire format。官方最佳实践提供的是 Android、iOS、HarmonyOS 的 AOQ SDK 集成方法；服务端、拥塞控制、帧格式、FEC/重传细节没有公开成 RFC 或开源实现。因此本仓库新增的是一个 **AOQ-like transport policy simulator**，用于复现它的工程思想，而不是兼容阿里云私有 AOQ。

## 公开资料能看出的实现形态

- 底座是 QUIC。它天然提供低握手延迟、多流复用、连接迁移、TLS 1.3 加密等能力，适合移动端实时交互。
- AOQ 在 QUIC 上做 AI 会话语义：同一 session 内有实时音视频轨、可靠控制/文件轨、模型事件轨。
- 实时轨追求 deadline，而不是绝对可靠。过期音频包重传意义很小，策略应是低延迟调度、可选冗余、过期丢弃。
- 非实时轨追求可靠到达。工具调用结果、文本事件、文件块应走可靠 stream 或 ACK/重传队列。
- 调度器是核心：弱网时要让实时轨优先获得稳定带宽，同时给可靠轨保留最小份额，避免控制事件饿死。
- 如果要支持高丢包，实时侧通常需要前向冗余、重复发送、关键帧优先、或者更低码率；可靠侧则依赖 QUIC stream 或应用层 ACK/重传。

## 本地原型

新增目标：

```bash
cmake -B build
cmake --build build --target rs-aoq-sim -j
./build/rs-aoq-sim --loss 0.30 --bandwidth-kbps 160 --data-kb 256
```

它模拟：

- 一个 20 ms cadence 的实时音频轨。
- 一个可靠数据轨，按 chunk 发送。
- 可配置丢包、带宽、RTT、jitter。
- 实时包 proactive copies，用来模拟弱网冗余。
- 可靠包 ACK 超时后的重传。
- 75/25 的实时/可靠基础带宽切分，实时未用完的预算可让给可靠轨。
- 输出实时送达率、p50/p95/p99 延迟、可靠数据完成时间、重传统计。

## 真正 QUIC 化的下一步

1. 选 QUIC 库：`msquic` 最适合 C/C++ 工程落地；`quiche` 和 `ngtcp2` 也可行但集成成本更高。
2. 会话层：定义 `session_id`、`track_id`、`event_id`、`timestamp_ms`、`deadline_ms`、`priority`。
3. 轨道映射：控制事件和文件走 QUIC stream；实时音视频优先走 QUIC DATAGRAM，如果库/网络不支持再退回 unreliable-like stream。
4. 可靠轨：用 QUIC stream 的有序可靠语义；需要跨轨同步时，额外带 `presentation_time_ms`。
5. 实时轨：用 deadline queue；过期包直接丢弃；在 loss 高时提高 copies/FEC，在拥塞时降低码率或丢非关键帧。
6. 调度：实时轨有最小带宽保证，可靠轨有最小控制带宽保证；control event 优先级高于 bulk file。
7. 与 RapidSpeech.cpp 集成：`/asr/stream`、`/asr/vad`、`/tts/stream` 的 WebSocket wire format 可以平移成 AOQ session tracks。

## 参考

- 原文章链接：https://mp.weixin.qq.com/s/zFnCF1Ei5S9ZDBcFmw-l8w
- 阿里云 Model Studio AOQ 最佳实践：https://help.aliyun.com/zh/model-studio/best-practice-aoq-omni-realtime
- QUIC RFC 9000：https://www.rfc-editor.org/rfc/rfc9000
- QUIC DATAGRAM RFC 9221：https://www.rfc-editor.org/rfc/rfc9221
