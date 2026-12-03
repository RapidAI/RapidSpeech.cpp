# RapidSpeech Realtime Transport

This module defines an AOQ-like application protocol without claiming wire
compatibility with Alibaba AOQ. The application layer uses the same Track and
Object framing regardless of the transport implementation.

## Current implementation

- `rs_realtime_protocol.h/.cpp` defines the fixed Object header, validation,
  deadline-aware scheduling, and transport statistics.
- `LoopbackTransport` provides a deterministic transport for tests.
- `XquicTransport` is an optional XQUIC adapter. It maps realtime Objects to
  QUIC DATAGRAM and reliable Objects to a QUIC stream. The application owns the
  XQUIC engine, connection, UDP event loop, and stream lifecycle.
- `WebrtcTransport` is a DataChannel bridge. `LibdatachannelPeer` is the
  optional native libdatachannel integration: it owns PeerConnection, ICE,
  SDP callbacks, and the two protocol DataChannels, then feeds their binary
  messages into `WebrtcTransport`.

The libdatachannel mapping is:

| Channel | Reliability | Use |
| --- | --- | --- |
| `rs-reliable-v1` | ordered, retransmitted | control, final results, reliable data objects |
| `rs-realtime-v1` | unordered, `maxRetransmits=0` | deadline-bound audio/video/data objects |

This adapter uses libdatachannel's C API to keep the integration small. It
does not attempt to replace WebRTC media tracks: encoded Opus/H264 RTP should
remain on separate `Track` objects when media interoperability is required.

## Object wire format

Objects use the `RSOQ` magic and network-byte-order fields:

```text
magic[4] version flags track_type delivery object_kind
track_id[4]
group_id[8] object_id[8]
timestamp_us[8] deadline_us[8]
fragment_index[2] fragment_count[2]
payload_length[4]
payload[payload_length]
```

The header is 53 bytes. A decoder rejects bad magic, unsupported versions,
invalid enum values, invalid fragment ranges, and inconsistent payload sizes.

Audio has the highest default scheduler priority, followed by video and data.
Objects whose deadline has passed are discarded before transmission. The
transport adapters do not retransmit expired realtime Objects.

## Build options

The default build has no external realtime transport dependency:

```bash
cmake -B build
cmake --build build --target test_realtime_protocol -j
ctest --test-dir build -R test_realtime_protocol --output-on-failure
```

Enable XQUIC only after installing/building XQUIC:

```bash
cmake -B build \
  -DRS_ENABLE_XQUIC=ON \
  -DRS_XQUIC_INCLUDE_DIR=/path/to/xquic/include \
  -DRS_XQUIC_LIBRARY=/path/to/libxquic.dylib
```

The browser cannot use raw XQUIC. A future WebTransport adapter must map the
same application protocol to HTTP/3 WebTransport sessions. The current
`WebrtcTransport` bridge is useful for native WebRTC integrations. A browser
can use the same DataChannel labels and reliability settings through the
standard JavaScript `RTCDataChannel` API; signaling is still application-owned.

Enable the native adapter only when libdatachannel is installed:

```bash
cmake -B build \
  -DRS_ENABLE_LIBDATACHANNEL=ON \
  -DRS_LIBDATACHANNEL_INCLUDE_DIR=/path/to/libdatachannel/include \
  -DRS_LIBDATACHANNEL_LIBRARY=/path/to/libdatachannel/libdatachannel.dylib
cmake --build build -j
```
