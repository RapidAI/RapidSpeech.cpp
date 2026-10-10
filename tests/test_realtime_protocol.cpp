#include "realtime/rs_realtime_protocol.h"
#include "realtime/rs_webrtc_transport.h"

#include <cassert>
#include <cstdint>
#include <string>
#include <utility>

using namespace rs::realtime;

namespace
{

MediaObject make_object(TrackType type, uint64_t object_id, uint64_t deadline_us,
                        size_t payload_size)
{
    MediaObject object;
    object.header.track_type = type;
    object.header.object_kind = type == TrackType::Audio ? ObjectKind::AudioFrame :
                                type == TrackType::Video ? ObjectKind::VideoFrame :
                                                           ObjectKind::DataMessage;
    object.header.track_id = static_cast<uint32_t>(type);
    object.header.object_id = object_id;
    object.header.timestamp_us = object_id * 20000;
    object.header.deadline_us = deadline_us;
    object.payload.assign(payload_size, static_cast<uint8_t>(object_id));
    return object;
}

class Observer final : public TransportObserver
{
public:
    void on_transport_object(MediaObject object) override
    {
        received = std::move(object);
        ++objects;
    }

    void on_transport_error(const std::string &message) override
    {
        error = message;
    }

    MediaObject received;
    std::string error;
    int objects = 0;
};

void test_round_trip()
{
    MediaObject source = make_object(TrackType::Audio, 7, 123456, 17);
    source.header.group_id = 3;
    source.header.fragment_index = 1;
    source.header.fragment_count = 2;
    const auto encoded = encode_object(source);
    assert(encoded.size() == k_object_header_size + source.payload.size());

    const auto decoded = decode_object(encoded.data(), encoded.size());
    assert(decoded.ok);
    assert(decoded.object.header.group_id == 3);
    assert(decoded.object.header.fragment_index == 1);
    assert(decoded.object.payload == source.payload);
}

void test_rejects_corruption()
{
    MediaObject source = make_object(TrackType::Video, 1, 0, 3);
    auto encoded = encode_object(source);
    encoded[0] = 'X';
    assert(!decode_object(encoded.data(), encoded.size()).ok);

    encoded = encode_object(source);
    encoded.pop_back();
    assert(!decode_object(encoded.data(), encoded.size()).ok);
}

void test_scheduler_deadline_and_priority()
{
    RealtimeScheduler scheduler(4);
    assert(scheduler.enqueue(make_object(TrackType::Data, 1, 0, 4), 100));
    assert(scheduler.enqueue(make_object(TrackType::Audio, 2, 500, 4), 100));
    assert(!scheduler.enqueue(make_object(TrackType::Video, 3, 50, 4), 100));

    const auto drained = scheduler.drain(2, 100, 100);
    assert(drained.size() == 2);
    assert(drained[0].header.track_type == TrackType::Audio);
    assert(drained[1].header.track_type == TrackType::Data);
    assert(scheduler.dropped_expired() == 1);
}

void test_loopback_transport()
{
    LoopbackTransport transport;
    Observer observer;
    transport.set_observer(&observer);
    assert(!transport.send_datagram(make_object(TrackType::Data, 1, 0, 1)));
    assert(transport.connect());
    assert(transport.send_datagram(make_object(TrackType::Data, 2, 0, 5)));
    assert(observer.objects == 1);
    assert(observer.received.header.object_id == 2);
    assert(transport.stats().bytes_sent > 0);
}

void test_webrtc_data_channel_bridge()
{
    std::vector<uint8_t> reliable;
    std::vector<uint8_t> unreliable;
    WebrtcDataChannelBridge bridge;
    bridge.send_reliable = [&](const uint8_t *data, size_t size) {
        reliable.assign(data, data + size);
        return true;
    };
    bridge.send_unreliable = [&](const uint8_t *data, size_t size) {
        unreliable.assign(data, data + size);
        return true;
    };

    WebrtcTransport transport(std::move(bridge));
    Observer observer;
    transport.set_observer(&observer);
    assert(transport.connect());
    assert(transport.send_reliable(make_object(TrackType::Data, 9, 0, 8)));
    assert(transport.receive_reliable(reliable.data(), reliable.size()));
    assert(observer.objects == 1);
    assert(observer.received.header.object_id == 9);
}

} // namespace

int main()
{
    test_round_trip();
    test_rejects_corruption();
    test_scheduler_deadline_and_priority();
    test_loopback_transport();
    test_webrtc_data_channel_bridge();
    return 0;
}
