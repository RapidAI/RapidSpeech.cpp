#pragma once

#include "arch/audio_jev.h"
#include "rs_json.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace rs {

struct JevRequest
{
    JevHead head;
    std::string task, question_id, prompt;
    std::vector<std::string> labels;
    std::vector<double> score_values;
    bool pad_final = false;
};

RS_API JevRequest parse_jev_request(const rsjson::Value &data, size_t audio_count, bool streaming);
RS_API rsjson::Value classify_jev(JevModel &model, const JevRequest &request,
                                 const std::vector<std::vector<float>> &clips);

class RS_API JevStream
{
public:
    JevStream(JevModel &model, JevRequest request);
    rsjson::Value push(const float *samples, size_t count);
    rsjson::Value finish();
    size_t remaining_samples() const { return (limit_ - steps_) * chunk_.size() - used_; }

private:
    rsjson::Value step(size_t valid);

    JevModel &model_;
    JevRequest request_;
    std::unique_ptr<JevSequence> sequence_;
    std::vector<int32_t> tokens_;
    std::vector<float> chunk_;
    size_t limit_ = 0, used_ = 0, steps_ = 0, samples_ = 0;
    int32_t marker_ = 0;
    double total_ms_ = 0, first_ms_ = 0;
    bool closed_ = false;
};

} // namespace rs
