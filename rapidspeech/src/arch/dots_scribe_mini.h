#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Prompts and TM2S layout from studio-dots-ai/dots.scribe (Apache-2.0),
// src/dots_scribe/prompts/*.txt and src/dots_scribe/mini.py.
namespace dots_scribe
{
inline constexpr char system_prompt[] = R"prompt(你是一个严格的多说话人语音转写器。你必须遵守输出 schema，并且只能输出合法 JSON。)prompt";
inline constexpr char user_prompt[] = R"prompt(请对给定音频执行多说话人语音转写，并严格遵守以下规则：
1. 只输出一个合法 JSON 对象；禁止 Markdown、代码块、解释、前后缀或额外字段。
2. 按每位说话人在音频中的首次可辨识发声顺序编号为 speaker_0、speaker_1、speaker_2……；同一人的编号在整段音频中必须保持一致。
3. 输出对象只能包含 speaker_count 和 segments 两个顶层字段：
   - speaker_count：非负整数，必须等于 segments 中不同 speaker 标签的数量。
   - segments：按时间顺序排列的语音片段列表。列表中的每个元素只能包含 speaker、start_s、end_s、text 四个字段，不得增加 language、confidence、translation 等字段。
4. segments 中每个元素的字段定义：
   - speaker：字符串，格式必须为 speaker_0、speaker_1、speaker_2……。同一说话人在整个音频中始终使用同一个标签。
   - start_s：该片段开始时间，单位为秒，使用数值类型，四舍五入到小数点后两位。
   - end_s：该片段结束时间，单位为秒，使用数值类型，四舍五入到小数点后两位。
   - text：该片段中可辨识的原语言文本，必须为非空字符串。
5. segments 必须按 start_s 升序排列，并满足 0 <= start_s < end_s。不同说话人的同时发声应分别输出为两个元素，时间范围允许重叠；不得为了消除重叠而修改时间戳。
6. 连续出现的同一 speaker 可以保留为多个自然语义片段。不要把不同 speaker 合并到同一个元素，也不要输出空文本片段。
7. text 保留原语言，不翻译；不要猜测听不清的内容。忽略纯音乐、环境噪声、静音和无法辨识的非语音声源。
8. segments 为空时 speaker_count 必须为 0。

正确输出示例：
{"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0.42,"end_s":2.18,"text":"你好，能听见吗？"},{"speaker":"speaker_1","start_s":2.05,"end_s":3.67,"text":"可以，听得见。"},{"speaker":"speaker_0","start_s":4.10,"end_s":5.32,"text":"那我们开始吧。"}]}
<no_think>)prompt";

// The projection graph packs prompt and timestamp embeddings before the
// audio. Return a gather index that puts each marker before its audio slot.
template <class Vocab>
std::vector<int32_t> build_prompt(const Vocab &vocab, int frames, int slots,
                                  std::vector<int32_t> &pre, std::vector<int32_t> &post)
{
    pre = vocab.tokenize(std::string("<|im_start|>system\n") + system_prompt +
                         "<|im_end|>\n<|im_start|>user\n<|audio_start|>", false);
    post = vocab.tokenize(std::string("<|audio_end|>") + user_prompt +
                          "<|im_end|>\n<|im_start|>assistant\n", false);

    std::vector<int32_t> order;
    for (int i = 0; i < (int)pre.size(); ++i) {
        order.push_back(i);
    }
    int audio = 0;
    for (int64_t time = 0; time < frames; time += 200) {
        const int index = (time * slots + frames - 1) / frames;
        if (index >= slots) {
            break;
        }
        while (audio < index) {
            order.push_back(-1 - audio++);
        }
        for (char digit : std::to_string(time / 100)) {
            order.push_back((int32_t)pre.size());
            pre.push_back(vocab.find_token_id(std::string(1, digit)));
        }
    }
    while (audio < slots) {
        order.push_back(-1 - audio++);
    }
    for (auto &row : order) {
        if (row < 0) {
            row = (int32_t)pre.size() - 1 - row;
        }
    }
    return order;
}
} // namespace dots_scribe
