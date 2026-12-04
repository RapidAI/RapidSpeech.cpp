export const officialDemos = "https://qwenaudio.github.io/qwen-audio-jev/";

function officialAudio(id, name, index = 0, role = "input") {
    return { name, url: new URL(`audio/${id}_audio${index}.wav`, officialDemos).href, role };
}

export const mandarinSample = {
    id: "mandarin",
    title: "普通话新闻",
    dataset: "内置音频",
    task: "choice",
    question: "What language is spoken in the audio?",
    labels: ["Mandarin Chinese", "English", "Japanese"],
    audio: [{ name: "普通话新闻", url: "./sample.wav" }],
};

export const samples = {
    offline: [
        mandarinSample,
        {
            id: "scene", title: "声学场景", dataset: "CochlScene", task: "choice",
            question: "Listen to the audio and identify the acoustic scene?",
            labels: ["bus", "cafe", "car", "crowdedindoor", "elevator", "kitchen", "park",
                "residentialarea", "restaurant", "restroom", "street", "subway", "subwaystation"],
            audio: [officialAudio("C02", "声学场景录音")],
        },
        {
            id: "emotion", title: "语音情感", dataset: "MELD", task: "choice",
            question: "Listen to the audio and identify the emotion of the speaker?",
            labels: ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"],
            audio: [officialAudio("C07", "对话片段")],
        },
        {
            id: "instrument", title: "乐器类别", dataset: "NSynth", task: "choice",
            question: "Listen to the audio and identify the instrument family?",
            labels: ["bass", "brass", "flute", "guitar", "keyboard", "mallet", "organ", "reed", "string", "vocal"],
            audio: [officialAudio("C12", "单音乐器录音")],
        },
        {
            id: "command", title: "语音指令", dataset: "Speech Commands v2", task: "choice",
            question: "Which command word is spoken? Choose silence if no speech is present, or unknown for a word outside the ten target commands.",
            labels: ["down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes", "silence", "unknown"],
            audio: [officialAudio("C14", "英文指令录音")],
        },
        {
            id: "overlap", title: "重叠语音", dataset: "AMI", task: "noul",
            question: "Does this audio contain at least 0.2 seconds of two or more distinct speakers uttering words simultaneously?",
            labels: ["Yes.", "No."],
            audio: [officialAudio("N01", "会议录音")],
        },
        {
            id: "speaker", title: "说话人验证", dataset: "VoxCeleb1-O", task: "noul",
            question: "Are the recordings spoken by the same person?",
            labels: ["Same speaker.", "Different speakers."],
            audio: [officialAudio("N07", "参考录音", 0, "reference"),
                officialAudio("N07", "对比录音", 1, "comparison")],
        },
        {
            id: "turn", title: "话轮结束", dataset: "Smart Turn v3.2", task: "noul",
            question: "Has the speaker finished their current conversational turn by the end of this audio?",
            labels: ["The speaker has finished their turn.", "The speaker has not finished their turn."],
            audio: [officialAudio("N06", "话轮录音")],
        },
        {
            id: "quality", title: "整体音质", dataset: "NISQA", task: "score",
            question: "Rate the overall perceptual speech quality on a scale from 1 to 5.",
            labels: ["Very poor", "Poor", "Fair", "Good", "Excellent"],
            values: [1, 2, 3, 4, 5],
            audio: [officialAudio("S05", "音质评分录音")],
        },
        {
            id: "pronunciation", title: "发音准确度", dataset: "SpeechOcean762", task: "score",
            question: 'Rate the pronunciation accuracy of this non-native English utterance on a scale from 1 to 10. Reference text: "Dora can see the sheep."',
            labels: Array.from({ length: 10 }, (_, index) => `Pronunciation rating ${index + 1}`),
            values: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            audio: [officialAudio("S06", "英文发音录音")],
        },
    ],
    online: [
        {
            id: "vad", title: "语音活动检测", dataset: "AISHELL-4", task: "noul",
            question: "Is human speech active now?",
            labels: ["Speech is active.", "No speech is active."],
            audio: [officialAudio("T01", "语音与停顿录音")],
        },
        {
            id: "snr", title: "滚动信噪比", dataset: "Rolling SNR", task: "score",
            question: "Score speech SNR over the past 1.28 seconds in ten levels 0 to 9.\nSNR boundaries in dB, from 0 to 9: -10, -5, 0, 5, 10, 15, 20, 25, 30.",
            labels: Array.from({ length: 10 }, (_, index) => `SNR level ${index}`),
            audio: [officialAudio("T02", "信噪比变化录音")],
        },
    ],
};
