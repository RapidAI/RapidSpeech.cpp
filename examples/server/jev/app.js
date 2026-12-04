import { JevClient, sampleRate, chunkSamples } from "./client.mjs";
import { mandarinSample, officialDemos, samples } from "./samples.mjs";

const byId = id => document.getElementById(id);
const client = new JevClient(location.href);
const colors = ["#6e42db", "#188176", "#bf4e75", "#2766a3", "#98601a", "#7352a6"];
const defaults = {
    choice: ["What language is spoken in the audio?", ["Mandarin Chinese", "English", "Japanese"]],
    noul: ["Is human speech active now?", ["Human speech is active.", "No human speech is active."]],
    score: ["How clear is the speech in the audio?", ["Unclear", "Somewhat clear", "Very clear"]],
};
const settings = { offline: {}, online: {} };
let mode = "offline";
let task = "choice";
let sources = [];
let selectedSample = null;
let sourceVersion = 0;
let available = false;
let active = false;
let useMic = false;
let recording = null;
let events = [];
let view = 0;
let followLatest = true;
let duration = 0;
let waveform = null;
const player = byId("player");
const stop = byId("stop");

function configuration() {
    return settings[mode][task] ||= {
        question: defaults[task][0],
        labels: [...defaults[task][1]],
        values: ["0", "1", "2"],
        mapped: false,
    };
}

function setStatus(text, error = false) {
    const status = byId("status");
    status.textContent = text;
    status.dataset.error = String(error);
}

function updateControls() {
    byId("run").disabled = active || !available;
    for (const id of ["question", "add", "mapping", "file", "microphone", "offline", "online"]) {
        byId(id).disabled = active;
    }
    for (const input of document.querySelectorAll(".task-tabs button, .criterion input, .remove, .sample-option")) {
        input.disabled = active;
    }
    byId("file").multiple = mode === "offline";
    byId("microphone").hidden = mode !== "online";
}

function renderEditor() {
    const set = configuration();
    byId("question").value = set.question;
    for (const button of document.querySelectorAll(".task-tabs button")) {
        button.setAttribute("aria-pressed", button.dataset.task === task);
    }
    byId("criteria-label").textContent = { choice: "候选答案", noul: "判断条件", score: "评分等级（从低到高）" }[task];
    byId("mapping-field").hidden = task !== "score";
    byId("mapping").checked = set.mapped;
    byId("add").hidden = task === "noul" || set.labels.length >= (task === "score" ? 10 : 64);
    const rows = set.labels.map((label, index) => {
        const row = document.createElement("div");
        row.className = "criterion";
        row.classList.toggle("fixed", task === "noul");
        row.classList.toggle("has-number", task === "score" && set.mapped);
        const input = document.createElement("input");
        input.id = "criterion-" + index;
        input.required = true;
        input.maxLength = 250;
        input.value = label;
        input.placeholder = task === "noul" ? (index === 0 ? "成立条件" : "不成立条件") : "名称或说明";
        input.setAttribute("aria-label", task === "noul" ? (index === 0 ? "成立条件" : "不成立条件") : "选项 " + (index + 1));
        input.addEventListener("input", () => { set.labels[index] = input.value; });
        row.append(input);
        if (task === "score" && set.mapped) {
            const number = document.createElement("input");
            number.type = "number";
            number.step = "any";
            number.required = true;
            number.value = set.values[index] ?? String(index);
            number.setAttribute("aria-label", "等级 " + (index + 1) + " 的分值");
            number.addEventListener("input", () => { set.values[index] = number.value; });
            row.append(number);
        }
        if (task !== "noul") {
            const remove = document.createElement("button");
            remove.className = "remove";
            remove.type = "button";
            remove.textContent = "×";
            remove.hidden = set.labels.length <= 2;
            remove.setAttribute("aria-label", "移除选项 " + (index + 1));
            remove.addEventListener("click", () => {
                set.labels.splice(index, 1);
                set.values.splice(index, 1);
                renderEditor();
            });
            row.append(remove);
        }
        return row;
    });
    byId("criteria").replaceChildren(...rows);
    updateControls();
}

function renderSamples() {
    const options = mode === "offline" ? samples.offline.filter(sample => sample.task === task) : samples.online;
    byId("sample-source").href = officialDemos + (mode === "offline" ? "#full-clip-demos" : "#streaming");
    byId("samples").replaceChildren(...options.map(sample => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "sample-option";
        button.dataset.sample = sample.id;
        button.disabled = active;
        button.setAttribute("aria-pressed", sample === selectedSample && sample.task === task);
        const title = document.createElement("strong");
        title.textContent = sample.title;
        const dataset = document.createElement("small");
        dataset.textContent = sample.dataset;
        button.append(title, dataset);
        button.addEventListener("click", () => selectSample(sample));
        return button;
    }));
}

function selectSample(sample) {
    task = sample.task;
    settings[mode][task] = {
        question: sample.question,
        labels: [...sample.labels],
        values: sample.labels.map((_, index) => String(sample.values?.[index] ?? index)),
        mapped: Boolean(sample.values),
        choiceLabelsOnly: task === "choice" && sample !== mandarinSample,
    };
    setSources(sample.audio.map(source => ({ ...source })), sample);
    renderEditor();
}

function currentRequest() {
    const set = configuration();
    const labels = set.labels.map(value => value.trim());
    if (!set.question.trim() || labels.some(label => !label)) throw new Error("请填写问题和所有选项。");
    if (task !== "noul" && new Set(labels).size !== labels.length) throw new Error("选项必须互不相同。");
    const request = { task, question: set.question.trim(), criteria: labels };
    if (task === "choice" && set.choiceLabelsOnly) {
        request.criteria = Object.fromEntries(labels.map(label => [label, null]));
    }
    if (task === "noul") request.criteria = { true: labels[0], false: labels[1] };
    if (task === "score" && set.mapped) {
        request.score_values = labels.map((_, index) => Number(set.values[index] ?? index));
        if (request.score_values.some((number, index, values) => !Number.isFinite(number) || (index > 0 && number <= values[index - 1]))) {
            throw new Error("评分映射必须从低到高严格递增。");
        }
    }
    if (mode === "online") request.pad_final_chunk = true;
    else if (sources.some(source => source.role)) request.audio_roles = sources.map(source => source.role ?? "input");
    return request;
}

function getCanvas(canvas) {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return null;
    const ratio = devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
        canvas.width = Math.round(width * ratio);
        canvas.height = Math.round(height * ratio);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
}

function drawWaveform() {
    const canvas = getCanvas(byId("waveform"));
    if (!canvas) return;
    const { ctx, width, height } = canvas;
    ctx.fillStyle = "#5d4a76";
    ctx.fillRect(12, height / 2, width - 24, 1);
    if (!waveform) return;
    const progress = duration > 0 ? (active && mode === "online" ? events.at(-1)?.time_seconds || 0 : player.currentTime) / duration : 0;
    const columns = Math.min(Math.floor((width - 24) / 3), waveform.length);
    for (let i = 0; i < columns; i++) {
        const start = Math.floor(i * waveform.length / columns);
        const end = Math.floor((i + 1) * waveform.length / columns);
        let peak = 0;
        for (let j = start; j < end; j++) peak = Math.max(peak, Math.abs(waveform[j]));
        const bar = Math.max(2, Math.min(1, peak * 1.35) * (height - 15));
        ctx.fillStyle = i / columns < progress ? "#e2c9ff" : "#9977d7";
        ctx.fillRect(12 + i * (width - 24) / columns, (height - bar) / 2, 2, bar);
    }
}

function answerEntries(answer) {
    if (answer.type === "noul") return [["成立", answer.noul], ["不成立", 1 - answer.noul]];
    return Object.entries(answer.probabilities).map(([name, p]) => [answer.legend?.[name] ?? name, p]);
}

function showAnswer(response, scoreLevel) {
    const answer = Object.values(response.answers)[0];
    const summary = document.createElement("p");
    summary.className = "answer";
    if (answer.type === "choice") summary.textContent = answer.choice;
    if (answer.type === "noul") summary.textContent = "成立概率 " + (answer.noul * 100).toFixed(1) + "%";
    if (answer.type === "score") {
        const level = scoreLevel === undefined ? "" : " · " + answer.legend[scoreLevel];
        const mapped = answer.mapped_score === undefined ? "" : " · 映射分值 " + answer.mapped_score.toFixed(2);
        summary.textContent = "期望等级 " + answer.score.toFixed(2) + level + mapped;
    }
    const bars = answerEntries(answer).map(([label, p], index) => {
        const row = document.createElement("div");
        row.className = "bar-row";
        const name = document.createElement("span");
        name.textContent = label;
        const track = document.createElement("span");
        track.className = "bar-track";
        const fill = document.createElement("span");
        fill.className = "bar-fill";
        fill.style.width = (p * 100) + "%";
        fill.style.background = colors[index % colors.length];
        track.append(fill);
        const value = document.createElement("strong");
        value.textContent = (p * 100).toFixed(1) + "%";
        row.append(name, track, value);
        return row;
    });
    byId("decision").replaceChildren(summary, ...bars);
}

function showMetrics(metrics = {}) {
    const format = (value, digits, suffix) => Number.isFinite(value) ? value.toFixed(digits) + suffix : "—";
    byId("audio-seconds").textContent = format(metrics.audio_seconds, 2, " s");
    byId("inference-ms").textContent = format(metrics.inference_ms, 1, " ms");
    byId("rtf").textContent = format(metrics.rtf, 3, "×");
    byId("first-ms").textContent = format(metrics.first_result_ms, 1, " ms");
    byId("chunk-ms").textContent = format(metrics.chunk_ms, 1, " ms");
}

function clearResults() {
    events = [];
    view = 0;
    followLatest = true;
    showMetrics();
    byId("timeline").hidden = true;
    byId("first-metric").hidden = mode !== "online";
    byId("chunk-metric").hidden = mode !== "online";
    const placeholder = document.createElement("p");
    placeholder.className = "empty";
    placeholder.textContent = "开始推理后，这里会显示判定结果。";
    byId("decision").replaceChildren(placeholder);
    setStatus("等待推理");
}

function drawChart() {
    const canvas = getCanvas(byId("chart"));
    if (!canvas || !events.length) return;
    const { ctx, width, height } = canvas;
    const span = Math.max(events.at(-1).time_seconds, recording ? 0 : duration, 0.16);
    const x = time => 33 + time / span * (width - 45);
    const y = p => height - 15 - p * (height - 28);
    ctx.font = "10px monospace";
    for (const level of [0, .5, 1]) {
        ctx.fillStyle = "#665871";
        ctx.fillText(Math.round(level * 100) + "%", 4, y(level) + 3);
        ctx.fillStyle = "#e5d9f5";
        ctx.fillRect(33, y(level), width - 45, 1);
    }
    const distributions = events.map(step => answerEntries(Object.values(step.response.answers)[0]));
    for (let i = 0; i < distributions[0].length; i++) {
        ctx.beginPath();
        ctx.strokeStyle = colors[i % colors.length];
        ctx.lineWidth = 2;
        events.forEach((step, index) => {
            const position = [x(step.time_seconds), y(distributions[index][i][1])];
            if (index === 0) ctx.moveTo(...position);
            else ctx.lineTo(...position);
        });
        ctx.stroke();
        ctx.fillStyle = ctx.strokeStyle;
        ctx.beginPath();
        ctx.arc(x(events[view].time_seconds), y(distributions[view][i][1]), 3, 0, 2 * Math.PI);
        ctx.fill();
    }
}

function selectStep(index) {
    view = index;
    const step = events[view];
    byId("seek-result").value = index;
    byId("cursor-time").textContent = step.time_seconds.toFixed(2) + " s";
    showAnswer(step.response, step.score_level);
    drawChart();
}

function onStep(step) {
    events.push(step);
    showMetrics(step.metrics);
    byId("timeline").hidden = false;
    byId("seek-result").max = events.length - 1;
    if (events.length === 1) {
        const entries = answerEntries(Object.values(step.response.answers)[0]);
        byId("legend").replaceChildren(...entries.map(([name], index) => {
            const item = document.createElement("span");
            item.textContent = name;
            item.style.setProperty("--series", colors[index % colors.length]);
            return item;
        }));
    }
    if (followLatest) selectStep(events.length - 1);
    else drawChart();
    drawWaveform();
}

function pcm16(samples) {
    const buffer = new ArrayBuffer(samples.length * 2);
    const bytes = new DataView(buffer);
    samples.forEach((sample, i) => bytes.setInt16(i * 2, Math.max(-32768, Math.min(32767, Math.round(sample * 32768))), true));
    return buffer;
}

async function decodeSource(source) {
    if (!source.pcm) source.pcm = (async () => {
        let data;
        if (source.file) {
            data = await source.file.arrayBuffer();
        } else {
            const response = await fetch(source.url);
            if (!response.ok) throw new Error("HTTP " + response.status);
            data = await response.arrayBuffer();
        }
        const context = new AudioContext({ sampleRate });
        try {
            const decoded = await context.decodeAudioData(data);
            const mono = new Float32Array(decoded.length);
            for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
                decoded.getChannelData(channel).forEach((value, index) => { mono[index] += value / decoded.numberOfChannels; });
            }
            return mono;
        } finally {
            await context.close();
        }
    })().catch(error => {
        source.pcm = null;
        throw new Error("无法读取音频 " + source.name + "。", { cause: error });
    });
    return source.pcm;
}

function previewSource() {
    const version = ++sourceVersion;
    byId("microphone").classList.toggle("active", useMic);
    byId("players").hidden = useMic;
    player.src = sources[0].url;
    player.setAttribute("aria-label", sources[0].name);
    const second = byId("second-player");
    second.hidden = !sources[1];
    if (sources[1]) {
        second.src = sources[1].url;
        second.setAttribute("aria-label", sources[1].name);
    } else {
        second.removeAttribute("src");
    }
    byId("source-name").textContent = useMic ? "麦克风 · 16 kHz 单声道" : sources.map(source => source.name).join(" + ");
    waveform = null;
    duration = 0;
    drawWaveform();
    if (!useMic) decodeSource(sources[0]).then(samples => {
        if (sourceVersion !== version || useMic) return;
        waveform = samples;
        duration = samples.length / sampleRate;
        drawWaveform();
    }).catch(error => {
        if (sourceVersion === version) setStatus(error.message, true);
    });
}

function setSources(next, sample = null) {
    for (const source of sources) {
        if (source.file && !next.includes(source)) URL.revokeObjectURL(source.url);
    }
    sources = next;
    selectedSample = sample;
    for (const button of byId("samples").children) {
        button.setAttribute("aria-pressed", button.dataset.sample === sample?.id);
    }
    useMic = false;
    clearResults();
    previewSource();
}

async function streamFile(session, samples) {
    const start = performance.now();
    for (let offset = 0; offset < samples.length; offset += chunkSamples) {
        const end = Math.min(offset + chunkSamples, samples.length);
        const delay = start + end / sampleRate * 1000 - performance.now();
        if (delay > 0) await new Promise(resolve => setTimeout(resolve, delay));
        session.push(pcm16(samples.subarray(offset, end)));
    }
    await session.finish();
}

async function streamMic(session, state) {
    let input, context;
    try {
        input = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
        context = new AudioContext({ sampleRate });
        await context.audioWorklet.addModule("./microphone.js");
        const capture = new AudioWorkletNode(context, "jev-microphone", { channelCount: 1, channelCountMode: "explicit" });
        const source = context.createMediaStreamSource(input);
        const mute = context.createGain();
        mute.gain.value = 0;
        source.connect(capture).connect(mute).connect(context.destination);
        await context.resume();
        waveform = null;
        duration = 0;
        recording = state;
        setStatus("正在录音并推理");
        stop.hidden = false;
        await new Promise((resolve, reject) => {
            state.fail = reject;
            capture.port.onmessage = event => {
                if (event.data === "done") {
                    resolve();
                    return;
                }
                try {
                    if (event.data.length) {
                        waveform = event.data;
                        drawWaveform();
                        session.push(pcm16(event.data));
                    }
                } catch (error) {
                    reject(error);
                }
            };
            stop.onclick = () => {
                stop.hidden = true;
                setStatus("正在完成最后一块");
                capture.port.postMessage("finish");
            };
        });
        await session.finish();
    } finally {
        recording = null;
        stop.hidden = true;
        input?.getTracks().forEach(track => track.stop());
        if (context && context.state !== "closed") await context.close();
    }
}

byId("question").addEventListener("input", event => { configuration().question = event.target.value; });
byId("mapping").addEventListener("change", event => { configuration().mapped = event.target.checked; renderEditor(); });
byId("add").addEventListener("click", () => {
    const set = configuration();
    set.values.push(String(set.labels.length));
    set.labels.push("");
    renderEditor();
    byId("criterion-" + (set.labels.length - 1)).focus();
});
for (const button of document.querySelectorAll(".task-tabs button")) {
    button.addEventListener("click", () => {
        task = button.dataset.task;
        clearResults();
        renderEditor();
        renderSamples();
    });
}
for (const name of ["offline", "online"]) {
    byId(name).addEventListener("click", () => {
        if (mode === name) return;
        mode = name;
        task = mode === "online" ? "noul" : "choice";
        byId("offline").setAttribute("aria-pressed", mode === "offline");
        byId("online").setAttribute("aria-pressed", mode === "online");
        if (selectedSample) {
            selectSample(mode === "offline" ? mandarinSample : samples.online[0]);
        } else {
            setSources(mode === "online" ? sources.slice(0, 1) : sources);
            renderEditor();
        }
        renderSamples();
    });
}
byId("file").addEventListener("change", event => {
    const files = [...event.target.files];
    event.target.value = "";
    if (files.length > (mode === "offline" ? 2 : 1)) {
        setStatus("请选择允许数量的音频文件。", true);
        return;
    }
    if (files.length) setSources(files.map(file => ({ name: file.name, url: URL.createObjectURL(file), file })));
});
byId("microphone").onclick = () => {
    useMic = true;
    selectedSample = null;
    renderSamples();
    clearResults();
    previewSource();
};
byId("seek-result").oninput = event => {
    followLatest = Number(event.target.value) === events.length - 1;
    selectStep(Number(event.target.value));
};
player.addEventListener("timeupdate", drawWaveform);
new ResizeObserver(() => { drawWaveform(); drawChart(); }).observe(byId("waveform"));

byId("editor").addEventListener("submit", async event => {
    event.preventDefault();
    if (active || !available) return;
    let session;
    const state = {};
    clearResults();
    active = true;
    updateControls();
    try {
        const request = currentRequest();
        setStatus(useMic ? "正在连接流式推理" : "正在读取音频");
        if (mode === "offline") {
            const clips = await Promise.all(sources.map(decodeSource));
            setStatus("模型推理中");
            const result = await client.classify(request, clips.map(pcm16));
            showMetrics(result.metrics);
            showAnswer(result);
            setStatus("推理完成");
        } else {
            const samples = useMic ? null : await decodeSource(sources[0]);
            if (useMic && !navigator.mediaDevices?.getUserMedia) throw new Error("当前页面无法访问麦克风。");
            session = await client.stream(request, onStep, { onError: error => state.fail?.(error) });
            if (useMic) await streamMic(session, state);
            else {
                setStatus("正在按 160 ms 分块推理");
                await streamFile(session, samples);
            }
            setStatus(`推理完成 · ${events.length} 个分块`);
        }
    } catch (error) {
        setStatus(error.message || "推理失败", true);
    } finally {
        session?.close();
        active = false;
        updateControls();
    }
});

selectSample(mandarinSample);
renderSamples();
client.info().then(() => {
    available = true;
    byId("connection").dataset.state = "ready";
    byId("connection").lastChild.textContent = " 本地模型已连接";
    updateControls();
}).catch(error => {
    byId("connection").dataset.state = "error";
    byId("connection").lastChild.textContent = " 本地模型未连接";
    setStatus(error.message, true);
});
