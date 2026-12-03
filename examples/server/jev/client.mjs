export const sampleRate = 16000;
export const chunkSamples = 2560;

// Audio bytes passed to both transports are mono PCM16LE at 16 kHz.
export class JevClient {
    constructor(baseUrl, { WebSocket: socketClass = globalThis.WebSocket } = {}) {
        this.endpoint = new URL("/v1/audio/jev", baseUrl);
        this.socketClass = socketClass;
    }

    async info() {
        const reply = await fetch(this.endpoint);
        if (!reply.ok) throw new Error("Jev 服务不可用");
        return reply.json();
    }

    async classify(request, clips) {
        const body = new FormData();
        body.append("request", new Blob([JSON.stringify(request)], { type: "application/json" }), "request.json");
        for (const audio of clips) {
            body.append("audio", new Blob([audio], { type: "application/octet-stream" }), "audio.pcm");
        }
        const reply = await fetch(this.endpoint, { method: "POST", body });
        const result = await reply.json();
        if (!reply.ok) throw new Error(result.error || "Jev 推理失败");
        return result;
    }

    async stream(request, onStep, { onError = () => {}, url } = {}) {
        if (!url) {
            const info = await this.info();
            const target = new URL(info.ws_path, this.endpoint);
            target.protocol = this.endpoint.protocol === "https:" ? "wss:" : "ws:";
            target.port = info.ws_port;
            url = target;
        }
        if (!this.socketClass) throw new Error("Provide a WebSocket implementation");
        const socket = new this.socketClass(url);
        let ready = false;
        let settled = false;
        let closing = false;
        let resolveReady, rejectReady, resolveDone, rejectDone;
        const opened = new Promise((resolve, reject) => { resolveReady = resolve; rejectReady = reject; });
        const done = new Promise((resolve, reject) => { resolveDone = resolve; rejectDone = reject; });
        done.catch(() => {});
        const fail = error => {
            if (settled) return;
            settled = true;
            if (!ready) rejectReady(error);
            else onError(error);
            rejectDone(error);
            socket.close();
        };

        socket.addEventListener("open", () => socket.send(JSON.stringify({ type: "start", request })));
        socket.addEventListener("message", event => {
            try {
                const packet = JSON.parse(event.data);
                if (packet.type === "error") {
                    fail(new Error(packet.error));
                    return;
                }
                if (packet.type === "ready") {
                    ready = true;
                    resolveReady();
                }
                for (const step of packet.steps || []) onStep(step);
                if (packet.type === "done") {
                    settled = true;
                    resolveDone();
                    socket.close();
                }
            } catch (error) {
                fail(error);
            }
        });
        socket.addEventListener("error", () => fail(new Error("Jev WebSocket 连接失败")));
        socket.addEventListener("close", () => {
            if (!settled) fail(new Error("Jev 流式连接已断开"));
        });
        await opened;
        return {
            push(audio) {
                if (settled || closing) throw new Error("Jev 流已结束");
                socket.send(audio);
            },
            finish() {
                if (!closing && !settled) socket.send(JSON.stringify({ type: "finish" }));
                closing = true;
                return done;
            },
            close() {
                settled = true;
                resolveDone();
                socket.close();
            },
        };
    }
}
