class JevMicrophone extends AudioWorkletProcessor {
    constructor() {
        super();
        this.chunk = new Float32Array(2560);
        this.used = 0;
        this.finished = false;
        this.port.onmessage = ({ data }) => {
            if (data === "finish" && !this.finished) {
                this.finished = true;
                if (this.used) this.port.postMessage(this.chunk.slice(0, this.used));
                this.port.postMessage("done");
            }
        };
    }

    process(inputs) {
        if (this.finished) return false;
        const audio = inputs[0]?.[0];
        if (audio) {
            for (const sample of audio) {
                this.chunk[this.used++] = sample;
                if (this.used === this.chunk.length) {
                    this.port.postMessage(this.chunk);
                    this.used = 0;
                }
            }
        }
        return true;
    }
}

registerProcessor("jev-microphone", JevMicrophone);
