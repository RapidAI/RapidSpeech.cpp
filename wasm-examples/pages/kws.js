/**
 * KWS (wake-word) page — microphone capture → SenseVoice CTC → keyword trie.
 *
 * Pipeline:
 *   1. User pastes a tokenized keywords.txt blob (use scripts/sensevoice_tokenize.py
 *      to convert phrases → token ids).
 *   2. Load Model: fetch SenseVoice GGUF, init RapidSpeechKWS with the keywords.
 *   3. Start: AudioWorklet/ScriptProcessor pushes 16 kHz mono PCM into the engine.
 *      A 200 ms timer drains hits via kws.poll() and appends each one to the log.
 *
 * Exposes window.RSPageKws.init({ root, createInstance }).
 */
(function () {
  const { formatTime, escapeHtml, statusSetter, makeDownloadProgress } = window.RSUtils;
  const SAMPLE_RATE = 16000;

  function $(root, id) { return root.querySelector(`[data-id="${id}"]`); }

  async function init({ root, createInstance }) {
    const els = {
      modelUrl:      $(root, 'model-url'),
      nThreads:      $(root, 'n-threads'),
      keywords:      $(root, 'keywords'),
      windowMs:      $(root, 'window-ms'),
      hopMs:         $(root, 'hop-ms'),
      debounceMs:    $(root, 'debounce-ms'),
      threshold:     $(root, 'threshold'),
      thresholdVal:  $(root, 'threshold-val'),
      loadBtn:       $(root, 'load-btn'),
      status:        $(root, 'status'),
      progress:      $(root, 'progress-container'),
      progressBar:   $(root, 'progress-bar'),
      progressInfo:  $(root, 'progress-info'),
      startBtn:      $(root, 'start-btn'),
      stopBtn:       $(root, 'stop-btn'),
      clearBtn:      $(root, 'clear-btn'),
      info:          $(root, 'info'),
      hits:          $(root, 'hits'),
    };

    const setStatus = statusSetter(els.status);

    let mod = null;
    let kws = null;
    let audioCtx = null;
    let mediaStream = null;
    let workletNode = null;
    let scriptNode  = null;
    let running = false;
    let pollTimer = null;
    let hitCount = 0;

    els.threshold.addEventListener('input', () => {
      els.thresholdVal.textContent = parseFloat(els.threshold.value).toFixed(2);
    });
    els.thresholdVal.textContent = parseFloat(els.threshold.value).toFixed(2);

    els.loadBtn.addEventListener('click', loadModel);
    els.startBtn.addEventListener('click', startMic);
    els.stopBtn.addEventListener('click', stopMic);
    els.clearBtn.addEventListener('click', clearHits);
    window.addEventListener('beforeunload', stopMic);

    async function loadModel() {
      const url = els.modelUrl.value.trim();
      const keywords = els.keywords.value;
      if (!url) { setStatus('Please enter a SenseVoice model URL.', 'error'); return; }
      if (!keywords.trim()) { setStatus('Paste at least one keyword line.', 'error'); return; }

      setStatus('Downloading model...', 'loading');
      els.loadBtn.disabled = true;
      els.progress.style.display = 'block';

      try {
        // Each tab owns its own MODULARIZE'd Emscripten module so KWS can
        // coexist with whatever the asr/tts tabs have loaded.
        if (!mod) {
          const inst = await createInstance();
          mod = inst._mod;
        }
        if (kws) { try { kws.free(); } catch {} kws = null; }
        kws = new window.RapidSpeechKWS(mod);

        const onProg = makeDownloadProgress(els.progressBar, els.progressInfo);
        await kws.load(url, keywords, {
          nThreads:         parseInt(els.nThreads.value, 10) || 2,
          windowMs:         parseInt(els.windowMs.value, 10) || 1600,
          hopMs:            parseInt(els.hopMs.value,    10) || 200,
          debounceMs:       parseInt(els.debounceMs.value,10) || 1500,
          defaultThreshold: parseFloat(els.threshold.value) || 0,
        }, onProg);

        els.progress.style.display = 'none';
        els.startBtn.disabled = false;
        setStatus(`Ready — ${kws.archName} @ ${kws.sampleRate}Hz`, 'ready');
        els.info.textContent = `${kws.archName} | ${kws.sampleRate} Hz`;
      } catch (err) {
        setStatus('Failed: ' + err.message, 'error');
        els.progress.style.display = 'none';
        if (kws) { try { kws.free(); } catch {} kws = null; }
      } finally {
        els.loadBtn.disabled = false;
      }
    }

    async function startMic() {
      if (running || !kws || !kws.isReady) return;
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          audio: { channelCount: 1, sampleRate: { ideal: SAMPLE_RATE },
                   echoCancellation: true, noiseSuppression: true }
        });
      } catch {
        setStatus('Microphone access denied.', 'error');
        return;
      }

      audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: SAMPLE_RATE });
      if (audioCtx.audioWorklet) {
        await startWithAudioWorklet();
      } else {
        startWithScriptProcessor();
      }

      kws.reset();
      running = true;
      els.startBtn.disabled = true;
      els.stopBtn.disabled  = false;
      setStatus('Listening — say a wake word...', 'listening');

      // Drain hits at half the hop interval so we never lag behind.
      const hopMs = parseInt(els.hopMs.value, 10) || 200;
      const drainMs = Math.max(50, Math.floor(hopMs / 2));
      pollTimer = setInterval(drainHits, drainMs);
    }

    function startWithScriptProcessor() {
      const source = audioCtx.createMediaStreamSource(mediaStream);
      scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
      scriptNode.onaudioprocess = (event) => {
        if (!running) return;
        feed(event.inputBuffer.getChannelData(0));
      };
      source.connect(scriptNode);
      scriptNode.connect(audioCtx.destination);
    }

    async function startWithAudioWorklet() {
      const workletCode = `
        class RSKwsProcessor extends AudioWorkletProcessor {
          process(inputs) {
            const input = inputs[0];
            if (input && input.length > 0) this.port.postMessage(input[0]);
            return true;
          }
        }
        registerProcessor('rs-kws-processor', RSKwsProcessor);
      `;
      const blob = new Blob([workletCode], { type: 'application/javascript' });
      const url = URL.createObjectURL(blob);
      await audioCtx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);

      workletNode = new AudioWorkletNode(audioCtx, 'rs-kws-processor');
      workletNode.port.onmessage = (event) => {
        if (!running) return;
        feed(event.data);
      };
      const source = audioCtx.createMediaStreamSource(mediaStream);
      source.connect(workletNode);
      workletNode.connect(audioCtx.destination);
    }

    function feed(buffer) {
      let pcm = buffer;
      if (audioCtx && audioCtx.sampleRate !== SAMPLE_RATE) {
        const ratio = audioCtx.sampleRate / SAMPLE_RATE;
        const outLen = Math.floor(buffer.length / ratio);
        const tmp = new Float32Array(outLen);
        for (let i = 0; i < outLen; ++i) tmp[i] = buffer[Math.floor(i * ratio)] || 0;
        pcm = tmp;
      }
      kws.pushAudio(pcm);
    }

    function drainHits() {
      if (!kws || !kws.isReady) return;
      let hits;
      try { hits = kws.poll(); }
      catch (err) { console.error('kws.poll() failed', err); return; }
      for (const h of hits) appendHit(h);
    }

    function appendHit(h) {
      ++hitCount;
      const line = document.createElement('div');
      line.className = 'transcript-line';
      const t = formatTime(h.time_s);
      const prob = (typeof h.avg_prob === 'number') ? h.avg_prob.toFixed(3) : '?';
      line.innerHTML =
        `<span class="timestamp">[#${hitCount} t=${t}]</span> ` +
        `<span class="tag tag-llm">HIT</span> ` +
        `<span>${escapeHtml(h.phrase)}</span> ` +
        `<span class="vad-info">avg_prob=${prob}</span>`;
      els.hits.appendChild(line);
      els.hits.scrollTop = els.hits.scrollHeight;
    }

    function stopMic() {
      if (!running) return;
      running = false;
      els.startBtn.disabled = false;
      els.stopBtn.disabled  = true;
      if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
      if (workletNode) { try { workletNode.disconnect(); } catch {} workletNode = null; }
      if (scriptNode)  { try { scriptNode.disconnect();  } catch {} scriptNode  = null; }
      if (mediaStream) { mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }
      if (audioCtx && audioCtx.state !== 'closed') { audioCtx.close().catch(() => {}); audioCtx = null; }
      setStatus('Stopped.', 'idle');
    }

    function clearHits() {
      els.hits.innerHTML = '';
      hitCount = 0;
    }
  }

  window.RSPageKws = { init };
})();
