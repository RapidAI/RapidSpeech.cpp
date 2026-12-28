// Node binding smoke test (no models needed).
//
// Verifies:
//   - the bridge module loads from a Node context
//   - all three classes are exported with the documented method names
//   - RS_TASK enum has the documented members
//   - the WASM .js loader path exists next to the bridge
//
// Run:  node tests/bindings/node/test_surface.mjs

import { createRequire } from 'node:module';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..', '..', '..');

const fails = [];
function check(name, cond, hint = '') {
  if (cond) {
    console.log(`  ok  ${name}`);
  } else {
    fails.push(`${name}${hint ? ' — ' + hint : ''}`);
    console.log(`  FAIL ${name}${hint ? ' — ' + hint : ''}`);
  }
}

// ── load bridge ──────────────────────────────────────────────────────
const bridgePath = path.join(repoRoot, 'wasm-examples', 'rapidspeech-bridge.js');
check('bridge file exists', existsSync(bridgePath), bridgePath);

const wasmJsPath = path.join(repoRoot, 'wasm-examples', 'rapidspeech-wasm.js');
const wasmBin = path.join(repoRoot, 'wasm-examples', 'rapidspeech-wasm.wasm');
check('rapidspeech-wasm.js present', existsSync(wasmJsPath));
check('rapidspeech-wasm.wasm present', existsSync(wasmBin));

const mod = require(bridgePath);
check('module.exports has RapidSpeechWASM', typeof mod.RapidSpeechWASM === 'function');
check('module.exports has RapidSpeechVAD', typeof mod.RapidSpeechVAD === 'function');
check('module.exports has RapidSpeechKWS', typeof mod.RapidSpeechKWS === 'function');
check('module.exports has RS_TASK', typeof mod.RS_TASK === 'object' && mod.RS_TASK !== null);

// ── RS_TASK enum ────────────────────────────────────────────────────
const taskKeys = ['ASR_OFFLINE', 'ASR_ONLINE', 'TTS_OFFLINE', 'TTS_ONLINE', 'T2M'];
for (const k of taskKeys) {
  check(`RS_TASK.${k} defined`, typeof mod.RS_TASK?.[k] === 'number');
}

// ── instance methods (without invoking WASM) ────────────────────────
function requireMethods(Cls, names) {
  const proto = Cls.prototype;
  for (const n of names) {
    check(`${Cls.name}.prototype.${n}`, typeof proto?.[n] === 'function');
  }
}

requireMethods(mod.RapidSpeechWASM, [
  'initAsr', 'initTts', 'free',
  'initMusic', 'initMounted', 'getAudioChannels', 'setMusicParams', 'generateMusic',
  'pushAudio', 'pushText',
  'pushReferenceAudio', 'pushReferenceText',
  'reset',
]);
requireMethods(mod.RapidSpeechVAD, [
  'free', 'reset', 'setThreshold', 'pushAudio',
  'drainSegments', 'drainFrames',
]);
requireMethods(mod.RapidSpeechKWS, [
  'free', 'reset', 'pushAudio',
]);

// wasm32 pointers above 2 GiB are returned as signed i32 by cwrap.
// Mock the heap view so the test needs only a handful of samples.
const highOffset = 0x90000000;
const music = Object.create(mod.RapidSpeechWASM.prototype);
Object.assign(music, {
  _ready: true,
  _pushMusicInput: () => 0,
  _generateMusic: async () => 0,
  _getAudioLen: () => 2,
  _getAudioPtr: () => highOffset | 0,
  _mod: { HEAPF32: {
    length: highOffset / 4 + 2,
    slice(start, end) {
      check('music PCM unsigned pointer', start === highOffset / 4 && end === start + 2);
      return Float32Array.of(0.2, -0.2);
    },
  } },
});
const samples = await music.generateMusic('piano');
check('music PCM stereo', samples.length === 2 && samples[0] > 0 && samples[1] < 0);

// ── summary ─────────────────────────────────────────────────────────
if (fails.length) {
  console.error(`\nFAIL — ${fails.length} check(s) failed:`);
  for (const f of fails) console.error(`  - ${f}`);
  process.exit(1);
}
console.log('\nAll surface checks passed.');
