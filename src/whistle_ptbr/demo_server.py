"""Local web app for live microphone testing of `whistle-ptbr.cact`.

Serves an interactive HTML/JS UI at http://127.0.0.1:8765 that records directly
from the browser microphone into 16 kHz mono PCM16 WAV (or accepts uploaded audio
files) and runs `whistle-ptbr.cact` side-by-side with optional `faster-whisper`
baselines on CPU.

Usage:
    $env:PYTHONPATH = "src"
    .venv\\Scripts\\python.exe -m whistle_ptbr.demo_server --port 8765
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("CACTUS_TELEMETRY", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cactus
import numpy as np
import soundfile as sf
import soxr
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACT = ROOT / "exports" / "whistle-ptbr.cact"
TARGET_SR = 16000

_MODEL_LOCK = threading.Lock()
_WHISPER_CACHE: dict[str, WhisperModel] = {}
_CACT_PATH: str = str(DEFAULT_CACT)


def _get_whisper(size: str) -> WhisperModel:
    if size not in _WHISPER_CACHE:
        _WHISPER_CACHE[size] = WhisperModel(size, device="cpu", compute_type="int8")
    return _WHISPER_CACHE[size]


def _decode_to_16k_wav(raw_bytes: bytes) -> tuple[str, np.ndarray, float]:
    """Decode uploaded WAV/MP3/FLAC/OGG bytes to a temp 16 kHz mono PCM16 WAV."""
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=-1)
    if sr != TARGET_SR:
        data = soxr.resample(data, sr, TARGET_SR, quality="HQ").astype(np.float32)
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    if peak > 1.0:
        data = data / peak
    dur = len(data) / float(TARGET_SR)

    pcm = np.clip(np.round(data * 32767.0), -32768, 32767).astype(np.int16)
    fd, tmp_path = tempfile.mkstemp(prefix="whistle_mic_", suffix=".wav")
    os.close(fd)
    with wave.open(tmp_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm.tobytes())
    return tmp_path, data, dur


def _run_transcribe(raw_bytes: bytes, lang: str, compare_tiny: bool, compare_base: bool) -> dict:
    tmp_wav, audio_f32, dur = _decode_to_16k_wav(raw_bytes)
    try:
        results = []
        with _MODEL_LOCK:
            # 1. whistle-ptbr.cact
            kwargs = {"weights": _CACT_PATH}
            if lang and lang != "auto":
                kwargs["language"] = lang
            t0 = time.perf_counter()
            out = cactus.transcribe(tmp_wav, **kwargs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            results.append({
                "model": "whistle-ptbr.cact",
                "size_mb": round(Path(_CACT_PATH).stat().st_size / (1024 * 1024), 2),
                "language": out.get("language") or lang,
                "text": (out.get("text") or "").strip(),
                "latency_ms": round(dt_ms, 1),
                "rtf": round((dt_ms / 1000.0) / max(1e-6, dur), 4),
                "ttft_ms": out.get("ttft_ms"),
                "decode_tps": out.get("decode_tps"),
                "primary": True,
            })

            # 2. Optional faster-whisper comparisons
            for enabled, size, sz_mb in [
                (compare_tiny, "tiny", 72.0),
                (compare_base, "base", 138.5),
            ]:
                if not enabled:
                    continue
                wm = _get_whisper(size)
                t0 = time.perf_counter()
                w_lang = None if lang == "auto" else lang
                segs, info = wm.transcribe(audio_f32, language=w_lang, beam_size=1, vad_filter=False)
                txt = " ".join(s.text.strip() for s in segs).strip()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                results.append({
                    "model": f"faster-whisper-{size}-int8",
                    "size_mb": sz_mb,
                    "language": info.language,
                    "text": txt,
                    "latency_ms": round(dt_ms, 1),
                    "rtf": round((dt_ms / 1000.0) / max(1e-6, dur), 4),
                    "primary": False,
                })

        return {"duration_sec": round(dur, 2), "results": results}
    finally:
        try:
            os.remove(tmp_wav)
        except OSError:
            pass


HTML_PAGE = r"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Whistle PT-BR — Live Mic Tester</title>
  <style>
    :root {
      --bg: #0b0f17;
      --panel: #131a27;
      --panel-2: #1a2335;
      --border: #26324a;
      --text: #eef2f9;
      --muted: #8ea0be;
      --accent: #22c55e;
      --accent-2: #38bdf8;
      --danger: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top, #121b2e 0%, var(--bg) 60%);
      color: var(--text);
      min-height: 100vh;
      padding: 28px 18px 60px;
    }
    .wrap { max-width: 920px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap; margin-bottom: 22px; }
    h1 { margin: 0; font-size: 1.7rem; letter-spacing: -0.02em; }
    h1 span { color: var(--accent); }
    .sub { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px;
      background: rgba(34, 197, 94, 0.12); border: 1px solid rgba(34, 197, 94, 0.35);
      color: #86efac; border-radius: 999px; padding: 5px 12px; font-size: 0.8rem; font-weight: 600;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 22px;
      box-shadow: 0 14px 40px rgba(0,0,0,0.35);
      margin-bottom: 18px;
    }
    .controls { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
    button.rec {
      appearance: none; border: none; cursor: pointer;
      display: inline-flex; align-items: center; gap: 10px;
      padding: 14px 24px; border-radius: 12px; font-size: 1rem; font-weight: 700;
      background: var(--accent); color: #052e16;
      transition: transform 0.1s ease, background 0.15s ease, box-shadow 0.15s ease;
      box-shadow: 0 6px 20px rgba(34, 197, 94, 0.3);
    }
    button.rec:hover { transform: translateY(-1px); }
    button.rec.recording {
      background: var(--danger); color: #fff;
      box-shadow: 0 0 0 6px rgba(239, 68, 68, 0.22);
      animation: pulse 1.3s infinite;
    }
    @keyframes pulse {
      0%, 100% { box-shadow: 0 0 0 4px rgba(239, 68, 68, 0.25); }
      50% { box-shadow: 0 0 0 11px rgba(239, 68, 68, 0.08); }
    }
    .dot { width: 11px; height: 11px; border-radius: 50%; background: currentColor; }
    .opts { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-left: auto; font-size: 0.88rem; color: var(--muted); }
    .opts label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }
    select {
      background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 6px 10px; font-size: 0.86rem;
    }
    .meter-wrap {
      margin-top: 16px; height: 10px; background: var(--panel-2); border-radius: 999px;
      overflow: hidden; border: 1px solid var(--border);
    }
    .meter {
      height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--accent-2));
      transition: width 60ms linear;
    }
    .status-row {
      display: flex; justify-content: space-between; align-items: center; margin-top: 10px;
      font-size: 0.85rem; color: var(--muted); gap: 10px; flex-wrap: wrap;
    }
    .dropzone {
      margin-top: 14px; border: 1px dashed var(--border); border-radius: 12px;
      padding: 12px 16px; text-align: center; color: var(--muted); font-size: 0.86rem;
      cursor: pointer; transition: border-color 0.15s, background 0.15s;
    }
    .dropzone:hover, .dropzone.drag { border-color: var(--accent-2); background: rgba(56, 189, 248, 0.06); color: var(--text); }
    .results-grid { display: grid; grid-template-columns: 1fr; gap: 12px; }
    .res-box {
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; padding: 15px 17px;
    }
    .res-box.primary { border-color: rgba(34, 197, 94, 0.55); background: linear-gradient(180deg, rgba(34,197,94,0.08), var(--panel-2)); }
    .res-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
    .res-name { font-weight: 700; font-size: 0.94rem; display: flex; align-items: center; gap: 8px; }
    .badge { font-size: 0.75rem; padding: 2px 8px; border-radius: 999px; background: #0f172a; border: 1px solid var(--border); color: var(--muted); }
    .badge.fast { color: #86efac; border-color: rgba(34,197,94,0.4); }
    .res-text { font-size: 1.18rem; line-height: 1.5; color: var(--text); white-space: pre-wrap; }
    .copy-btn {
      background: transparent; color: var(--muted); border: 1px solid var(--border);
      border-radius: 7px; padding: 4px 9px; font-size: 0.78rem; cursor: pointer;
    }
    .copy-btn:hover { color: var(--text); border-color: var(--accent-2); }
    .hist-item { border-top: 1px solid var(--border); padding-top: 14px; margin-top: 14px; }
    .hist-item:first-child { border-top: none; padding-top: 0; margin-top: 0; }
    audio { width: 100%; height: 34px; margin-bottom: 10px; filter: invert(0.92) hue-rotate(180deg); }
    kbd { background: var(--panel-2); border: 1px solid var(--border); border-radius: 5px; padding: 1px 6px; font-size: 0.78rem; color: var(--text); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Whistle <span>PT-BR</span> — Live Mic Tester</h1>
        <div class="sub">Local on-device CPU inference via Cactus Compute &bull; <code>whistle-ptbr.cact</code> (28.1 MiB W4A8)</div>
      </div>
      <div class="pill">Ready &bull; 100% Local</div>
    </header>

    <div class="card">
      <div class="controls">
        <button id="recBtn" class="rec"><span class="dot"></span><span id="recLabel">Start Recording</span></button>
        <div class="opts">
          <label>Lang:
            <select id="langSel">
              <option value="pt" selected>pt (Português)</option>
              <option value="auto">auto-detect</option>
            </select>
          </label>
          <label><input type="checkbox" id="cmpTiny" checked /> Compare Whisper-tiny (72 MB)</label>
          <label><input type="checkbox" id="cmpBase" /> Compare Whisper-base (138 MB)</label>
        </div>
      </div>

      <div class="meter-wrap"><div id="meter" class="meter"></div></div>
      <div class="status-row">
        <span id="status">Press <kbd>Space</kbd> or click <strong>Start Recording</strong> and speak in Brazilian Portuguese.</span>
        <span id="timer">0.0s</span>
      </div>

      <div id="dropzone" class="dropzone">
        Or <strong>drop / click to upload</strong> any <code>.wav</code>, <code>.mp3</code>, <code>.ogg</code>, or Handy recording here
        <input id="fileInput" type="file" accept="audio/*" style="display:none" />
      </div>
    </div>

    <div id="outputCard" class="card" style="display:none">
      <div id="history"></div>
    </div>
  </div>

<script>
const recBtn = document.getElementById('recBtn');
const recLabel = document.getElementById('recLabel');
const statusEl = document.getElementById('status');
const timerEl = document.getElementById('timer');
const meterEl = document.getElementById('meter');
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const outputCard = document.getElementById('outputCard');
const historyEl = document.getElementById('history');
const langSel = document.getElementById('langSel');
const cmpTiny = document.getElementById('cmpTiny');
const cmpBase = document.getElementById('cmpBase');

let audioCtx = null, mediaStream = null, sourceNode = null, procNode = null;
let pcmChunks = [], recording = false, recStart = 0, timerInt = null;

function encodeWav16k(chunks, inputSr) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const merged = new Float32Array(total);
  let off = 0;
  for (const c of chunks) { merged.set(c, off); off += c.length; }

  // Linear downsample to 16 kHz in JS for fast upload
  const targetSr = 16000;
  let samples = merged;
  if (inputSr !== targetSr) {
    const ratio = inputSr / targetSr;
    const newLen = Math.round(merged.length / ratio);
    samples = new Float32Array(newLen);
    for (let i = 0; i < newLen; i++) {
      const idx = i * ratio;
      const i0 = Math.floor(idx), i1 = Math.min(merged.length - 1, i0 + 1);
      const frac = idx - i0;
      samples[i] = merged[i0] * (1 - frac) + merged[i1] * frac;
    }
  }

  const buf = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buf);
  const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, targetSr, true);
  view.setUint32(28, targetSr * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  let pos = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(pos, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    pos += 2;
  }
  return new Blob([buf], { type: 'audio/wav' });
}

async function startRec() {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    procNode = audioCtx.createScriptProcessor(4096, 1, 1);
    pcmChunks = [];
    procNode.onaudioprocess = (e) => {
      if (!recording) return;
      const ch = e.inputBuffer.getChannelData(0);
      pcmChunks.push(new Float32Array(ch));
      let sum = 0;
      for (let i = 0; i < ch.length; i++) sum += ch[i] * ch[i];
      const rms = Math.sqrt(sum / ch.length);
      meterEl.style.width = Math.min(100, rms * 380) + '%';
    };
    sourceNode.connect(procNode);
    procNode.connect(audioCtx.destination);

    recording = true;
    recStart = performance.now();
    recBtn.classList.add('recording');
    recLabel.textContent = 'Stop & Transcribe';
    statusEl.textContent = 'Listening... speak in Brazilian Portuguese!';
    timerInt = setInterval(() => {
      timerEl.textContent = ((performance.now() - recStart) / 1000).toFixed(1) + 's';
    }, 100);
  } catch (err) {
    statusEl.textContent = 'Microphone error: ' + err.message;
  }
}

async function stopRec() {
  if (!recording) return;
  recording = false;
  clearInterval(timerInt);
  meterEl.style.width = '0%';
  recBtn.classList.remove('recording');
  recLabel.textContent = 'Start Recording';

  const sr = audioCtx ? audioCtx.sampleRate : 48000;
  if (procNode) procNode.disconnect();
  if (sourceNode) sourceNode.disconnect();
  if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
  if (audioCtx) await audioCtx.close();

  const wavBlob = encodeWav16k(pcmChunks, sr);
  await transcribeBlob(wavBlob, 'Mic recording');
}

async function transcribeBlob(blob, label) {
  statusEl.textContent = `Transcribing (${label})...`;
  const qs = new URLSearchParams({
    lang: langSel.value,
    tiny: cmpTiny.checked ? '1' : '0',
    base: cmpBase.checked ? '1' : '0',
  });
  try {
    const resp = await fetch('/api/transcribe?' + qs.toString(), {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: blob,
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Server error');
    renderResult(blob, label, data);
    statusEl.textContent = `Done (${data.duration_sec}s audio). Press Space or click Start Recording to try another!`;
  } catch (err) {
    statusEl.textContent = 'Error: ' + err.message;
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderResult(blob, label, data) {
  outputCard.style.display = 'block';
  const url = URL.createObjectURL(blob);
  const item = document.createElement('div');
  item.className = 'hist-item';

  const cards = data.results.map(r => {
    const tps = r.decode_tps ? ` &bull; ${Math.round(r.decode_tps)} tok/s` : '';
    return `
      <div class="res-box ${r.primary ? 'primary' : ''}">
        <div class="res-head">
          <div class="res-name">
            <span>${escapeHtml(r.model)}</span>
            <span class="badge">${r.size_mb} MB</span>
            <span class="badge">lang: ${escapeHtml(r.language)}</span>
            <span class="badge fast">${r.latency_ms} ms &bull; RTF ${r.rtf}${tps}</span>
          </div>
          <button class="copy-btn" onclick="navigator.clipboard.writeText(${JSON.stringify(r.text)})">Copy</button>
        </div>
        <div class="res-text">${escapeHtml(r.text || '(empty)')}</div>
      </div>
    `;
  }).join('');

  item.innerHTML = `
    <div style="display:flex;justify-content:space-between;color:var(--muted);font-size:0.82rem;margin-bottom:6px;">
      <span>${escapeHtml(label)} &bull; ${data.duration_sec}s</span>
      <span>${new Date().toLocaleTimeString()}</span>
    </div>
    <audio controls src="${url}"></audio>
    <div class="results-grid">${cards}</div>
  `;
  historyEl.prepend(item);
}

recBtn.addEventListener('click', () => recording ? stopRec() : startRec());
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && e.target.tagName !== 'INPUT' && e.target.tagName !== 'SELECT') {
    e.preventDefault();
    recording ? stopRec() : startRec();
  }
});

dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) transcribeBlob(fileInput.files[0], fileInput.files[0].name);
  fileInput.value = '';
});
dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault(); dropzone.classList.remove('drag');
  if (e.dataTransfer.files.length) transcribeBlob(e.dataTransfer.files[0], e.dataTransfer.files[0].name);
});
</script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[demo] {self.address_string()} - {fmt % args}", flush=True)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif parsed.path == "/api/health":
            self._send(200, json.dumps({"ok": True, "model": _CACT_PATH}).encode("utf-8"), "application/json")
        else:
            self._send(404, b"Not Found", "text/plain")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/transcribe":
            self._send(404, b"Not Found", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            qs = parse_qs(parsed.query)
            lang = qs.get("lang", ["pt"])[0]
            cmp_tiny = qs.get("tiny", ["1"])[0] == "1"
            cmp_base = qs.get("base", ["0"])[0] == "1"
            out = _run_transcribe(raw, lang=lang, compare_tiny=cmp_tiny, compare_base=cmp_base)
            self._send(200, json.dumps(out, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        except Exception as exc:
            self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")


def main() -> None:
    global _CACT_PATH
    parser = argparse.ArgumentParser(description="Live microphone web tester for whistle-ptbr.cact")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_CACT))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--preload-tiny", action="store_true")
    args = parser.parse_args()

    _CACT_PATH = args.weights
    if not Path(_CACT_PATH).exists():
        raise SystemExit(f"Model file not found: {_CACT_PATH}")

    # Warm up whistle-ptbr.cact with 0.5s silence so first mic click is instant
    silence = np.zeros(TARGET_SR // 2, dtype=np.int16)
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        with wave.open(tmp, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(TARGET_SR)
            wf.writeframes(silence.tobytes())
        cactus.transcribe(tmp, weights=_CACT_PATH, language="pt")
    finally:
        os.remove(tmp)

    if args.preload_tiny:
        _get_whisper("tiny")

    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"Whistle PT-BR Mic Tester listening on http://{args.host}:{args.port} (model={_CACT_PATH})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
