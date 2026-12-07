#!/usr/bin/env python3
"""
infer_server.py — Live keystroke inference server.

Listens on the microphone, detects keypress events, classifies each one
with MobileNetV3, and streams results to the dashboard via Server-Sent Events.

Usage:
    python src/infer_server.py

Then open http://localhost:5173 (Vite dashboard) or http://localhost:5050 (plain HTML).

Requirements (keystroke venv):
    torch torchvision timm librosa soundfile sounddevice matplotlib numpy flask flask-cors pillow
"""

import io
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sounddevice as sd
import timm
import torch
from PIL import Image
from flask import Flask, Response, jsonify, send_from_directory
from flask_cors import CORS
from torchvision import transforms

PROJECT_ROOT   = Path(__file__).resolve().parent.parent
MODEL_PATH     = PROJECT_ROOT / "models" / "mobilenetv3_keystrokes.pth"
MAPPING_PATH   = PROJECT_ROOT / "models" / "class_mapping.json"
STATIC_DIR     = PROJECT_ROOT / "src" / "dashboard"

SAMPLE_RATE      = 44100
CLIP_MS          = 100
PRE_PEAK_MS      = 25
THRESHOLD        = 0.012
MIN_GAP_SEC      = 0.15
WORD_GAP_SEC     = 1.5
RING_SECS        = 3

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}\nRun: python run.py --keys a b d m --presses 25")
    with open(MAPPING_PATH) as f:
        idx_to_class = {int(k): v for k, v in json.load(f).items()}
    model = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=len(idx_to_class))
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, idx_to_class

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def clip_to_tensor(clip: np.ndarray) -> torch.Tensor:
    mel = librosa.feature.melspectrogram(y=clip, sr=SAMPLE_RATE, n_mels=128, n_fft=2048, hop_length=512)
    db  = librosa.power_to_db(mel, ref=np.max)
    fig, ax = plt.subplots(figsize=(2.24, 2.24), dpi=100)
    ax.imshow(db, aspect="auto", origin="lower", cmap="magma")
    ax.axis("off")
    plt.subplots_adjust(0, 0, 1, 1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=100)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    return TRANSFORM(img).unsqueeze(0)

class InferState:
    def __init__(self):
        self.clip_queue: queue.Queue = queue.Queue()
        self.event_queue: queue.Queue = queue.Queue()
        self.current_word: list[dict] = []
        self.transcript: list[dict] = []
        self.last_key_time: float = 0.0
        self.rms_level: float = 0.0
        self.listening: bool = False
        self.lock = threading.Lock()

STATE = InferState()

RING_BUFFER      = np.zeros(SAMPLE_RATE * RING_SECS, dtype=np.float32)
_ring_pos        = 0
_total           = 0
_last_det        = 0
_pending         = []

CLIP_SAMPLES      = int(SAMPLE_RATE * CLIP_MS / 1000)
PRE_PEAK_SAMPLES  = int(SAMPLE_RATE * PRE_PEAK_MS / 1000)
POST_PEAK_SAMPLES = CLIP_SAMPLES - PRE_PEAK_SAMPLES
MIN_GAP_SAMPLES   = int(SAMPLE_RATE * MIN_GAP_SEC)

def audio_callback(indata, frames, time_info, status):
    global _ring_pos, _total, _last_det, _pending
    chunk = indata.flatten()
    n     = len(chunk)
    rms   = float(np.sqrt(np.mean(chunk ** 2)))
    STATE.rms_level = rms
    end = _ring_pos + n
    if end <= len(RING_BUFFER):
        RING_BUFFER[_ring_pos:end] = chunk
    else:
        first = len(RING_BUFFER) - _ring_pos
        RING_BUFFER[_ring_pos:]  = chunk[:first]
        RING_BUFFER[:n - first]  = chunk[first:]
    chunk_start = _total
    _total     += n
    _ring_pos   = end % len(RING_BUFFER)
    if rms > THRESHOLD and (_total - _last_det) > MIN_GAP_SAMPLES:
        peak_local  = int(np.argmax(np.abs(chunk)))
        peak_global = chunk_start + peak_local
        _pending.append(peak_global)
        _last_det = _total
    still_pending = []
    for pg in _pending:
        if _total >= pg + POST_PEAK_SAMPLES:
            start = (pg - PRE_PEAK_SAMPLES) % len(RING_BUFFER)
            end_i = start + CLIP_SAMPLES
            if end_i <= len(RING_BUFFER):
                clip = RING_BUFFER[start:end_i].copy()
            else:
                first = len(RING_BUFFER) - start
                clip  = np.concatenate([RING_BUFFER[start:], RING_BUFFER[:CLIP_SAMPLES - first]])
            STATE.clip_queue.put(clip)
        else:
            still_pending.append(pg)
    _pending[:] = still_pending

def inference_worker(model, idx_to_class):
    while True:
        clip = STATE.clip_queue.get()
        if clip is None:
            break
        try:
            tensor = clip_to_tensor(clip)
            with torch.no_grad():
                logits = model(tensor)
                probs  = torch.softmax(logits, dim=1)[0]
            ranked = sorted(
                [(idx_to_class[i], float(probs[i])) for i in range(len(probs))],
                key=lambda x: x[1], reverse=True
            )
            top_key, top_conf = ranked[0]
            runners_up = ranked[1:4]
            now = time.time()
            with STATE.lock:
                STATE.last_key_time = now
                char_entry = {"key": top_key, "conf": round(top_conf * 100, 1),
                              "alts": [(k, round(c * 100, 1)) for k, c in runners_up], "ts": now}
                STATE.current_word.append(char_entry)
            event = {"type": "keypress", "key": top_key, "conf": round(top_conf * 100, 1),
                     "alts": [(k, round(c * 100, 1)) for k, c in runners_up],
                     "word": [c["key"] for c in STATE.current_word]}
            STATE.event_queue.put(json.dumps(event))
        except Exception as e:
            STATE.event_queue.put(json.dumps({"type": "error", "msg": str(e)}))

def word_watcher():
    while True:
        time.sleep(0.1)
        now = time.time()
        with STATE.lock:
            if STATE.current_word and STATE.last_key_time > 0 and now - STATE.last_key_time > WORD_GAP_SEC:
                word_str = "".join(c["key"] for c in STATE.current_word)
                alts = []
                for i, char in enumerate(STATE.current_word):
                    if char["alts"]:
                        alt_word = word_str[:i] + char["alts"][0][0] + word_str[i+1:]
                        alts.append(alt_word)
                word_entry = {"word": word_str, "chars": STATE.current_word[:],
                              "alts": list(dict.fromkeys(alts))[:3]}
                STATE.transcript.append(word_entry)
                STATE.current_word.clear()
                STATE.last_key_time = 0.0
                STATE.event_queue.put(json.dumps({"type": "word", "word": word_str,
                    "alts": word_entry["alts"], "transcript": [w["word"] for w in STATE.transcript]}))

app = Flask(__name__, static_folder=str(STATIC_DIR))
CORS(app)

@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")

@app.route("/api/status")
def status():
    return jsonify({"listening": STATE.listening, "rms": round(STATE.rms_level, 5),
                    "threshold": THRESHOLD, "model": str(MODEL_PATH.name)})

@app.route("/api/stream")
def stream():
    def generate():
        yield "data: " + json.dumps({"type": "connected"}) + "\n\n"
        while True:
            try:
                event = STATE.event_queue.get(timeout=0.5)
                yield "data: " + event + "\n\n"
            except queue.Empty:
                yield "data: " + json.dumps({"type": "heartbeat", "rms": round(STATE.rms_level, 5)}) + "\n\n"
    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/api/reset", methods=["POST"])
def reset():
    with STATE.lock:
        STATE.current_word.clear()
        STATE.transcript.clear()
        STATE.last_key_time = 0.0
    while not STATE.event_queue.empty():
        try: STATE.event_queue.get_nowait()
        except: pass
    return jsonify({"ok": True})

if __name__ == "__main__":
    print("Loading model...")
    model, idx_to_class = load_model()
    print(f"Model loaded. Classes: {list(idx_to_class.values())}")
    threading.Thread(target=inference_worker, args=(model, idx_to_class), daemon=True).start()
    threading.Thread(target=word_watcher, daemon=True).start()
    stream_obj = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                blocksize=int(SAMPLE_RATE * 0.05), callback=audio_callback)
    stream_obj.start()
    STATE.listening = True
    print(f"Listening. Threshold: {THRESHOLD}")
    print("Dashboard → http://localhost:5050")
    app.run(host="0.0.0.0", port=5050, debug=False, threaded=True)
