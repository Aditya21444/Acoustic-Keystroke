# Acoustic Keystroke Inference — Project Report

> **For any AI or developer picking this up:** this is the single source of truth.
> Read this before touching anything. Everything that was tried, what works, what doesn't,
> and what's left to do is in here.

---

## What this is

A research prototype of an acoustic side-channel attack on keyboards.

The idea: a phone placed near a keyboard can record the sound of keypresses. Those sounds
are distinct enough per key that a trained classifier can identify which key was pressed —
just from the audio. This project builds that classifier and demonstrates it via a live
web dashboard running on the phone's browser.

This is a 4-class proof of concept (keys: a, b, d, m). It is not production software.

---

## How it works end to end

```
Phone records keys (voice recorder, any format)
        ↓
User uploads recordings via web dashboard
        ↓
Backend: isolate 100ms clips → mel spectrograms → fine-tune MobileNetV3
        ↓
Phone browser mic listens while user types
        ↓
Each keystroke: 100ms clip → mel spectrogram → model → prediction
        ↓
Dashboard shows predicted key + confidence + transcript
```

---

## Machine setup

| Thing | Detail |
|-------|--------|
| OS | Windows 11 + WSL2 |
| Project root | `C:\Users\Aditya\Documents\Acoustic-Keystroke-Project` |
| WSL path | `/mnt/c/Users/Aditya/Documents/Acoustic-Keystroke-Project` |
| ML venv (WSL) | `/home/Adi/venvs/keystroke` |
| Inference server | Runs on **Windows Python** (CMD), not WSL |
| Why Windows for server | WSL2 has no mic access — PortAudio finds no input devices |

**WSL keystroke venv packages:**
torch (CPU), torchvision, timm, librosa, soundfile, matplotlib, numpy, flask, flask-cors, pillow

**Windows Python packages (already installed):**
torch, torchvision, timm, librosa, soundfile, flask, flask-cors, matplotlib, numpy, pillow
(no sounddevice — mic access is handled by the phone browser, not the server)

---

## Directory structure

```
Acoustic-Keystroke-Project/
│
├── github/                      ← READ ONLY. Reference clone of KelvinWCH/keyboard-acoustic-side-channel-attack.
│                                   Has its own .git. Never edit, never run, never commit from root.
│
├── data/                        ← All generated data. Gitignored entirely.
│   ├── raw/                     ← Uploaded recordings land here as <key>.<ext>
│   ├── raw_converted/           ← Auto-converted WAVs (from run.py)
│   ├── isolated_v2/             ← 100ms clips per key (25 each), in subdirs a/ b/ d/ m/
│   ├── spectrograms_v2/         ← 224×224 mel spectrogram PNGs, in subdirs a/ b/ d/ m/
│   ├── val_raw/                 ← (future) separate session recordings for honest val
│   ├── val_isolated/            ← (future) clips from val session
│   └── val_spectrograms/        ← (future) spectrograms from val session
│
├── models/                      ← Gitignored. Contains trained checkpoint.
│   ├── mobilenetv3_keystrokes.pth
│   └── class_mapping.json       ← {0: "a", 1: "b", ...} — must stay alongside .pth
│
├── notebooks/
│   ├── find_peaks.py            ← Standalone adaptive peak-finder for analysis (not in pipeline)
│   └── retrim.py                ← Retrim WAV clips to shorter window (not in pipeline)
│
├── src/
│   ├── isolate.py               ← Extract 100ms clips from continuous WAV per key
│   ├── spectrogram.py           ← Generate mel spectrogram PNGs (128 mel, n_fft=2048, hop=512)
│   ├── train.py                 ← Two-phase MobileNetV3-Small fine-tuning
│   ├── infer_server.py          ← Flask API: upload, train, classify, status, reset
│   └── dashboard/               ← React/Vite/Tailwind frontend
│       ├── src/
│       │   ├── App.tsx          ← 4-screen state machine: landing→upload→training→prediction
│       │   ├── screens/
│       │   │   ├── Landing.tsx  ← Distance warning before anything else
│       │   │   ├── Upload.tsx   ← File upload + key labelling + Start Training
│       │   │   ├── Training.tsx ← SSE progress bar
│       │   │   └── Prediction.tsx ← Live mic inference + transcript
│       │   └── lib/
│       │       ├── audio.ts     ← WebAudio ring buffer, onset detection, clip extraction
│       │       ├── api.ts       ← Typed fetch wrappers for all endpoints
│       │       └── types.ts     ← KeyEvent, Prediction, WordEntry interfaces
│       └── package.json
│
├── recorder/                    ← Alternative data collection: Flask app served over HTTPS,
│                                   opened on phone browser, records individual clips directly.
│                                   Built before the voice-recorder approach. Still works.
│   ├── app.py                   ← HTTPS port 5443, /api/upload, /api/export
│   ├── static/index.html        ← Phone browser UI
│   └── .venv/                   ← Flask + flask-cors only. Never install torch here.
│
├── run.py                       ← One-command CLI pipeline (alternative to the web UI)
├── report.md                    ← This file
├── README.md                    ← Public-facing repo description
└── .gitignore
```

---

## Running the project

### Inference server (Windows CMD — always run this first)

```cmd
cd C:\Users\Aditya\Documents\Acoustic-Keystroke-Project
python src\infer_server.py
```

Prints local network IP. Open that URL on the phone.

### Dashboard dev server (Windows CMD, separate terminal)

```cmd
cd src\dashboard
npm run dev -- --host
```

`--host` exposes it on the local network so the phone can reach it.
Open the network URL (not localhost) on the phone browser.

### Manual training pipeline (WSL)

```bash
source /home/Adi/venvs/keystroke/bin/activate
cd /mnt/c/Users/Aditya/Documents/Acoustic-Keystroke-Project

python src/isolate.py --raw-dir data/raw --output-dir data/isolated_v2 --target 25
python src/spectrogram.py --input-dir data/isolated_v2 --output-dir data/spectrograms_v2
python src/train.py --train-dir data/spectrograms_v2 --epochs 30 --freeze-epochs 5 --batch-size 8
```

### One-command CLI alternative

```bash
python run.py --keys a b d m --presses 25
```

Handles format conversion, isolation, spectrogram, training in one go.

---

## API endpoints (infer_server.py)

| Method | Endpoint | What it does |
|--------|----------|--------------|
| POST | `/api/upload` | Upload a recording. FormData: `file`, `key` (label) |
| POST | `/api/train` | Start training. Body: `{"keys": [...], "presses": 25}` |
| GET | `/api/train/progress` | SSE stream: `{"msg": "...", "pct": 0–100}` |
| POST | `/api/classify` | Raw float32 PCM body → `{"predictions": [{key, confidence}]}` |
| GET | `/api/status` | `{"model_ready": bool, "training": bool, "classes": [...]}` |
| POST | `/api/reset` | Wipe data, model, start over |

---

## Model

| Property | Value |
|----------|-------|
| Architecture | MobileNetV3-Small (`mobilenetv3_small_100` via timm) |
| Parameters | ~1.5M |
| Input | 224×224 mel spectrogram PNG |
| Classes | Dynamic — whatever keys the user trains on |
| Current PoC classes | a, b, d, m |
| Training clips | 25 per key (100 total) |
| Best val accuracy | 70% — same-session 80/20 split, leakage-prone |
| Epochs | 30 (5 frozen backbone, 25 full fine-tune) |
| Speed | ~3s/epoch on CPU |
| Freeze guard | Checks `'head'`, `'fc'`, `'classifier'` — MobileNetV3 uses `classifier.*` |
| DataLoader | `num_workers=0`, `pin_memory=False` (WSL + no GPU) |

---

## Audio pipeline (phone browser)

```
getUserMedia (phone mic, 44100 Hz, no echo/noise cancellation)
    ↓
ScriptProcessorNode (2048 buffer)
    ↓
Ring buffer (3 seconds of float32 samples)
    ↓
Per chunk: compute RMS
    ↓
Track slow baseline: baseline = baseline*0.98 + rms*0.02
    ↓
Onset when: rms > baseline + threshold  AND  refractory period elapsed (140ms)
    ↓
Extract 100ms clip centred on peak sample from ring buffer
    ↓
POST raw Float32Array to /api/classify as application/octet-stream
    ↓
Response: [{key, confidence}] sorted by confidence
    ↓
Display + append to transcript
```

Word boundary: 1.5s of silence commits current chars as a word.

---

## What we tried and what stuck

### Data collection
- **android-recorder app** (Flask + HTTPS, real-time per-keypress in browser) — works,
  but generates 330ms clips that need retrimming. Still in `recorder/`.
- **Voice recorder → continuous WAV → isolate.py** — simpler, more reliable. Current approach.

### Model
- **CoAtNet-0** (26M params) — OOM killed on CPU after epoch 1 at 137s/epoch.
- **MobileNetV3-Small** (1.5M params) — 3s/epoch, runs clean. Current model.

### Inference mic
- **Browser mic → AudioCapture class** — removed from live path (was used in earlier demo mode design).
- **sounddevice on WSL** — PortAudio finds no input devices. WSL2 limitation.
- **sounddevice on Windows** — works but requires laptop mic, not phone mic. Removed.
- **Phone browser mic via WebAudio** — correct architecture. Current approach.

### Frontend
- **Single HTML file** (my own infer dashboard) — replaced by proper React app.
- **Kimi-built React app** (shadcn/ui, complex component structure) — replaced.
- **DeepSeek-built React app** (plain Tailwind, 4-screen flow) — current dashboard.

---

## Known issues and watch-outs

**Critical:**
- `infer_server.py` runs `isolate.py`, `spectrogram.py`, `train.py` as subprocesses
  via `sys.executable`. On Windows this is Windows Python. Those scripts need `librosa`
  which must be installed in Windows Python:
  ```cmd
  python -c "import librosa; print('ok')"
  ```
  If that fails: `pip install librosa soundfile`

**Important:**
- `github/` has its own `.git` — it's in `.gitignore`, do not commit it from the root.
- `class_mapping.json` must stay alongside `.pth` — both are needed at inference time.
- Phone must stay at the same distance from keyboard during recording AND prediction.
  The model learns the acoustic profile of a specific setup. Moving the phone breaks it.
- iOS Safari blocks `getUserMedia` on plain HTTP. Android Chrome is fine.
  For iOS: either serve dashboard over HTTPS or test on Android.

**Minor:**
- `data/raw_converted/` created by `run.py` — gitignored, fine to delete between runs.
- `results/` has early experiment plots — committed but not meaningful, can be removed.
- `ScriptProcessorNode` in `audio.ts` is deprecated — works but may show browser warnings.
  Replace with AudioWorklet when time allows.

---

## Next steps in order

**1. Test end to end on phone**
- Start `infer_server.py` in CMD
- Start `npm run dev -- --host` in another CMD
- Open network URL on phone
- Upload 4 recordings, label them, train, predict
- Fix whatever breaks (most likely: librosa on Windows)

**2. Held-out validation session**
Record a separate session (different day, same keyboard distance):
```bash
python src/isolate.py --raw-dir data/val_raw --output-dir data/val_isolated --target 10
python src/spectrogram.py --input-dir data/val_isolated --output-dir data/val_spectrograms
python src/train.py \
  --train-dir data/spectrograms_v2 \
  --val-dir   data/val_spectrograms \
  --epochs 30 --freeze-epochs 5 --batch-size 8
```
This gives the first val accuracy number worth trusting.

**3. Scale up**
- Record more keys (aim 10–15 keys, 50+ clips each)
- `train.py` already handles dynamic class count — no code change needed
- Update `inference.ts` KEYS array in dashboard if hardcoded

**4. LLM correction (optional, nice-to-have)**
Add a POST to local Ollama after each word commit in `infer_server.py`.
Takes the raw predicted char sequence and returns corrected English.
`infer.py` in `github/` has a reference implementation using Gemma.

---

## Working style notes (for the next AI)

- Aditya is direct and technical. No over-explaining, no unnecessary abstractions.
- Always verify paths before suggesting commands. Path confusion has caused lost work before.
- `github/` is a read-only reference. Never suggest running or editing it.
- Inference server = Windows Python (CMD). Training pipeline = WSL keystroke venv.
- Phone does all user-facing work. Laptop is just the server.
- When something is uncertain, say so and check rather than guessing.
