# Acoustic Keystroke Inference

A research prototype demonstrating an acoustic side-channel attack on keyboards.
Record the sound of keypresses on your phone, train a classifier, and predict which keys are being pressed in real time — all from the phone's microphone.

> **PoC status:** 4-class classifier (a, b, d, m), 70% val accuracy on same-session split.
> Not production software.

---

## How it works

1. User records each key being pressed ~25 times on their phone (any audio format)
2. Recordings are uploaded through the web dashboard
3. The backend extracts 100ms keystroke clips, generates mel spectrograms, and fine-tunes a MobileNetV3-Small classifier
4. Once trained, the phone's browser mic listens for keypresses and the model predicts which key was pressed in real time

---

## Setup

### Requirements

- Python 3.11+ (Windows, for the inference server)
- Node.js 18+ (for the dashboard)
- WSL2 (for the training pipeline)

### Install Python deps (Windows CMD)

```cmd
pip install torch torchvision timm librosa soundfile flask flask-cors matplotlib numpy pillow
```

### Install dashboard deps

```cmd
cd src\dashboard
npm install
```

---

## Running

### 1. Start the inference server (Windows CMD)

```cmd
cd C:\path\to\acoustic-keystroke-research
python src\infer_server.py
```

Prints a local IP — open that URL on your phone.

### 2. Start the dashboard (separate CMD window)

```cmd
cd src\dashboard
npm run dev -- --host
```

Open the network URL on your phone browser.

### 3. Use the app

- **Upload screen:** record each key on your phone, rename files to the key label (`a.mp4`, `b.mp4` etc.), upload and label them
- **Training screen:** wait while the model trains (~2–3 minutes on CPU)
- **Prediction screen:** place phone next to keyboard, type, see predictions

> Keep your phone at the same distance from the keyboard during recording and prediction.
> The model learns the acoustic profile of your specific setup.

---

## Project structure

```
├── src/
│   ├── isolate.py          # Extract 100ms clips from continuous recordings
│   ├── spectrogram.py      # Generate mel spectrogram PNGs
│   ├── train.py            # Fine-tune MobileNetV3-Small
│   ├── infer_server.py     # Flask API + inference server
│   └── dashboard/          # React/Vite/Tailwind frontend
├── data/                   # Generated data (gitignored)
├── models/                 # Trained checkpoints (gitignored)
├── notebooks/              # Analysis scripts
├── recorder/               # Alternative phone recording app (Flask, HTTPS)
└── run.py                  # One-command CLI pipeline
```

---

## CLI pipeline (alternative to the UI)

```bash
# WSL, keystroke venv
python run.py --keys a b d m --presses 25
```

Handles any audio format, auto-converts, runs the full pipeline.

---

## Model

| Property | Value |
|----------|-------|
| Architecture | MobileNetV3-Small |
| Classes | 4 (a, b, d, m) — expandable |
| Training clips | 25 per key |
| Val accuracy | ~70% (same-session split) |
| Inference | CPU, ~100ms per clip |

---

## References

- [Keyboard Acoustic Emanations](https://people.eecs.berkeley.edu/~tygar/papers/Keyboard_Acoustic_Emanations/USENIX_Security_05_Zhuang.pdf) — Zhuang et al., 2005
- [KelvinWCH/keyboard-acoustic-side-channel-attack](https://github.com/KelvinWCH/keyboard-acoustic-side-channel-attack) — reference pipeline
