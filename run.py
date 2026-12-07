#!/usr/bin/env python3
"""
run.py — One-command training pipeline for acoustic keystroke inference.

Usage:
    python run.py --keys a b d m --presses 25

What it does:
    1. Scans data/raw/ for audio files matching each key label
    2. Converts any format (m4a, mp3, ogg, flac, wav) to WAV automatically
    3. Isolates individual keystroke clips from each continuous recording
    4. Generates mel spectrogram PNGs from each clip
    5. Fine-tunes MobileNetV3-Small on the spectrograms
    6. Saves model to models/mobilenetv3_keystrokes.pth

If a recording is missing, the script tells you exactly what to record and where to put it.
If fewer clips than expected are isolated, you are warned before training begins.

Note on val accuracy:
    The default 80/20 split is from the same recording session and has leakage.
    For a trustworthy number, record a separate session and pass --val-dir.
"""

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT    = Path(__file__).resolve().parent
RAW_DIR         = PROJECT_ROOT / "data" / "raw"
CONVERTED_DIR   = PROJECT_ROOT / "data" / "raw_converted"
ISOLATED_DIR    = PROJECT_ROOT / "data" / "isolated_v2"
SPEC_DIR        = PROJECT_ROOT / "data" / "spectrograms_v2"
MODELS_DIR      = PROJECT_ROOT / "models"
SRC_DIR         = PROJECT_ROOT / "src"

SUPPORTED_EXTS  = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".mp4"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_recording(key: str) -> Path | None:
    for ext in SUPPORTED_EXTS:
        p = RAW_DIR / f"{key}{ext}"
        if p.exists():
            return p
    return None


def convert_to_wav(src: Path, dst: Path) -> bool:
    try:
        import librosa
        import soundfile as sf
        y, sr = librosa.load(str(src), sr=44100, mono=True)
        sf.write(str(dst), y, sr, subtype="PCM_16")
        return True
    except Exception as e:
        print(f"  ERROR converting {src.name}: {e}")
        return False


def run_script(script: Path, args: list[str]) -> bool:
    import subprocess
    print(f"\n{'─' * 52}")
    print(f"  {script.name}")
    print(f"{'─' * 52}")
    result = subprocess.run(
        [sys.executable, str(script)] + args,
        cwd=str(PROJECT_ROOT),
    )
    return result.returncode == 0


def count_clips(key: str) -> int:
    d = ISOLATED_DIR / key
    return len(list(d.glob("*.wav"))) if d.exists() else 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="One-command acoustic keystroke training pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--keys", nargs="+", default=["a", "b", "d", "m"],
                    help="Key labels to train on (default: a b d m)")
    ap.add_argument("--presses", type=int, default=25,
                    help="Expected keypresses per recording (default: 25)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--freeze-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--val-dir", type=Path, default=None,
                    help="Held-out spectrogram dir for honest val accuracy")
    args = ap.parse_args()

    keys    = args.keys
    presses = args.presses

    print()
    print("  ACOUSTIC KEYSTROKE INFERENCE — TRAINING PIPELINE")
    print(f"  Keys: {' · '.join(keys)}    Presses: {presses}")
    print()

    # ── Step 0: Check recordings ──────────────────────────────────────────
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CONVERTED_DIR.mkdir(parents=True, exist_ok=True)

    missing = [k for k in keys if find_recording(k) is None]
    if missing:
        print("  MISSING RECORDINGS")
        print(f"  No audio file found for: {', '.join(missing)}")
        print()
        print("  To record:")
        print("    1. Open any voice recorder app on your phone")
        print("    2. Place phone at a fixed distance from your keyboard")
        print(f"       (keep this distance the same during prediction)")
        print(f"    3. Press the key {presses} times with ~1 second between presses")
        print(f"    4. Save the file named after the key (e.g. a.m4a, b.mp3)")
        print(f"    5. Copy to: {RAW_DIR}/")
        print(f"\n  Supported formats: {' '.join(sorted(SUPPORTED_EXTS))}")
        sys.exit(1)

    # ── Step 1: Convert to WAV ────────────────────────────────────────────
    print("  CONVERTING RECORDINGS")
    for key in keys:
        src = find_recording(key)
        dst = CONVERTED_DIR / f"{key}.wav"

        if src.suffix.lower() == ".wav":
            if src != dst:
                shutil.copy2(src, dst)
            print(f"    {key}: {src.name} — copied")
        else:
            print(f"    {key}: {src.name} → {key}.wav ... ", end="", flush=True)
            if convert_to_wav(src, dst):
                print("done")
            else:
                sys.exit(1)

    # ── Step 2: Isolate keystrokes ────────────────────────────────────────
    ok = run_script(SRC_DIR / "isolate.py", [
        "--raw-dir",    str(CONVERTED_DIR),
        "--output-dir", str(ISOLATED_DIR),
        "--target",     str(presses),
    ])
    if not ok:
        print("\n  ERROR: isolate.py failed")
        sys.exit(1)

    # Warn if any key has fewer clips than expected
    low = {k: count_clips(k) for k in keys if count_clips(k) < presses * 0.8}
    if low:
        print()
        print("  WARNING: low clip count after isolation:")
        for k, n in low.items():
            print(f"    {k}: found {n}, expected ~{presses}")
        print("  Consider re-recording those keys.")
        resp = input("\n  Continue anyway? (y/n): ").strip().lower()
        if resp != "y":
            sys.exit(0)

    # ── Step 3: Generate spectrograms ─────────────────────────────────────
    ok = run_script(SRC_DIR / "spectrogram.py", [
        "--input-dir",  str(ISOLATED_DIR),
        "--output-dir", str(SPEC_DIR),
    ])
    if not ok:
        print("\n  ERROR: spectrogram.py failed")
        sys.exit(1)

    # ── Step 4: Train ─────────────────────────────────────────────────────
    train_args = [
        "--train-dir",     str(SPEC_DIR),
        "--epochs",        str(args.epochs),
        "--freeze-epochs", str(args.freeze_epochs),
        "--batch-size",    str(args.batch_size),
    ]
    if args.val_dir:
        train_args += ["--val-dir", str(args.val_dir)]

    ok = run_script(SRC_DIR / "train.py", train_args)
    if not ok:
        print("\n  ERROR: train.py failed")
        sys.exit(1)

    # ── Done ──────────────────────────────────────────────────────────────
    print()
    print("  ✓ PIPELINE COMPLETE")
    print(f"  Model → {MODELS_DIR / 'mobilenetv3_keystrokes.pth'}")
    print(f"  Classes: {' · '.join(keys)}")
    print()
    if not args.val_dir:
        print("  Val accuracy shown above is from a random 80/20 same-session split.")
        print("  It is leakage-prone. For a real number:")
        print("  Record a separate session and pass --val-dir data/val_spectrograms")
    print()


if __name__ == "__main__":
    main()
