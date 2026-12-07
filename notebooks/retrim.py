#!/usr/bin/env python3
"""
retrim.py — Retrim existing per-key WAV clips to a shorter window.

The android-recorder frontend captures 330 ms clips. The reference
pipeline (isolate.py → spectrogram.py → train.py) expects 100 ms clips.
This script reads every WAV in raw/<key>/ and writes a shorter clip
centred on the loudest sample into a sibling directory (isolated/<key>/).

Usage (from the project root):
    python personal/notebooks/retrim.py

Defaults:
    --input-dir   personal/data/raw          (android-recorder clips)
    --output-dir  personal/data/isolated     (ready for spectrogram.py)
    --window-ms   100
    --pre-ms      25   (how much to keep before the peak; rest goes after)

No external dependencies — only the stdlib + numpy.
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# WAV I/O  (no librosa needed)
# ---------------------------------------------------------------------------

def load_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    data = path.read_bytes()
    if len(data) < 44 or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError(f"Not a valid WAV file: {path.name}")

    offset = 12
    fmt_data = None
    audio_bytes = None

    while offset + 8 <= len(data):
        chunk_id   = data[offset:offset + 4]
        chunk_size = struct.unpack_from('<I', data, offset + 4)[0]
        chunk_body = data[offset + 8: offset + 8 + chunk_size]

        if chunk_id == b'fmt ':
            fmt_data = chunk_body
        elif chunk_id == b'data':
            audio_bytes = chunk_body
            break

        offset += 8 + chunk_size
        if chunk_size % 2:
            offset += 1

    if fmt_data is None or len(fmt_data) < 16:
        raise ValueError(f"Missing fmt chunk: {path.name}")
    if audio_bytes is None:
        raise ValueError(f"Missing data chunk: {path.name}")

    audio_format, num_channels, sr, _, _, bits = struct.unpack_from('<HHIIHH', fmt_data, 0)

    if audio_format != 1:
        raise ValueError(f"Only PCM WAV supported (got format {audio_format}): {path.name}")
    if bits == 16:
        samples = np.frombuffer(audio_bytes, dtype='<i2').astype(np.float32) / 32768.0
    elif bits == 32:
        samples = np.frombuffer(audio_bytes, dtype='<i4').astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported bit depth {bits}: {path.name}")

    if num_channels > 1:
        samples = samples.reshape(-1, num_channels).mean(axis=1)

    return samples, sr


def write_wav_mono_16bit(path: Path, samples: np.ndarray, sr: int):
    int16     = np.clip(samples, -1.0, 1.0)
    int16     = (int16 * 32767).astype('<i2')
    data_b    = int16.tobytes()
    n         = len(data_b)

    with open(path, 'wb') as f:
        def w(fmt, *v): f.write(struct.pack(fmt, *v))
        f.write(b'RIFF'); w('<I', 36 + n)
        f.write(b'WAVE')
        f.write(b'fmt '); w('<I', 16)
        w('<H', 1)        # PCM
        w('<H', 1)        # mono
        w('<I', sr)
        w('<I', sr * 2)   # byte rate
        w('<H', 2)        # block align
        w('<H', 16)       # bits per sample
        f.write(b'data'); w('<I', n)
        f.write(data_b)


# ---------------------------------------------------------------------------
# Retrim logic
# ---------------------------------------------------------------------------

def retrim(samples: np.ndarray, sr: int, window_ms: int, pre_ms: int) -> np.ndarray:
    """
    Find the loudest sample in `samples`, then cut a window_ms clip
    with pre_ms of audio before the peak and the rest after.

    If the clip would run off either edge, it is padded with silence
    rather than shifting the window (keeps the peak position stable).
    """
    window_len = int(sr * window_ms / 1000)
    pre_len    = int(sr * pre_ms    / 1000)
    post_len   = window_len - pre_len

    peak = int(np.argmax(np.abs(samples)))

    start = peak - pre_len
    end   = peak + post_len

    if start >= 0 and end <= len(samples):
        return samples[start:end].copy()

    # pad with silence if clip runs off the edge
    clip = np.zeros(window_len, dtype=np.float32)
    src_start = max(start, 0)
    src_end   = min(end,   len(samples))
    dst_start = src_start - start
    dst_end   = dst_start + (src_end - src_start)
    clip[dst_start:dst_end] = samples[src_start:src_end]
    return clip


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Retrim 330 ms clips → 100 ms")
    ap.add_argument("--input-dir",  type=Path,
                    default=Path("personal/data/raw"),
                    help="Directory containing per-key subdirs of WAV clips")
    ap.add_argument("--output-dir", type=Path,
                    default=Path("personal/data/isolated"),
                    help="Where to write retrimmed clips (same subdir layout)")
    ap.add_argument("--window-ms",  type=int, default=100,
                    help="Output clip length in ms (default: 100)")
    ap.add_argument("--pre-ms",     type=int, default=25,
                    help="Ms to keep before the peak (default: 25)")
    ap.add_argument("--dry-run",    action="store_true",
                    help="Print what would be done without writing files")
    args = ap.parse_args()

    if not args.input_dir.exists():
        print(f"ERROR: input dir not found: {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    key_dirs = sorted(p for p in args.input_dir.iterdir() if p.is_dir())
    if not key_dirs:
        print(f"ERROR: no subdirectories found in {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Input:     {args.input_dir.resolve()}")
    print(f"Output:    {args.output_dir.resolve()}")
    print(f"Window:    {args.window_ms} ms  (pre-peak: {args.pre_ms} ms)")
    if args.dry_run:
        print("Dry run — no files will be written.\n")

    total_written = 0
    total_skipped = 0

    for key_dir in key_dirs:
        key = key_dir.name
        wavs = sorted(key_dir.glob("*.wav"))

        if not wavs:
            print(f"  [{key}]  no WAV files, skipping")
            continue

        out_dir = args.output_dir / key
        if not args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)

        written = 0
        for wav in wavs:
            try:
                samples, sr = load_wav_mono(wav)
            except ValueError as e:
                print(f"  [{key}]  SKIP {wav.name}: {e}")
                total_skipped += 1
                continue

            clip = retrim(samples, sr, args.window_ms, args.pre_ms)
            out_path = out_dir / wav.name   # keep the same filename

            if not args.dry_run:
                write_wav_mono_16bit(out_path, clip, sr)
            written += 1

        status = "would write" if args.dry_run else "wrote"
        print(f"  [{key}]  {status} {written} clips → {out_dir}")
        total_written += written

    print(f"\nDone. {total_written} clips {'would be ' if args.dry_run else ''}written, "
          f"{total_skipped} skipped.")
    if not args.dry_run:
        print(f"\nNext step:")
        print(f"  python github/2_preprocess/spectrogram.py \\")
        print(f"    --input-dir  {args.output_dir} \\")
        print(f"    --output-dir personal/data/spectrograms")


if __name__ == "__main__":
    main()
