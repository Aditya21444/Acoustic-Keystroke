#!/usr/bin/env python3
"""
find_peaks.py — Adaptive keystroke peak-finder for continuous WAV recordings.

Usage:
    python find_peaks.py recording.wav --expected 25 --window-ms 330

Place in personal/notebooks/ and run against any continuous recording.
Requires: numpy, matplotlib  (both already in the reference venv)
No librosa needed.
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# WAV loading (no external deps — mirrors the backend's approach)
# ---------------------------------------------------------------------------

def load_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """
    Load a WAV file and return (samples_float32, sample_rate).
    Mixes down to mono if stereo. Accepts 16-bit or 32-bit PCM.
    Raises ValueError for anything else.
    """
    data = path.read_bytes()
    if len(data) < 44 or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError("Not a valid WAV file")

    offset = 12
    fmt_data = None
    audio_bytes = None

    while offset + 8 <= len(data):
        chunk_id = data[offset:offset + 4]
        chunk_size = struct.unpack_from('<I', data, offset + 4)[0]
        chunk_data = data[offset + 8: offset + 8 + chunk_size]

        if chunk_id == b'fmt ':
            fmt_data = chunk_data
        elif chunk_id == b'data':
            audio_bytes = chunk_data
            break  # stop after first data chunk

        offset += 8 + chunk_size
        if chunk_size % 2 != 0:
            offset += 1

    if fmt_data is None or len(fmt_data) < 16:
        raise ValueError("Missing or truncated fmt chunk")
    if audio_bytes is None:
        raise ValueError("Missing data chunk")

    (audio_format, num_channels, sample_rate,
     _, _, bits_per_sample) = struct.unpack_from('<HHIIHH', fmt_data, 0)

    if audio_format != 1:
        raise ValueError(f"Only PCM WAV supported (got format {audio_format})")
    if bits_per_sample == 16:
        samples = np.frombuffer(audio_bytes, dtype='<i2').astype(np.float32) / 32768.0
    elif bits_per_sample == 32:
        samples = np.frombuffer(audio_bytes, dtype='<i4').astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported bit depth: {bits_per_sample}")

    if num_channels > 1:
        samples = samples.reshape(-1, num_channels).mean(axis=1)

    return samples, sample_rate


# ---------------------------------------------------------------------------
# Adaptive peak-finding
# ---------------------------------------------------------------------------

def compute_energy_envelope(samples: np.ndarray, sr: int, frame_ms: int = 10) -> np.ndarray:
    """
    Compute RMS energy in non-overlapping frames.
    Returns array of per-frame RMS values (same length as frames).
    """
    frame_len = int(sr * frame_ms / 1000)
    # Trim to whole frames
    n_frames = len(samples) // frame_len
    trimmed = samples[:n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt((trimmed ** 2).mean(axis=1))
    return rms


def find_peaks_adaptive(
    rms: np.ndarray,
    expected: int,
    frame_ms: int = 10,
    min_gap_ms: int = 150,
) -> np.ndarray:
    """
    Adapt the energy threshold until we find exactly `expected` peaks.

    Strategy: binary-search on threshold between (noise_floor, max_rms).
    Returns frame indices of detected peaks.

    min_gap_ms: minimum silence between two distinct keypresses (frames).
    """
    min_gap_frames = max(1, min_gap_ms // frame_ms)
    noise_floor = np.percentile(rms, 20)   # 20th percentile = ambient
    rms_max     = rms.max()

    if rms_max <= noise_floor:
        raise ValueError("Signal appears silent — check the recording")

    lo, hi = noise_floor, rms_max
    best_peaks = np.array([], dtype=int)

    for _ in range(60):  # bisection iterations
        mid = (lo + hi) / 2
        peaks = _extract_peaks(rms, mid, min_gap_frames)
        n = len(peaks)
        if n == expected:
            return peaks
        elif n > expected:
            lo = mid   # threshold too low → raise it
        else:
            hi = mid   # threshold too high → lower it

        # Track closest result
        if best_peaks.size == 0 or abs(len(peaks) - expected) < abs(len(best_peaks) - expected):
            best_peaks = peaks

    return best_peaks


def _extract_peaks(rms: np.ndarray, threshold: float, min_gap: int) -> np.ndarray:
    """
    Given a threshold, extract one peak per contiguous run above it,
    enforcing a minimum gap between peaks.
    """
    above = rms >= threshold
    peaks = []
    i = 0
    while i < len(above):
        if above[i]:
            # Find end of this run
            j = i
            while j < len(above) and above[j]:
                j += 1
            # Peak = frame with max RMS in the run
            peak = i + int(np.argmax(rms[i:j]))
            if not peaks or (peak - peaks[-1]) >= min_gap:
                peaks.append(peak)
            i = j
        else:
            i += 1
    return np.array(peaks, dtype=int)


# ---------------------------------------------------------------------------
# Slice extraction
# ---------------------------------------------------------------------------

def extract_clips(
    samples: np.ndarray,
    sr: int,
    peak_frames: np.ndarray,
    frame_ms: int,
    window_ms: int = 330,
    pre_ms: int = 60,
) -> list[np.ndarray]:
    """
    For each detected peak frame, extract a window_ms clip centred
    slightly after the onset (pre_ms before the peak frame start).
    Returns list of float32 arrays.
    """
    clips = []
    frame_len   = int(sr * frame_ms  / 1000)
    window_len  = int(sr * window_ms / 1000)
    pre_len     = int(sr * pre_ms    / 1000)

    for pf in peak_frames:
        onset = pf * frame_len - pre_len
        start = max(0, onset)
        end   = start + window_len
        if end > len(samples):
            end   = len(samples)
            start = max(0, end - window_len)
        clips.append(samples[start:end].copy())

    return clips


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_results(
    samples: np.ndarray,
    sr: int,
    rms: np.ndarray,
    frame_ms: int,
    peak_frames: np.ndarray,
    expected: int,
    out_path: Path | None,
):
    t_audio = np.linspace(0, len(samples) / sr, len(samples))
    t_rms   = (np.arange(len(rms)) + 0.5) * frame_ms / 1000

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    fig.suptitle(
        f"Peak detection  |  found {len(peak_frames)} / expected {expected}",
        fontsize=13,
    )

    # Waveform
    ax1.plot(t_audio, samples, color='steelblue', linewidth=0.4, alpha=0.7)
    ax1.set_ylabel("Amplitude")
    ax1.set_title("Waveform")
    for pf in peak_frames:
        t = pf * frame_ms / 1000
        ax1.axvline(t, color='tomato', linewidth=1.0, alpha=0.8)

    # RMS envelope
    ax2.plot(t_rms, rms, color='darkorange', linewidth=1.0)
    ax2.set_ylabel("RMS energy")
    ax2.set_xlabel("Time (s)")
    ax2.set_title("Energy envelope (10 ms frames)")
    for pf in peak_frames:
        t = pf * frame_ms / 1000
        ax2.axvline(t, color='tomato', linewidth=1.0, alpha=0.8, label='_')
    ax2.scatter(
        peak_frames * frame_ms / 1000,
        rms[peak_frames],
        color='red', zorder=5, s=30,
    )

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=120)
        print(f"Plot saved → {out_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Save clips as WAV
# ---------------------------------------------------------------------------

def write_wav_mono_16bit(path: Path, samples: np.ndarray, sr: int):
    """Write a float32 array as 16-bit mono PCM WAV."""
    int16 = np.clip(samples, -1.0, 1.0)
    int16 = (int16 * 32767).astype('<i2')
    data_bytes = int16.tobytes()
    n_bytes = len(data_bytes)

    with open(path, 'wb') as f:
        def w(fmt, *v): f.write(struct.pack(fmt, *v))
        f.write(b'RIFF')
        w('<I', 36 + n_bytes)
        f.write(b'WAVE')
        f.write(b'fmt ')
        w('<I', 16)
        w('<H', 1)       # PCM
        w('<H', 1)       # mono
        w('<I', sr)
        w('<I', sr * 2)  # byte rate
        w('<H', 2)       # block align
        w('<H', 16)      # bits per sample
        f.write(b'data')
        w('<I', n_bytes)
        f.write(data_bytes)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Adaptive keystroke peak-finder")
    ap.add_argument("wav", type=Path, help="Path to continuous WAV recording")
    ap.add_argument("--expected", type=int, default=25,
                    help="Expected number of keypresses (default: 25)")
    ap.add_argument("--window-ms", type=int, default=330,
                    help="Clip window length in ms (default: 330)")
    ap.add_argument("--frame-ms", type=int, default=10,
                    help="RMS frame size in ms (default: 10)")
    ap.add_argument("--min-gap-ms", type=int, default=150,
                    help="Min ms between two distinct events (default: 150)")
    ap.add_argument("--save-clips", action="store_true",
                    help="Save extracted clips as WAV files next to the input")
    ap.add_argument("--plot", type=Path, default=None,
                    help="Save plot to this path instead of showing it (e.g. plot.png)")
    ap.add_argument("--no-plot", action="store_true",
                    help="Skip plotting entirely")
    args = ap.parse_args()

    if not args.wav.exists():
        print(f"ERROR: file not found: {args.wav}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {args.wav} …")
    samples, sr = load_wav_mono(args.wav)
    duration = len(samples) / sr
    print(f"  {duration:.1f}s  |  {sr} Hz  |  {len(samples):,} samples")

    print(f"Computing energy envelope ({args.frame_ms} ms frames) …")
    rms = compute_energy_envelope(samples, sr, frame_ms=args.frame_ms)

    print(f"Searching for {args.expected} peaks …")
    peaks = find_peaks_adaptive(
        rms,
        expected=args.expected,
        frame_ms=args.frame_ms,
        min_gap_ms=args.min_gap_ms,
    )

    print(f"\nResult: {len(peaks)} peaks detected (expected {args.expected})")
    if len(peaks) != args.expected:
        print("  WARNING: count mismatch — try adjusting --min-gap-ms or --expected")

    for i, pf in enumerate(peaks, 1):
        t = pf * args.frame_ms / 1000
        print(f"  [{i:02d}]  t={t:.3f}s  rms={rms[pf]:.5f}")

    if args.save_clips:
        clips = extract_clips(samples, sr, peaks, args.frame_ms, args.window_ms)
        stem = args.wav.stem
        for i, clip in enumerate(clips, 1):
            out = args.wav.parent / f"{stem}_clip_{i:03d}.wav"
            write_wav_mono_16bit(out, clip, sr)
            print(f"  Saved {out.name}")
        print(f"Saved {len(clips)} clips.")

    if not args.no_plot:
        plot_results(samples, sr, rms, args.frame_ms, peaks, args.expected,
                     out_path=args.plot)


if __name__ == "__main__":
    main()
