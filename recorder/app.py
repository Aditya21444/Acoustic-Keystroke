#!/usr/bin/env python3
"""
Acoustic Keystroke Recording Backend
Flask server for receiving, validating, and storing WAV recordings.
"""

import os
import re
import json
import struct
import shutil
import zipfile
import tempfile
import datetime
import csv
from pathlib import Path

from flask import Flask, request, jsonify, send_file, abort
from flask_cors import CORS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "personal" / "data" / "raw"
METADATA_FILE = BASE_DIR / "personal" / "data" / "metadata.csv"

# Each entry is an exact key label as sent by the frontend.
# Single letters/digits are stored as-is; named keys use their full label.
ALLOWED_KEYS: set[str] = set([
    # Letters
    *"abcdefghijklmnopqrstuvwxyz",
    # Digits
    *"0123456789",
    # Named keys — must match frontend `value` fields exactly
    "space", "enter", "backspace", "tab", "shift", "ctrl", "alt",
    "comma", "period", "slash", "backslash", "semicolon", "apostrophe",
    "minus", "equal", "leftbracket", "rightbracket", "grave",
    "up", "down", "left", "right",
    "exclamation", "at", "hash", "dollar", "percent", "caret",
    "ampersand", "asterisk", "lparen", "rparen", "underscore", "plus",
    "tilde", "backtick", "pipe", "colon", "lessthan", "greaterthan",
    "question", "doublequote",
    "del", "insert", "home", "end", "pageup", "pagedown",
    "f1", "f2", "f3", "f4", "f5", "f6",
    "f7", "f8", "f9", "f10", "f11", "f12",
])

WAV_HEADER_SIZE = 44
MIN_WAV_SIZE = WAV_HEADER_SIZE + 882  # at least 10 ms of audio @ 44100 Hz mono 16-bit
MAX_WAV_SIZE = 44100 * 2 * 10  # 10 seconds max (stereo 16-bit)

EXPECTED_SAMPLE_RATE = 44100
EXPECTED_BIT_DEPTH = 16

app = Flask(__name__, static_folder="static", static_url_path="/static")
CORS(app, resources={r"/api/*": {"origins": "*"}})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sanitize_key_label(label: str) -> str:
    """
    Normalise a key label to its canonical, filesystem-safe form.

    Single letters/digits pass through as-is.  Named key labels (e.g.
    "space", "enter") are already alphanumeric, so no substitution is
    needed.  The function does NOT map arbitrary punctuation to '_';
    callers must validate against ALLOWED_KEYS before calling this.
    """
    return label.strip().lower()


def parse_wav_header(data: bytes) -> dict | None:
    """
    Parse a WAV file header and return metadata, or None if invalid.
    Expects standard PCM WAV (RIFF…WAVE fmt  data).
    """
    if len(data) < WAV_HEADER_SIZE:
        return None

    try:
        riff, size, wave = struct.unpack_from('<4sI4s', data, 0)
        if riff != b'RIFF' or wave != b'WAVE':
            return None

        # Find fmt chunk
        offset = 12
        fmt_data = None
        data_size = None
        data_offset = None

        while offset + 8 <= len(data):
            chunk_id = data[offset:offset + 4]
            chunk_size = struct.unpack_from('<I', data, offset + 4)[0]
            chunk_data = data[offset + 8: offset + 8 + chunk_size]

            if chunk_id == b'fmt ':
                fmt_data = chunk_data
            elif chunk_id == b'data':
                data_size = chunk_size
                data_offset = offset + 8

            offset += 8 + chunk_size
            # 2-byte alignment
            if chunk_size % 2 != 0:
                offset += 1

        if fmt_data is None or len(fmt_data) < 16:
            return None

        (audio_format, num_channels, sample_rate,
         byte_rate, block_align, bits_per_sample) = struct.unpack_from('<HHIIHH', fmt_data, 0)

        if audio_format != 1:  # Only PCM
            return None

        if data_size is None:
            return None

        num_samples = data_size // block_align
        duration_seconds = num_samples / sample_rate if sample_rate else 0

        return {
            "audio_format": audio_format,
            "num_channels": num_channels,
            "sample_rate": sample_rate,
            "byte_rate": byte_rate,
            "block_align": block_align,
            "bits_per_sample": bits_per_sample,
            "data_size": data_size,
            "num_samples": num_samples,
            "duration_seconds": round(duration_seconds, 4),
        }

    except struct.error:
        return None


def get_next_sample_number(key_dir: Path, key_label: str) -> int:
    """Return the next available sample number for the given key directory."""
    existing = list(key_dir.glob(f"{key_label}_*.wav"))
    if not existing:
        return 1

    nums = []
    for p in existing:
        m = re.match(rf'^{re.escape(key_label)}_(\d+)\.wav$', p.name)
        if m:
            nums.append(int(m.group(1)))

    return max(nums) + 1 if nums else 1


def append_metadata(record: dict):
    """Append a metadata record to the CSV file."""
    METADATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "key_label", "sample_number", "filename", "timestamp",
        "sample_rate", "num_channels", "bits_per_sample",
        "duration_seconds", "file_size_bytes",
        "threshold", "cooldown_ms", "pre_buffer_ms", "post_buffer_ms",
    ]

    write_header = not METADATA_FILE.exists()
    with open(METADATA_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(record)


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    return app.send_static_file("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "time": datetime.datetime.now(datetime.timezone.utc).isoformat()})


@app.route("/api/upload", methods=["POST"])
def upload():
    """
    Receive a WAV file for a given key label.

    Form fields:
      - file   : WAV binary
      - key    : key label string
      - threshold      : float (optional, for metadata)
      - cooldown_ms    : int (optional)
      - pre_buffer_ms  : int (optional)
      - post_buffer_ms : int (optional)
    """
    # --- Validate key label ---
    key_raw = request.form.get("key", "").strip()
    if not key_raw:
        return jsonify({"error": "Missing 'key' field"}), 400

    key_label = sanitize_key_label(key_raw)
    if key_label not in ALLOWED_KEYS:
        return jsonify({"error": f"Unknown key label: {key_raw!r}"}), 400

    # --- Validate file ---
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    wav_file = request.files["file"]
    wav_data = wav_file.read()

    if len(wav_data) < MIN_WAV_SIZE:
        return jsonify({"error": f"File too small ({len(wav_data)} bytes); minimum is {MIN_WAV_SIZE}"}), 400

    if len(wav_data) > MAX_WAV_SIZE:
        return jsonify({"error": f"File too large ({len(wav_data)} bytes)"}), 400

    wav_meta = parse_wav_header(wav_data)
    if wav_meta is None:
        return jsonify({"error": "Invalid or non-PCM WAV file"}), 400

    if wav_meta["bits_per_sample"] != EXPECTED_BIT_DEPTH:
        return jsonify({
            "error": f"Expected {EXPECTED_BIT_DEPTH}-bit audio, got {wav_meta['bits_per_sample']}-bit"
        }), 400

    if wav_meta["sample_rate"] != EXPECTED_SAMPLE_RATE:
        return jsonify({
            "error": f"Expected {EXPECTED_SAMPLE_RATE} Hz, got {wav_meta['sample_rate']} Hz"
        }), 400

    if wav_meta["duration_seconds"] < 0.01:
        return jsonify({"error": "Audio duration too short (< 10 ms)"}), 400

    # --- Check for clipping (simple scan of 16-bit samples) ---
    # Read data chunk
    # Count samples at max/min int16 value
    import struct as st
    num_samples = wav_meta["num_samples"]
    # Data starts at header; find data offset
    data_start = WAV_HEADER_SIZE  # approximate; good enough for validation
    # Find the data chunk more precisely
    offset = 12
    actual_data_start = None
    actual_data_size = None
    while offset + 8 <= len(wav_data):
        cid = wav_data[offset:offset + 4]
        csz = st.unpack_from('<I', wav_data, offset + 4)[0]
        if cid == b'data':
            actual_data_start = offset + 8
            actual_data_size = csz
            break
        offset += 8 + csz
        if csz % 2 != 0:
            offset += 1

    if actual_data_start is not None:
        samples_bytes = wav_data[actual_data_start: actual_data_start + actual_data_size]
        n = len(samples_bytes) // 2
        if n > 0:
            samples = st.unpack(f'<{n}h', samples_bytes[:n * 2])
            clip_count = sum(1 for s in samples if s == 32767 or s == -32768)
            clip_ratio = clip_count / n
            if clip_ratio > 0.01:  # more than 1% clipped
                return jsonify({
                    "error": f"Audio appears clipped ({clip_ratio:.1%} of samples at max/min)"
                }), 400

    # --- Save file ---
    key_dir = DATA_DIR / key_label
    key_dir.mkdir(parents=True, exist_ok=True)

    sample_num = get_next_sample_number(key_dir, key_label)
    filename = f"{key_label}_{sample_num:03d}.wav"
    file_path = key_dir / filename

    # Double-check collision (race condition safety)
    if file_path.exists():
        sample_num = get_next_sample_number(key_dir, key_label)
        filename = f"{key_label}_{sample_num:03d}.wav"
        file_path = key_dir / filename

    file_path.write_bytes(wav_data)

    # --- Save metadata ---
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    record = {
        "key_label": key_raw,
        "sample_number": sample_num,
        "filename": filename,
        "timestamp": timestamp,
        "sample_rate": wav_meta["sample_rate"],
        "num_channels": wav_meta["num_channels"],
        "bits_per_sample": wav_meta["bits_per_sample"],
        "duration_seconds": wav_meta["duration_seconds"],
        "file_size_bytes": len(wav_data),
        "threshold": request.form.get("threshold", ""),
        "cooldown_ms": request.form.get("cooldown_ms", ""),
        "pre_buffer_ms": request.form.get("pre_buffer_ms", ""),
        "post_buffer_ms": request.form.get("post_buffer_ms", ""),
    }
    append_metadata(record)

    return jsonify({
        "success": True,
        "filename": filename,
        "sample_number": sample_num,
        "key_label": key_raw,
        "duration_seconds": wav_meta["duration_seconds"],
    }), 201


@app.route("/api/progress", methods=["GET"])
def progress():
    """Return per-key sample counts."""
    result = {}
    if DATA_DIR.exists():
        for key_dir in sorted(DATA_DIR.iterdir()):
            if key_dir.is_dir():
                wavs = list(key_dir.glob("*.wav"))
                result[key_dir.name] = len(wavs)
    return jsonify(result)


@app.route("/api/keys/<key_label>", methods=["GET"])
def key_info(key_label):
    """Return sample list for one key."""
    safe = sanitize_key_label(key_label)
    if safe not in ALLOWED_KEYS:
        return jsonify({"error": f"Unknown key label: {key_label!r}"}), 400
    key_dir = DATA_DIR / safe
    if not key_dir.exists():
        return jsonify({"key": safe, "count": 0, "samples": []})

    samples = []
    for wav in sorted(key_dir.glob("*.wav")):
        samples.append({
            "filename": wav.name,
            "size_bytes": wav.stat().st_size,
        })
    return jsonify({"key": safe, "count": len(samples), "samples": samples})


@app.route("/api/keys/<key_label>/delete", methods=["POST"])
def delete_key(key_label):
    """Delete all recordings for a key and remove its metadata rows."""
    safe = sanitize_key_label(key_label)
    if safe not in ALLOWED_KEYS:
        return jsonify({"error": f"Unknown key label: {key_label!r}"}), 400

    # Remove audio files
    key_dir = DATA_DIR / safe
    if key_dir.exists():
        shutil.rmtree(key_dir)

    # Rewrite metadata CSV without this key's rows
    if METADATA_FILE.exists():
        tmp_path = METADATA_FILE.with_suffix(".tmp")
        kept = 0
        removed = 0
        with open(METADATA_FILE, newline="", encoding="utf-8") as fin, \
             open(tmp_path, "w", newline="", encoding="utf-8") as fout:
            reader = csv.DictReader(fin)
            if reader.fieldnames:
                writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    # Match on the sanitised label so the comparison is
                    # consistent regardless of how the original was stored.
                    if sanitize_key_label(row.get("key_label", "")) == safe:
                        removed += 1
                    else:
                        writer.writerow(row)
                        kept += 1
        # Atomic replace; if tmp is empty (no rows left), keep an empty CSV
        # with just the header rather than deleting the file.
        tmp_path.replace(METADATA_FILE)
    else:
        removed = 0

    return jsonify({"success": True, "key": safe})


@app.route("/api/export", methods=["GET"])
def export_dataset():
    """
    Stream a ZIP archive of the entire dataset including metadata.
    """
    if not DATA_DIR.exists():
        return jsonify({"error": "No data recorded yet"}), 404

    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp.close()

    with zipfile.ZipFile(tmp.name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in DATA_DIR.rglob("*"):
            if path.is_file():
                arcname = path.relative_to(DATA_DIR.parent.parent)
                zf.write(path, arcname)
        # Include metadata CSV
        if METADATA_FILE.exists():
            zf.write(METADATA_FILE, "personal/data/metadata.csv")

    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    return send_file(
        tmp.name,
        as_attachment=True,
        download_name=f"keystroke_dataset_{timestamp}.zip",
        mimetype="application/zip",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import ssl
    import sys

    cert_file = BASE_DIR / "certs" / "cert.pem"
    key_file = BASE_DIR / "certs" / "key.pem"

    if not cert_file.exists() or not key_file.exists():
        print("ERROR: SSL certificates not found in ./certs/")
        print("Run ./setup.sh first to generate locally trusted certificates.")
        sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert_file), str(key_file))

    host = "0.0.0.0"
    port = 5443

    print(f"\n{'='*60}")
    print(f"  Keystroke Recorder Backend")
    print(f"{'='*60}")
    print(f"  Listening on: https://0.0.0.0:{port}")
    print(f"  Data saved to: {DATA_DIR}")
    print(f"{'='*60}\n")
    print("  Open on your phone:")

    # Try to find a likely LAN IP
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        lan_ip = s.getsockname()[0]
        s.close()
        print(f"  https://{lan_ip}:{port}\n")
    except Exception:
        print(f"  https://<your-laptop-ip>:{port}\n")

    app.run(host=host, port=port, ssl_context=context, debug=False)
