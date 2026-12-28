"""
Build a clean, mobile-friendly, interactive static website in ./docs/
for publishing to GitHub Pages (or opening directly in a browser).

Usage (from A:\\audiomoth with your audiomoth conda env active):
    python build_site.py

Only lightweight outputs (docs/index.html, docs/specs/*.png, docs/clips/*.wav)
are written to docs/. Raw recordings in ./recordings/ are never copied.
"""

import glob
import json
import os
import re
import shutil
import struct
import wave
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt, spectrogram as scipy_spectrogram


# --- SITE CONFIGURATION ----------------------------------------------------------------------
SITE_TITLE = "Backyard Birds — AudioMoth Dashboard"
SITE_LOCATION_LABEL = "Albuquerque, NM"  # Keep general (no exact GPS coords on public Pages)
SITE_SUBTITLE = "Passive acoustic monitoring powered by BirdNET-Analyzer"
TIME_ZONE = ZoneInfo("America/Denver")   # Local display timezone (matches Albuquerque, NM)

AUDIO_PATH = "./recordings"
RESULTS_CSV = "./detections_cache.csv"
REJECTED_CSV = "./rejected_detections.csv"
EBIRD_CHECKLIST_JSON = "./ebird_checklist_US-NM.json"
OUT_DIR = "./docs"

EXPORT_MIN_CONFIDENCE = 0.50     # Minimum confidence included in the website slider range
MIN_DURATION_SEC = 3.0           # Exclude 0 s / sub-window files from effort calculations
NOISE_CATEGORIES = {"human vocal", "engine", "dog"}

# Map older BirdNET scientific names to current eBird taxonomy
SCIENTIFIC_NAME_ALIASES = {
    "coccothraustes vespertinus": "hesperiphona vespertina",  # Evening Grosbeak
}

# Audio clip & spectrogram settings
TOP_N_CLIPS_PER_SPECIES = 3      # Audio + spectrogram cards generated per species
CLIP_PADDING_SEC = 1.0           # Extra context seconds before/after BirdNET's 3 s window
CLIP_TARGET_SR = 24000           # 24 kHz mono WAV keeps files compact while covering 0-12 kHz
HIGHPASS_HZ = 200                # Suppress low wind/traffic rumble (<200 Hz)
SPEC_FREQ_MIN_HZ = 150
SPEC_FREQ_MAX_HZ = 8000
SPEC_LOW_FREQ_MAX_HZ = 3000      # Auto-zoom for owls, doves, loons, etc.
SPEC_DYNAMIC_RANGE_DB = 55
SPEC_CMAP = "viridis"
SPEC_DPI = 95

_LOW_FREQ_KEYWORDS = ("owl", "dove", "pigeon", "loon", "bittern", "grouse", "rail", "turkey")
_AUDIOMOTH_ICMT_RE = re.compile(
    r"Recorded at (\d{2}:\d{2}:\d{2} \d{2}/\d{2}/\d{4}) \(([^)]+)\) "
    r"by AudioMoth (\w+) at ([^ ]+) gain while battery was ([0-9.]+)V "
    r"and temperature was ([0-9.-]+)C\.(.*)"
)
# ---------------------------------------------------------------------------------------------


def sanitize_filename(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def parse_utc_offset(tz_label):
    """Parse AudioMoth ICMT timezone label like 'UTC', 'UTC-7', or 'UTC+5:30'."""
    if not tz_label:
        return timezone.utc
    s = tz_label.strip().upper()
    if s in ("UTC", "GMT", "Z"):
        return timezone.utc
    m = re.match(r"^(?:UTC|GMT)\s*([+-])\s*(\d{1,2})(?::?(\d{2}))?$", s)
    if not m:
        return timezone.utc
    sign = 1 if m.group(1) == "+" else -1
    hours = int(m.group(2))
    mins = int(m.group(3) or 0)
    return timezone(sign * timedelta(hours=hours, minutes=mins))


def parse_audiomoth_filename(filename, src_tz=timezone.utc):
    stem = os.path.splitext(os.path.basename(filename))[0]
    try:
        return datetime.strptime(stem, "%Y%m%d_%H%M%S").replace(tzinfo=src_tz).astimezone(TIME_ZONE)
    except ValueError:
        return None


def extract_icmt_comment(file_path):
    with open(file_path, "rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return ""
        while True:
            chunk_hdr = f.read(8)
            if len(chunk_hdr) < 8:
                return ""
            chunk_id, chunk_size = chunk_hdr[:4], struct.unpack("<I", chunk_hdr[4:8])[0]
            if chunk_id == b"LIST":
                list_data = f.read(chunk_size)
                if list_data[:4] == b"INFO":
                    pos = 4
                    while pos + 8 <= len(list_data):
                        sub_id = list_data[pos:pos + 4]
                        sub_size = struct.unpack("<I", list_data[pos + 4:pos + 8])[0]
                        sub_body = list_data[pos + 8:pos + 8 + sub_size]
                        if sub_id == b"ICMT":
                            return sub_body.rstrip(b"\x00").decode("ascii", errors="replace").strip()
                        pos += 8 + sub_size + (sub_size % 2)
                if chunk_size % 2:
                    f.seek(1, os.SEEK_CUR)
            elif chunk_id == b"data":
                return ""
            else:
                f.seek(chunk_size + (chunk_size % 2), os.SEEK_CUR)


def scan_inventory(audio_dir):
    wav_files = sorted(glob.glob(os.path.join(audio_dir, "*.[wW][aA][vV]")))
    rows = []
    for fp in wav_files:
        dur = 0.0
        try:
            with wave.open(fp, "rb") as wf:
                sr = wf.getframerate()
                nframes = wf.getnframes()
                dur = (nframes / sr) if sr > 0 else 0.0
        except Exception:
            continue

        comment = extract_icmt_comment(fp)
        m = _AUDIOMOTH_ICMT_RE.match(comment)
        src_tz = parse_utc_offset(m.group(2)) if m else timezone.utc
        ts = parse_audiomoth_filename(fp, src_tz=src_tz)
        if ts is None and m:
            try:
                ts = datetime.strptime(m.group(1), "%H:%M:%S %d/%m/%Y").replace(tzinfo=src_tz).astimezone(TIME_ZONE)
            except ValueError:
                pass

        rows.append({
            "file_name": os.path.basename(fp),
            "file_path": fp,
            "duration_sec": dur,
            "timestamp": ts,
            "hour": ts.hour if ts is not None else np.nan,
            "eligible": dur >= MIN_DURATION_SEC,
        })
    return pd.DataFrame(rows)


def read_wav_segment(file_path, start_sec, end_sec):
    with wave.open(file_path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth}")
        start_frame = max(0, int(round(start_sec * sr)))
        end_frame = min(total_frames, int(round(end_sec * sr)))
        if end_frame <= start_frame:
            raise ValueError(f"Empty clip slice [{start_sec:.2f}s, {end_sec:.2f}s]")
        wf.setpos(start_frame)
        raw = wf.readframes(end_frame - start_frame)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape((-1, n_channels))[:, 0]
    return samples, sr, start_frame / sr, end_frame / sr


def apply_highpass(samples, sr, cutoff_hz):
    if cutoff_hz <= 0 or cutoff_hz >= 0.5 * sr:
        return samples
    sos = butter(4, cutoff_hz / (0.5 * sr), btype="highpass", output="sos")
    return sosfiltfilt(sos, samples).astype(np.float32)


def save_compact_wav(out_path, samples, sr, target_sr=CLIP_TARGET_SR):
    play_samples = samples
    play_sr = int(sr)
    if target_sr and play_sr > target_sr and play_sr % target_sr == 0:
        factor = play_sr // target_sr
        play_samples = resample_poly(samples, 1, factor).astype(np.float32)
        play_sr = target_sr
    pcm = (np.clip(play_samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(play_sr)
        wf.writeframes(pcm.tobytes())


def save_spectrogram_png(out_path, samples, sr, time_offset, det_start, det_end, f_min, f_max, title):
    nperseg = min(1024, len(samples))
    noverlap = int(nperseg * 0.75)
    freqs, times, Sxx = scipy_spectrogram(
        samples, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, scaling="density"
    )
    Sxx_db = 10.0 * np.log10(np.maximum(Sxx, np.finfo(float).tiny))
    f_mask = (freqs >= f_min) & (freqs <= f_max)
    vis_db = Sxx_db[f_mask, :]
    vmax = float(np.percentile(vis_db, 99.5)) if vis_db.size else 0.0
    vmin = vmax - SPEC_DYNAMIC_RANGE_DB

    fig, ax = plt.subplots(figsize=(8.8, 2.35))
    pcm = ax.pcolormesh(
        times + time_offset, freqs[f_mask], vis_db,
        shading="auto", cmap=SPEC_CMAP, vmin=vmin, vmax=vmax,
    )
    ax.axvline(det_start, color="white", linestyle="--", linewidth=1.3, alpha=0.95, label="BirdNET window")
    ax.axvline(det_end, color="white", linestyle="--", linewidth=1.3, alpha=0.95)
    ax.set_ylim(f_min, f_max)
    ax.set_ylabel("Freq (Hz)", fontsize=8.5)
    ax.set_xlabel("Time in Recording (s)", fontsize=8.5)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.75)
    cb = fig.colorbar(pcm, ax=ax, label="dB/Hz", pad=0.015)
    cb.ax.tick_params(labelsize=7.5)
    cb.set_label("dB/Hz", fontsize=8)
    fig.tight_layout(pad=0.55)
    fig.savefig(out_path, format="png", dpi=SPEC_DPI, bbox_inches="tight")
    plt.close(fig)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__SITE_TITLE__</title>
<style>
  :root {
    --bg: #f4f6f2;
    --surface: #ffffff;
    --border: #dde3da;
    --text: #1c241e;
    --muted: #5b695e;
    --accent: #2f6f4e;
    --accent-soft: #e6f2eb;
    --accent-dark: #214f37;
    --badge: #2457a7;
    --unrec: #eaede8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .wrap {
    max-width: 1120px;
    margin: 0 auto;
    padding: 20px 16px 48px;
  }
  header {
    background: linear-gradient(135deg, #244f38 0%, #3a7554 100%);
    color: #fff;
    padding: 24px 24px 20px;
    border-radius: 14px;
    margin-bottom: 16px;
    box-shadow: 0 4px 16px rgba(28, 36, 30, 0.12);
  }
  header h1 { margin: 0 0 4px; font-size: clamp(22px, 4vw, 30px); letter-spacing: -0.02em; }
  header p { margin: 0; opacity: 0.9; font-size: 14px; }
  .updated { margin-top: 8px; font-size: 12px; opacity: 0.8; }

  .stats {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }
  .stat {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .stat .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .stat .value { font-size: 22px; font-weight: 700; color: var(--accent-dark); margin-top: 2px; }
  .stat .sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 16px;
  }
  .card h2 {
    margin: 0 0 12px;
    font-size: 16px;
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
  }
  .card h2 .hint { font-size: 12px; font-weight: 400; color: var(--muted); }

  .controls {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    align-items: end;
  }
  .ctrl label {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 4px;
  }
  .ctrl label span.val { color: var(--accent-dark); font-variant-numeric: tabular-nums; }
  .ctrl input[type="range"] { width: 100%; accent-color: var(--accent); }
  .ctrl select, .ctrl input[type="search"] {
    width: 100%;
    padding: 7px 9px;
    border: 1px solid var(--border);
    border-radius: 7px;
    font-size: 13px;
    background: #fff;
    color: var(--text);
  }
  .btn-row { display: flex; gap: 8px; flex-wrap: wrap; }
  button {
    padding: 7px 12px;
    border: 1px solid var(--border);
    background: #f8faf7;
    color: var(--text);
    border-radius: 7px;
    cursor: pointer;
    font-size: 12.5px;
    font-weight: 600;
  }
  button:hover { background: var(--accent-soft); border-color: var(--accent); }
  button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  button.primary:hover { background: var(--accent-dark); }

  /* Bar chart */
  .bars { display: flex; flex-direction: column; gap: 6px; }
  .bar-row {
    display: grid;
    grid-template-columns: minmax(135px, 210px) 1fr 44px;
    gap: 10px;
    align-items: center;
    cursor: pointer;
    padding: 3px 6px;
    border-radius: 6px;
    transition: background 0.12s;
  }
  .bar-row:hover { background: var(--accent-soft); }
  .bar-row.active { background: #d2e8db; }
  .bar-label { font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar-track { background: #edf1eb; border-radius: 5px; height: 18px; overflow: hidden; }
  .bar-fill { background: linear-gradient(90deg, #2f6f4e, #5ca17b); height: 100%; border-radius: 5px; min-width: 3px; }
  .bar-count { font-size: 12.5px; text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; font-weight: 600; }

  /* Heatmap */
  .hm-scroll { overflow-x: auto; padding-bottom: 4px; }
  .hm-grid {
    display: grid;
    grid-template-columns: repeat(24, minmax(30px, 1fr));
    gap: 3px;
    min-width: 720px;
  }
  .hm-cell {
    height: 36px;
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    border: 1px solid rgba(0, 0, 0, 0.04);
  }
  .hm-cell.unrec { background: var(--unrec); color: transparent; }
  .hm-hour {
    text-align: center;
    font-size: 10.5px;
    color: var(--muted);
    line-height: 1.2;
    padding-top: 3px;
    font-variant-numeric: tabular-nums;
  }
  .hm-hour .min { display: block; font-size: 9.5px; opacity: 0.78; }
  .hm-legend {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 8px;
    flex-wrap: wrap;
  }
  .hm-swatch {
    width: 14px; height: 14px; border-radius: 3px; display: inline-block; vertical-align: middle; margin-right: 4px;
    border: 1px solid rgba(0, 0, 0, 0.08);
  }

  /* Species cards */
  .species-list { display: flex; flex-direction: column; gap: 10px; }
  details.sp-card {
    border: 1px solid var(--border);
    border-radius: 10px;
    background: #fff;
    overflow: hidden;
  }
  details.sp-card > summary {
    cursor: pointer;
    padding: 11px 14px;
    background: #f5f7f3;
    list-style-position: inside;
    display: flow-root;
  }
  details.sp-card > summary:hover { background: var(--accent-soft); }
  .sp-name { font-weight: 700; font-size: 15px; }
  .sp-sci { font-style: italic; font-size: 12.5px; color: var(--muted); margin-left: 6px; }
  .sp-stats { float: right; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; padding-top: 2px; }
  .clips-wrap { padding: 10px; display: flex; flex-direction: column; gap: 10px; }
  .clip-card {
    border: 1px solid #e6eae3;
    border-radius: 8px;
    padding: 9px 10px;
    background: #fafbf9;
  }
  .clip-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    margin-bottom: 6px;
  }
  .badge {
    background: var(--badge);
    color: #fff;
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 11.5px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }
  audio { height: 32px; max-width: 100%; }
  .clip-card img {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 5px;
    border: 1px solid #e5e7eb;
  }
  .empty {
    text-align: center;
    padding: 28px 16px;
    color: var(--muted);
    font-size: 14px;
  }
  footer {
    text-align: center;
    color: var(--muted);
    font-size: 12px;
    margin-top: 24px;
  }
  @media (max-width: 640px) {
    .bar-row { grid-template-columns: 120px 1fr 36px; }
    .sp-stats { float: none; display: block; margin-top: 2px; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>__SITE_TITLE__</h1>
    <p>__SITE_LOCATION_LABEL__ &middot; __SITE_SUBTITLE__</p>
    <div class="updated" id="meta-line"></div>
  </header>

  <section class="stats" id="stats-grid"></section>

  <section class="card">
    <div class="controls">
      <div class="ctrl">
        <label for="conf-slider">Min Confidence <span class="val" id="conf-val">0.50</span></label>
        <input id="conf-slider" type="range" min="0.50" max="0.98" step="0.01" value="0.50">
      </div>
      <div class="ctrl">
        <label for="species-select">Species</label>
        <select id="species-select"><option value="">All species</option></select>
      </div>
      <div class="ctrl">
        <label for="search-input">Search</label>
        <input id="search-input" type="search" placeholder="Filter species name...">
      </div>
      <div class="ctrl">
        <label for="sort-select">Sort by</label>
        <select id="sort-select">
          <option value="count">Detection count</option>
          <option value="max_conf">Highest confidence</option>
          <option value="alpha">Name (A–Z)</option>
        </select>
      </div>
      <div class="btn-row">
        <button id="btn-expand">Expand all</button>
        <button id="btn-collapse">Collapse all</button>
        <button id="btn-reset" class="primary">Reset</button>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>Detection Frequency <span class="hint">Click a bar to filter to that species</span></h2>
    <div class="bars" id="bar-chart"></div>
  </section>

  <section class="card">
    <h2>Hourly Call Rate <span class="hint" id="hm-subtitle">Color = detections per recorded hour &middot; Number = raw count</span></h2>
    <div class="hm-scroll">
      <div class="hm-grid" id="hm-grid"></div>
      <div class="hm-grid" id="hm-labels"></div>
    </div>
    <div class="hm-legend">
      <span><span class="hm-swatch" style="background:var(--unrec)"></span>No recordings</span>
      <span><span class="hm-swatch" style="background:#f3f7f2"></span>Recorded, 0 detections</span>
      <span><span class="hm-swatch" style="background:#74b49b"></span>Moderate rate</span>
      <span><span class="hm-swatch" style="background:#1c4d3a"></span>Peak rate</span>
    </div>
  </section>

  <section class="card">
    <h2>Species Clips &amp; Spectrograms <span class="hint" id="sp-summary"></span></h2>
    <div class="species-list" id="species-list"></div>
  </section>

  <footer>
    Detections generated locally with BirdNET-Analyzer &amp; AudioMoth. Clips are high-pass filtered (__HIGHPASS_HZ__ Hz) to reduce wind/traffic rumble.
  </footer>
</div>

<script>
const DATA = __DATA_JSON__;

const slider = document.getElementById("conf-slider");
const confVal = document.getElementById("conf-val");
const speciesSelect = document.getElementById("species-select");
const searchInput = document.getElementById("search-input");
const sortSelect = document.getElementById("sort-select");

slider.min = DATA.meta.min_conf.toFixed(2);
slider.value = DATA.meta.min_conf.toFixed(2);
confVal.textContent = Number(slider.value).toFixed(2);

document.getElementById("meta-line").textContent =
  `${DATA.meta.span} · ${DATA.meta.total_files} recordings · Times in ${DATA.meta.tz_label} · Updated ${DATA.meta.generated}`;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, ch => (
    {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]
  ));
}

function rateColor(rate, maxRate) {
  if (!maxRate || rate <= 0) return "#f3f7f2";
  const t = Math.min(1, rate / maxRate);
  // Soft mint (#d7efe3) -> deep forest (#1c4d3a)
  const r = Math.round(215 + (28 - 215) * t);
  const g = Math.round(239 + (77 - 239) * t);
  const b = Math.round(227 + (58 - 227) * t);
  return `rgb(${r},${g},${b})`;
}

function getFilteredDetections(minConf, spFilter, query) {
  return DATA.detections.filter(d => {
    if (d.conf < minConf) return false;
    if (spFilter && d.sp !== spFilter) return false;
    if (query && !d.sp.toLowerCase().includes(query) && !d.sci.toLowerCase().includes(query)) return false;
    return true;
  });
}

function populateSpeciesSelect(minConf) {
  const current = speciesSelect.value;
  const counts = {};
  for (const d of DATA.detections) {
    if (d.conf >= minConf) counts[d.sp] = (counts[d.sp] || 0) + 1;
  }
  const names = Object.keys(counts).sort();
  speciesSelect.innerHTML = `<option value="">All species (${names.length})</option>` +
    names.map(n => `<option value="${esc(n)}">${esc(n)} (${counts[n]})</option>`).join("");
  if (names.includes(current)) speciesSelect.value = current;
}

function render(openOverride = null) {
  const minConf = parseFloat(slider.value);
  confVal.textContent = minConf.toFixed(2);
  populateSpeciesSelect(minConf);

  const spFilter = speciesSelect.value;
  const query = searchInput.value.trim().toLowerCase();
  const sortBy = sortSelect.value;

  const dets = getFilteredDetections(minConf, spFilter, query);

  // Aggregate species stats
  const spMap = {};
  for (const d of dets) {
    if (!spMap[d.sp]) {
      spMap[d.sp] = { sp: d.sp, sci: d.sci, count: 0, maxConf: 0 };
    }
    spMap[d.sp].count += 1;
    if (d.conf > spMap[d.sp].maxConf) spMap[d.sp].maxConf = d.conf;
  }
  const spStats = Object.values(spMap);
  spStats.sort((a, b) => {
    if (sortBy === "max_conf") return b.maxConf - a.maxConf || b.count - a.count;
    if (sortBy === "alpha") return a.sp.localeCompare(b.sp);
    return b.count - a.count || b.maxConf - a.maxConf;
  });

  // Top stats
  const topSp = spStats.length ? spStats.reduce((a, b) => b.count > a.count ? b : a) : null;
  document.getElementById("stats-grid").innerHTML = `
    <div class="stat"><div class="label">Species</div><div class="value">${spStats.length}</div><div class="sub">at conf ≥ ${minConf.toFixed(2)}</div></div>
    <div class="stat"><div class="label">Detections</div><div class="value">${dets.length}</div><div class="sub">${spFilter ? esc(spFilter) : "across all hours"}</div></div>
    <div class="stat"><div class="label">Recording Time</div><div class="value">${DATA.meta.total_hours.toFixed(1)} h</div><div class="sub">${DATA.meta.total_files} eligible WAVs</div></div>
    <div class="stat"><div class="label">Most Frequent</div><div class="value" style="font-size:16px;padding-top:4px">${topSp ? esc(topSp.sp) : "—"}</div><div class="sub">${topSp ? `${topSp.count} det(s), max ${topSp.maxConf.toFixed(2)}` : "none matching"}</div></div>
  `;

  // Bar chart
  const barEl = document.getElementById("bar-chart");
  if (!spStats.length) {
    barEl.innerHTML = `<div class="empty">No detections match your current filters.</div>`;
  } else {
    const maxCnt = Math.max(...spStats.map(s => s.count));
    barEl.innerHTML = spStats.map(s => {
      const pct = (s.count / maxCnt) * 100;
      const active = spFilter === s.sp ? " active" : "";
      return `<div class="bar-row${active}" data-sp="${esc(s.sp)}" title="Click to filter to ${esc(s.sp)}">
        <div class="bar-label">${esc(s.sp)}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="bar-count">${s.count}</div>
      </div>`;
    }).join("");
    barEl.querySelectorAll(".bar-row").forEach(row => {
      row.addEventListener("click", () => {
        const name = row.dataset.sp;
        speciesSelect.value = (speciesSelect.value === name) ? "" : name;
        render();
      });
    });
  }

  // Hourly effort-normalized heatmap
  const hourCounts = new Array(24).fill(0);
  for (const d of dets) {
    if (d.hr >= 0 && d.hr < 24) hourCounts[d.hr] += 1;
  }
  const rates = DATA.effort_min.map((m, h) => m > 0 ? hourCounts[h] / (m / 60) : null);
  const maxRate = Math.max(0, ...rates.filter(r => r !== null));
  document.getElementById("hm-subtitle").textContent = spFilter
    ? `${spFilter} — color = det/hr recorded · number = raw count (${DATA.meta.tz_label})`
    : `All matching species — color = det/hr recorded · number = raw count (${DATA.meta.tz_label})`;

  document.getElementById("hm-grid").innerHTML = rates.map((r, h) => {
    const mins = Math.round(DATA.effort_min[h]);
    if (r === null) {
      return `<div class="hm-cell unrec" title="${String(h).padStart(2,"0")}:00 — no recordings"></div>`;
    }
    const cnt = hourCounts[h];
    const bg = rateColor(r, maxRate);
    const fg = (maxRate > 0 && r / maxRate > 0.55) ? "#ffffff" : "#1c241e";
    return `<div class="hm-cell" style="background:${bg};color:${fg}" title="${String(h).padStart(2,"0")}:00 · ${cnt} det(s) in ${mins} min (${r.toFixed(1)}/hr)">${cnt}</div>`;
  }).join("");

  document.getElementById("hm-labels").innerHTML = DATA.effort_min.map((m, h) => {
    const hh = String(h).padStart(2, "0");
    return `<div class="hm-hour">${hh}${m > 0 ? `<span class="min">${Math.round(m)}m</span>` : ""}</div>`;
  }).join("");

  // Species cards
  const listEl = document.getElementById("species-list");
  document.getElementById("sp-summary").textContent = `${spStats.length} species shown`;
  if (!spStats.length) {
    listEl.innerHTML = `<div class="empty">Try lowering the confidence slider or clearing search.</div>`;
    return;
  }

  listEl.innerHTML = spStats.map((s, idx) => {
    const clips = (DATA.clips[s.sp] || []).filter(c => c.conf >= minConf);
    const isOpen = openOverride !== null
      ? openOverride
      : (spStats.length === 1 || idx < 2);
    const clipHtml = clips.length
      ? clips.map(c => `
          <div class="clip-card">
            <div class="clip-meta">
              <span class="badge">${c.conf.toFixed(2)}</span>
              <strong>${esc(c.when)}</strong>
              <span>${esc(c.file)} &middot; ${c.win_start.toFixed(1)}–${c.win_end.toFixed(1)}s</span>
              <audio controls preload="none" src="${esc(c.audio)}"></audio>
            </div>
            <img loading="lazy" src="${esc(c.spec)}" alt="${esc(s.sp)} spectrogram">
          </div>
        `).join("")
      : `<div class="empty" style="padding:12px">No preview clips saved at ≥ ${minConf.toFixed(2)} (showing top ${DATA.meta.top_n} clips per species).</div>`;

    return `
      <details class="sp-card"${isOpen ? " open" : ""}>
        <summary>
          <span class="sp-name">${esc(s.sp)}</span>
          <span class="sp-sci">(${esc(s.sci)})</span>
          <span class="sp-stats">${s.count} det(s) &middot; max ${s.maxConf.toFixed(2)}</span>
        </summary>
        <div class="clips-wrap">${clipHtml}</div>
      </details>
    `;
  }).join("");
}

slider.addEventListener("input", () => render());
speciesSelect.addEventListener("change", () => render());
searchInput.addEventListener("input", () => render());
sortSelect.addEventListener("change", () => render());
document.getElementById("btn-expand").addEventListener("click", () => render(true));
document.getElementById("btn-collapse").addEventListener("click", () => render(false));
document.getElementById("btn-reset").addEventListener("click", () => {
  slider.value = DATA.meta.min_conf.toFixed(2);
  speciesSelect.value = "";
  searchInput.value = "";
  sortSelect.value = "count";
  render();
});

render();
</script>
</body>
</html>
"""


def main():
    if not os.path.exists(RESULTS_CSV):
        raise FileNotFoundError(f"Missing {RESULTS_CSV}. Run local inference first.")

    print("1/4 Scanning recordings inventory...")
    inv_df = scan_inventory(AUDIO_PATH)
    eligible_df = inv_df[inv_df["eligible"]].copy()
    if len(eligible_df) == 0:
        raise RuntimeError(f"No eligible WAV files found in {AUDIO_PATH}")

    effort_min = (
        eligible_df.dropna(subset=["hour"])
        .assign(hour=lambda d: d["hour"].astype(int))
        .groupby("hour")["duration_sec"]
        .sum()
        .div(60.0)
        .reindex(range(24), fill_value=0.0)
        .tolist()
    )

    print("2/4 Filtering detections...")
    det_df = pd.read_csv(RESULTS_CSV)
    meta_cols = inv_df[["file_name", "timestamp", "hour"]].drop_duplicates("file_name")
    det_df = det_df.merge(meta_cols, on="file_name", how="left")

    det_df = det_df[det_df["confidence"] >= EXPORT_MIN_CONFIDENCE].copy()
    det_df = det_df[~det_df["common_name"].str.lower().isin({c.lower() for c in NOISE_CATEGORIES})].copy()

    if os.path.exists(EBIRD_CHECKLIST_JSON):
        with open(EBIRD_CHECKLIST_JSON, "r", encoding="utf-8") as f:
            expected_sci = set(json.load(f))
        sci_norm = (
            det_df["scientific_name"]
            .fillna("")
            .str.strip()
            .str.lower()
            .replace(SCIENTIFIC_NAME_ALIASES)
        )
        det_df = det_df[sci_norm.isin(expected_sci)].copy()
        print(f"    Applied eBird checklist ({len(expected_sci)} species + {len(SCIENTIFIC_NAME_ALIASES)} alias).")
    else:
        print(f"    Note: {EBIRD_CHECKLIST_JSON} not found; skipping eBird checklist filter.")

    det_df = det_df.dropna(subset=["hour"]).copy()
    det_df["hour"] = det_df["hour"].astype(int)

    if os.path.exists(REJECTED_CSV):
        rej_df = pd.read_csv(REJECTED_CSV)
        if len(rej_df) > 0:
            exact_keys = set()
            seg_keys = set()
            for _, r in rej_df.iterrows():
                fn = str(r.get("file_name", "")).strip()
                st = round(float(r.get("start_time", -1)), 2)
                cn = str(r.get("common_name", "") if pd.notna(r.get("common_name")) else "").strip().lower()
                if cn:
                    exact_keys.add((fn, st, cn))
                else:
                    seg_keys.add((fn, st))
            rej_mask = det_df.apply(
                lambda r: (
                    (str(r["file_name"]).strip(), round(float(r["start_time"]), 2), str(r["common_name"]).strip().lower()) in exact_keys
                    or (str(r["file_name"]).strip(), round(float(r["start_time"]), 2)) in seg_keys
                ),
                axis=1,
            )
            n_rej = int(rej_mask.sum())
            if n_rej > 0:
                print(f"    Excluded {n_rej} manually rejected detection(s) from {REJECTED_CSV}.")
            det_df = det_df[~rej_mask].copy()

    n_sp = det_df["common_name"].nunique()
    print(f"    Exporting {len(det_df)} detections across {n_sp} species (conf >= {EXPORT_MIN_CONFIDENCE:.2f}).")

    # Clean & prepare docs/
    clips_dir = os.path.join(OUT_DIR, "clips")
    specs_dir = os.path.join(OUT_DIR, "specs")
    for sub in (clips_dir, specs_dir):
        if os.path.isdir(sub):
            shutil.rmtree(sub)
        os.makedirs(sub, exist_ok=True)
    open(os.path.join(OUT_DIR, ".nojekyll"), "w").close()

    print(f"3/4 Generating compact clips ({CLIP_TARGET_SR} Hz) & zoomed spectrograms...")
    top_clips_df = (
        det_df.sort_values("confidence", ascending=False)
        .groupby("common_name", as_index=False, group_keys=False)
        .head(TOP_N_CLIPS_PER_SPECIES)
    )
    clips_by_sp = {}
    clip_count = 0
    for _, row in top_clips_df.iterrows():
        sp_name = row["common_name"]
        file_name = row["file_name"]
        conf = float(row["confidence"])
        det_start = float(row["start_time"])
        det_end = float(row["end_time"])
        ts = row["timestamp"]
        if pd.notna(ts):
            local_ts = ts.astimezone(TIME_ZONE) if ts.tzinfo is not None else ts.replace(tzinfo=TIME_ZONE)
            det_local_ts = local_ts + timedelta(seconds=det_start)
            when_str = det_local_ts.strftime("%b %d, %I:%M:%S %p %Z")
            local_stem = local_ts.strftime("%Y%m%d_%H%M%S")
            title_when = local_ts.strftime("%b %d, %I:%M %p %Z")
        else:
            when_str = file_name
            local_stem = sanitize_filename(os.path.splitext(file_name)[0])
            title_when = file_name

        src_path = os.path.join(AUDIO_PATH, file_name)
        if not os.path.exists(src_path):
            print(f"    Skipping missing WAV: {src_path}")
            continue

        raw_samples, sr, clip_start, clip_end = read_wav_segment(
            src_path, det_start - CLIP_PADDING_SEC, det_end + CLIP_PADDING_SEC
        )
        clean_samples = apply_highpass(raw_samples, sr, HIGHPASS_HZ)

        is_low_freq = any(kw in sp_name.lower() for kw in _LOW_FREQ_KEYWORDS)
        f_max = SPEC_LOW_FREQ_MAX_HZ if is_low_freq else SPEC_FREQ_MAX_HZ

        stem = f"{sanitize_filename(sp_name)}_{local_stem}_{int(round(det_start))}s"
        wav_rel = f"clips/{stem}.wav"
        png_rel = f"specs/{stem}.png"

        save_compact_wav(os.path.join(OUT_DIR, wav_rel), clean_samples, sr)
        save_spectrogram_png(
            os.path.join(OUT_DIR, png_rel),
            clean_samples, sr, clip_start, det_start, det_end,
            SPEC_FREQ_MIN_HZ, f_max,
            f"{sp_name} ({conf:.2f}) — {title_when} — {SPEC_FREQ_MIN_HZ}–{f_max} Hz, HP {HIGHPASS_HZ} Hz",
        )
        clips_by_sp.setdefault(sp_name, []).append({
            "conf": round(conf, 4),
            "file": file_name,
            "when": when_str,
            "win_start": round(det_start, 2),
            "win_end": round(det_end, 2),
            "audio": wav_rel,
            "spec": png_rel,
        })
        clip_count += 1

    # Compact detection payload for live JS filtering
    det_records = [
        {
            "sp": r["common_name"],
            "sci": str(r.get("scientific_name", "") or ""),
            "conf": round(float(r["confidence"]), 4),
            "hr": int(r["hour"]),
        }
        for _, r in det_df.iterrows()
    ]

    ts_min = eligible_df["timestamp"].min()
    ts_max = eligible_df["timestamp"].max()
    tz_label = ts_max.tzname() if (pd.notna(ts_max) and ts_max.tzinfo is not None) else str(TIME_ZONE)
    span_str = f"{ts_min.strftime('%b %d')}–{ts_max.strftime('%b %d, %Y')}" if pd.notna(ts_min) else "Unknown dates"
    payload = {
        "meta": {
            "span": span_str,
            "tz_label": tz_label,
            "total_files": int(len(eligible_df)),
            "total_hours": round(float(eligible_df["duration_sec"].sum() / 3600.0), 2),
            "min_conf": EXPORT_MIN_CONFIDENCE,
            "top_n": TOP_N_CLIPS_PER_SPECIES,
            "generated": datetime.now(TIME_ZONE).strftime("%b %d, %Y %I:%M %p %Z"),
        },
        "effort_min": [round(x, 2) for x in effort_min],
        "detections": det_records,
        "clips": clips_by_sp,
    }

    print("4/4 Writing docs/index.html...")
    html_out = (
        HTML_TEMPLATE
        .replace("__SITE_TITLE__", SITE_TITLE)
        .replace("__SITE_LOCATION_LABEL__", SITE_LOCATION_LABEL)
        .replace("__SITE_SUBTITLE__", SITE_SUBTITLE)
        .replace("__HIGHPASS_HZ__", str(HIGHPASS_HZ))
        .replace("__DATA_JSON__", json.dumps(payload, separators=(",", ":")))
    )
    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html_out)

    total_bytes = sum(
        os.path.getsize(os.path.join(root, fn))
        for root, _, files in os.walk(OUT_DIR)
        for fn in files
    )
    print(f"Done! Generated {OUT_DIR}/ ({clip_count} clip+spectrogram pairs, {total_bytes / (1024 * 1024):.2f} MB total).")


if __name__ == "__main__":
    main()
