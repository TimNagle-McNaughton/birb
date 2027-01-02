"""
Build a clean, mobile-friendly, interactive static website in ./docs/
for publishing to GitHub Pages (or opening directly in a browser).

Usage (from A:\\audiomoth with your audiomoth conda env active):
    python build_site.py

Only lightweight outputs (docs/index.html, docs/specs/*.png, docs/clips/*.wav)
are written to docs/. Raw recordings in ./recordings/ are never copied.
"""

import base64
import glob
import json
import math
import os
import re
import shutil
import struct
import urllib.error
import urllib.request
import wave
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import (
    butter,
    resample_poly,
    sosfiltfilt,
    spectrogram as scipy_spectrogram,
)

# --- SITE CONFIGURATION ----------------------------------------------------------------------
SITE_TITLE = "AudioMoth Dashboard"
SITE_LOCATION_LABEL = (
    "Albuquerque, NM"  # Keep general (no exact GPS coords on public Pages)
)
SITE_APPROX_COORDS = (
    35.1,
    -106.7,
)  # Rounded to ~0.1 deg for accurate sunrise/sunset (<1 min)
SITE_SUBTITLE = "Passive acoustic monitoring powered by BirdNET-Analyzer"
TIME_ZONE = ZoneInfo(
    "America/Denver"
)  # Local display timezone (matches Albuquerque, NM)

AUDIO_PATH = "./recordings"
RESULTS_CSV = "./detections_cache.csv"
REJECTED_CSV = "./rejected_detections.csv"
VERIFIED_SPECIES_CSV = "./verified_species.csv"
BIRD_MASSES_CSV = "./bird_masses.csv"
EBIRD_CHECKLIST_JSON = "./ebird_checklist_US-NM.json"
OUT_DIR = "./docs"

EXPORT_MIN_CONFIDENCE = 0.50  # Minimum confidence included in the website slider range
MIN_DURATION_SEC = 3.0  # Exclude 0 s / sub-window files from effort calculations
NOISE_CATEGORIES = {"human vocal", "engine", "dog"}

# Map older BirdNET scientific names to current eBird taxonomy
SCIENTIFIC_NAME_ALIASES = {
    "coccothraustes vespertinus": "hesperiphona vespertina",  # Evening Grosbeak
}

# Audio clip & spectrogram settings
TOP_N_CLIPS_PER_SPECIES = 3  # Audio + spectrogram cards generated per species
CLIP_PADDING_SEC = 1.0  # Extra context seconds before/after BirdNET's 3 s window
CLIP_TARGET_SR = 24000  # 24 kHz mono WAV keeps files compact while covering 0-12 kHz
HIGHPASS_HZ = 200  # Suppress low wind/traffic rumble (<200 Hz)
SPEC_FREQ_MIN_HZ = 150
SPEC_FREQ_MAX_HZ = 8000
SPEC_LOW_FREQ_MAX_HZ = 3000  # Auto-zoom for owls, doves, loons, etc.
SPEC_DYNAMIC_RANGE_DB = 55
SPEC_CMAP = "viridis"
SPEC_DPI = 95

# Japanese Woodblock collage illustrations (from Twarner491/AvianVisitors, CC BY-NC-SA 4.0)
ENABLE_BIRD_COLLAGE = True
ILLUSTRATIONS_CACHE_DIR = "./illustrations"
AVIAN_BUNDLE_ID = "official-japanese-woodblock-us"
AVIAN_CATALOG_URL = (
    "https://raw.githubusercontent.com/Twarner491/AvianVisitors/"
    "avian-visitors/avian/bundles/catalog-v1.json"
)
AVIAN_OBJECTS_BASE_URL = "https://avianvisitors.com/api/bundles/objects"
AVIAN_VISITORS_BASE_URL = (
    "https://raw.githubusercontent.com/Twarner491/AvianVisitors/"
    "avian-visitors/avian/assets/illustrations"
)
BIRD_MAX_DIM_PX = 380
BIRD_WEBP_QUALITY = 84
MASK_GRID_WIDTH = 32  # Downsampled alpha-mask width for fast JS spiral packing

# Optional per-species body mass overrides (grams); primary source is BIRD_MASSES_CSV (AVONET, ~12,310 species)
BIRD_MASS_G = {}
DEFAULT_BIRD_MASS_G = 45.0

WATER_ORDERS = {
    "Anseriformes",
    "Gaviiformes",
    "Podicipediformes",
    "Pelecaniformes",
    "Suliformes",
    "Charadriiformes",
    "Phoenicopteriformes",
}
WATER_FAMILIES = {
    "Gruidae",
    "Rallidae",
    "Ardeidae",
    "Threskiornithidae",
    "Alcedinidae",
    "Cinclidae",
}
RAPTOR_ORDERS = {"Strigiformes", "Accipitriformes", "Falconiformes", "Cathartiformes"}
CLIMBER_FAMILIES = {"Picidae", "Sittidae", "Certhiidae"}
DOVE_FAMILIES = {"Columbidae"}
CORVID_FAMILIES = {"Corvidae"}


def load_bird_traits(path=BIRD_MASSES_CSV):
    """Load {scientific_name_lower: {mass_g, order, family, migration}} from bird_masses.csv (AVONET)."""
    traits = {}
    if not os.path.exists(path):
        return traits
    try:
        df_m = pd.read_csv(path)
        for _, r in df_m.iterrows():
            sci = str(r.get("scientific_name", "") or "").strip().lower()
            if not sci:
                continue
            mass_val = None
            try:
                m = float(r.get("mass_g"))
                if m > 0:
                    mass_val = m
            except (TypeError, ValueError):
                pass
            mig_raw = r.get("migration", "")
            mig = ""
            if pd.notna(mig_raw) and str(mig_raw).strip():
                try:
                    mig = str(int(float(mig_raw)))
                except (TypeError, ValueError):
                    mig = str(mig_raw).strip()
            traits[sci] = {
                "mass_g": mass_val,
                "order": (
                    str(r.get("order", "") or "").strip()
                    if pd.notna(r.get("order", ""))
                    else ""
                ),
                "family": (
                    str(r.get("family", "") or "").strip()
                    if pd.notna(r.get("family", ""))
                    else ""
                ),
                "migration": mig,
            }
    except Exception as e:
        print(f"    Note: could not load {path} ({e}); falling back to defaults.")
    return traits


def lookup_bird_trait(sci_name, avonet_traits):
    """Look up AVONET trait dict by scientific name (checking taxonomy aliases)."""
    sci_k = str(sci_name or "").strip().lower()
    if sci_k in avonet_traits:
        return avonet_traits[sci_k]
    alias = SCIENTIFIC_NAME_ALIASES.get(sci_k)
    if alias and alias in avonet_traits:
        return avonet_traits[alias]
    for old_n, new_n in SCIENTIFIC_NAME_ALIASES.items():
        if new_n == sci_k and old_n in avonet_traits:
            return avonet_traits[old_n]
    return None


def compute_species_tags(sci_name, avonet_traits):
    """Derive themed slice tags for a species from AVONET order, family, and migration."""
    t = lookup_bird_trait(sci_name, avonet_traits)
    if not t:
        return []
    tags = []
    order = t.get("order", "")
    fam = t.get("family", "")
    mig = t.get("migration", "")
    if order in WATER_ORDERS or fam in WATER_FAMILIES:
        tags.append("water")
    if order in RAPTOR_ORDERS:
        tags.append("raptors")
    if mig in ("1", "2"):
        tags.append("year_round")
    elif mig == "3":
        tags.append("migratory")
    if fam in CLIMBER_FAMILIES:
        tags.append("climbers")
    if fam in DOVE_FAMILIES:
        tags.append("doves")
    if fam in CORVID_FAMILIES:
        tags.append("corvids")
    return tags


def load_bird_masses(path=BIRD_MASSES_CSV):
    """Load {scientific_name_lower: mass_g} from bird_masses.csv (AVONET, Tobias et al. 2022)."""
    return {
        k: v["mass_g"]
        for k, v in load_bird_traits(path).items()
        if v.get("mass_g") is not None
    }


def lookup_bird_mass(common_name, sci_name, avonet_masses):
    """Look up adult mean body mass (g): manual override -> AVONET scientific name -> default."""
    if common_name in BIRD_MASS_G:
        return float(BIRD_MASS_G[common_name]), True
    sci_k = str(sci_name or "").strip().lower()
    if sci_k in avonet_masses:
        return avonet_masses[sci_k], True
    alias = SCIENTIFIC_NAME_ALIASES.get(sci_k)
    if alias and alias in avonet_masses:
        return avonet_masses[alias], True
    for old_n, new_n in SCIENTIFIC_NAME_ALIASES.items():
        if new_n == sci_k and old_n in avonet_masses:
            return avonet_masses[old_n], True
    return DEFAULT_BIRD_MASS_G, False


_LOW_FREQ_KEYWORDS = (
    "owl",
    "dove",
    "pigeon",
    "loon",
    "bittern",
    "grouse",
    "rail",
    "turkey",
)
_AUDIOMOTH_ICMT_RE = re.compile(
    r"Recorded at (\d{2}:\d{2}:\d{2} \d{2}/\d{2}/\d{4}) \(([^)]+)\) "
    r"by AudioMoth (\w+) at ([^ ]+) gain while battery was ([0-9.]+)V "
    r"and temperature was ([0-9.-]+)C\.(.*)"
)
# ---------------------------------------------------------------------------------------------


def sanitize_filename(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def slugify_sci(name):
    return re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")


def compute_solar_times_local(day_date, lat, lon, tz):
    """Compute local [civil_dawn, sunrise, sunset, civil_dusk] in fractional hours (0-24).

    Uses NOAA solar equations + the date's exact local UTC offset (handles MST/MDT automatically).
    """
    n = day_date.timetuple().tm_yday
    gamma = 2.0 * math.pi / 365.0 * (n - 1)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )
    lat_rad = math.radians(lat)
    noon_dt = datetime(day_date.year, day_date.month, day_date.day, 12, 0, tzinfo=tz)
    tz_offset_min = (noon_dt.utcoffset() or timedelta(0)).total_seconds() / 60.0

    def _event_pair(zenith_deg):
        cos_ha = math.cos(math.radians(zenith_deg)) / (
            math.cos(lat_rad) * math.cos(decl)
        ) - math.tan(lat_rad) * math.tan(decl)
        cos_ha = max(-1.0, min(1.0, cos_ha))
        ha_deg = math.degrees(math.acos(cos_ha))
        rise_min = 720.0 - 4.0 * (lon + ha_deg) - eqtime + tz_offset_min
        set_min = 720.0 - 4.0 * (lon - ha_deg) - eqtime + tz_offset_min
        return round(max(0.0, min(24.0, rise_min / 60.0)), 3), round(
            max(0.0, min(24.0, set_min / 60.0)), 3
        )

    dawn, dusk = _event_pair(96.0)  # Civil twilight (-6 deg)
    sunrise, sunset = _event_pair(90.833)  # Standard refraction sunrise/sunset
    return [dawn, sunrise, sunset, dusk]


def load_avian_bundle_index(bundle_id=AVIAN_BUNDLE_ID):
    """Load & cache {sci_slug: object_sha256} for the perched pose from an official AvianVisitors bundle."""
    os.makedirs(ILLUSTRATIONS_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(ILLUSTRATIONS_CACHE_DIR, f"_manifest_{bundle_id}.json")
    manifest = None
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = None

    if manifest is None:
        try:
            req = urllib.request.Request(
                AVIAN_CATALOG_URL, headers={"User-Agent": "AudioMothDashboard/1.0"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                catalog = json.loads(resp.read().decode())
            pack = next(
                (p for p in catalog.get("packs", []) if p.get("id") == bundle_id), None
            )
            if pack:
                man_url = pack["manifest"]["url"]
                req2 = urllib.request.Request(
                    man_url, headers={"User-Agent": "AudioMothDashboard/1.0"}
                )
                with urllib.request.urlopen(req2, timeout=20) as resp2:
                    manifest = json.loads(resp2.read().decode())
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(manifest, f)
        except Exception as e:
            print(
                f"    Note: could not load bundle manifest '{bundle_id}' ({e}); using repo fallback."
            )
            return {}

    index = {}
    for sp in (manifest or {}).get("species", []):
        sci = sp.get("scientific_name", "")
        poses = sp.get("poses", [])
        if not sci or not poses:
            continue
        entry = {}
        for pose_id in ("perched", "flight"):
            hit = next(
                (p for p in poses if p.get("id") == pose_id and p.get("sha256")), None
            )
            if hit:
                entry[pose_id] = hit["sha256"]
        if "perched" not in entry and poses[0].get("sha256"):
            entry["perched"] = poses[0]["sha256"]
        if entry:
            index[slugify_sci(sci)] = entry
    return index


def _encode_pose_webp(cached_png, webp_path, webp_rel):
    with Image.open(cached_png).convert("RGBA") as im:
        bbox = im.getbbox()
        if bbox:
            pad = 4
            left = max(0, bbox[0] - pad)
            top = max(0, bbox[1] - pad)
            right = min(im.width, bbox[2] + pad)
            bottom = min(im.height, bbox[3] + pad)
            im = im.crop((left, top, right, bottom))
        im.thumbnail((BIRD_MAX_DIM_PX, BIRD_MAX_DIM_PX), Image.Resampling.LANCZOS)
        if not os.path.exists(webp_path):
            im.save(webp_path, format="WEBP", quality=BIRD_WEBP_QUALITY, method=4)
        w, h = im.size
        aspect = round(h / max(w, 1), 4)
        mw = MASK_GRID_WIDTH
        mh = max(8, int(round(mw * aspect)))
        alpha_small = np.array(
            im.split()[3].resize((mw, mh), Image.Resampling.BILINEAR)
        )
        bits = (alpha_small > 40).astype(np.uint8).flatten()
        packed = np.packbits(bits).tobytes()
        mask_b64 = base64.b64encode(packed).decode("ascii")

    return {
        "src": webp_rel,
        "aspect": aspect,
        "mw": mw,
        "mh": mh,
        "mask": mask_b64,
    }


def _fetch_pose_png(candidates, pose_id, bundle_index):
    suffix = "-2" if pose_id == "flight" else ""
    for slug in candidates:
        p = os.path.join(ILLUSTRATIONS_CACHE_DIR, f"{slug}{suffix}.png")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return slug, p

    bundle_index = bundle_index or {}
    for slug in candidates:
        urls = []
        b_entry = bundle_index.get(slug)
        if isinstance(b_entry, dict) and b_entry.get(pose_id):
            urls.append(f"{AVIAN_OBJECTS_BASE_URL}/{b_entry[pose_id]}.png")
        elif isinstance(b_entry, str) and pose_id == "perched":
            urls.append(f"{AVIAN_OBJECTS_BASE_URL}/{b_entry}.png")
        urls.append(f"{AVIAN_VISITORS_BASE_URL}/{slug}{suffix}.png")
        dst = os.path.join(ILLUSTRATIONS_CACHE_DIR, f"{slug}{suffix}.png")
        for url in urls:
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "AudioMothDashboard/1.0"}
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    blob = resp.read()
                if blob:
                    with open(dst, "wb") as f:
                        f.write(blob)
                    return slug, dst
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
                continue
    return None, None


def prepare_bird_illustration(sci_name, out_birds_dir, bundle_index=None):
    """Fetch & optimize perched + flight Japanese Woodblock PNGs into docs/birds/."""
    if not ENABLE_BIRD_COLLAGE or not sci_name:
        return None

    os.makedirs(ILLUSTRATIONS_CACHE_DIR, exist_ok=True)
    os.makedirs(out_birds_dir, exist_ok=True)

    raw_slug = slugify_sci(sci_name)
    candidates = [raw_slug]
    alias = SCIENTIFIC_NAME_ALIASES.get(sci_name.strip().lower())
    if alias:
        candidates.append(slugify_sci(alias))
    for old_n, new_n in SCIENTIFIC_NAME_ALIASES.items():
        if new_n == sci_name.strip().lower():
            candidates.append(slugify_sci(old_n))
    candidates = list(dict.fromkeys(c for c in candidates if c))

    result = {}
    for pose_id in ("perched", "flight"):
        slug, png_path = _fetch_pose_png(candidates, pose_id, bundle_index)
        if png_path is not None:
            suffix = "-2" if pose_id == "flight" else ""
            webp_name = f"{slug}{suffix}.webp"
            result[pose_id] = _encode_pose_webp(
                png_path,
                os.path.join(out_birds_dir, webp_name),
                f"birds/{webp_name}",
            )

    if not result:
        return None
    return result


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
        return (
            datetime.strptime(stem, "%Y%m%d_%H%M%S")
            .replace(tzinfo=src_tz)
            .astimezone(TIME_ZONE)
        )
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
                        sub_id = list_data[pos : pos + 4]
                        sub_size = struct.unpack("<I", list_data[pos + 4 : pos + 8])[0]
                        sub_body = list_data[pos + 8 : pos + 8 + sub_size]
                        if sub_id == b"ICMT":
                            return (
                                sub_body.rstrip(b"\x00")
                                .decode("ascii", errors="replace")
                                .strip()
                            )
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
                ts = (
                    datetime.strptime(m.group(1), "%H:%M:%S %d/%m/%Y")
                    .replace(tzinfo=src_tz)
                    .astimezone(TIME_ZONE)
                )
            except ValueError:
                pass

        rows.append(
            {
                "file_name": os.path.basename(fp),
                "file_path": fp,
                "duration_sec": dur,
                "timestamp": ts,
                "hour": ts.hour if ts is not None else np.nan,
                "eligible": dur >= MIN_DURATION_SEC,
            }
        )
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


def save_spectrogram_png(
    out_path, samples, sr, time_offset, det_start, det_end, f_min, f_max, title
):
    nperseg = min(1024, len(samples))
    noverlap = int(nperseg * 0.75)
    freqs, times, Sxx = scipy_spectrogram(
        samples,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="density",
    )
    Sxx_db = 10.0 * np.log10(np.maximum(Sxx, np.finfo(float).tiny))
    f_mask = (freqs >= f_min) & (freqs <= f_max)
    vis_db = Sxx_db[f_mask, :]
    vmax = float(np.percentile(vis_db, 99.5)) if vis_db.size else 0.0
    vmin = vmax - SPEC_DYNAMIC_RANGE_DB

    fig, ax = plt.subplots(figsize=(8.8, 2.35))
    pcm = ax.pcolormesh(
        times + time_offset,
        freqs[f_mask],
        vis_db,
        shading="auto",
        cmap=SPEC_CMAP,
        vmin=vmin,
        vmax=vmax,
    )
    ax.axvline(
        det_start,
        color="white",
        linestyle="--",
        linewidth=1.3,
        alpha=0.95,
        label="BirdNET window",
    )
    ax.axvline(det_end, color="white", linestyle="--", linewidth=1.3, alpha=0.95)
    ax.set_xlim(time_offset, time_offset + len(samples) / sr)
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
    fig.canvas.draw()
    pad_in = 0.06
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    full_x0, full_y0 = tight.x0 - pad_in, tight.y0 - pad_in
    full_x1, full_y1 = tight.x1 + pad_in, tight.y1 + pad_in
    full_w = max(1e-6, full_x1 - full_x0)
    full_h = max(1e-6, full_y1 - full_y0)
    ax_in = ax.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
    plot_box = {
        "l": round(((ax_in.x0 - full_x0) / full_w) * 100.0, 2),
        "r": round(((ax_in.x1 - full_x0) / full_w) * 100.0, 2),
        "t": round(((full_y1 - ax_in.y1) / full_h) * 100.0, 2),
        "b": round(((full_y1 - ax_in.y0) / full_h) * 100.0, 2),
    }
    fig.savefig(
        out_path, format="png", dpi=SPEC_DPI, bbox_inches="tight", pad_inches=pad_in
    )
    plt.close(fig)
    return plot_box


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="only light">
<title>__SITE_TITLE__</title>
<style>
  :root {
    color-scheme: light only;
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
    padding: 12px 14px 40px;
  }
  header {
    background: linear-gradient(135deg, #244f38 0%, #3a7554 100%);
    color: #fff;
    padding: 12px 16px;
    border-radius: 10px;
    margin-bottom: 12px;
    box-shadow: 0 3px 12px rgba(28, 36, 30, 0.12);
  }
  .header-top {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 4px 10px;
  }
  header h1 { margin: 0; font-size: clamp(17px, 3vw, 22px); letter-spacing: -0.02em; line-height: 1.2; }
  header .sec-link { color: #fff; opacity: 0.5; font-size: 0.85em; }
  header .sec-link:hover { opacity: 1; color: #fff; }
  header[id] { scroll-margin-top: 12px; }
  .header-loc { font-size: 12.5px; opacity: 0.9; font-weight: 500; }
  .updated { margin-top: 3px; font-size: 11.5px; opacity: 0.82; line-height: 1.3; }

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
  .sec-link {
    color: var(--muted);
    text-decoration: none;
    opacity: 0.42;
    margin-left: 5px;
    font-weight: 600;
    transition: opacity 0.12s ease, color 0.12s ease;
  }
  .sec-link:hover { opacity: 1; color: var(--accent); }
  .card[id] { scroll-margin-top: 12px; }

  .controls {
    display: grid;
    grid-template-columns: repeat(4, minmax(140px, 1fr)) auto;
    gap: 12px;
    align-items: end;
  }
  @media (max-width: 780px) {
    .controls { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .controls .btn-row { grid-column: 1 / -1; justify-content: flex-end; }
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
  .hm-inner { width: 100%; min-width: 789px; }
  .hm-grid {
    display: grid;
    grid-template-columns: repeat(24, minmax(30px, 1fr));
    gap: 3px;
    width: 100%;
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
  .hm-daylight {
    position: relative;
    height: 12px;
    width: 100%;
    border-radius: 6px;
    background: #2f3e52;
    overflow: hidden;
    margin-bottom: 5px;
    border: 1px solid rgba(0, 0, 0, 0.08);
  }
  .hm-band {
    position: absolute;
    top: 0;
    bottom: 0;
  }
  .hm-band.twilight { background: #e6a856; }
  .hm-band.day { background: #f3e4a4; }
  .hm-sun-note {
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 5px;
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
  .ver-check {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    background: var(--accent);
    color: #fff;
    font-size: 10px;
    font-weight: 800;
    vertical-align: middle;
    margin-left: 4px;
    line-height: 1;
  }
  audio { height: 32px; max-width: 100%; }
  .clip-card img {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 5px;
    border: 1px solid #e5e7eb;
    user-select: none;
  }
  .spec-wrap {
    position: relative;
    cursor: crosshair;
  }
  .spec-playhead {
    position: absolute;
    width: 2px;
    background: #ffffff;
    box-shadow: 0 0 6px rgba(0, 0, 0, 0.9), 0 0 3px #ff5252;
    pointer-events: none;
    transform: translateX(-50%);
    opacity: 0;
    transition: opacity 0.12s ease;
  }
  .spec-playhead.active { opacity: 1; }
  .spec-playhead::before {
    content: "";
    position: absolute;
    top: -4px;
    left: 50%;
    transform: translateX(-50%);
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #ff5252;
    border: 1.5px solid #fff;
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
  /* Japanese Woodblock Bird Collage */
  .collage-controls { display: inline-flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .collage-controls button { padding: 4px 10px; font-size: 11.5px; }
  .collage-controls button.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .collage-canvas {
    position: relative;
    width: 100%;
    min-height: 360px;
    background: #f5efe2;
    border: 1px solid #d5cab2;
    border-radius: 10px;
    overflow: hidden;
  }
  .collage-bg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    pointer-events: none;
    z-index: 0;
    display: block;
  }
  .collage-bird {
    position: absolute;
    transform: translate(-50%, -50%);
    cursor: pointer;
    transition: transform 0.18s ease, filter 0.18s ease, opacity 0.18s ease;
    border: none;
    background: none;
    padding: 0;
  }
  .collage-bird img {
    display: block;
    width: 100%;
    height: auto;
    pointer-events: none;
    filter: drop-shadow(0 3px 5px rgba(45, 38, 28, 0.18));
  }
  .collage-bird:hover {
    z-index: 90 !important;
    transform: translate(-50%, -50%) scale(1.13);
    filter: drop-shadow(0 6px 10px rgba(45, 38, 28, 0.28));
  }
  .collage-bird.dimmed { opacity: 0.22; }
  .collage-bird.selected { z-index: 95 !important; transform: translate(-50%, -50%) scale(1.15); }
  .collage-tip {
    position: absolute;
    bottom: 10px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(28, 36, 30, 0.88);
    color: #fff;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 12px;
    white-space: nowrap;
    pointer-events: none;
    z-index: 100;
    opacity: 0;
    transition: opacity 0.12s ease;
  }
  .collage-tip.show { opacity: 1; }
  .collage-note { font-size: 11.5px; color: var(--muted); margin-top: 8px; }
  .slice-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-top: 10px;
  }
  .slice-btn {
    padding: 4px 10px;
    font-size: 11.5px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    cursor: pointer;
    font-weight: 600;
    transition: background 0.12s ease, color 0.12s ease, border-color 0.12s ease;
  }
  .slice-btn:hover:not(:disabled) { border-color: var(--accent); background: #eef6f0; }
  .slice-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .slice-btn:disabled { opacity: 0.42; cursor: default; }
  .slice-btn .sc { font-weight: 500; opacity: 0.78; margin-left: 3px; font-variant-numeric: tabular-nums; }
  .slice-sep { color: var(--border); margin: 0 2px; user-select: none; }
  .bird-gallery {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(128px, 1fr));
    gap: 10px;
  }
  .bird-tile {
    background: #f8f3e8;
    border: 1px solid #dfd6c2;
    border-radius: 8px;
    padding: 8px 6px 6px;
    text-align: center;
    cursor: pointer;
    transition: transform 0.12s ease, border-color 0.12s ease, background 0.12s ease;
  }
  .bird-tile:hover { transform: translateY(-2px); border-color: var(--accent); background: #f1ebdc; }
  .bird-tile.active { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(47, 111, 78, 0.28); }
  .bird-tile img { height: 84px; width: auto; max-width: 100%; object-fit: contain; display: block; margin: 0 auto 4px; }
  .bird-tile .t-name { font-size: 12px; font-weight: 700; line-height: 1.2; color: var(--text); }
  .bird-tile .t-meta { font-size: 10.5px; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; }
  .sp-thumb {
    width: 34px;
    height: 34px;
    object-fit: contain;
    vertical-align: middle;
    margin-right: 6px;
    filter: drop-shadow(0 1px 2px rgba(0, 0, 0, 0.14));
  }
  @media (max-width: 640px) {
    .bar-row { grid-template-columns: 120px 1fr 36px; }
    .sp-stats { float: none; display: block; margin-top: 2px; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header id="top">
    <div class="header-top">
      <h1>__SITE_TITLE__<a class="sec-link" href="#top" data-sec="top" title="Direct link to top">#</a></h1>
      <span class="header-loc">__SITE_LOCATION_LABEL__</span>
    </div>
    <div class="updated" id="meta-line"></div>
  </header>

  <section class="card" id="collage">
    <h2>
      <span>Detected Birds Collage<a class="sec-link" href="#collage" data-sec="collage" title="Direct link to collage">#</a> <span class="hint" id="collage-hint">Sized by body mass (largest at center) &middot; click a bird to filter</span></span>
      <span class="collage-controls">
        <button id="ver-all" type="button">All</button>
        <button id="ver-only" class="active" type="button">Verified &#10003;</button>
        <span style="color:var(--border);margin:0 2px;">|</span>
        <button id="pose-perched" class="active" type="button">Perched</button>
        <button id="pose-flight" type="button">In Flight</button>
        <span style="color:var(--border);margin:0 2px;">|</span>
        <button id="view-collage" class="active" type="button">Collage</button>
        <button id="view-gallery" type="button">Gallery</button>
      </span>
    </h2>
    <div id="collage-wrap"></div>
    <div class="slice-bar" id="slice-bar" role="group" aria-label="Themed bird slices"></div>
    <div class="collage-note" id="collage-note"></div>
  </section>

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
        <button id="btn-reset" class="primary">Reset</button>
      </div>
    </div>
  </section>

  <section class="card" id="frequency">
    <h2>
      <span>Detection Frequency<a class="sec-link" href="#frequency" data-sec="frequency" title="Direct link to detection frequency">#</a> <span class="hint" id="bar-hint">Log scale &middot; click a bar to filter</span></span>
      <span class="collage-controls">
        <button id="scale-log" class="active" type="button">Log</button>
        <button id="scale-linear" type="button">Linear</button>
        <span style="color:var(--border);margin:0 2px;">|</span>
        <button id="freq-toggle" type="button" aria-expanded="false">Expand</button>
      </span>
    </h2>
    <div class="bars" id="bar-chart" style="display:none"></div>
  </section>

  <section class="card" id="hourly">
    <h2><span>Hourly Call Rate<a class="sec-link" href="#hourly" data-sec="hourly" title="Direct link to hourly call rate">#</a></span> <span class="hint" id="hm-subtitle">Color = detections per recorded hour &middot; Number = raw count</span></h2>
    <div class="hm-scroll">
      <div class="hm-inner">
        <div class="hm-daylight" id="hm-daylight"></div>
        <div class="hm-grid" id="hm-grid"></div>
        <div class="hm-grid" id="hm-labels"></div>
      </div>
    </div>
    <div class="hm-sun-note" id="hm-sun-note"></div>
    <div class="hm-legend">
      <span><span class="hm-swatch" style="background:var(--unrec)"></span>No recordings</span>
      <span><span class="hm-swatch" style="background:#f3f7f2"></span>Recorded, 0 detections</span>
      <span><span class="hm-swatch" style="background:#74b49b"></span>Moderate rate</span>
      <span><span class="hm-swatch" style="background:#1c4d3a"></span>Peak rate</span>
      <span><span class="hm-swatch" style="background:#2f3e52"></span>Night</span>
      <span><span class="hm-swatch" style="background:#e6a856"></span>Twilight / seasonal shift</span>
      <span><span class="hm-swatch" style="background:#f3e4a4"></span>Daylight</span>
    </div>
  </section>

  <section class="card" id="clips">
    <h2>
      <span>Species Clips &amp; Spectrograms<a class="sec-link" href="#clips" data-sec="clips" title="Direct link to recordings">#</a> <span class="hint" id="sp-summary"></span></span>
      <span class="collage-controls">
        <button id="btn-expand" type="button">Expand all</button>
        <button id="btn-collapse" type="button">Collapse all</button>
      </span>
    </h2>
    <div class="species-list" id="species-list"></div>
  </section>

  <footer>
    Detections generated locally with BirdNET-Analyzer &amp; AudioMoth. Clips are high-pass filtered (__HIGHPASS_HZ__ Hz) to reduce wind/traffic rumble.<br>Bird illustrations: Japanese Woodblock set from <a href="https://github.com/Twarner491/AvianVisitors" target="_blank" rel="noopener" style="color:var(--accent-dark);">AvianVisitors</a> (CC BY-NC-SA 4.0).
  </footer>
</div>

<script>
const DATA = __DATA_JSON__;

const slider = document.getElementById("conf-slider");
const confVal = document.getElementById("conf-val");
const speciesSelect = document.getElementById("species-select");
const searchInput = document.getElementById("search-input");
const sortSelect = document.getElementById("sort-select");
const verAllBtn = document.getElementById("ver-all");
const verOnlyBtn = document.getElementById("ver-only");
const viewCollageBtn = document.getElementById("view-collage");
const viewGalleryBtn = document.getElementById("view-gallery");
const posePerchedBtn = document.getElementById("pose-perched");
const poseFlightBtn = document.getElementById("pose-flight");
const scaleLogBtn = document.getElementById("scale-log");
const scaleLinearBtn = document.getElementById("scale-linear");
const freqToggleBtn = document.getElementById("freq-toggle");
const sliceBar = document.getElementById("slice-bar");
const DEFAULT_VERIFIED_ONLY = (DATA.verified || []).length > 0;
let verifiedOnly = DEFAULT_VERIFIED_ONLY;
let activeSlice = "";
let collageView = "collage";
let birdPose = "perched";
let barScale = "log";
let freqExpanded = false;
let activeSection = "";
const VALID_SECTIONS = new Set(["top", "collage", "frequency", "hourly", "clips"]);
const SLICE_DEFS = [
  { id: "", label: "All" },
  { sep: true },
  { id: "year_round", label: "Year-Round" },
  { id: "migratory", label: "Migratory" },
  { sep: true },
  { id: "water", label: "Water & Pond" },
  { id: "raptors", label: "Raptors & Owls" },
  { id: "climbers", label: "Woodpeckers & Climbers" },
  { id: "doves", label: "Doves & Pigeons" },
  { id: "corvids", label: "Corvids" },
];
const VALID_SLICES = new Set(SLICE_DEFS.filter(s => s.id).map(s => s.id));
const SLICE_LABELS = Object.fromEntries(SLICE_DEFS.filter(s => s.id).map(s => [s.id, s.label]));

function matchesSlice(sp, sliceId) {
  if (!sliceId) return true;
  const tags = (DATA.tags && DATA.tags[sp]) || [];
  return tags.includes(sliceId);
}

function hashSeed(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 4294967295;
}

function activePoseMeta(birdObj) {
  if (!birdObj) return null;
  if (typeof birdObj === "string") return { src: birdObj, mass_g: 45, aspect: 1 };
  const poseData = birdObj[birdPose] || birdObj.perched || birdObj.flight || birdObj;
  return { ...poseData, mass_g: birdObj.mass_g || poseData.mass_g || 45 };
}

function isVerifiedSp(sp) {
  return VERIFIED_SET.has(String(sp || "").toLowerCase());
}

function verBadgeHtml(sp) {
  return isVerifiedSp(sp) ? `<span class="ver-check" title="Verified by ear">&#10003;</span>` : "";
}

const VERIFIED_SET = new Set((DATA.verified || []).map(s => String(s).toLowerCase()));

function birdSrc(meta) {
  const m = activePoseMeta(meta);
  return m ? m.src : "";
}

function formatMass(g) {
  if (!g) return "";
  return g >= 1000 ? `${(g / 1000).toFixed(1)} kg` : `${g >= 20 ? Math.round(g) : g.toFixed(1)} g`;
}

function decodeMask(meta) {
  const raw = atob(meta.mask);
  const mw = meta.mw, mh = meta.mh;
  const total = mw * mh;
  const out = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    out[i] = (raw.charCodeAt(i >> 3) >> (7 - (i & 7))) & 1;
  }
  return out;
}

function sampleMask(mask, mw, mh, gx, gy, gw, gh, flipped) {
  const out = [];
  for (let r = 0; r < gh; r++) {
    const sy = Math.min(mh - 1, Math.floor((r + 0.5) * mh / gh));
    for (let c = 0; c < gw; c++) {
      let sx = Math.min(mw - 1, Math.floor((c + 0.5) * mw / gw));
      if (flipped) sx = mw - 1 - sx;
      if (mask[sy * mw + sx]) out.push([gx + c, gy + r]);
    }
  }
  return out;
}

function packSpiralCollage(items, canvasW, canvasH) {
  // Occupancy grid (2px-ish resolution for fast exact alpha-mask packing)
  const cellPx = Math.max(3, Math.round(canvasW / 240));
  const occW = Math.ceil(canvasW / cellPx);
  const occH = Math.ceil(canvasH / cellPx);
  const occ = new Uint8Array(occW * occH);

  // Perceptual area budget from real body mass (largest birds centered, smallest spiraling out)
  const areaBudget = canvasW * canvasH * 0.44;
  const scores = items.map(s => Math.pow(Math.max(1.0, s.meta.mass_g || 45), 0.34));
  const scoreSum = scores.reduce((a, b) => a + b, 0) || 1;

  // Sort strictly descending by body mass so largest birds occupy center of mass
  const sorted = items.map((s, i) => ({ s, score: scores[i] }))
    .sort((a, b) => (b.s.meta.mass_g || 45) - (a.s.meta.mass_g || 45));

  const cx = Math.floor(occW / 2);
  const cy = Math.floor(occH / 2);
  const placed = [];

  for (let i = 0; i < sorted.length; i++) {
    const { s, score } = sorted[i];
    const aspect = s.meta.aspect || 1.0;
    const targetAreaPx = Math.max(1200, (areaBudget * score) / scoreSum);
    let wPx = Math.sqrt(targetAreaPx / Math.max(0.35, aspect));
    let hPx = wPx * aspect;
    // Enforce minimum clickable size on the longer dimension (avoids blowing up tall narrow birds like woodpeckers)
    const minLongPx = 34;
    if (Math.max(wPx, hPx) < minLongPx) {
      const k = minLongPx / Math.max(wPx, hPx);
      wPx *= k;
      hPx *= k;
    }
    if (wPx > canvasW * 0.32) {
      const k = (canvasW * 0.32) / wPx;
      wPx *= k;
      hPx *= k;
    }
    if (hPx > canvasH * 0.56) {
      const k = (canvasH * 0.56) / hPx;
      hPx *= k;
      wPx *= k;
    }

    const gw = Math.max(6, Math.round(wPx / cellPx));
    const gh = Math.max(6, Math.round(hPx / cellPx));
    const flipped = hashSeed(s.sp + "f") > 0.55;
    const rawMask = s.meta.mask ? decodeMask(s.meta) : null;

    // Precompute local mask offsets for fast collision checks
    const localPts = [];
    if (rawMask) {
      for (let r = 0; r < gh; r++) {
        const sy = Math.min(s.meta.mh - 1, Math.floor((r + 0.5) * s.meta.mh / gh));
        for (let c = 0; c < gw; c++) {
          let sx = Math.min(s.meta.mw - 1, Math.floor((c + 0.5) * s.meta.mw / gw));
          if (flipped) sx = s.meta.mw - 1 - sx;
          if (rawMask[sy * s.meta.mw + sx]) localPts.push([c, r]);
        }
      }
    }

    const pad = 1;
    let bestX = cx - Math.floor(gw / 2);
    let bestY = cy - Math.floor(gh / 2);
    let found = false;

    const maxSteps = 2200;
    const startAngle = hashSeed(s.sp + "a") * Math.PI * 2;
    const rxBias = 1.65; // Horizontally-biased cluster for wide landscape canvas

    for (let step = 0; step < maxSteps; step++) {
      const theta = startAngle + step * 0.28;
      const rad = i === 0 ? 0 : step * 0.085;
      const tx = Math.round(cx + Math.cos(theta) * rad * rxBias - gw / 2);
      const ty = Math.round(cy + Math.sin(theta) * rad - gh / 2);
      if (tx < 1 || ty < 1 || tx + gw >= occW - 1 || ty + gh >= occH - 1) continue;

      let collides = false;
      if (localPts.length) {
        for (let p = 0; p < localPts.length; p++) {
          const px = tx + localPts[p][0];
          const py = ty + localPts[p][1];
          if (occ[py * occW + px]) { collides = true; break; }
        }
      } else {
        for (let r = 0; r < gh && !collides; r++) {
          for (let c = 0; c < gw; c++) {
            if (occ[(ty + r) * occW + (tx + c)]) { collides = true; break; }
          }
        }
      }
      if (!collides) {
        bestX = tx;
        bestY = ty;
        found = true;
        break;
      }
    }

    // Stamp placed bird silhouette (+1 cell breathing gap) into occupancy grid
    if (localPts.length) {
      for (let p = 0; p < localPts.length; p++) {
        const px = bestX + localPts[p][0];
        const py = bestY + localPts[p][1];
        for (let dy = -pad; dy <= pad; dy++) {
          const ny = py + dy;
          if (ny < 0 || ny >= occH) continue;
          for (let dx = -pad; dx <= pad; dx++) {
            const nx = px + dx;
            if (nx >= 0 && nx < occW) occ[ny * occW + nx] = 1;
          }
        }
      }
    } else {
      for (let r = -pad; r < gh + pad; r++) {
        const ny = bestY + r;
        if (ny < 0 || ny >= occH) continue;
        for (let c = -pad; c < gw + pad; c++) {
          const nx = bestX + c;
          if (nx >= 0 && nx < occW) occ[ny * occW + nx] = 1;
        }
      }
    }

    placed.push({
      s,
      x: (bestX + gw / 2) * cellPx,
      y: (bestY + gh / 2) * cellPx,
      w: gw * cellPx,
      h: gh * cellPx,
      flipped,
      z: 10 + i,  // Smaller birds sit above larger transparent bounding boxes so all remain clickable
      found,
    });
  }

  // Re-center the resulting cluster inside the canvas
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const b of placed) {
    minX = Math.min(minX, b.x - b.w / 2);
    maxX = Math.max(maxX, b.x + b.w / 2);
    minY = Math.min(minY, b.y - b.h / 2);
    maxY = Math.max(maxY, b.y + b.h / 2);
  }
  const cw = maxX - minX, ch = maxY - minY;
  const padPx = 22;
  const fitScale = Math.min(
    1.18,
    (canvasW - padPx * 2) / Math.max(1, cw),
    (canvasH - padPx * 2) / Math.max(1, ch)
  );
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;
  return placed.map(b => ({
    ...b,
    xPct: ((canvasW / 2 + (b.x - midX) * fitScale) / canvasW) * 100,
    yPct: ((canvasH / 2 + (b.y - midY) * fitScale) / canvasH) * 100,
    wPct: ((b.w * fitScale) / canvasW) * 100,
  }));
}

function renderCollage(allSpStatsAtConf, spFilter) {
  const section = document.getElementById("collage");
  const wrap = document.getElementById("collage-wrap");
  const note = document.getElementById("collage-note");
  const birds = DATA.birds || {};
  const withArt = allSpStatsAtConf
    .filter(s => birds[s.sp])
    .map(s => ({ ...s, meta: activePoseMeta(birds[s.sp]) }));
  const missing = allSpStatsAtConf.filter(s => !birds[s.sp]).map(s => s.sp);
  if (!Object.keys(birds).length) { section.style.display = "none"; return; }
  section.style.display = "";
  if (!withArt.length) {
    wrap.innerHTML = `<div class="empty">No illustrated species match this confidence threshold.</div>`;
    note.textContent = "";
    return;
  }

  if (collageView === "gallery") {
    const byMass = [...withArt].sort((a, b) => (b.meta.mass_g || 45) - (a.meta.mass_g || 45));
    wrap.innerHTML = `<div class="bird-gallery">` + byMass.map(s => {
      const active = spFilter === s.sp ? " active" : "";
      const massStr = formatMass(s.meta.mass_g);
      return `<div class="bird-tile${active}" data-sp="${esc(s.sp)}" title="Click to filter to ${esc(s.sp)}">
        <img loading="lazy" src="${esc(birdSrc(s.meta))}" alt="${esc(s.sp)}">
        <div class="t-name">${esc(s.sp)}${verBadgeHtml(s.sp)}</div>
        <div class="t-meta">${massStr ? `~${massStr} &middot; ` : ""}${s.count} det(s)</div>
      </div>`;
    }).join("") + `</div>`;
    wrap.querySelectorAll(".bird-tile").forEach(el => {
      el.addEventListener("click", () => {
        const name = el.dataset.sp;
        speciesSelect.value = (speciesSelect.value === name) ? "" : name;
        render();
      });
    });
  } else {
    const virtualW = 960;
    const virtualH = withArt.length > 24 ? 540 : (withArt.length > 10 ? 480 : 420);
    const placed = packSpiralCollage(withArt, virtualW, virtualH);
    const itemsHtml = placed.map(b => {
      const s = b.s;
      const flip = b.flipped ? "scaleX(-1)" : "";
      const cls = spFilter ? (spFilter === s.sp ? " selected" : " dimmed") : "";
      const massStr = formatMass(s.meta.mass_g);
      const tipTxt = `${s.sp}${isVerifiedSp(s.sp) ? " ✓" : ""}${massStr ? ` (~${massStr})` : ""} · ${s.count} det(s) · max ${s.maxConf.toFixed(2)}`;
      return `<button type="button" class="collage-bird${cls}" data-sp="${esc(s.sp)}"
        data-tip="${esc(tipTxt)}"
        style="left:${b.xPct.toFixed(2)}%;top:${b.yPct.toFixed(2)}%;width:${b.wPct.toFixed(2)}%;z-index:${b.z}"
        aria-label="${esc(s.sp)}">
        <img loading="lazy" src="${esc(birdSrc(s.meta))}" alt="${esc(s.sp)}" style="transform:${flip}">
      </button>`;
    }).join("");
    const paperSvg = "data:image/svg+xml," + encodeURIComponent(
      `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 960 540' preserveAspectRatio='none'>` +
      `<defs><radialGradient id='g' cx='50%' cy='45%' r='70%'>` +
      `<stop offset='0%' stop-color='#fbf7ee'/><stop offset='70%' stop-color='#f3ecdc'/><stop offset='100%' stop-color='#e9e0cb'/>` +
      `</radialGradient></defs>` +
      `<rect width='960' height='540' fill='url(#g)'/>` +
      `<rect x='7' y='7' width='946' height='526' rx='7' fill='none' stroke='#7a6c54' stroke-opacity='0.32' stroke-width='1.5'/>` +
      `</svg>`
    );
    wrap.innerHTML = `<div class="collage-canvas" style="aspect-ratio:${virtualW}/${virtualH};min-height:0"><img class="collage-bg" src="${paperSvg}" alt="">${itemsHtml}<div class="collage-tip" id="collage-tip"></div></div>`;
    const tip = document.getElementById("collage-tip");
    wrap.querySelectorAll(".collage-bird").forEach(el => {
      el.addEventListener("mouseenter", () => { tip.textContent = el.dataset.tip; tip.classList.add("show"); });
      el.addEventListener("mouseleave", () => { tip.classList.remove("show"); });
      el.addEventListener("click", () => {
        const name = el.dataset.sp;
        speciesSelect.value = (speciesSelect.value === name) ? "" : name;
        render();
      });
    });
  }
  const scopeLabel = [
    verifiedOnly ? "verified" : "",
    activeSlice ? SLICE_LABELS[activeSlice].toLowerCase() : "",
  ].filter(Boolean).join(" ") || "detected";
  note.textContent = missing.length
    ? `${withArt.length} of ${allSpStatsAtConf.length} ${scopeLabel} species illustrated · Not yet illustrated: ${missing.join(", ")}`
    : `All ${withArt.length} ${scopeLabel} species illustrated · Center-out spiral packing scaled by adult body mass`;
}

function renderSliceBar(minConf, query) {
  const baseSpecies = new Set();
  for (const d of DATA.detections) {
    if (d.conf < minConf) continue;
    if (verifiedOnly && !isVerifiedSp(d.sp)) continue;
    if (query && !d.sp.toLowerCase().includes(query) && !d.sci.toLowerCase().includes(query)) continue;
    baseSpecies.add(d.sp);
  }
  const spList = Array.from(baseSpecies);
  sliceBar.innerHTML = SLICE_DEFS.map(def => {
    if (def.sep) return `<span class="slice-sep">|</span>`;
    const cnt = def.id ? spList.filter(sp => matchesSlice(sp, def.id)).length : spList.length;
    const active = activeSlice === def.id ? " active" : "";
    const dis = (def.id && cnt === 0 && !active) ? " disabled" : "";
    return `<button type="button" class="slice-btn${active}" data-slice="${esc(def.id)}"${dis}>${esc(def.label)}<span class="sc">(${cnt})</span></button>`;
  }).join("");
  sliceBar.querySelectorAll(".slice-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const next = btn.dataset.slice || "";
      activeSlice = (activeSlice === next) ? "" : next;
      render();
    });
  });
}

slider.min = DATA.meta.min_conf.toFixed(2);
slider.value = DATA.meta.min_conf.toFixed(2);
confVal.textContent = Number(slider.value).toFixed(2);

document.getElementById("meta-line").textContent =
  `${DATA.meta.span} · ${DATA.meta.tz_label} · Updated ${DATA.meta.generated}`;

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
    if (verifiedOnly && !isVerifiedSp(d.sp)) return false;
    if (activeSlice && !matchesSlice(d.sp, activeSlice)) return false;
    if (spFilter && d.sp !== spFilter) return false;
    if (query && !d.sp.toLowerCase().includes(query) && !d.sci.toLowerCase().includes(query)) return false;
    return true;
  });
}

function populateSpeciesSelect(minConf) {
  const current = speciesSelect.value;
  const counts = {};
  for (const d of DATA.detections) {
    if (d.conf < minConf) continue;
    if (verifiedOnly && !isVerifiedSp(d.sp)) continue;
    if (activeSlice && !matchesSlice(d.sp, activeSlice)) continue;
    counts[d.sp] = (counts[d.sp] || 0) + 1;
  }
  const names = Object.keys(counts).sort();
  const baseLbl = activeSlice
    ? `All ${SLICE_LABELS[activeSlice]}`
    : (verifiedOnly ? "All verified" : "All species");
  speciesSelect.innerHTML = `<option value="">${esc(baseLbl)} (${names.length})</option>` +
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

  // Collage uses all species at minConf (highlighting active filter)
  const allSpMap = {};
  for (const d of DATA.detections) {
    if (d.conf < minConf) continue;
    if (verifiedOnly && !isVerifiedSp(d.sp)) continue;
    if (activeSlice && !matchesSlice(d.sp, activeSlice)) continue;
    if (query && !d.sp.toLowerCase().includes(query) && !d.sci.toLowerCase().includes(query)) continue;
    if (!allSpMap[d.sp]) allSpMap[d.sp] = { sp: d.sp, sci: d.sci, count: 0, maxConf: 0 };
    allSpMap[d.sp].count += 1;
    if (d.conf > allSpMap[d.sp].maxConf) allSpMap[d.sp].maxConf = d.conf;
  }
  const allSpAtConf = Object.values(allSpMap).sort((a, b) => b.count - a.count || b.maxConf - a.maxConf);
  renderCollage(allSpAtConf, spFilter);
  renderSliceBar(minConf, query);

  // Bar chart (collapsible)
  const barEl = document.getElementById("bar-chart");
  barEl.style.display = freqExpanded ? "" : "none";
  freqToggleBtn.textContent = freqExpanded ? "Collapse" : `Expand (${spStats.length})`;
  freqToggleBtn.setAttribute("aria-expanded", String(freqExpanded));
  document.getElementById("bar-hint").textContent = freqExpanded
    ? `${barScale === "log" ? "Log scale" : "Linear scale"} · click a bar to filter`
    : `${spStats.length} species · click Expand to view chart`;
  if (!spStats.length) {
    barEl.innerHTML = `<div class="empty">No detections match your current filters.</div>`;
  } else {
    const maxCnt = Math.max(...spStats.map(s => s.count));
    const logDenom = Math.log10(maxCnt + 1) || 1;
    barEl.innerHTML = spStats.map(s => {
      const pct = barScale === "log"
        ? (Math.log10(s.count + 1) / logDenom) * 100
        : (s.count / maxCnt) * 100;
      const active = spFilter === s.sp ? " active" : "";
      return `<div class="bar-row${active}" data-sp="${esc(s.sp)}" title="Click to filter to ${esc(s.sp)}">
        <div class="bar-label">${esc(s.sp)}${verBadgeHtml(s.sp)}</div>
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

  renderSolarBar();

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
      : (spStats.length === 1);
    const clipHtml = clips.length
      ? clips.map(c => {
          const box = c.box || { l: 8.5, r: 87.5, t: 11.0, b: 83.0 };
          return `
          <div class="clip-card" data-l="${box.l}" data-r="${box.r}" data-dur="${c.dur || 0}">
            <div class="clip-meta">
              <span class="badge">${c.conf.toFixed(2)}</span>
              <strong>${esc(c.when)}</strong>
              <span>${esc(c.file)} &middot; ${c.win_start.toFixed(1)}–${c.win_end.toFixed(1)}s</span>
              <audio controls preload="none" src="${esc(c.audio)}"></audio>
            </div>
            <div class="spec-wrap" title="Click spectrogram to seek">
              <img loading="lazy" src="${esc(c.spec)}" alt="${esc(s.sp)} spectrogram">
              <div class="spec-playhead" style="left:${box.l}%;top:${box.t}%;height:${(box.b - box.t).toFixed(2)}%"></div>
            </div>
          </div>
        `;
        }).join("")
      : `<div class="empty" style="padding:12px">No preview clips saved at ≥ ${minConf.toFixed(2)} (showing top ${DATA.meta.top_n} clips per species).</div>`;

    return `
      <details class="sp-card"${isOpen ? " open" : ""}>
        <summary>
          ${DATA.birds && DATA.birds[s.sp] ? `<img class="sp-thumb" loading="lazy" src="${esc(birdSrc(DATA.birds[s.sp]))}" alt="">` : ""}
          <span class="sp-name">${esc(s.sp)}${verBadgeHtml(s.sp)}</span>
          <span class="sp-sci">(${esc(s.sci)})</span>
          <span class="sp-stats">${s.count} det(s) &middot; max ${s.maxConf.toFixed(2)}</span>
        </summary>
        <div class="clips-wrap">${clipHtml}</div>
      </details>
    `;
  }).join("");

  wirePlayheads(listEl);
  syncHashState();
}

function syncHashState() {
  const params = new URLSearchParams();
  const minConf = parseFloat(slider.value);
  if (Math.abs(minConf - DATA.meta.min_conf) >= 0.005) params.set("conf", minConf.toFixed(2));
  if (speciesSelect.value) params.set("species", speciesSelect.value);
  if (searchInput.value.trim()) params.set("q", searchInput.value.trim());
  if (sortSelect.value && sortSelect.value !== "count") params.set("sort", sortSelect.value);
  if (collageView !== "collage") params.set("view", collageView);
  if (birdPose !== "perched") params.set("pose", birdPose);
  if (verifiedOnly !== DEFAULT_VERIFIED_ONLY) params.set("verified", verifiedOnly ? "1" : "0");
  if (activeSlice) params.set("slice", activeSlice);
  if (barScale !== "log") params.set("scale", barScale);
  const str = params.toString();
  let nextHash = "";
  if (activeSection && !str) {
    nextHash = `#${activeSection}`;
  } else if (activeSection && str) {
    params.set("section", activeSection);
    nextHash = `#${params.toString()}`;
  } else if (str) {
    nextHash = `#${str}`;
  }
  if (window.location.hash !== nextHash) {
    history.replaceState(null, "", nextHash || (window.location.pathname + window.location.search));
  }
}

function applyHashState() {
  const raw = window.location.hash.replace(/^#/, "");
  if (VALID_SECTIONS.has(raw)) {
    activeSection = raw;
  }
  const params = new URLSearchParams(VALID_SECTIONS.has(raw) ? "" : raw);
  const secParam = params.get("section");
  if (secParam && VALID_SECTIONS.has(secParam)) {
    activeSection = secParam;
  } else if (!VALID_SECTIONS.has(raw)) {
    activeSection = "";
  }
  const conf = parseFloat(params.get("conf"));
  if (Number.isFinite(conf)) {
    const clamped = Math.max(DATA.meta.min_conf, Math.min(0.98, conf));
    slider.value = clamped.toFixed(2);
  } else {
    slider.value = DATA.meta.min_conf.toFixed(2);
  }
  const verParam = params.get("verified");
  verifiedOnly = verParam === "0" ? false : (verParam === "1" ? true : DEFAULT_VERIFIED_ONLY);
  verAllBtn.classList.toggle("active", !verifiedOnly);
  verOnlyBtn.classList.toggle("active", verifiedOnly);
  const sl = params.get("slice") || "";
  activeSlice = VALID_SLICES.has(sl) ? sl : "";
  populateSpeciesSelect(parseFloat(slider.value));
  const sp = params.get("species") || "";
  speciesSelect.value = Array.from(speciesSelect.options).some(o => o.value === sp) ? sp : "";
  searchInput.value = params.get("q") || "";
  const sort = params.get("sort");
  sortSelect.value = ["count", "max_conf", "alpha"].includes(sort) ? sort : "count";
  const view = params.get("view");
  collageView = view === "gallery" ? "gallery" : "collage";
  viewCollageBtn.classList.toggle("active", collageView === "collage");
  viewGalleryBtn.classList.toggle("active", collageView === "gallery");
  const pose = params.get("pose");
  birdPose = pose === "flight" ? "flight" : "perched";
  posePerchedBtn.classList.toggle("active", birdPose === "perched");
  poseFlightBtn.classList.toggle("active", birdPose === "flight");
  const scale = params.get("scale");
  barScale = scale === "linear" ? "linear" : "log";
  scaleLogBtn.classList.toggle("active", barScale === "log");
  scaleLinearBtn.classList.toggle("active", barScale === "linear");
  if (activeSection === "frequency") freqExpanded = true;
}

function fmtHour(h) {
  const totalMin = Math.round(h * 60);
  const hh24 = Math.floor(totalMin / 60) % 24;
  const mm = totalMin % 60;
  const ampm = hh24 >= 12 ? "PM" : "AM";
  const hh12 = hh24 % 12 || 12;
  return `${hh12}:${String(mm).padStart(2, "0")} ${ampm}`;
}

function renderSolarBar() {
  const bar = document.getElementById("hm-daylight");
  const note = document.getElementById("hm-sun-note");
  const sunMap = DATA.sun_by_date || {};
  const vals = Object.values(sunMap);
  if (!vals.length) {
    bar.style.display = "none";
    note.textContent = "";
    return;
  }
  bar.style.display = "";
  const minDawn = Math.min(...vals.map(v => v[0]));
  const minRise = Math.min(...vals.map(v => v[1]));
  const maxRise = Math.max(...vals.map(v => v[1]));
  const minSet = Math.min(...vals.map(v => v[2]));
  const maxSet = Math.max(...vals.map(v => v[2]));
  const maxDusk = Math.max(...vals.map(v => v[3]));

  const pct = h => (Math.max(0, Math.min(24, h)) / 24) * 100;
  const bands = [];
  // Morning twilight + seasonal sunrise shift
  bands.push(`<div class="hm-band twilight" style="left:${pct(minDawn).toFixed(2)}%;width:${Math.max(0, pct(maxRise) - pct(minDawn)).toFixed(2)}%" title="Dawn / sunrise: ${fmtHour(minDawn)} – ${fmtHour(maxRise)}"></div>`);
  // Evening seasonal sunset shift + twilight
  bands.push(`<div class="hm-band twilight" style="left:${pct(minSet).toFixed(2)}%;width:${Math.max(0, pct(maxDusk) - pct(minSet)).toFixed(2)}%" title="Sunset / dusk: ${fmtHour(minSet)} – ${fmtHour(maxDusk)}"></div>`);
  // Core always-daylight span
  if (minSet > maxRise) {
    bands.push(`<div class="hm-band day" style="left:${pct(maxRise).toFixed(2)}%;width:${(pct(minSet) - pct(maxRise)).toFixed(2)}%" title="Daylight: ${fmtHour(maxRise)} – ${fmtHour(minSet)}"></div>`);
  }
  bar.innerHTML = bands.join("");

  const multiSeason = (maxRise - minRise) > 0.17 || (maxSet - minSet) > 0.17;
  note.textContent = multiSeason
    ? `Solar span across recording dates (${DATA.meta.tz_label}): Sunrise ${fmtHour(minRise)}–${fmtHour(maxRise)} · Sunset ${fmtHour(minSet)}–${fmtHour(maxSet)}`
    : `Solar times (${DATA.meta.tz_label}): Dawn ${fmtHour(minDawn)} · Sunrise ${fmtHour(minRise)} · Sunset ${fmtHour(maxSet)} · Dusk ${fmtHour(maxDusk)}`;
}

function wirePlayheads(container) {
  const audios = Array.from(container.querySelectorAll(".clip-card audio"));
  container.querySelectorAll(".clip-card").forEach(card => {
    const audio = card.querySelector("audio");
    const wrap = card.querySelector(".spec-wrap");
    const head = card.querySelector(".spec-playhead");
    if (!audio || !wrap || !head) return;

    const l = parseFloat(card.dataset.l || "8.5");
    const r = parseFloat(card.dataset.r || "87.5");
    const fallbackDur = parseFloat(card.dataset.dur || "0");
    let rafId = null;

    function getDur() {
      return (Number.isFinite(audio.duration) && audio.duration > 0) ? audio.duration : fallbackDur;
    }

    function updateHead(show) {
      const dur = getDur();
      if (!dur) return;
      const frac = Math.max(0, Math.min(1, audio.currentTime / dur));
      head.style.left = `${(l + frac * (r - l)).toFixed(3)}%`;
      if (show !== undefined) head.classList.toggle("active", show);
    }

    function tick() {
      if (audio.paused || audio.ended) {
        rafId = null;
        return;
      }
      updateHead(true);
      rafId = requestAnimationFrame(tick);
    }

    audio.addEventListener("play", () => {
      audios.forEach(other => { if (other !== audio && !other.paused) other.pause(); });
      updateHead(true);
      if (!rafId) rafId = requestAnimationFrame(tick);
    });
    audio.addEventListener("pause", () => {
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
      updateHead(audio.currentTime > 0 && !audio.ended);
    });
    audio.addEventListener("ended", () => {
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
      head.classList.remove("active");
    });
    audio.addEventListener("seeked", () => updateHead(true));
    audio.addEventListener("timeupdate", () => { if (!rafId) updateHead(audio.currentTime > 0); });

    wrap.addEventListener("click", ev => {
      const rect = wrap.getBoundingClientRect();
      const xPct = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 100;
      const frac = Math.max(0, Math.min(1, (xPct - l) / Math.max(1, r - l)));
      const applySeek = () => {
        const dur = getDur();
        if (!dur) return;
        audio.currentTime = frac * dur;
        updateHead(true);
        if (audio.paused) audio.play().catch(() => {});
      };
      if (audio.readyState >= 1) {
        applySeek();
      } else {
        audio.addEventListener("loadedmetadata", applySeek, { once: true });
        audio.load();
      }
    });
  });
}

slider.addEventListener("input", () => render());
speciesSelect.addEventListener("change", () => render());
searchInput.addEventListener("input", () => render());
sortSelect.addEventListener("change", () => render());
scaleLogBtn.addEventListener("click", () => {
  barScale = "log";
  scaleLogBtn.classList.add("active");
  scaleLinearBtn.classList.remove("active");
  render();
});
scaleLinearBtn.addEventListener("click", () => {
  barScale = "linear";
  scaleLinearBtn.classList.add("active");
  scaleLogBtn.classList.remove("active");
  render();
});
freqToggleBtn.addEventListener("click", () => {
  freqExpanded = !freqExpanded;
  render();
});
verAllBtn.addEventListener("click", () => {
  verifiedOnly = false;
  verAllBtn.classList.add("active");
  verOnlyBtn.classList.remove("active");
  render();
});
verOnlyBtn.addEventListener("click", () => {
  verifiedOnly = true;
  verOnlyBtn.classList.add("active");
  verAllBtn.classList.remove("active");
  render();
});
posePerchedBtn.addEventListener("click", () => {
  birdPose = "perched";
  posePerchedBtn.classList.add("active");
  poseFlightBtn.classList.remove("active");
  render();
});
poseFlightBtn.addEventListener("click", () => {
  birdPose = "flight";
  poseFlightBtn.classList.add("active");
  posePerchedBtn.classList.remove("active");
  render();
});
viewCollageBtn.addEventListener("click", () => {
  collageView = "collage";
  viewCollageBtn.classList.add("active");
  viewGalleryBtn.classList.remove("active");
  render();
});
viewGalleryBtn.addEventListener("click", () => {
  collageView = "gallery";
  viewGalleryBtn.classList.add("active");
  viewCollageBtn.classList.remove("active");
  render();
});
document.getElementById("btn-expand").addEventListener("click", () => render(true));
document.getElementById("btn-collapse").addEventListener("click", () => render(false));
document.getElementById("btn-reset").addEventListener("click", () => {
  slider.value = DATA.meta.min_conf.toFixed(2);
  speciesSelect.value = "";
  searchInput.value = "";
  sortSelect.value = "count";
  collageView = "collage";
  viewCollageBtn.classList.add("active");
  viewGalleryBtn.classList.remove("active");
  verifiedOnly = DEFAULT_VERIFIED_ONLY;
  verAllBtn.classList.toggle("active", !verifiedOnly);
  verOnlyBtn.classList.toggle("active", verifiedOnly);
  activeSlice = "";
  birdPose = "perched";
  posePerchedBtn.classList.add("active");
  poseFlightBtn.classList.remove("active");
  barScale = "log";
  scaleLogBtn.classList.add("active");
  scaleLinearBtn.classList.remove("active");
  activeSection = "";
  render();
});
document.querySelectorAll(".sec-link").forEach(a => {
  a.addEventListener("click", ev => {
    ev.preventDefault();
    activeSection = a.dataset.sec || "";
    syncHashState();
    const target = document.getElementById(activeSection);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
  });
});
window.addEventListener("hashchange", () => {
  applyHashState();
  render();
  if (activeSection) {
    const target = document.getElementById(activeSection);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
  }
});

applyHashState();
render();
if (activeSection) {
  const target = document.getElementById(activeSection);
  if (target) setTimeout(() => target.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
}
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
    det_df = det_df[
        ~det_df["common_name"].str.lower().isin({c.lower() for c in NOISE_CATEGORIES})
    ].copy()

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
        print(
            f"    Applied eBird checklist ({len(expected_sci)} species + {len(SCIENTIFIC_NAME_ALIASES)} alias)."
        )
    else:
        print(
            f"    Note: {EBIRD_CHECKLIST_JSON} not found; skipping eBird checklist filter."
        )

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
                cn = (
                    str(
                        r.get("common_name", "")
                        if pd.notna(r.get("common_name"))
                        else ""
                    )
                    .strip()
                    .lower()
                )
                if cn:
                    exact_keys.add((fn, st, cn))
                else:
                    seg_keys.add((fn, st))
            rej_mask = det_df.apply(
                lambda r: (
                    (
                        str(r["file_name"]).strip(),
                        round(float(r["start_time"]), 2),
                        str(r["common_name"]).strip().lower(),
                    )
                    in exact_keys
                    or (str(r["file_name"]).strip(), round(float(r["start_time"]), 2))
                    in seg_keys
                ),
                axis=1,
            )
            n_rej = int(rej_mask.sum())
            if n_rej > 0:
                print(
                    f"    Excluded {n_rej} manually rejected detection(s) from {REJECTED_CSV}."
                )
            det_df = det_df[~rej_mask].copy()

    n_sp = det_df["common_name"].nunique()
    print(
        f"    Exporting {len(det_df)} detections across {n_sp} species (conf >= {EXPORT_MIN_CONFIDENCE:.2f})."
    )

    # Clean & prepare docs/
    clips_dir = os.path.join(OUT_DIR, "clips")
    specs_dir = os.path.join(OUT_DIR, "specs")
    birds_dir = os.path.join(OUT_DIR, "birds")
    for sub in (clips_dir, specs_dir, birds_dir):
        if os.path.isdir(sub):
            shutil.rmtree(sub)
        os.makedirs(sub, exist_ok=True)
    open(os.path.join(OUT_DIR, ".nojekyll"), "w").close()

    print(
        f"3/4 Generating compact clips ({CLIP_TARGET_SR} Hz) & zoomed spectrograms..."
    )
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
            local_ts = (
                ts.astimezone(TIME_ZONE)
                if ts.tzinfo is not None
                else ts.replace(tzinfo=TIME_ZONE)
            )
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
        plot_box = save_spectrogram_png(
            os.path.join(OUT_DIR, png_rel),
            clean_samples,
            sr,
            clip_start,
            det_start,
            det_end,
            SPEC_FREQ_MIN_HZ,
            f_max,
            f"{sp_name} ({conf:.2f}) — {title_when} — {SPEC_FREQ_MIN_HZ}–{f_max} Hz, HP {HIGHPASS_HZ} Hz",
        )
        clips_by_sp.setdefault(sp_name, []).append(
            {
                "conf": round(conf, 4),
                "file": file_name,
                "when": when_str,
                "win_start": round(det_start, 2),
                "win_end": round(det_end, 2),
                "dur": round(len(clean_samples) / sr, 3),
                "box": plot_box,
                "audio": wav_rel,
                "spec": png_rel,
            }
        )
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
    tz_names = list(
        dict.fromkeys(
            ts.tzname()
            for ts in eligible_df["timestamp"].dropna()
            if ts.tzinfo is not None and ts.tzname()
        )
    )
    tz_label = "/".join(tz_names) if tz_names else str(TIME_ZONE)
    span_str = (
        f"{ts_min.strftime('%b %d')}–{ts_max.strftime('%b %d, %Y')}"
        if pd.notna(ts_min)
        else "Unknown dates"
    )
    sun_by_date = {}
    if SITE_APPROX_COORDS:
        s_lat, s_lon = SITE_APPROX_COORDS
        rec_dates = sorted({ts.date() for ts in eligible_df["timestamp"].dropna()})
        for d in rec_dates:
            sun_by_date[d.isoformat()] = compute_solar_times_local(
                d, s_lat, s_lon, TIME_ZONE
            )
    avonet_traits = load_bird_traits(BIRD_MASSES_CSV)
    avonet_masses = {
        k: v["mass_g"] for k, v in avonet_traits.items() if v.get("mass_g") is not None
    }
    sp_sci_pairs = (
        det_df[["common_name", "scientific_name"]]
        .drop_duplicates("common_name")
        .sort_values("common_name")
    )
    species_tags = {
        r["common_name"]: compute_species_tags(
            str(r.get("scientific_name", "") or ""), avonet_traits
        )
        for _, r in sp_sci_pairs.iterrows()
    }
    birds_map = {}
    if ENABLE_BIRD_COLLAGE:
        print(f"3b/4 Fetching & optimizing illustrations ({AVIAN_BUNDLE_ID})...")
        bundle_index = load_avian_bundle_index(AVIAN_BUNDLE_ID)
        missing_art = []
        missing_mass = []
        for _, r in sp_sci_pairs.iterrows():
            sp = r["common_name"]
            sci = str(r.get("scientific_name", "") or "")
            rel = prepare_bird_illustration(sci, birds_dir, bundle_index=bundle_index)
            if rel:
                mass_g, found_mass = lookup_bird_mass(sp, sci, avonet_masses)
                rel["mass_g"] = mass_g
                if not found_mass:
                    missing_mass.append(f"{sp} ({sci})")
                birds_map[sp] = rel
            else:
                missing_art.append(sp)
        print(f"    Illustrated {len(birds_map)}/{len(sp_sci_pairs)} species.")
        if missing_art:
            print(
                f"    Not in AvianVisitors repo ({len(missing_art)}): {', '.join(missing_art)}"
            )
        if missing_mass:
            print(
                f"    Warning: missing body mass ({len(missing_mass)}, using {DEFAULT_BIRD_MASS_G:g}g): {', '.join(missing_mass)}"
            )

    verified_species = []
    if os.path.exists(VERIFIED_SPECIES_CSV):
        ver_df = pd.read_csv(VERIFIED_SPECIES_CSV)
        if "common_name" in ver_df.columns:
            verified_species = sorted(
                {
                    str(x).strip()
                    for x in ver_df["common_name"].dropna()
                    if str(x).strip()
                }
            )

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
        "sun_by_date": sun_by_date,
        "detections": det_records,
        "clips": clips_by_sp,
        "birds": birds_map,
        "tags": species_tags,
        "verified": verified_species,
    }

    print("4/4 Writing docs/index.html...")
    html_out = (
        HTML_TEMPLATE.replace("__SITE_TITLE__", SITE_TITLE)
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
    print(
        f"Done! Generated {OUT_DIR}/ ({clip_count} clip+spectrogram pairs, {total_bytes / (1024 * 1024):.2f} MB total)."
    )


if __name__ == "__main__":
    main()
