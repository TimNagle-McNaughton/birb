"""Parallel BirdNET-Analyzer inference for AudioMoth WAV recordings.

Writes directly to the same cache files used by `audiomoth.ipynb`:
  - detections_cache.csv
  - processed_files.csv

Usage:
  conda activate audiomoth
  python run_inference.py
  python run_inference.py --workers 12 --min-conf 0.15 --reprocess
"""

import argparse
import contextlib
import glob
import io
import os
import re
import struct
import wave
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from time import perf_counter

import numpy as np
import pandas as pd

DEFAULT_AUDIO_PATH = "./recordings"
DEFAULT_RESULTS_CSV = "./detections_cache.csv"
DEFAULT_PROCESSED_LOG_CSV = "./processed_files.csv"
DEFAULT_LAT = 35.08449
DEFAULT_LON = -106.65114
DEFAULT_MIN_CONF = 0.20
DEFAULT_MIN_DURATION_SEC = 3.0
DEFAULT_SAVE_EVERY = 10
DEFAULT_BATTERY_TYPE = "alkaline"  # "alkaline", "nimh", or "lithium"

BATTERY_PRESETS = {
    "alkaline": {
        "label": "3x AA Alkaline",
        "warn_v": 3.9,
        "crit_v": 3.7,
        "cutoff_v": 3.6,
        "swap_jump_v": 0.4,
    },
    "nimh": {
        "label": "3x AA NiMH (rechargeable)",
        "warn_v": 3.65,
        "crit_v": 3.55,
        "cutoff_v": 3.55,
        "swap_jump_v": 0.25,
    },
    "lithium": {
        "label": "3x AA Lithium (primary)",
        "warn_v": 4.4,
        "crit_v": 4.1,
        "cutoff_v": 4.1,
        "swap_jump_v": 0.4,
    },
}

_AUDIOMOTH_ICMT_RE = re.compile(
    r"Recorded at (\d{2}:\d{2}:\d{2} \d{2}/\d{2}/\d{4}) \(([^)]+)\) "
    r"by AudioMoth (\w+) at ([^ ]+) gain while battery was ([0-9.]+)V "
    r"and temperature was ([0-9.-]+)C\.(.*)"
)

DETECTION_COLS = [
    "file_name",
    "common_name",
    "scientific_name",
    "label",
    "confidence",
    "start_time",
    "end_time",
]

# Per-process global initialized once in each worker process
_WORKER_ANALYZER = None
_WORKER_CONFIG = {}


def parse_audiomoth_filename(filename):
    """Parse timestamp from standard AudioMoth filename YYYYMMDD_HHMMSS.WAV."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    try:
        return datetime.strptime(stem, "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def _parse_utc_offset(tz_label):
    if not tz_label:
        return timezone.utc
    s = tz_label.strip().upper()
    if s in ("UTC", "GMT", "Z"):
        return timezone.utc
    m = re.match(r"^(?:UTC|GMT)\s*([+-])\s*(\d{1,2})(?::?(\d{2}))?$", s)
    if not m:
        return timezone.utc
    sign = 1 if m.group(1) == "+" else -1
    return timezone(
        sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3) or 0))
    )


def extract_audiomoth_battery_info(file_path, duration_sec=0.0):
    """Read AudioMoth ICMT comment for timestamp (UTC), battery voltage, temp, and stop reason."""
    comment = ""
    try:
        with open(file_path, "rb") as f:
            hdr = f.read(12)
            if len(hdr) >= 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE":
                while True:
                    ch = f.read(8)
                    if len(ch) < 8:
                        break
                    cid, csz = ch[:4], struct.unpack("<I", ch[4:8])[0]
                    if cid == b"LIST":
                        data = f.read(csz)
                        if data[:4] == b"INFO":
                            pos = 4
                            while pos + 8 <= len(data):
                                sid = data[pos : pos + 4]
                                ssz = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
                                sb = data[pos + 8 : pos + 8 + ssz]
                                if sid == b"ICMT":
                                    comment = (
                                        sb.rstrip(b"\x00")
                                        .decode("ascii", errors="replace")
                                        .strip()
                                    )
                                    break
                                pos += 8 + ssz + (ssz % 2)
                        break
                    elif cid == b"data":
                        break
                    else:
                        f.seek(csz + (csz % 2), os.SEEK_CUR)
    except Exception:
        return None

    m = _AUDIOMOTH_ICMT_RE.match(comment)
    if not m:
        return None
    ts_str, tz_str, _dev, _gain, volt_s, temp_s, tail = m.groups()
    try:
        ts_utc = (
            datetime.strptime(ts_str, "%H:%M:%S %d/%m/%Y")
            .replace(tzinfo=_parse_utc_offset(tz_str))
            .astimezone(timezone.utc)
        )
    except ValueError:
        return None
    return {
        "file_name": os.path.basename(file_path),
        "ts": ts_utc,
        "battery_v": float(volt_s),
        "temp_c": float(temp_s),
        "duration_sec": float(duration_sec),
        "stop_reason": tail.strip(),
    }


def assess_battery_health(records, battery_type=DEFAULT_BATTERY_TYPE):
    """Evaluate current battery set health using chronological WAV ICMT telemetry."""
    btype = battery_type.lower().strip()
    preset = BATTERY_PRESETS.get(btype, BATTERY_PRESETS["alkaline"])
    valid = [
        r
        for r in records
        if r and r.get("ts") is not None and r.get("battery_v") is not None
    ]
    if not valid:
        return None
    valid.sort(key=lambda r: r["ts"])

    # Detect most recent fresh battery swap via upward voltage jump
    cycle_start = 0
    running_min = valid[0]["battery_v"]
    for i in range(1, len(valid)):
        v = valid[i]["battery_v"]
        if v < running_min:
            running_min = v
        elif (v - running_min) >= preset["swap_jump_v"] and v >= (
            preset["warn_v"] + 0.25
        ):
            cycle_start = i
            running_min = v

    cycle = valid[cycle_start:]
    latest = cycle[-1]
    latest_ts = latest["ts"]
    latest_v = latest["battery_v"]
    start_v = cycle[0]["battery_v"]
    cycle_days = max(0.0, (latest_ts - cycle[0]["ts"]).total_seconds() / 86400.0)
    cycle_rec_hours = sum(r.get("duration_sec", 0.0) for r in cycle) / 3600.0

    cutoff_24h = latest_ts - timedelta(hours=24)
    recent = [r for r in cycle if r["ts"] >= cutoff_24h]
    min_24h_v = min(r["battery_v"] for r in recent)
    min_24h_temp = min(r["temp_c"] for r in recent)
    low_volt_stops = [r for r in cycle if "voltage" in r.get("stop_reason", "").lower()]

    # Estimate remaining days when there is a meaningful discharge slope (e.g., alkaline)
    est_days_left = None
    v_drop = start_v - latest_v
    if btype == "alkaline" and cycle_days >= 1.0 and v_drop >= 0.20:
        v_per_day = v_drop / cycle_days
        if v_per_day > 0:
            est_days_left = max(0.0, (latest_v - preset["cutoff_v"]) / v_per_day)

    if low_volt_stops or latest_v <= preset["crit_v"] or min_24h_v <= preset["crit_v"]:
        level = "CRITICAL"
        advice = "CHANGE BATTERIES NOW"
    elif (
        latest_v <= preset["warn_v"]
        or min_24h_v <= preset["warn_v"]
        or (est_days_left is not None and est_days_left <= 3.0)
    ):
        level = "WARN"
        advice = "Plan to swap batteries on next pull"
    else:
        level = "OK"
        advice = "Batteries healthy"

    return {
        "level": level,
        "advice": advice,
        "battery_type": btype,
        "preset_label": preset["label"],
        "latest_v": latest_v,
        "min_24h_v": min_24h_v,
        "min_24h_temp": min_24h_temp,
        "start_v": start_v,
        "cycle_days": cycle_days,
        "cycle_rec_hours": cycle_rec_hours,
        "est_days_left": est_days_left,
        "low_volt_stops": len(low_volt_stops),
        "warn_v": preset["warn_v"],
        "crit_v": preset["crit_v"],
    }


def _enable_ansi_colors():
    """Enable VT100 ANSI colors on Windows console; return True if supported."""
    import sys

    if not sys.stdout.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        if mode.value & ENABLE_VIRTUAL_TERMINAL_PROCESSING:
            return True
        return bool(
            kernel32.SetConsoleMode(
                handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING
            )
        )
    except Exception:
        return False


def print_battery_report(health):
    if not health:
        return
    use_color = _enable_ansi_colors()
    colors = {"OK": "\033[92m", "WARN": "\033[93m", "CRITICAL": "\033[91m"}
    c = colors.get(health["level"], "") if use_color else ""
    reset = "\033[0m" if use_color else ""
    est_part = (
        f" | est. ~{health['est_days_left']:.1f} day(s) left"
        if health["est_days_left"] is not None
        else ""
    )
    stop_part = (
        f" | {health['low_volt_stops']} low-voltage stop(s)!"
        if health["low_volt_stops"] > 0
        else ""
    )
    border = "=" * 74
    print(f"\n{c}{border}")
    print(
        f" BATTERY [{health['level']}]: {health['advice']} ({health['preset_label']})"
    )
    print(
        f"   Latest: {health['latest_v']:.1f}V | 24h min: {health['min_24h_v']:.1f}V "
        f"(coldest {health['min_24h_temp']:.1f}C) | warn <= {health['warn_v']:.2f}V, crit <= {health['crit_v']:.2f}V"
    )
    print(
        f"   Current set: {health['start_v']:.1f}V -> {health['latest_v']:.1f}V over "
        f"{health['cycle_days']:.1f} day(s) ({health['cycle_rec_hours']:.1f} rec hrs){est_part}{stop_part}"
    )
    print(f"{border}{reset}\n")


def get_wav_duration_sec(file_path):
    """Return WAV duration in seconds (or 0.0 and error string on failure)."""
    try:
        with wave.open(file_path, "rb") as wf:
            sr = wf.getframerate()
            if sr <= 0:
                return 0.0, "invalid sample rate"
            return wf.getnframes() / sr, ""
    except Exception as e:
        return 0.0, str(e)


def read_wav_if_pcm16_48k_mono(file_path):
    """Fast stdlib loader for native AudioMoth 48 kHz mono 16-bit PCM WAVs."""
    with wave.open(file_path, "rb") as wf:
        if (
            wf.getnchannels() == 1
            and wf.getsampwidth() == 2
            and wf.getframerate() == 48000
        ):
            raw = wf.readframes(wf.getnframes())
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            return samples, 48000
    return None, None


def _init_worker(config):
    """Initialize one BirdNET Analyzer instance per worker process."""
    global _WORKER_ANALYZER, _WORKER_CONFIG
    _WORKER_CONFIG = config

    # Avoid oversubscribing threads inside each worker
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    with contextlib.redirect_stdout(io.StringIO()):
        from birdnetlib.analyzer import Analyzer

        _WORKER_ANALYZER = Analyzer()


def _analyze_one(task):
    """Analyze a single WAV file inside a worker process."""
    file_path, file_name, rec_iso = task
    cfg = _WORKER_CONFIG

    kwargs = {"min_conf": cfg["min_conf"]}
    if cfg["use_location_filter"]:
        kwargs["lat"] = cfg["lat"]
        kwargs["lon"] = cfg["lon"]
        if rec_iso:
            kwargs["date"] = datetime.fromisoformat(rec_iso)

    t0 = perf_counter()
    try:
        from birdnetlib import Recording, RecordingBuffer

        samples, sr = read_wav_if_pcm16_48k_mono(file_path)
        with contextlib.redirect_stdout(io.StringIO()):
            if samples is not None:
                recording = RecordingBuffer(_WORKER_ANALYZER, samples, sr, **kwargs)
            else:
                recording = Recording(_WORKER_ANALYZER, file_path, **kwargs)
            recording.analyze()
            dets = recording.detections or []

        rows = []
        for d in dets:
            row = dict(d)
            row["file_name"] = file_name
            rows.append(row)
        return file_name, rows, "ok", perf_counter() - t0
    except Exception as e:
        return file_name, [], f"error: {e}", perf_counter() - t0


def _load_or_empty(csv_path, columns):
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return pd.DataFrame(columns=columns)


def _flush_cache(
    results_csv,
    processed_log_csv,
    detections_df,
    processed_df,
    new_detections,
    new_processed,
):
    if new_detections:
        new_det_df = pd.DataFrame(new_detections)
        detections_df = (
            new_det_df
            if len(detections_df) == 0
            else pd.concat([detections_df, new_det_df], ignore_index=True)
        )
        new_detections.clear()

    if new_processed:
        new_proc_df = pd.DataFrame(new_processed)
        processed_df = (
            new_proc_df
            if len(processed_df) == 0
            else pd.concat([processed_df, new_proc_df], ignore_index=True)
        )
        processed_df = processed_df.drop_duplicates(subset=["file_name"], keep="last")
        new_processed.clear()

    detections_df.to_csv(results_csv, index=False)
    processed_df.to_csv(processed_log_csv, index=False)
    return detections_df, processed_df


def main():
    default_workers = max(1, min((os.cpu_count() or 2) - 2, 16))

    parser = argparse.ArgumentParser(
        description="Parallel BirdNET inference for AudioMoth WAVs"
    )
    parser.add_argument("--audio-path", default=DEFAULT_AUDIO_PATH)
    parser.add_argument("--results-csv", default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--processed-log", default=DEFAULT_PROCESSED_LOG_CSV)
    parser.add_argument("--lat", type=float, default=DEFAULT_LAT)
    parser.add_argument("--lon", type=float, default=DEFAULT_LON)
    parser.add_argument("--min-conf", type=float, default=DEFAULT_MIN_CONF)
    parser.add_argument("--min-duration", type=float, default=DEFAULT_MIN_DURATION_SEC)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY)
    parser.add_argument(
        "--location-filter",
        action="store_true",
        help="Enable BirdNET built-in lat/lon/date species filtering (off by default)",
    )
    parser.add_argument(
        "--battery-type",
        choices=sorted(BATTERY_PRESETS.keys()),
        default=DEFAULT_BATTERY_TYPE,
        help="Battery chemistry for low-battery alerts (default: %(default)s)",
    )
    parser.add_argument("--reprocess", action="store_true")
    args = parser.parse_args()

    if not os.path.isdir(args.audio_path):
        raise FileNotFoundError(
            f"Audio folder not found: {os.path.abspath(args.audio_path)}"
        )

    audio_files = sorted(glob.glob(os.path.join(args.audio_path, "*.[wW][aA][vV]")))
    eligible = []
    skipped = []
    battery_records = []
    for fp in audio_files:
        dur, err = get_wav_duration_sec(fp)
        binfo = extract_audiomoth_battery_info(fp, duration_sec=dur)
        if binfo:
            battery_records.append(binfo)
        fname = os.path.basename(fp)
        if err or dur < args.min_duration:
            skipped.append((fname, err or f"{dur:.1f}s"))
            continue
        dt = parse_audiomoth_filename(fname)
        eligible.append((fp, fname, dt.isoformat() if dt else None))

    battery_health = assess_battery_health(
        battery_records, battery_type=args.battery_type
    )

    if args.reprocess:
        processed_df = pd.DataFrame(columns=["file_name", "num_detections", "status"])
        detections_df = pd.DataFrame(columns=DETECTION_COLS)
    else:
        processed_df = _load_or_empty(
            args.processed_log, ["file_name", "num_detections", "status"]
        )
        detections_df = _load_or_empty(args.results_csv, DETECTION_COLS)

    already_done = set(processed_df.loc[processed_df["status"] == "ok", "file_name"])
    pending = [t for t in eligible if t[1] not in already_done]

    print(
        f"Found {len(audio_files)} WAV(s) | {len(eligible)} eligible | "
        f"{len(skipped)} skipped | {len(already_done)} cached | {len(pending)} pending"
    )
    if not pending:
        print("All eligible files are already cached. Nothing to run.")
        print_battery_report(battery_health)
        return

    workers = max(1, min(args.workers, len(pending)))
    cfg = {
        "lat": args.lat,
        "lon": args.lon,
        "min_conf": args.min_conf,
        "use_location_filter": args.location_filter,
    }
    print(
        f"Starting parallel inference with {workers} worker(s) "
        f"(min_conf={args.min_conf}, location_filter={cfg['use_location_filter']})..."
    )

    new_detections = []
    new_processed = []
    completed = 0
    total_dets_new = 0
    t_start = perf_counter()

    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(cfg,),
        ) as pool:
            futures = [pool.submit(_analyze_one, task) for task in pending]
            for fut in as_completed(futures):
                fname, rows, status, elapsed = fut.result()
                completed += 1
                if status == "ok":
                    new_detections.extend(rows)
                    total_dets_new += len(rows)
                    new_processed.append(
                        {
                            "file_name": fname,
                            "num_detections": len(rows),
                            "status": "ok",
                        }
                    )
                    print(
                        f"[{completed}/{len(pending)}] {fname}: "
                        f"{len(rows)} raw det(s) ({elapsed:.2f}s)"
                    )
                else:
                    new_processed.append(
                        {"file_name": fname, "num_detections": 0, "status": status}
                    )
                    print(f"[{completed}/{len(pending)}] {fname}: {status}")

                if completed % max(1, args.save_every) == 0:
                    detections_df, processed_df = _flush_cache(
                        args.results_csv,
                        args.processed_log,
                        detections_df,
                        processed_df,
                        new_detections,
                        new_processed,
                    )
    except KeyboardInterrupt:
        print("\nInterrupted by user — flushing completed results to cache...")
    finally:
        detections_df, processed_df = _flush_cache(
            args.results_csv,
            args.processed_log,
            detections_df,
            processed_df,
            new_detections,
            new_processed,
        )

    total_elapsed = perf_counter() - t_start
    print(
        f"Done in {total_elapsed:.1f}s | processed {completed}/{len(pending)} file(s) | "
        f"+{total_dets_new} new det(s) | total cached: {len(detections_df)} raw det(s)"
    )
    print_battery_report(battery_health)


if __name__ == "__main__":
    main()
