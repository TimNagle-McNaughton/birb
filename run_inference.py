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
import wave
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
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
        if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 48000:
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

    parser = argparse.ArgumentParser(description="Parallel BirdNET inference for AudioMoth WAVs")
    parser.add_argument("--audio-path", default=DEFAULT_AUDIO_PATH)
    parser.add_argument("--results-csv", default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--processed-log", default=DEFAULT_PROCESSED_LOG_CSV)
    parser.add_argument("--lat", type=float, default=DEFAULT_LAT)
    parser.add_argument("--lon", type=float, default=DEFAULT_LON)
    parser.add_argument("--min-conf", type=float, default=DEFAULT_MIN_CONF)
    parser.add_argument("--min-duration", type=float, default=DEFAULT_MIN_DURATION_SEC)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY)
    parser.add_argument("--location-filter", action="store_true",
                        help="Enable BirdNET built-in lat/lon/date species filtering (off by default)")
    parser.add_argument("--reprocess", action="store_true")
    args = parser.parse_args()

    if not os.path.isdir(args.audio_path):
        raise FileNotFoundError(f"Audio folder not found: {os.path.abspath(args.audio_path)}")

    audio_files = sorted(glob.glob(os.path.join(args.audio_path, "*.[wW][aA][vV]")))
    eligible = []
    skipped = []
    for fp in audio_files:
        dur, err = get_wav_duration_sec(fp)
        fname = os.path.basename(fp)
        if err or dur < args.min_duration:
            skipped.append((fname, err or f"{dur:.1f}s"))
            continue
        dt = parse_audiomoth_filename(fname)
        eligible.append((fp, fname, dt.isoformat() if dt else None))

    if args.reprocess:
        processed_df = pd.DataFrame(columns=["file_name", "num_detections", "status"])
        detections_df = pd.DataFrame(columns=DETECTION_COLS)
    else:
        processed_df = _load_or_empty(args.processed_log, ["file_name", "num_detections", "status"])
        detections_df = _load_or_empty(args.results_csv, DETECTION_COLS)

    already_done = set(processed_df.loc[processed_df["status"] == "ok", "file_name"])
    pending = [t for t in eligible if t[1] not in already_done]

    print(
        f"Found {len(audio_files)} WAV(s) | {len(eligible)} eligible | "
        f"{len(skipped)} skipped | {len(already_done)} cached | {len(pending)} pending"
    )
    if not pending:
        print("All eligible files are already cached. Nothing to run.")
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
                        {"file_name": fname, "num_detections": len(rows), "status": "ok"}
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


if __name__ == "__main__":
    main()
