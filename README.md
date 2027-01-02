# AudioMoth Dashboard

Turn raw **AudioMoth** `.WAV` recordings into a fast local **BirdNET** detection pipeline, a review notebook with clickable **Verify** and **Reject** controls, and an interactive, mobile-friendly website you can host for free on **GitHub Pages**.

All raw audio stays on your computer. Only compact preview clips, zoomed spectrograms, optimized bird illustrations, and summary data go into `docs/` for the website.

## Features

- **Fast parallel local inference (`run_inference.py`):** Runs BirdNET-Analyzer across up to 16 CPU workers (`--workers` to override) with incremental caching, so re-running only processes newly added recordings.
- **Battery health alerts:** Reads voltage, temperature, and low-voltage stop notes from AudioMoth WAV headers, automatically detects fresh battery swaps across multi-year archives, and prints a color-coded **OK / WARN / CRITICAL** alert in `run_inference.py` and Cell 4 of `audiomoth.ipynb` (supports `alkaline`, `nimh`, and `lithium` presets; kept off the public website).
- **Automatic AudioMoth timezone handling:** Reads each file's `ICMT` header timezone (`UTC`, `UTC-7`, etc.) before converting to your local `TIME_ZONE`, so mixed clock settings and DST shifts stay accurate.
- **Fast new-species triage (`audiomoth.ipynb`):**
  - `REVIEW_MODE = "unreviewed"` (default) hides already-verified species and sorts remaining newcomers fewest-detections-first so new SD card pulls take seconds to review.
  - Click **Reject** (with an optional reason) to mask false positives in `rejected_detections.csv` without modifying raw inference caches.
  - Click **Verify** on a species header to save it to `verified_species.csv`.
  - Cleaned, zoomed `viridis` spectrograms (200 Hz high-pass filter, white BirdNET window markers) and log-scaled detection frequency plots.
- **Interactive static website (`build_site.py` -> `docs/`):**
  - **Japanese Woodblock Bird Collage:** Uses the `official-japanese-woodblock-us` set from [AvianVisitors](https://github.com/Twarner491/AvianVisitors) (CC BY-NC-SA 4.0) with real AVONET body-mass sizing (`bird_masses.csv`), center-out spiral alpha-mask packing, **All | Verified** toggle, **Perched | In Flight** toggle, **Collage | Gallery** toggle, and click-to-filter.
  - **Verified-first default view:** When `verified_species.csv` contains verified species, the dashboard opens in **Verified** mode by default (filtering the collage, stats, charts, and clips to ear-verified species) with an **All** button one click away to include unverified candidates. If `verified_species.csv` is empty, it automatically falls back to **All** so a fresh setup is never blank.
  - **Themed collage slice pills:** One-click filter pills below the collage (**Year-Round**, **Migratory**, **Water & Pond**, **Raptors & Owls**, **Woodpeckers & Climbers**, **Doves & Pigeons**, and **Corvids**) automatically derived from AVONET taxonomy and migration data in `bird_masses.csv` with live species counts.
  - **Audio-synced spectrogram playhead:** Moving vertical playhead synced to `<audio>` playback with click-to-seek directly on the spectrogram.
  - **Collapsible Detection Frequency chart:** Defaults to collapsed (`Expand (N)` / `Collapse`) to keep the page compact, with a **Log | Linear** scale toggle (defaulting to **Log**) so common species do not flatten rare visitors.
  - **Effort-normalized 24-hour heatmap with solar shading:** Shows detections per recorded hour, masks unrecorded hours in gray, and draws a multi-season **Night / Twilight / Daylight** bar computed from `SITE_APPROX_COORDS` (automatically handles daylight saving time across years).
  - **Shareable links & section anchors:** Direct `#` anchor links on every section header (`#top`, `#collage`, `#frequency`, `#hourly`, `#clips`) and live URL hash syncing for active filters (`conf`, `species`, `q`, `sort`, `verified`, `slice`, `view`, `pose`, `scale`).

---

## 1. What you'll need

- A computer running **Windows** (macOS and Linux work too, with minor command differences)
- **AudioMoth** `.WAV` recordings (48 kHz mono 16-bit PCM works best)
- **Miniconda** (free, manages Python and packages cleanly)
- **Git** (for cloning the project and publishing to GitHub Pages)
- *(Optional)* A free **eBird API key** if you want to cross-check species against your state's eBird checklist

---

## 2. One-time setup

### A. Install Miniconda & Git
1. Download and install **Miniconda** (default options are fine): https://docs.conda.io/en/latest/miniconda.html
2. Download and install **Git**: https://git-scm.com/downloads
3. Open **Anaconda Prompt** from the Windows Start Menu. *(Use Anaconda Prompt for the commands below; regular Command Prompt may say `conda` is not recognized.)*

### B. Download this project
Pick a folder where you want the project to live (for example `C:\Users\You\Documents`), then run:

```powershell
cd C:\Users\You\Documents
git clone https://github.com/<owner>/<repo-name>.git
cd <repo-name>
```

### C. Create the Python environment
This creates an isolated **Python 3.11** environment named `audiomoth` (recommended for TensorFlow compatibility on Windows) and installs everything listed in `requirements.txt`:

```powershell
conda create -n audiomoth python=3.11 -y
conda activate audiomoth
pip install -r requirements.txt
python -m ipykernel install --user --name audiomoth --display-name "Python (audiomoth)"
```

*(Whenever you open a new Anaconda Prompt later, run `conda activate audiomoth` first so you are using this environment.)*

### D. *(Optional)* Set up an eBird API key
If you want the notebook to filter detections against your state's official eBird checklist:
1. Request a free key at https://ebird.org/api/keygen
2. Set it as an environment variable in Anaconda Prompt:
   ```powershell
   setx EBIRD_API_KEY "your-key-here"
   ```
3. **Close and reopen** Anaconda Prompt / VS Code / Jupyter so it picks up the new variable.

*(Skip this if you prefer: you can run `run_inference.py --location-filter` to use BirdNET's built-in location/date filter instead, with no API key needed.)*

---

## 3. Customize for your location

Update these settings for your own location before running:

| File | What to change |
|---|---|
| `run_inference.py` | `DEFAULT_LAT`, `DEFAULT_LON`, `DEFAULT_BATTERY_TYPE` (`"alkaline"`, `"nimh"`, or `"lithium"`, or pass `--lat` / `--lon` / `--battery-type`) |
| `audiomoth.ipynb` (Cell 2) | `RECORDER_COORDINATES`, `TIME_ZONE` (e.g. `ZoneInfo("America/New_York")`, `ZoneInfo("America/Los_Angeles")`), and `BATTERY_TYPE` |
| `build_site.py` | `SITE_TITLE`, `SITE_LOCATION_LABEL`, `SITE_APPROX_COORDS`, `TIME_ZONE`, and `EBIRD_CHECKLIST_JSON` |

> **Privacy tip:** Free GitHub Pages repositories are **public**. Use a general city-level `SITE_LOCATION_LABEL` (like `"Albuquerque, NM"`) and rounded coordinates (`SITE_APPROX_COORDS` to ~0.1 deg is accurate to under 1 minute for sunrise/sunset) in `build_site.py`, and avoid putting exact home GPS coordinates in files you push publicly.

---

## 4. Every time you pull new recordings

Open **Anaconda Prompt**, navigate to the project folder, and activate your environment:

```powershell
cd C:\path\to\<repo-name>
conda activate audiomoth
```

### Step 1: Add your `.WAV` files
Copy new AudioMoth `.WAV` files into the `recordings/` folder. (Create it if it does not exist yet.)

### Step 2: Run BirdNET inference locally
```powershell
python run_inference.py
```
- Runs in parallel across CPU cores (default up to 16 workers) and saves progress incrementally to `detections_cache.csv` and `processed_files.csv`.
- **Already-analyzed files are skipped automatically** (including quiet files with 0 detections), so re-running only processes newly added recordings.
- Useful optional flags:
  ```powershell
  python run_inference.py --workers 16 --min-conf 0.20 --battery-type nimh --lat 35.08 --lon -106.65 --location-filter
  ```
- At the end of each run, `run_inference.py` prints a **Battery Health** summary box (latest voltage, 24-hour minimum + coldest temperature, current battery set runtime, estimated days left for alkalines, and any low-voltage shutdowns). Battery swap jumps are detected automatically.

| Battery preset (`--battery-type` / `BATTERY_TYPE`) | Warn (`WARN`) | Critical (`CRITICAL`) | Best for |
|---|---|---|---|
| `alkaline` *(default)* | `<= 3.90 V` or `<= 3 days` left | `<= 3.70 V` or low-voltage stop | Warm weather, easy voltage slope |
| `nimh` | `<= 3.65 V` | `<= 3.55 V` or low-voltage stop | Frequent backyard pulls (Eneloop / Eneloop Pro) |
| `lithium` | `<= 4.40 V` | `<= 4.10 V` or low-voltage stop | Long deployments & sub-freezing cold |

### Step 3: Review new species & reject false positives
Open Jupyter (or open `audiomoth.ipynb` in VS Code):

```powershell
jupyter lab audiomoth.ipynb
```

1. Select the **Python (audiomoth)** kernel (top right).
2. Run **Cells 1 through 6**.
   - Cells 1 to 3 load imports, configuration (including `BATTERY_TYPE` and `REVIEW_MODE`), and helper functions.
   - Cell 4 reads the cached CSVs (skipping already-processed files) and shows a color-coded **Battery Health** banner (green / amber / red) under the inventory summary.
   - Cell 5 prints the filter funnel and plots the log-scaled frequency chart, confidence distribution, and effort-normalized hourly heatmap.
   - Cell 6 defaults to `REVIEW_MODE = "new_and_unverified"`, showing unverified species (fewest detections first) plus species first heard within `NEW_SPECIES_DAYS` days so you can revisit recent newcomers. Set `REVIEW_MODE = "all"` to browse every species.
3. Click **Reject** (with an optional reason like `people talking`) on any false positive to save it to `rejected_detections.csv`, or click **Verify** in a species header to save it to `verified_species.csv`. Re-run Cells 5 and 6 to refresh counts and charts.

### Step 4: Rebuild the website
```powershell
python build_site.py
```
This regenerates `docs/`:
- `docs/index.html`: interactive dashboard with collage, charts, solar bar, audio-synced playheads, verified badges, and URL hash filters
- `docs/clips/*.wav`: compact 24 kHz high-pass filtered audio previews named in local time
- `docs/specs/*.png`: zoomed `viridis` spectrogram images
- `docs/birds/*.webp`: trimmed, optimized perched and in-flight Japanese Woodblock illustrations (raw PNGs are cached locally in `illustrations/`)

*(Custom species art: if a rare local bird is not in the official bundle, place transparent PNGs at `illustrations/<scientific-name-slug>.png` for perched and `illustrations/<scientific-name-slug>-2.png` for in-flight, and `build_site.py` will include them automatically.)*

To preview locally before publishing, double-click `docs/index.html` or run `python -m http.server -d docs` and visit `http://localhost:8000`.

---

## 5. Publish (or update) on GitHub Pages

### First-time publishing
1. Create a new **empty public repository** on GitHub (no README needed).
2. From the project folder:
   ```powershell
   git add .gitignore build_site.py run_inference.py requirements.txt README.md audiomoth.ipynb rejected_detections.csv verified_species.csv docs/
   git commit -m "Publish AudioMoth Dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git push -u origin main
   ```
3. On GitHub, go to **Settings -> Pages -> Build and deployment**:
   - **Source:** `Deploy from a branch`
   - **Branch:** `main` / `/docs` -> **Save**
4. After about a minute, your site is live at `https://<your-username>.github.io/<repo-name>/`.

*(Raw recordings in `recordings/`, full-rate notebook clips in `extracted_clips/`, and raw illustration PNGs in `illustrations/` are ignored by `.gitignore` and never uploaded.)*

### Updating after new recordings
```powershell
# Optional: clear saved notebook outputs before committing so audiomoth.ipynb stays small
jupyter nbconvert --clear-output --ClearMetadataPreprocessor.enabled=True --inplace audiomoth.ipynb

git add docs/ rejected_detections.csv verified_species.csv detections_cache.csv processed_files.csv
git commit -m "Add new recordings"
git push
```
GitHub Pages redeploys automatically in ~30 seconds.

---

## 6. Project files at a glance

| File / Folder | Purpose | Committed to Git? |
|---|---|---|
| `recordings/` | Raw AudioMoth `.WAV` files | No (ignored) |
| `extracted_clips/` | Full 48 kHz clips saved by the notebook | No (ignored) |
| `illustrations/` | Local cache of raw woodblock PNGs and bundle manifest | No (ignored) |
| `run_inference.py` | Parallel BirdNET inference script (up to 16 workers) | Yes |
| `audiomoth.ipynb` | Analysis dashboard & Verify/Reject review notebook | Yes *(clear outputs first)* |
| `build_site.py` | Generates the static website in `docs/` | Yes |
| `detections_cache.csv` | Cached raw BirdNET detections | Optional |
| `processed_files.csv` | Tracks analyzed files (including 0-detection files) | Optional |
| `rejected_detections.csv` | Manually masked false positives | Yes |
| `verified_species.csv` | Species confirmed by ear (shown by default in **Verified** mode with a checkmark badge) | Yes |
| `bird_masses.csv` | AVONET global bird body mass, order, family, and migration traits (12,310 species) | Yes |
| `ebird_checklist_*.json` | Cached regional eBird scientific-name checklist | Optional |
| `docs/` | Generated GitHub Pages website (`index.html`, `clips/`, `specs/`, `birds/`) | Yes |
| `requirements.txt` | Python package list for setup | Yes |

---

## 7. Quick troubleshooting

- **`conda` is not recognized:** Open **Anaconda Prompt** from the Start Menu instead of regular Command Prompt or PowerShell.
- **Wrong Python / missing package errors:** Run `conda activate audiomoth` before running scripts, and make sure the notebook kernel is set to **Python (audiomoth)**.
- **Times look shifted by several hours:** AudioMoth headers can be tagged `(UTC)` or `(UTC-7)` depending on your config app settings. Both `build_site.py` and `audiomoth.ipynb` read each file's header timezone tag automatically before converting to `TIME_ZONE`.
- **`EBIRD_API_KEY` not found:** Set it with `setx EBIRD_API_KEY "..."` and **restart** Anaconda Prompt or VS Code.
- **Huge `audiomoth.ipynb` file size:** Embedded audio players and spectrograms grow quickly inside the notebook. Clear them before committing: `jupyter nbconvert --clear-output --ClearMetadataPreprocessor.enabled=True --inplace audiomoth.ipynb`.
- **Empty or 0-second `.WAV` files:** Handled automatically; files shorter than 3 seconds (or unreadable) are skipped cleanly.

---

## Attribution

- Bird acoustic classification powered by [BirdNET-Analyzer](https://github.com/kahst/BirdNET-Analyzer) via `birdnetlib`.
- Japanese Woodblock bird illustrations adapted from [AvianVisitors](https://github.com/Twarner491/AvianVisitors) (`official-japanese-woodblock-us`, licensed under **CC BY-NC-SA 4.0**, non-commercial use only).
