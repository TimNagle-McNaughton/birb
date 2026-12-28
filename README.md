# AudioMoth Dashboard

Turn raw **AudioMoth** `.WAV` recordings into a local **BirdNET** bird-detection pipeline, a review notebook with clickable **Reject / Undo** buttons for false positives, and a clean, mobile-friendly website you can host for free on **GitHub Pages**.

All audio stays on your computer — only small preview clips, spectrogram images, and summary data go into `docs/` for the website.

---

## 1. What you'll need

- **AudioMoth** `.WAV` recordings (48 kHz mono 16-bit PCM works best)
- **Miniconda** (free — manages Python and packages cleanly)
- **Git** (for cloning the project and publishing to GitHub Pages)
- *(Optional but HIGHLY recommended)* A free **eBird API key** if you want to cross-check species against your state's eBird checklist

---

## 2. One-time setup

### A. Install Miniconda & Git
1. Download and install **Miniconda** (default options are fine): https://docs.conda.io/en/latest/miniconda.html
2. Download and install **Git**: https://git-scm.com/downloads
3. Open **Anaconda Prompt** from the Windows Start Menu. *(Use Anaconda Prompt for the commands below — regular Command Prompt may say `conda` isn't recognized.)*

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

*(Whenever you open a new Anaconda Prompt later, run `conda activate audiomoth` first so you're using this environment.)*

### D. *(Optional but HIGHLY recommended)* Set up an eBird API key
If you want the notebook to filter detections against your state's official eBird checklist:
1. Request a free key at https://ebird.org/api/keygen
2. Set it as an environment variable in Anaconda Prompt:
   ```powershell
   setx EBIRD_API_KEY "your-key-here"
   ```
3. **Close and reopen** Anaconda Prompt / VS Code / Jupyter so it picks up the new variable.

*(You can run `run_inference.py --location-filter` to use BirdNET's built-in location/date filter instead, but it's hugely inferior.)*

---

## 3. Customize for your location

Update these settings for your own backyard before running:

| File | What to change |
|---|---|
| `run_inference.py` | `DEFAULT_LAT`, `DEFAULT_LON` (or just pass `--lat` / `--lon` when running) |
| `audiomoth.ipynb` (Cell 1) | `RECORDER_COORDINATES` and `TIME_ZONE` (e.g. `ZoneInfo("America/New_York")`, `ZoneInfo("America/Los_Angeles")`, etc.) |
| `build_site.py` | `SITE_TITLE`, `SITE_LOCATION_LABEL`, `TIME_ZONE`, and `EBIRD_CHECKLIST_JSON` |

> **Privacy tip:** Free GitHub Pages repositories are **public**. Use a general city-level location label (like `"Albuquerque, NM"`) in `build_site.py`, and avoid putting exact home GPS coordinates in files.

---

## 4. Every time you pull new recordings

Open **Anaconda Prompt**, navigate to the project folder, and activate your environment:

```powershell
cd C:\path\to\<repo-name>
conda activate audiomoth
```

### Step 1 — Add your `.WAV` files
Copy new AudioMoth `.WAV` files into the `recordings/` folder. (Create it if it doesn't exist yet.)

### Step 2 — Run BirdNET inference locally
```powershell
python run_inference.py
```
- Runs in parallel across CPU cores and saves progress incrementally to `detections_cache.csv` and `processed_files.csv`.
- **Already-analyzed files are skipped automatically** (even quiet files with 0 detections), so re-running only processes newly added recordings.
- Useful optional flags:
  ```powershell
  python run_inference.py --workers 8 --min-conf 0.20 --lat 35.08 --lon -106.65 --location-filter
  ```

### Step 3 — Review detections & reject false positives
Open Jupyter (or open `audiomoth.ipynb` in VS Code):

```powershell
jupyter lab audiomoth.ipynb
```

1. Select the **Python (audiomoth)** kernel (top right).
2. Run **Cells 1, 2, 3, and 4**.
   - Cell 2 uses the cached CSVs, so it won't re-run inference.
   - Cell 3 shows the filter funnel, species bar chart, confidence distribution, and effort-normalized hourly heatmap.
   - Cell 4 lets you listen to each clip, view the zoomed `viridis` spectrogram, and click **Reject** (with an optional reason like `people talking`) on any false positive.
3. Rejections are saved immediately to `rejected_detections.csv` (your raw `detections_cache.csv` is never modified). Re-run Cells 3 and 4 to refresh counts and charts.

### Step 4 — Rebuild the website
```powershell
python build_site.py
```
This regenerates `docs/` with:
- `docs/index.html` — interactive dashboard (live confidence slider, species filter, search, hourly heatmap, local timestamps)
- `docs/clips/*.wav` — compact 24 kHz high-pass filtered audio previews
- `docs/specs/*.png` — zoomed spectrogram images

To preview locally before publishing, just double-click `docs/index.html` (or run `python -m http.server -d docs` and visit `http://localhost:8000`).

---

## 5. Publish (or update) on GitHub Pages

### First-time publishing
1. Create a new **empty public repository** on GitHub (no README needed).
2. From the project folder:
   ```powershell
   git add .gitignore build_site.py run_inference.py requirements.txt README.md audiomoth.ipynb rejected_detections.csv docs/
   git commit -m "Publish AudioMoth Dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git push -u origin main
   ```
3. On GitHub, go to **Settings → Pages → Build and deployment**:
   - **Source:** `Deploy from a branch`
   - **Branch:** `main` / `/docs` → **Save**
4. After about a minute, your site is live at `https://<your-username>.github.io/<repo-name>/`.

*(Raw recordings in `recordings/` and temporary files in `extracted_clips/` are ignored by `.gitignore` and never uploaded.)*

### Updating after new recordings
```powershell
# Optional: clear saved notebook outputs before committing so audiomoth.ipynb stays small
jupyter nbconvert --clear-output --inplace audiomoth.ipynb

git add docs/ rejected_detections.csv detections_cache.csv processed_files.csv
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
| `run_inference.py` | Fast parallel BirdNET inference script | Yes |
| `audiomoth.ipynb` | Analysis dashboard & Reject/Undo review notebook | Yes *(clear outputs first)* |
| `build_site.py` | Generates the static website in `docs/` | Yes |
| `detections_cache.csv` | Cached raw BirdNET detections | Optional |
| `processed_files.csv` | Tracks analyzed files (including 0-detection files) | Optional |
| `rejected_detections.csv` | Manually masked false positives | Yes |
| `ebird_checklist_*.json` | Cached regional eBird scientific-name checklist | Optional |
| `docs/` | Generated GitHub Pages website | Yes |
| `requirements.txt` | Python package list for setup | Yes |

---

## 7. Quick troubleshooting

- **`conda` is not recognized:** Open **Anaconda Prompt** from the Start Menu instead of regular Command Prompt/PowerShell.
- **Wrong Python / missing package errors:** Run `conda activate audiomoth` before running scripts, and make sure the notebook kernel is set to **Python (audiomoth)**.
- **Times look shifted by several hours:** AudioMoth headers can be tagged `(UTC)` or `(UTC-7)` depending on your config app settings. Both `build_site.py` and `audiomoth.ipynb` read each file's header timezone tag automatically before converting to `TIME_ZONE`.
- **`EBIRD_API_KEY` not found:** Make sure you set it with `setx EBIRD_API_KEY "..."` and **restarted** Anaconda Prompt / VS Code.
- **Huge `audiomoth.ipynb` file size:** Embedded audio players and spectrograms grow quickly inside the notebook. Clear them before committing: `jupyter nbconvert --clear-output --inplace audiomoth.ipynb`.
- **Empty or 0-second `.WAV` files:** Handled automatically — files shorter than 3 seconds (or unreadable) are skipped cleanly.
