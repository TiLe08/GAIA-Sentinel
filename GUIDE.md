# Gaia Sentinel — Observatory Workstation Guide

**Gaia Sentinel** is a local, Windows-portable multi-modal astronomical scanner that streams real data from the **ESA Gaia Archive (DR3 & DR4)**, cross-matches candidates against the **NASA Exoplanet Archive**, runs classical astrophysics DSP + a trainable neural classifier + Gemini AI triage, simulates discovered star systems in 3D, and exports shareable reports.

---

## 1. Windows Installation & Startup

### Requirements
- **Node.js 22.13 or newer** (compatible with Node 22, 24, and 26+ on Windows).
- Zero C++ compilers or Visual Studio Build Tools are required—Gaia Sentinel uses Node's built-in `node:sqlite` database engine.

### First Launch
1. Double-click **`start-windows.bat`** (or run `npm install && npm run dev` in PowerShell / Command Prompt).
2. Your browser will open at `http://localhost:3000`.
3. Your local SQLite checkpoint database is automatically created at `.\data\gaia-sentinel.db`.

---

## 2. Updating Your Local Install from GitHub (`update-windows.bat`)

You never need to re-download the whole project manually or risk wiping your scanned database.

- Double-click **`update-windows.bat`** (or run `./update.sh` on macOS/Linux).
- **If you cloned via Git**: It runs `git pull --ff-only` and `npm install`.
- **If you downloaded a GitHub ZIP** (no `.git` folder): On first run, paste your GitHub repo (`owner/repo` or full URL). It saves it to `.gaia-repo`, downloads the latest `main` snapshot, updates all application files, runs `npm install`, and **strictly preserves `.\data\` (your SQLite database) and `.\.env`**.

---

## 3. Running Multi-Target Sweeps & Checkpointing

In the **Scanner** tab:
1. Select **`All-in-One Multi-Target Sweep`** (default) to scan stars for **everything simultaneously**:
   - **Transiting Exoplanets** (detrended Box Least Squares + U/V-shape & odd/even vetting)
   - **RV / Astrometric Planets** (Gaia Non-Single-Star orbits & radial-velocity scatter)
   - **Hierarchical Multiple-Star Systems (3–8+ Stars!)** — queries ESA Gaia TAP around every target up to 50,000 AU for gravitationally bound co-moving, co-distant companion stars, plus unresolved inner NSS/RUWE/eclipsing subsystems. An **8+ star Octuple system** triggers a **Champagne Alert**!
   - **Compact-Object Binaries (Black Holes / Neutron Stars)** — solves the Thiele-Innes / RV binary mass function for massive dark companions ($M_2 \ge 1.35\,M_\odot$) with no optical excess.
   - **Dust / Exocometary Dippers** — detects deep aperiodic asymmetric photometric dimming.
   - **XP / RVS Spectral Anomalies** — flags $>3.6\sigma$ emission/absorption line spikes and near-IR continuum excesses.
2. **Pause & Resume Anytime**: After every batch finishes, Gaia Sentinel saves the exact `source_id` cursor to SQLite. You can close the laptop, reboot Windows, and click **Resume Checkpoint** later to pick up from the exact star where you left off.

---

## 4. Sorting & Filtering Discoveries

Open **Discoveries** to explore curated targets:
- Filter by **`Possible Planets (All)`**, **`Multiple Systems (3+★)`**, **`Compact Binaries`**, **`Dust Dippers`**, **`Spectral Anomalies`**, or toggle **`Multi-Hit Only`** (stars triggering 2+ categories simultaneously, such as a planet orbiting inside a triple star system).
- Sort by **Combined Score**, **Highest Multiplicity (N-tuple)**, **Possible Planets First**, **BLS SNR**, **Orbital Period**, or **Most Recent**.

---

## 5. 3D System Preview & Export Studio (PDF, Twitter JPEG, Animated GIF)

Click **Inspect** on any discovery to open the **Inspector**:
- **Interactive 3D System Preview**: Orbit, zoom, switch camera presets (`Overview`, `Transit Edge`, `Top-Down`), toggle orbital tracks & the emerald Habitable Zone band, and inspect procedural host stars (colored by Gaia $T_{\text{eff}}$), exoplanets, black-hole accretion disks/jets, dust clumps, and nested multi-star orbits.
- **Export PDF Report**: Generates a multi-section scientific dossier with embedded 3D system render, phase-folded light curve, physical parameters, binary vetting, companion breakdown, and Gemini AI review.
- **Export Twitter JPEG**: Renders a `1200×675` share-ready social card combining the 3D render, light curve, and headline metrics.
- **Export Animated GIF**: Captures a 32-frame seamless orbital loop directly from the 3D simulation.

---

## 6. Calibration: Ground-Truth Benchmark & Neural Classifier

Open **Calibration** to:
1. Run the **Ground-Truth Benchmark** against real confirmed targets (WASP-19 b, TrES-1 b, HD 189733 b, HD 81040 b, Gaia BH1 + live eclipsing binary decoys) to prove the pipeline recovers real worlds and rejects ordinary binaries.
2. **Seed & Train the 24-Feature Neural MLP**: Fetches real Gaia DR3 telemetry for confirmed exoplanets, Gaia BH1, eclipsing binaries, and quiet control stars (plus any stars you label manually in the Inspector) and trains a neural probability scorer that blends with the DSP score.

---

## 7. Leaving It Running Overnight (Disk Usage)

Everything Gaia Sentinel saves goes into one file: `.\data\gaia-sentinel.db`. Each scanned star brings a light curve and spectra (a few hundred KB), so without cleanup a long scan would keep growing that file. Gaia Sentinel now cleans up after itself automatically, every 10 minutes and before every batch:

- **Quiet stars** ("nothing found") are deleted 30 minutes after they were scanned, together with their downloaded data. The scan cursor and counters are kept, so nothing is re-scanned.
- **Detections are kept**, including the raw Gaia light curve and spectra they came from, so you can re-run the analysis later (Inspector → Re-analyze).
- Anything **you touched** (triage status, notes, Gemini review) and **known-planet matches** are never deleted automatically.
- **Size limit**: if the database goes over **5 GB**, the weakest untouched detections are dropped first (ordinary eclipsing binaries, then lowest score) until it's back under the limit.
- **Drive guard**: if your drive gets below **2 GB** free (or only protected results are left above the limit), scanning **pauses** with a message instead of filling the disk. Free space or raise the limit, then press Resume.
- The bottom of the **Scanner** tab shows the current database size and has a **Clean up now** button.

To change the limits, add these lines to your `.env` file (next to `start-windows.bat`) and restart:

```
GAIA_MAX_DB_MB=5120
GAIA_MIN_FREE_DISK_MB=2048
GAIA_KEEP_QUIET_MINUTES=30
```

The first start after this update compacts the database file once (it can take a minute if the file is already big).
