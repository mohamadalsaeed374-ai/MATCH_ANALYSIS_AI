# MATCH ANALYSIS AI
Advanced Football Intelligence & Tactical Analysis

**Developed & Owned by Mohammed Alsaeed**
Copyright © 2026 Mohammed Alsaeed. All Rights Reserved.

## Stage 4.2-A — detector safety + result provenance
A weights file that is not a football **detection** model (for example a pitch-keypoint / pose model) is now refused with a clear message before any analysis; every stored analysis records the weights file and input size; the optional `imgsz` analysis option exists (default unchanged). Details and tests: `DEVLOG.md` (Stage 4.2-A).

## Stage 3.9 — pre-run quality upgrade
A pre-run **System Readiness** check now tells you, before any analysis, whether this computer can run a REAL analysis and exactly what to fix: `python app.py --check`, `check_system.bat`, or the **System Readiness** page in the dashboard. A missing GPU never blocks anything; a missing YOLO model / PyTorch / Ultralytics blocks only real analysis (the interface and stored analyses keep working). Errors are logged to `data/logs/app.log`. Install / run on Windows + VS Code: [`docs/INSTALL_AND_RUN.md`](docs/INSTALL_AND_RUN.md); common problems: [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md); what changed and what was tested: [`docs/STAGE3_9_REPORT.md`](docs/STAGE3_9_REPORT.md).

**Requirements are split:** `requirements.txt` (core: dashboard + stored analyses) · `requirements-ai.txt` (real detection: install PyTorch first, then this) · `requirements-dev.txt` (tests only).

## Current status: Phases 1-5 complete; Phase 6 Stage 3 (interactive sections 3.2-3.7) built and verified on SYNTHETIC data only. Stage 4 (full testing with real footage) and Phase 7 (final packaging) remain.

What exists and is tested: video decoding, detection filtering, the tracking engine (players, goalkeepers, referees, ball), camera-cut detection, jersey-colour team classification, pitch calibration with a tactical-map data layer, heatmaps / possession / passing / match statistics, the Flask API, the dashboard (Overview, Video Analysis with upload / jobs / manual pitch calibration / synchronised video overlay, interactive tactical pitch, heatmaps, possession, passing, player statistics, reports / exports, settings, About) and a standalone HTML report.
See `DEVLOG.md` for exactly what is tested, untested, and not started.

| Phase | Content | Status |
|---|---|---|
| 1 | Foundation, video decoding/metadata | Done, tested |
| 2 | Detection cleanup, multi-object tracking, ball tracking, camera motion | Done, tested on synthetic data only |
| 3 | Team assignment (with UNKNOWN), scene-cut detection | Done, tested on synthetic data only |
| 4 | Pitch geometry, homography calibration, quality scoring, tactical map data + quick-look renderer | Done, tested on synthetic cameras only |
| 5 | Heatmaps, possession, passing, spatial analysis, match statistics | Done, tested on synthetic play only |
| 6 | Web UI (Flask dashboard, all 12 sections) | Stage 3.2-3.7 built, tested on synthetic data only; real YOLO / real footage / Windows 11 untested |
| 7 | Final packaging | Not started |

Tracking accuracy on real match footage has **not** been measured.

## Validation status - read this first
Everything so far was tested with **synthetic data only** (generated boxes, rendered colour patches, synthetic textures).
**No real-world accuracy is claimed** for player tracking, ID persistence, team classification, ball tracking or scene-cut detection.
Nothing has been run on real broadcast footage, with a real YOLO model, or on a GPU.
Real accuracy must be measured on labelled real footage before any result is trusted. See `DEVLOG.md` for per-feature status.

## Requirements
- Windows 11, Python 3.12 (64-bit), Visual Studio Code
- Optional: NVIDIA GPU (RTX 4050 6 GB) with a current NVIDIA driver. CPU works as a fallback (slower).

## Installation (Windows 11, PowerShell, inside the project folder)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
If PowerShell blocks activation, run once for your user only (no security features need to be disabled):
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use `.\.venv\Scripts\activate.bat` from cmd.

**1. Core packages (enough to run all current tests):**
```powershell
pip install numpy scipy opencv-python flask
```

**2. Detection and the proven trackers (needed for real video analysis):**

With NVIDIA GPU (install PyTorch first, then Ultralytics):
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install ultralytics
```
CPU only:
```powershell
pip install torch torchvision
pip install ultralytics
```
Check the GPU is visible: `python -c "import torch; print(torch.cuda.is_available())"` (should print `True`).
If it prints `False`, the app will fall back to CPU. Check your NVIDIA driver and that you installed the `cu124` build.

**Install the libraries (Stage 3.9 split):**
```powershell
pip install -r requirements.txt        # CORE: numpy, scipy, opencv-python, flask  -> the dashboard opens, stored analyses work
# REAL analysis (optional, large downloads): install PyTorch FIRST (CPU: pip install torch torchvision; NVIDIA: the cu124 command above), then
pip install -r requirements-ai.txt     # adds Ultralytics
```
Then run `python app.py --check` (or open **System Readiness** in the dashboard): it lists what is missing and how to fix it. Full step-by-step guide: `docs/INSTALL_AND_RUN.md`.

## Model setup  (adding a YOLO model)
Real analysis needs a **football-specific YOLO model** (classes such as `player`, `goalkeeper`, `referee`, `ball`) saved as:

```
models/football_yolo.pt
```
This model is **not included** and is not downloaded automatically. Obtain a football detection model in Ultralytics YOLO format
(for example, train or download one from a football-players dataset such as those published on Roboflow Universe) and place it at the path above.
A generic COCO model only knows `person` and `sports ball`: it cannot separate goalkeepers or referees, and detects the ball poorly in broadcast footage.
The application will report a clear "model missing" error rather than produce fake results. After copying the file run `python app.py --check --deep`: it loads the model and lists its classes (a model without a `ball` class is rejected).

Note: Ultralytics is licensed under AGPL-3.0 (or a commercial license). Check that this suits how you plan to distribute the project.

## Running the dashboard (Stage 3.9 build)
```powershell
.\.venv\Scripts\Activate.ps1          # the environment created in "Installation"
python app.py                           # opens http://127.0.0.1:5000/ (this computer only; nothing leaves it)
```
`python app.py --no-browser` does not open a browser; `--port 5050` changes the port. **What is built:** every sidebar section has a real view: Overview, Video Analysis (upload with progress, video list, start analysis, job pause / resume / cancel, manual pitch calibration, video playback with a synchronised tracking overlay), Tactical (interactive pitch, frame scrubber, trajectories), Heatmaps, Possession, Passing, Player Statistics, Reports (JSON / CSV / HTML report / annotated video), Settings and About. **All of it was verified on SYNTHETIC data only**: nothing has been run with a real YOLO model, real match footage, a GPU, or on Windows 11. Known limits: no live animation on the tactical pitch (frame scrubbing only), the pass network is shown as counts (not drawn on the pitch), Firefox / Edge / Chrome not browser-tested (automated browser checks run in Chromium).

**Video playback stability (Stage 4.2A).** The `<video>` element, its stage and its controls are created once per semantic media identity (`matchId` + video stream identity) and are never replaced by store emissions, job-polling ticks or analysis-result refreshes. Playback position, `play`/`pause` state and `<img>` preview elements survive data updates; out-of-order overlay fetches and seek requests are discarded by sequence tokens; overlapping status polls are prevented; play/pause interruptions (`AbortError`) are not reported as media failures. Manual calibration has its own persistent `<img>` and overlay `<canvas>`: placing or removing landmark clicks redraws only the canvas overlay and never reloads the calibration image.
**Real detection requires PyTorch, Ultralytics and a model file** (see "Model setup"): without them the dashboard says so and the Analyse button stays disabled.
Every figure is labelled MEASURED / ESTIMATED / LOW CONFIDENCE / UNAVAILABLE; unavailable values appear as an em dash (—), never as zero. See `docs/FRONTEND.md`, `docs/API.md`, `docs/INTEGRATION.md`.

## Running the tests (VS Code terminal or PowerShell)
```powershell
python -m unittest discover -s tests -t . -v
python -m tests.bench_synthetic
node --test tests/js/*.test.mjs          # JavaScript unit tests (needs Node.js 20+; skipped by the Python suite if Node is missing)
```
The real-browser tests need `pip install playwright` and `playwright install chromium` (development only); without them they are skipped with a stated reason.
`bench_synthetic` is a synthetic stress test, **not** a measure of real-match accuracy. One test uses a reference clip if present and is otherwise skipped.
Expected result: **0 failures, 0 errors**; optional tests skip with a stated reason when their input is absent (developer reference clip missing, `PITCH_VALIDATION_DIR` not set for two CSV-mapping tests, `ultralytics` not installed for one BoT-SORT test, or Playwright/Node unavailable for browser/JS bridge tests). In this build's verification environment all Chromium browser tests ran and none were skipped. In VS Code: open the folder, press `Ctrl+Shift+P` -> "Python: Select Interpreter" -> choose `.venv`.

## Project layout
```
MATCH_ANALYSIS_AI/
  config.py            paths, allowed formats, ownership notice
  requirements.txt     core libraries      (requirements-ai.txt: real detection · requirements-dev.txt: tests)
  check_system.bat / start_app.bat   Windows shortcuts for the readiness check / the dashboard
  DEVLOG.md            development log (tested / untested / not started)
  src/
    prerun_check.py      Stage 3.9 pre-run system check (PASS / WARNING / FAIL) used by the CLI and GET /api/prerun
    logging_setup.py     rotating log file data/logs/app.log
    video_processor.py   probe, validation, memory-safe frame streaming, pause/cancel
    detections.py        Detection model, NMS, duplicate / implausible filtering
    detector.py          YOLO wrapper (UNTESTED: needs model + Ultralytics)
    kalman.py            Kalman filter
    appearance.py        HSV torso descriptor for re-identification
    camera_motion.py     optical-flow camera motion compensation
    player_tracker.py    built-in ByteTrack-style tracker + Ultralytics adapter (adapter UNTESTED)
    ball_tracker.py      separate ball tracker (detected / predicted / lost)
    tracking_pipeline.py per-frame orchestration, role-separated trackers
    scene_cut.py         hard-cut detector (trackers reset on cuts)
    team_assigner.py     jersey-colour team classification (LAB, multi-frame, UNKNOWN when unsure)
    pitch_model.py       pitch geometry + 31 named landmarks (default 105x68 m = ASSUMED)
    homography.py        landmark -> homography calibration, validation, confidence, frame-to-frame propagation
    tactical_analyzer.py pitch positions with per-point status, distance/speed (calibrated only), JSON export, renderer
    metric_types.py      measured / estimated / low_confidence / unavailable vocabulary + JSON-safe conversion
    heatmap_generator.py individual / team / interval heatmaps, comparison, zones, PNG rendering
    possession_analyzer.py  evidence-based possession sequences (never "nearest player")
    pass_analyzer.py     evidence-based passes, networks, direction/progression
    spatial_analyzer.py  team shape / separation of VISIBLE players
    match_statistics.py  one JSON-safe statistics dictionary for the dashboard / reports
  tests/               unit tests, synthetic simulators (tracking, pinhole camera), benchmark, project-structure check
  tools/package.py     builds a validated release ZIP:  python -m tools.package
  app.py               local launcher (127.0.0.1 only)
  templates/ static/   dashboard shell, CSS design system, JavaScript modules (no external resources)
  tests/js/            Node unit tests;  tests/test_browser_foundation.py = real-browser tests
  tools/generate_api_docs.py  regenerates + verifies docs/API.md and docs/INTEGRATION.md against the live app
  docs/                API reference and front-end integration contract (verified on synthetic data)
  templates/ static/ data/ models/   reserved for later phases
```

## Tracking design in brief
- One tracker per role (player / goalkeeper / referee), plus an independent ball tracker.
- ByteTrack-style two-stage association with a Kalman filter; IDs are issued only after 3 consecutive detections.
- Appearance is a secondary cue: spatial evidence dominates for recently seen players; appearance helps recover long-lost tracks.
- Every track carries `id_confidence`, `ambiguous` and `recovered` flags; the ball is labelled `detected`, `predicted` or `lost`.
- `auto` backend uses Ultralytics BoT-SORT when installed, otherwise the built-in tracker. The backend used is always reported.

## Team classification in brief
Per player track, the median CIELAB colour of non-grass torso pixels is sampled over many frames (overlapped/ambiguous detections are skipped).
A robust 2-cluster fit over tracks decides the teams. If the kits are not clearly different, or a track's colour history is inconsistent
(for example after an ID switch), the result is `UNKNOWN` rather than a guess. Team names can be changed with `TeamAssigner.set_team_name`.
Burgundy/white are used only as a hint for which cluster is called Team 1/Team 2. Any two kit colours can be separated.
Goalkeepers and referees are never fed to the team classifier. Camera cuts reset the trackers, and player identity across a cut is not claimed.

## Pitch calibration & tactical map (Phase 4)
**How calibration gets its input.** The dashboard's **manual landmark tool is built and works on its own**: it does not need a pitch-keypoint model,
and it does not need the player detector to be loaded. Click landmarks in the *Video Analysis → Manual pitch calibration* panel on one or more frames,
press **Check fit** (the exact same `calibrate()` verification the pipeline runs), then **Save calibration to this video**. The profile is stored per video at
`data/manual_calibrations/<video_id>.json` in **original video pixel coordinates** (not preview-JPEG pixels), survives page reloads and server restarts,
and is loaded automatically by *Start analysis* whenever `options.anchors` is omitted (pass `options.anchors: []` explicitly to ignore the saved profile for one run).
`calibrate()` takes named landmark correspondences and *verifies* them instead of trusting them:

- Saved profiles are re-validated **all-or-nothing** by the server on every `PUT /api/videos/<id>/calibration`: every anchor frame must exist in the video, landmarks must be 4..40 known names with finite in-image coordinates, and every anchor must fit to `usable` calibration. Any bad anchor rejects the whole write with HTTP 400 and leaves the previous saved profile untouched.
- Saved anchors must fall on analysed (stride-grid) source frames. At analysis time an anchor whose frame is not on the processed stride grid (or was not reached) is **explicitly skipped and recorded in calibration diagnostics** — clicks from frame 31 are never applied to frame 32. The UI snaps the manual frame index to the current stride.
- Analysis option `stride` in the saved profile is merged only when `/api/analyze` uses that profile; explicit request `options` always win.

```python
from src.homography import calibrate, PitchCalibrator, Landmark
result = calibrate([Landmark("CENTER", 640, 380), Landmark("L_PA_IN_TOP", 210, 300), ...], image_shape=(720, 1280))
result.status, result.confidence, result.reasons, result.warnings, result.allows_metric
```
Landmark names (31): corners, halfway-line ends, centre spot/circle points, penalty-area and goal-area corners, penalty spots and penalty-arc points
(`PitchModel().landmarks()`).

| Status | Meaning | What the app may do |
|---|---|---|
| `calibrated` | >= 5 consistent landmarks, cross-validated error <= 1 m, good coverage, geometry plausible, not stale | positions, distance, speed |
| `approximate` | homography exists but unverified / weakly supported / drifting (e.g. only 4 landmarks, high error, propagated far) | positions drawn **flagged approximate**; **no** distance or speed |
| `uncalibrated` | missing, collinear, contradictory, mirrored or expired | **no coordinates at all** |

- `confidence` (0..1) is a **heuristic score, not a probability**; its weights are not validated on real footage.
- Rejected on purpose: unknown/duplicate/non-finite/outside-image landmarks, collinear layouts, mirrored labelling, points behind the camera plane.
- Geometry cannot tell which *end* of the pitch is which (a consistent 180-degree relabelling is a valid camera pose): labels must come from a trustworthy source.
- Calibration is carried across frames with camera motion and **decays** with accumulated motion and age; a camera cut expires it (re-anchor required).
- Pitch size is assumed 105 x 68 m unless given (`PitchModel(length, width, False)`); every metric value scales with it and carries that warning.
- Each position has a status (`calibrated` / `approximate` / `unavailable`). The ball is at best `approximate` (ground-plane projection is wrong when it is airborne).
- Distance and speed come from **calibrated points only**, are labelled lower bounds when coverage is incomplete, and exclude implausible jumps (e.g. ID switches).
  Smoothing slightly underestimates twisty runs. Speed needs a known frame rate.
- `TacticalFrame.to_dict()` / `TacticalAnalyzer.snapshot()` are JSON-safe and are the data contract for the Phase 6 Flask dashboard.
  `render_tactical_frame()` is only a quick-look OpenCV renderer (filled = calibrated, hollow with `*` = approximate).

## Match statistics (Phase 5)
`build_match_statistics(analyzer, team_assigner, attack_direction=None)` returns one JSON-safe dictionary. **Every statistic is a record with a `kind`:**

| kind | meaning | examples |
|---|---|---|
| `measured` | computed directly from calibrated tracked positions | positions, distance, speed, speed bands, heatmaps, ball detection rate |
| `estimated` | inferred from temporal evidence | possession share, passes, passing networks, team shape |
| `low_confidence` | an estimate with weak evidence (kept visible but flagged) | few possession sequences, ball unseen in flight, low calibrated coverage |
| `unavailable` | cannot be computed: `value` is always `None` and a `reason` is given | everything without calibration / ball / frame rate; pass completion; formation; defensive pressure |

Rules the code enforces (and the tests check, including a property test over randomised matches):
- No calibration -> no positions, distances, speeds, heatmaps, possession or passes. Approximate calibration gives flagged positions only.
- Possession is never "the nearest player": it needs sustained control by one identified player, on calibrated frames, with a *detected* ball moving with the player, and no contest. Time between sequences stays unassigned.
- A pass needs control by two different identities of the same known team, a plausible ball flight, and no opposition/cut in between. Passes where the ball flew near another person are flagged `low_confidence`. Pass completion is never reported.
- Forward / backward / progressive passes need an `attack_direction` you supply (`{TEAM_1: +1, TEAM_2: -1}`); otherwise they are `unavailable`.
- Distance and speed use calibrated points only; movement slower than 0.7 m/s counts as standing (tracker jitter must not become distance). Walking-pace distance is still biased upward by jitter. Pass the *effective* sample rate `fps = video_fps / stride` **and** the source `frame_fps = video_fps` (`TacticalAnalyzer(..., fps=eff_fps, frame_fps=video_fps)`): trajectory timestamps are source frame indices, so all `dt` values, gap tolerances and speed windows are computed in real seconds — measured speeds and distances do not divide or multiply by stride. Segments are split before fitting at time gaps and at raw implausible jumps (allowing for position uncertainty), so jumps and gaps are never bridged into false speed or distance.
- Statistics are per **track identity**: one real player can appear under several ids after tracking fragmentation.
- Heatmaps and team shape describe where players were *seen* in the broadcast view, not the whole pitch or whole team. Heatmaps support `scope=team`, `scope=player` and `scope=all` (all outfield players). Heatmaps built on `approximate` calibration are returned with `quality: "approximate"`, `kind: "low_confidence"` and `include_approximate: true`, and the UI labels them **APPROXIMATE — not precise measurements**. The setting *Show approximate positions* also filters approximate tactical points and trails in the UI.
- Nothing in this phase has been validated on real footage: no real-world accuracy is claimed.

## About
MATCH ANALYSIS AI - Developed & Owned by Mohammed Alsaeed.
Copyright © 2026 Mohammed Alsaeed. All Rights Reserved.
