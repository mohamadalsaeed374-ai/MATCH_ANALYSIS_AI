# Install and run — Windows 11 + VS Code

> **ملخص سريع (عربي):** فكّ الضغط في مسار بسيط (مثل `C:\Projects\MATCH_ANALYSIS_AI`) ← افتح المجلد في VS Code ← في الـTerminal:
> `py -3.12 -m venv .venv` ثم `.venv\Scripts\Activate.ps1` ثم `pip install -r requirements.txt` ← شغّل `python app.py --check` (أو `check_system.bat`) لترى الجاهزية ← شغّل `python app.py` وافتح `http://127.0.0.1:5000` ← قسم **System Readiness** في الواجهة يشرح بالضبط ما ينقص وكيف تصلحه.
> لتحليل فيديو حقيقي تحتاج أيضاً PyTorch + Ultralytics + نموذج YOLO (الخطوة 6).

The application runs **only on this computer** (it binds to 127.0.0.1; nothing is uploaded anywhere).

## 1. What you need
| Item | Needed for | Notes |
|---|---|---|
| Windows 11, 64-bit | everything | not yet tested on Windows by the author (see "Tested environment") |
| Python **3.12**, 64-bit (3.10+ is accepted, 3.12 recommended) | everything | python.org installer, tick "Add python.exe to PATH" |
| VS Code + the *Python* extension | development / running | any terminal works too |
| NVIDIA GPU + current driver | faster real analysis | **optional**: the CPU is fully supported (slower) |
| A football-specific YOLO model | **real** analysis | see step 7; the interface opens without it |

Put the project in a **simple, writable folder** (e.g. `C:\Projects\MATCH_ANALYSIS_AI`): not in `Program Files`, not in a read-only or cloud-synced folder.

## 2. Open the project in VS Code
`File → Open Folder…` → the `MATCH_ANALYSIS_AI` folder. The project ships `.vscode/launch.json` (Run and Debug entries) and `.vscode/settings.json`.

## 3. Create the virtual environment and install the core libraries
In the VS Code terminal (`Ctrl+\``):
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1            # if PowerShell blocks scripts:  Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt       # numpy, scipy, opencv-python, flask  (enough to open the dashboard and view analyses)
```
Select the interpreter: `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv\Scripts\python.exe`.

## 4. Check readiness (before analysing anything)
Any one of:
* `python app.py --check`  or double-click **`check_system.bat`** (prints the full report; exit code 1 means a REAL analysis cannot start yet);
* `python -m tools.prerun_check --json` (machine-readable) / `--deep` (also loads the YOLO model);
* the dashboard → **System Readiness** (same checks, with colours, fix hints, a *Run check again* button and a *Deep model check* button);
* VS Code → Run and Debug → *MATCH ANALYSIS AI - pre-run system check*.

How to read it:
* **PASS** — fine. **WARNING** — works with limits (for example no GPU → the CPU is used). **FAIL** — this check blocks a feature; the text says which one and how to fix it.
* **READY** — every requirement of real analysis is met. **READY WITH LIMITS** — real analysis can run, with the warnings shown. **REAL ANALYSIS NOT READY** — the interface still opens and stored analyses can be viewed, but starting a real analysis is refused until the FAILs are fixed.
* A missing GPU never blocks anything. A missing model / PyTorch / Ultralytics blocks only *real* analysis.

## 5. Start the dashboard
`python app.py` (or `start_app.bat`, or Run and Debug → *MATCH ANALYSIS AI - run dashboard*), then open <http://127.0.0.1:5000>. Another port: `python app.py --port 5001`. Errors are written to `data/logs/app.log`.

## 6. Enable REAL analysis (PyTorch + Ultralytics)
Install **PyTorch first**, choosing the build for your hardware (the project deliberately does not pin it):
```powershell
# CPU only
pip install torch torchvision
# NVIDIA GPU (CUDA build; check https://pytorch.org/get-started/locally/ for the current index URL for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
Then: `pip install -r requirements-ai.txt` (adds Ultralytics).

## 7. Adding a YOLO model
1. Copy your model to **`models/football_yolo.pt`** (that exact name; the folder already exists).
2. Preferred: a football-specific model whose class names include `player`, `goalkeeper`, `referee`, `ball`.
3. A generic COCO model (`person`, `sports ball`) also loads, but it cannot separate goalkeepers and referees: everybody is reported as `player` (the deep check says so).
4. Verify: `python app.py --check --deep` → **Load model & read classes** must be PASS (or WARNING for a generic model). A FAIL there means the file is corrupt, from an incompatible Ultralytics version, or has no ball / player class.

## 8. Video requirements
* Accepted: `.mp4 .mov .avi .mkv .webm .m4v`, up to 8 GB; short broadcast clips (seconds to minutes) are the intended input.
* OpenCV must be able to decode the file. The *Video Processing Status* checks encode/decode with a tiny test file; a particular file can still be unreadable (rare codecs) — the upload then fails with a clear message.
* If the dashboard marks a video "limited playback", analysis still works; the browser just cannot play that codec, so the overlay is shown on still frames.
* On CPU, real analysis is slow: raise the *default stride* in Settings (analyse every Nth frame).

## 9. Run the tests (optional)
```powershell
pip install -r requirements-dev.txt
python -m playwright install chromium         # only for the browser tests (skipped with a reason if unavailable)
python -m unittest discover -s tests -t . -p "test_*.py"
cd tests\js ; node --test                      # needs Node.js; skipped by the Python suite if Node is missing
```

## Updating an existing Stage 4.2A installation with this ZIP
The release ZIP deliberately contains **no weights and no user data**: `models/` and `data/` appear only as empty directory entries (their contents are excluded by `tools/package.py`), and `.venv` is not included either.
1. Close the running app (`Ctrl+C`).
2. Extract the ZIP with **merge/overwrite into your existing `MATCH_ANALYSIS_AI` folder** (so the project's files land inside the existing project root). Nothing overwrites `models\football_yolo.pt` (or other weights), `data\input_videos`, `data\matches`, `data\settings.json`, `data\logs` or saved manual calibrations in `data\manual_calibrations\`. No model path or `data` path changed.
3. **Do not** reinstall PyTorch/CUDA or recreate `.venv` for this update — the fix uses only the existing core stack. Activate your existing `.venv` and run `python app.py` (optionally `python app.py --check --deep` first to confirm CUDA and model classes are unchanged).
4. In the browser press **`Ctrl+F5`** once on `http://127.0.0.1:5000` so cached older ES modules are replaced by the new ones (this is a one-time cache refresh after updating files, not something the app does during playback).

## Manual calibration and Stage 4.2A local verification (on your RTX 4050 machine)
1. **Continuous playback check:** open *Video Analysis*, select a video and play it. While it plays, start or poll an analysis or let matches/jobs refresh in the sidebar — the video must **not** restart, flash or lose `currentTime`. Pause, seek and step frame forward/backward must work normally. Opening or clicking inside *Manual pitch calibration* must not reload the video or the calibration JPEG.
2. **Manual calibration check (independent of pitch-keypoint weights):**
   - Open *Manual pitch calibration* on a video. Wait for `data-loading` to finish (panel unlocked).
   - Choose source frames on the stride grid (the frame input snaps to multiples of the stride, e.g. 0, 2, 4 at stride 2). Click 5–10 well-spread named landmarks per frame. Clicks are stored in **original video pixels**, even if the preview image is downscaled.
   - Press **Check fit** until status is usable (`calibrated`). Only then **Save calibration to this video** becomes enabled. Press it; a saved summary appears.
   - Reload the page (or restart the server): the saved anchors and frame markers come back from `GET /api/videos/<id>/calibration`.
   - Run a bad calibration test (e.g. collinear points or 180°-swapped labels) and press Check fit / Save: it is rejected with reasons and the previously saved good profile on disk is **not** modified.
3. **Analysis uses saved calibration and keeps metric honesty:**
   - Press **Start analysis** without custom options: the runner logs how many saved manual anchors were applied and explicitly skips (with reasons) any anchor off the stride grid. A usable manual anchor produces `calibrated` metrics only while its calibration remains verified; if calibration degrades to `approximate`, distances and speeds become `unavailable` (`—`), approximate positions are labelled, and approximate heatmaps carry `kind: low_confidence`.
4. **GPU / RTX 4050 and long-video checks:**
   - Check `System Readiness → Deep model check` for `cuda:0` and inspect the saved analysis `meta.provenance` (weights name, `imgsz`, device) in the exported report JSON.
   - On a longer video, watch Windows Task Manager / `nvidia-smi -l 5` for GPU memory growth over time, and verify analysis output is committed atomically: if a run is cancelled or fails, previous completed match folders in `data\matches\` are untouched.
5. **Run the automated suites in your existing `.venv` (no downloads):**
   ```powershell
   python -m unittest discover -s tests -t . -p "test_*.py"
   node --test tests/js/*.test.mjs
   ```
   Tests labelled `SYNTHETIC` or using `Sim` / a test-only synthetic detector are **synthetic tests**; browser playback tests use short locally generated H.264 MP4 clips. None of them is a substitute for real YOLO weights + real match footage + CUDA verification on your GPU.

## Tested environment (what was actually run — nothing else is claimed)
| | |
|---|---|
| OS | Linux (sandbox), headless Chromium via Playwright 1.63.0 |
| Python | 3.12.3 |
| numpy / scipy / opencv-python / flask | 2.5.4 / 1.18.1 / 5.0.0.93 / 3.1.3 |
| Node.js | 22.23.5 |
| **Not tested** | Windows 11, VS Code launch files, `.bat` files, PyTorch, Ultralytics, any real YOLO model, any GPU, real match footage, Edge / Chrome / Firefox |

The minimum versions in `requirements.txt` are the ones the project declared from the start; only the versions in the table above were exercised.
