# MATCH ANALYSIS AI — Stage 3.9 PRE-RUN QUALITY UPGRADE: report

Base: `MATCH_ANALYSIS_AI_phase1-6_STAGE3_8_REVIEWED.zip` **plus** the Stage 3.8b corrections made afterwards in the same working copy and never packaged before (see DEVLOG "Stage 3.8b"). A full copy of the tree before any Stage 3.9 edit was kept (`MATCH_ANALYSIS_AI_STAGE3_8_BEFORE_3_9`, outside the ZIP).

## 1. Files that changed

**Added (Stage 3.9)**
| File | Purpose |
|---|---|
| `src/prerun_check.py` | the pre-run check engine (8 groups, PASS / WARNING / FAIL, features blocked, deep model check, text report) |
| `src/logging_setup.py` | rotating `data/logs/app.log`, idempotent, never fatal; `recent_problems()` |
| `tools/prerun_check.py` | CLI: `python -m tools.prerun_check [--json] [--deep]` (exit code 1 = NOT_READY) |
| `static/js/views/readiness.js` | the **System Readiness** screen |
| `tests/test_prerun.py` | 46 tests |
| `requirements-ai.txt`, `requirements-dev.txt` | optional AI layer / test-only requirements |
| `check_system.bat`, `start_app.bat` | Windows shortcuts |
| `.vscode/launch.json`, `.vscode/settings.json` | Run and Debug entries (dashboard, check, deep check), unittest discovery |
| `docs/INSTALL_AND_RUN.md`, `docs/TROUBLESHOOTING.md`, `docs/STAGE3_9_REPORT.md` | documentation |

**Modified**
| File | Change |
|---|---|
| `app.py` | `--check`, `--deep`, startup readiness summary (cannot crash the launcher), log file |
| `src/web/app.py` | `GET /api/prerun`; log setup; refused analyses / 5xx logged; the 500 message names the log file; `model_missing` message points to System Readiness |
| `requirements.txt` | now core only (numpy, scipy, opencv-python, flask); Ultralytics moved to `requirements-ai.txt` |
| `static/js/core/routes.js`, `core/api.js`, `templates/index.html`, `static/css/views.css` | 13th section, API helper, sidebar entry, readiness styles (dark tactical theme, responsive) |
| `tests/api_contract.py`, `tools/generate_api_docs.py`, `docs/API.md`, `docs/INTEGRATION.md`, `tests/test_api_docs.py` | route 41 documented and exercised (276 contract fields checked against real responses) |
| `tests/test_browser_foundation.py`, `tests/test_frontend_foundation.py`, `tests/js/kinds_routes_colors.test.mjs` | 13 sections; readiness browser test |
| `README.md`, `DEVLOG.md`, `docs/FRONTEND.md` | updated |

**Carried over from Stage 3.8b** (first delivered in this ZIP): `static/js/views/tracking.js`, `ball.js` (new), `passing.js`, `heatmaps.js`, `overview.js`, `tests/test_browser_foundation.py` (deterministic fixtures, `test_no_section_is_a_placeholder`, view-content test), `tests/js/frames_cache.test.mjs`.

**Removed:** nothing from Stage 3.8 except the obsolete `docs/screenshots/stage2-section-not-yet-built.png` (the placeholder page it showed no longer exists). No API route, file name or feature was renamed or deleted.

## 2. Test results (all actually executed, Linux sandbox, Python 3.12.3)
| Suite | Result |
|---|---|
| Python `unittest discover` (all 428 tests, includes browser tests in headless Chromium) | **428 run, OK, 1 skipped** (`test_reference_video_if_present`: the reference clip is not in the ZIP) |
| `tests/test_prerun.py` alone | 46 run, OK |
| JavaScript `node --test` | 47 / 47 pass |
| `python app.py --check` / `python -m tools.prerun_check` on the sandbox | run; state **NOT_READY** (exit code 1) because PyTorch, Ultralytics and the model are absent — the correct answer for this machine |
| Stage 3.9 browser screenshots | `stage3_9_screenshots/` (real app, no injected detector, empty data folder) |

The line `ERROR: broken thing` that appears in the test output is the intended log line of the logging test, not a failure.

Requirement-by-requirement (task section 6): existing tests re-run ✔ · PRE-RUN tests ✔ · missing YOLO model ✔ (app keeps serving, `/api/analyze` → 409, `/api/prerun` NOT_READY) · missing GPU ✔ (WARNING, never a blocker) · missing libraries ✔ (each required / AI library removed in turn) · storage permissions ✔ (simulated with a file in place of the folder, see below) · Flask interface ✔ (test client + live server in Chromium) · old features unaffected ✔ (full suite).

## 3. Tests that could not be run, and why
* **Real PyTorch / CUDA probe and real deep model check**: PyTorch and Ultralytics are not installed in the sandbox, no GPU, no YOLO model. The code paths were exercised with simulated probes and a fake `ultralytics` module only.
* **Windows 11 / VS Code / `.bat` / `.vscode` files / RTX 4050**: no Windows machine available; those files were written but never executed.
* **Edge / Chrome / Firefox**: only headless Chromium (Playwright 1.63.0).
* **Read-only folders**: the sandbox user is not subject to permission bits, so an unwritable folder was simulated by placing a file where the folder should be (the same `OSError` path).
* **Real low disk space**: simulated by replacing the disk probe.
* **Real match footage**: none was used; all dashboard data in screenshots/tests of analyses is SYNTHETIC and labelled so.

## 4. Open issues
1. Everything about real detection (YOLO inference, tracking quality on broadcast footage) remains unverified — Stage 4 on the real LaLiga clip is still required.
2. The disk thresholds (200 MB / 5 GB) and "Python 3.10 minimum" are engineering choices, not measured requirements; lower bounds in `requirements.txt` were never tested below the versions in `docs/INSTALL_AND_RUN.md`.
3. The deep model check requires Ultralytics and loads the model in the web server process (a few seconds; the page shows "Loading model…"). A very large model could make that request slow.
4. The readiness page is computed on demand (no auto-refresh, no background monitoring); the status bar at the bottom of the dashboard still uses the older detector status, not the full check.
5. Carried from Stage 3.8: possession bin edges still use `frame / fps`; the tactical pitch has no live animation; the passing network shows tracker identities (one player can appear as several nodes); `time_source` is not shown in the UI; Edge/Firefox untested.
6. mp4v videos cannot be played by the browser (shown as "limited playback"); transcoding is not offered.
