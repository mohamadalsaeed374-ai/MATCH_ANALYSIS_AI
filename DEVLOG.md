# MATCH ANALYSIS AI - Development Log
Developed & Owned by Mohammed Alsaeed. Copyright © 2026 Mohammed Alsaeed. All Rights Reserved.

Legend: TESTED = automated test passes in dev sandbox | UNTESTED = written, never executed | NOT STARTED

## Checkpoint correction (after Phase 3 review)
- DEFECT: the first scaffold command ran in a shell without brace expansion and created 5 empty directories with literal names like
  `{src,tests,templates,static/...}`. They shipped in the first two ZIPs (no files inside them, no functional impact).
- FIX: directories removed; `tests/test_project_structure.py` fails if such paths reappear; `tools/package.py` builds the ZIP,
  refuses malformed paths and verifies the written archive. All previous source files and tests are unchanged.
- Reminder: all results so far are synthetic. No real-world accuracy is claimed for tracking, team classification or scene-cut detection.

## Phase 1 - Foundation & video pipeline  (complete)
| Item | Status |
|---|---|
| Project structure, config.py | TESTED (imports) |
| Video probe / metadata / format validation | TESTED (synthetic + reference clip) |
| Memory-safe frame streaming, stride, progress, pause/cancel | TESTED |
| Corrupt / missing file errors | TESTED |

## Phase 2 - Detection filtering & tracking  (complete, with caveats)
| Item | Status |
|---|---|
| Detection model, class-wise NMS, cross-role dedupe, implausible-box filter, overlap flagging | TESTED (synthetic) |
| Kalman filter (xyah) | TESTED (round trip) |
| Built-in ByteTrack-style tracker (2-stage association, tentative->confirmed IDs, lost-track buffer) | TESTED (synthetic only) |
| Appearance re-ID (HSV torso histogram; spatial-dominant fusion; recovery of long-lost tracks) | TESTED (synthetic features only; HSV extractor itself not validated on real footage) |
| Identity-uncertainty reporting (id_confidence, ambiguous, recovered) | TESTED (synthetic) |
| Camera-motion compensation (sparse optical flow) | TESTED (synthetic pure translation; zoom/rotation/real broadcast pans NOT validated) |
| Ball tracker (separate; detected vs predicted vs lost, gating, prediction cap) | TESTED (synthetic) |
| Role separation (player / goalkeeper / referee / ball independent trackers) | TESTED |
| Tracking pipeline orchestration | TESTED (synthetic detections) |
| Ultralytics BoT-SORT / ByteTrack adapter | **UNTESTED** (Ultralytics not installable in sandbox). Fails with a clear error if missing; `auto` falls back to builtin. |
| YOLO detector wrapper (models/football_yolo.pt) | **UNTESTED** (no weights, no Ultralytics, no GPU in sandbox) |
| GPU/CUDA path | **UNTESTED** |

### Findings during Phase 2 (kept for honesty)
1. First benchmark showed appearance *increasing* ID switches. Two causes: (a) tracker bug - `min(iou, 0.5*appearance)` let a same-colour
   neighbour outrank the correct spatial match -> replaced by spatial-dominant weighted fusion; (b) benchmark bug - players clipped to the same
   corner coincided exactly, producing fake "switches" -> generator now reflects at borders and excludes indistinguishable GT pairs from scoring.
2. Pipeline NMS at IoU 0.6 suppressed one of two heavily overlapping players -> raised to 0.75.
3. Heavily overlapped detections are excluded from appearance matching on purpose (mixed torso colours); those frames are flagged ambiguous.

### Synthetic stress benchmark (python -m tests.bench_synthetic)
22 random-walking players x 300 frames x 5 seeds, 10% random missed detections, 20% duplicates.
ID switches: 10 with appearance, 14 without. **This is NOT a real-match accuracy figure.** Real broadcast footage (motion blur, camera cuts,
similar kits, detector failures) has not been tested. Real accuracy must be measured on labelled real footage (e.g. MOT-style annotation) before any claim.

### Known limitations / next-step risks
- Camera cuts (replays/close-ups) are not detected; trackers should be reset on a scene cut (planned: histogram-difference cut detector).
- Goalkeeper vs player flips by the detector are not reconciled yet.
- (Phase 4) No automatic landmark detection; real-footage calibration accuracy unknown.
- (Phase 5) Possession, passes, heatmaps, distances and team shape have only been tested on scripted synthetic play.
- Zoom/rotation compensation untested.

## Phase 3 - Team identification & scene cuts  (complete, with caveats)
| Item | Status |
|---|---|
| Torso LAB sampling (grass masked, median), per-track multi-frame evidence | TESTED (synthetic rendered frames) |
| Robust 2-cluster fit (multi-start, trimmed centres), separation/spread acceptance test | TESTED |
| UNKNOWN for: too few samples, indistinguishable kits, outlier colours, inconsistent track history, ambiguous/low-score observations | TESTED |
| Burgundy/white ordering hint; arbitrary kit colours still split | TESTED |
| Team renaming, quality/colour report (`TeamModel.to_dict`) | TESTED |
| Pipeline feeds players only (never referee/goalkeeper) to team assigner | TESTED |
| Scene-cut detector (HS histogram correlation + structural diff) | TESTED (synthetic textures only) |
| Tracker reset on cut; public IDs never reused across a cut | TESTED |
| Real-footage accuracy of team colours / cut detection | **UNTESTED** |

### Findings during Phase 3
1. First cut detector used an HSV histogram including brightness: a smooth 2%/frame brightness drift produced a false cut (whole regions crossed a V-bin edge). Now hue/saturation only; brightness handled by the structural difference.
2. Known weaknesses: dissolves/fades are not detected; two visually similar pitch shots may not register as a cut; shadows, floodlight colour casts, striped/two-tone kits, and goalkeepers/referees mislabelled as players by the detector are not validated on real footage.
3. A wrong team is never acceptable but UNKNOWN is: tests assert zero WRONG assignments under +/-30% lighting variation, not zero UNKNOWN.

## Phase 4 - Pitch calibration, homography & tactical map  (complete, synthetic cameras only)
| Item | Status |
|---|---|
| Pitch geometry + 31 named landmarks, symmetry, custom/invalid dimensions | TESTED |
| Homography from landmarks (RANSAC + least squares), degeneracy checks (collinear, 3-of-4 collinear, DLT conditioning) | TESTED |
| Rejection of unknown / duplicate / NaN / inf / malformed / outside-image / low-confidence landmarks (never raises) | TESTED |
| Mirrored-label rejection (orientation check); 180-degree relabelling documented as geometrically undetectable | TESTED |
| Gross-outlier handling; random-corruption sweep | TESTED |
| Quality: reprojection error (px, m), leave-one-out error (m), spread, count, conditioning -> heuristic confidence + 3 status tiers | TESTED |
| Honesty invariant: "CALIBRATED => true ground error < 1 m" over 4 cameras x 6 noise levels x 4 seeds, and over 40 corruption trials | TESTED (synthetic) |
| 4-landmark (unverifiable) fits capped at APPROXIMATE | TESTED |
| Perspective: low/high/wide/end-view pinhole cameras; far-vs-near uncertainty; points above horizon -> no position; extrapolation flag | TESTED |
| Uncertainty covers measured error (>=90% within 3x stated uncertainty) | TESTED (synthetic) |
| Metric gating: distance between points is None unless CALIBRATED | TESTED |
| Propagation: exact under pan+zoom+rotation; confidence decays monotonically; status never recovers upward; cut/unreliable motion expire; failed or worse anchors never replace a valid state | TESTED |
| Tactical frames: no coordinates when uncalibrated; calibrated/approximate/unavailable per point; truncated feet, outside-pitch, extrapolated, horizon cases | TESTED |
| Ball projected as approximate-at-best, predicted vs detected flagged | TESTED |
| Distance/speed from calibrated points only; lower-bound labelling; glitch and persistent ID-switch jump handling; fps-unknown behaviour | TESTED |
| JSON export (no NaN), snapshot, quick-look renderer (visually inspected) | TESTED |
| End-to-end: TrackingPipeline -> PitchCalibrator -> TacticalAnalyzer | TESTED (synthetic) |
| Automatic pitch-landmark detection | **NOT IMPLEMENTED** (needs a trained keypoint model; manual landmark tool planned for Phase 6) |
| Calibration accuracy on real broadcast footage | **UNTESTED** |
| Lens distortion (real broadcast lenses are not pinhole) | **NOT MODELLED / UNTESTED** |
| Propagation decay constants (drift_scale=5 widths, max_age=750 frames, 0.85/frame) and confidence weights | **HEURISTIC, unvalidated** |
| Propagation under camera tilt/perspective change (only similarity motion is modelled) | **UNTESTED** (known limitation) |
| Interactive tactical map in the browser | NOT STARTED (Phase 6; data contract + renderer done) |

### Findings during Phase 4 (kept for honesty)
1. Simulator bug: pitch frame is x-right/y-down seen from above, so "up" is -z. My first camera mirrored the world and the engine correctly rejected it as mirrored.
2. RANSAC threshold 4 px discarded ~1/3 of good landmarks at 2 px noise and then penalised confidence for "outliers"; raised to 8 px, quality is judged by cross-validated metres instead.
3. `uncertainty_m` first covered only detection pixel noise; it now includes the calibration error floor (cross-validated error, or 1.5 m when unverifiable).
4. Distance: raw frame-to-frame path length was ~2x the truth at 1 px noise; median-only smoothing left +11..34%; median + moving average is within ~3% on synthetic runs (sharp turns are slightly cut).
5. Test mistakes fixed (not code bugs): duplicate-count expectation, propagation tolerance (must chain from the calibrated anchor), glitch vs persistent ID-switch jump are different cases (a median filter removes the former, the plausibility filter handles the latter).
6. A camera that sees mostly halfway-line landmarks is a realistic weak geometry; such views calibrate only with extra off-line landmarks.

## Phase 5 - Heatmaps, statistics, passing, possession  (complete, synthetic data only)
| Item | Status |
|---|---|
| `metric_types.py`: measured / estimated / low_confidence / unavailable vocabulary; unavailable can never carry a value; NaN/inf-safe JSON conversion | **TESTED** |
| `TacticalAnalyzer` additions: ball track, ball counts, calibration-frame counts, scene cuts, per-track identity confidence, `speed_samples`, optional distance dead-band | **TESTED**, additive; all Phase 1-4 tests unchanged and passing |
| `heatmap_generator.py`: individual / team / time-interval heatmaps, comparison, zone shares, uncertainty-weighted Gaussians, calibrated-only by default, unavailable when too few samples, PNG rendering | **TESTED** (13) |
| `possession_analyzer.py`: control events + possession sequences (calibrated frames only, detected ball only, ball must move WITH the player, contest margin, unknown-team blocking, no bridging across cuts / opposition / long gaps, unassigned time never given to a team) | **TESTED** (with passes: 35) |
| `pass_analyzer.py`: evidence-based passes, near-miss flagging, rejection reasons, networks, direction/progression (only with a supplied attack direction); pass completion permanently unavailable | **TESTED** |
| `spatial_analyzer.py`: team shape / separation from VISIBLE players (>=5) | **TESTED** (15) |
| `match_statistics.py`: per-player distance, speed, speed bands; team sections; ball statistics; metric catalog; one JSON-safe dict | **TESTED** (34, incl. end-to-end) |
| Property-based validation (30 randomised matches x 4 properties): every `unavailable` record has value fields None and a reason; every other record uses the vocabulary and non-None values; strictly JSON-safe; probabilities/shares in range; nothing is claimed without its prerequisites (no calibration -> no positional metrics, no ball -> no possession/passes, no fps -> no speed/time and no "estimated" possession); deterministic | **TESTED**; mutation-checked (corrupting an unavailable value or dropping a reason makes it fail) |
| Real-footage validation of any Phase 5 metric | **UNTESTED**: no accuracy is claimed |
| Formation, defensive pressure | **NOT IMPLEMENTED** (reported as unavailable with a reason) |
| Pass completion rate | **PERMANENTLY UNAVAILABLE** (failed passes cannot be observed reliably) |
| Interactive dashboard views of these results | NOT STARTED (Phase 6; data contract = `build_match_statistics()`) |

Test totals: **204 tests, all passing** (7 video + 23 tracking + 18 team/cuts + 3 structure + 37 homography + 19 tactical + 13 heatmaps + 35 possession/passes + 15 spatial + 34 statistics).

### Findings during Phase 5 (kept for honesty)
1. Duration of proximity alone cannot separate control from a flyby: a ground ball rolling past a player at ~12 m/s stayed in range for ~12 frames. Added a relative-velocity rule (the ball must move WITH the player; needs fps, otherwise possession is capped at low_confidence).
2. A pass whose ball flew within reach of another person cannot exclude a touch: kept but flagged low_confidence.
3. DEFECT FOUND AND FIXED: distance reliability was judged by coverage of trajectory points, but frames without calibration create no point, so a player calibrated for only 40% of the frames they were seen in was labelled `measured` with coverage 1.0. Coverage is now measured against the frames actually observed (`low_confidence` below 50%).
4. DEFECT FOUND AND FIXED: tracker jitter accumulates as phantom distance (a player standing still for 10 s was credited 4.79 m). Added an optional dead-band (0.7 m/s) to `distance_m`, used by the statistics: standing still now gives 0.00 m. Default behaviour of `distance_m` is unchanged.
5. KNOWN LIMITATION: distance at walking pace is still biased upward by jitter (synthetic: +8% at 0.7 px noise, +33% at 1.5 px noise); running/sprinting distance is within ~1-3%. Every distance record carries a `bias_warning`.
6. DEFECT FOUND AND FIXED by the property test: top-level `possession` and `passes` records said `kind: unavailable` without a `reason`.
7. Test-design flaws fixed (not code bugs): a scripted 48 m/s pass (correctly rejected as implausible), a teleporting opponent (correctly refused as evidence), `import *` not exporting `_` helpers, an over-strict "all frames contested" assertion.
8. `fps` given to the analyzer must be the EFFECTIVE rate of the frames actually processed (video fps / frame stride); durations and speeds are wrong otherwise.
9. Team-shape metrics describe only the players VISIBLE in the broadcast view; they are never presented as whole-team structure.

## Phase 6 - Dashboard & full application integration  (IN PROGRESS: backend + web API, Stage 1-2 complete, Stage 3.1-3.7 built on SYNTHETIC data; Stage 4 full testing + Phase 7 packaging remain)
Foundation = the FINAL Phase 1-5 project. All 20 Phase 1-5 engine modules are byte-identical to the reviewed interim ZIP (verified with `cmp`).

| Item | Status |
|---|---|
| Identity constants (`SUPERVISOR_NOTICE`, `IDENTITY_LINES`), `APP_VERSION` in `config.py`; exact identity served by `/api/system`, stamped into JSON export | implemented, TESTED |
| Detector provenance (`kind`, `is_synthetic`); `detector_factory.py` (real-detector status + install hint, device resolution with CPU fallback + warning) | implemented, TESTED with injected probes. **The real YOLO path is UNTESTED**: no torch / ultralytics / weights / GPU in this environment |
| `analysis_runner.py` full pipeline (video -> detector -> tracking -> teams -> calibration anchors -> tactical -> statistics -> disk), atomic commit, cancel/failure leave nothing behind, weights restricted to a plain .pt name in models/ | implemented, TESTED end to end on SYNTHETIC data |
| `match_store.py` persistence (frames + index, teams, analyzer state, stats), reopen without the video | implemented, TESTED (identical results after reopen and after an app restart) |
| `insights.py`, `timeline.py`, `calibration_explain.py`, `overlay_renderer.py`, `exports.py` (JSON/CSV with provenance, unavailable = empty cell) | implemented, TESTED |
| Flask app `src/web/*`, `app.py` launcher (127.0.0.1 only): upload (streaming, sanitised names, size limit), video Range/seek, frame preview, calibration check, jobs (one at a time, pause/resume/cancel), matches, heatmaps (JSON/PNG), passes, possession, exports, annotated-video job, settings | implemented, TESTED (46 API tests incl. security) |
| Security: loopback Host only, `X-MAI-Client` header + same-origin check on mutating calls, strict CSP, JSON errors without tracebacks, no user text in file paths, no request can select a detector | implemented, TESTED |
| TEST-ONLY synthetic detector + scene renderer (`tests/synthetic_detector.py`): analyses made with it are flagged `synthetic=true` everywhere | implemented; reachable only through `create_app(detector_factory=...)` |
| HTML report endpoint | added in Stage 3.7 (see Stage 3.8 for its verification) |
| Front end (sidebar, views, tactical pitch, synchronized video overlay, calibration tool, reports) | built in Stages 2-3.7; Playwright browser tests exist; final ZIP is Phase 7 |

*(Status at the time of the interim backend ZIP; later stages are listed below.)* Everything in Phase 6 is verified on SYNTHETIC data only. Nothing has been tested with a real YOLO model or real match footage.

### Review fixes (two failures reported against `MATCH_ANALYSIS_AI_phase1-6_INTERIM_backend.zip`)
Both were investigated from the reviewed code. **The original two test assertions were restored unchanged and now pass because the product was fixed.**
1. **Calibration explanation text (`test_ignored_and_outlier_landmarks_are_named`).** Root cause: the Phase-4 engine records rejected landmarks in three different shapes (`unknown landmark 'X'`, `'X': reason`, bare `malformed observation`) and the explainer pasted them raw after "Ignored:", so users saw inconsistent text and the landmark name was not reliably first. Fix (presentation layer only, `calibrate()` untouched): `describe_rejection()` renders every rejection as `Ignored: 'NAME' - reason` (plus the landmark's plain-language description for real pitch landmarks; malformed entries get a clear sentence; unknown shapes pass through, never dropped).
2. **Overlay colours (`test_team_colours_on_the_brackets`).** Root cause: a real rendering defect. The 1 px brackets were drawn with `LINE_AA` over a dark under-stroke, so the specified colours never reached the pixels: burgundy (70,35,150) rendered as (65,33,139) and the white team (240) as light grey (220). Fix: axis-aligned brackets use `LINE_8` (exact colour). Further finding by measurement: through the `mp4v` encode used for the annotated video, 4:2:0 chroma subsampling washes out a 1 px saturated line (colour off by 24-38 levels; green read as grey; only 26 of 32 brackets read as the right colour end to end), while a 3 px line survives (off by 0-3; 32 of 32). The coloured arm now uses cv2 thickness >= 2, scaling with resolution. **Correction of an earlier statement:** OpenCV renders thickness 2 as 3 px wide (thickness 1..6 -> 1,3,5,5,7,7 px); `bracket_width_px()` reports the true width.
- New tests (10, nothing removed): every rejection shape, explainer never alters calibration or mutates the engine record, exact colour on every arm for every role/team, hue families, readable on bright/dark footage, resolution scaling, survival through mp4v compression, the real pipeline end to end, ball marker outline and hollow predicted ball.
- Note on the reported "1 skipped": `test_reference_video_if_present` is skipped whenever the optional local reference clip is absent. It is expected, not a defect.

### Test state (exact)
319 tests: video 7, tracking 23, team/cuts 18, structure 3, homography 37, tactical 19, heatmaps 13, possession/passes 35, spatial 15, statistics 34, pipeline integration 33, backend support 36, web API 46. All pass; 1 is skipped when the optional reference clip is missing (318 passed + 1 skipped on a machine without it).

## Phase 6 - Stage 1: Backend inspection  (COMPLETE, verified on SYNTHETIC data)
Deliverables: `docs/API.md` (live route table + verified statuses + request bodies + reproduced error cases + real response shapes), `docs/INTEGRATION.md` (every response field the dashboard relies on, by integration point), `tests/api_contract.py` (single source of truth for that contract), `tools/generate_api_docs.py` (regenerates + verifies both), `tests/test_api_docs.py` (8 tests).

| Verification (all on a SYNTHETIC test analysis; test-only detector) | Result |
|---|---|
| Routes in the live Flask URL map | **39** |
| Routes exercised with a real request | **39 / 39** (46 live calls, all returned the expected status) |
| Documented error cases really reproduced (403 bad_host / missing_client_header / bad_origin, 404, 400, 409 busy / bad_state / model_missing, 411, 413, 415, 422 ...) | **23 / 23** |
| Front-end contract field paths present in real responses | **255 / 255** across 8 integration areas (playback, overlay, tactical, calibration, analytics, jobs, system, exports) |
| Job lifecycle (cancel -> `cancelled`, analysis -> `complete`, annotation -> `complete`) | verified |

Integration findings: frame records already carry `t`, `f`, per-person `team`, pitch coordinates and calibration status; `meta` carries `video.fps_used`, `stride`, `effective_fps`, `last_frame_index` (enough for overlay sync); uploads need XHR for progress; heatmaps are `grid[y][x]`; unavailable records always have `value: null` plus a `reason`.
Limitations / issues: nothing was verified with a real YOLO model or real footage; `/` returns 503 until the dashboard files exist; the HTML report endpoint does not exist yet (planned for Stage 3); static files have no explicit cache policy in the Stage 1 checkpoint (`src/web/app.py` is byte-identical to the FIXED version there); the `Cache-Control: no-cache` policy for non-API responses is introduced in Stage 2 (see the Stage 2 section).

## Phase 6 - Stage 2: Frontend foundation  (COMPLETE: verified in a real browser on SYNTHETIC data)
Built on the verified Stage 1 API contract; backend behaviour unchanged except one `Cache-Control: no-cache` header for non-API responses (so an updated module is never served stale). **This is the foundation only: Overview and About are functional; the other ten sections are registered and show an honest "built in Stage 3" notice. Nothing is simulated and the dashboard is NOT claimed to be fully functional.**

| Deliverable | Status |
|---|---|
| `templates/index.html` shell: responsive sidebar (12 sections), topbar (match picker + chips), banner slot, status bar, exact identity (4 official lines) in the sidebar | done, TESTED (static + browser) |
| Design system: `tokens.css`, `layout.css`, `components.css`, `views.css` (navy/charcoal, electric blue + cyan + subtle purple, glass panels, floodlight background, reduced-motion support, responsive at 1180 / 1100 / 900 / 700 px) | done, TESTED (variables all defined, braces balanced, no overflow at 900-1920 px, collapsed sidebar keeps accessible names) |
| JS core: routes, safe DOM builder (text nodes only), icons, kinds, colours, pure formatting, API client, store (stale-response guard), router (lazy loading + error boundary), charts (pure geometry; gaps for missing data) | done, TESTED (42 Node unit tests) |
| Components: loading / empty / error / unavailable states, metric + evidence badge (em-dash rule), panel, banners (server down, SYNTHETIC, real detection unavailable), toast | done, TESTED (browser) |
| Views: Overview (6 KPIs, possession donut, key insights, "not detected by this engine", structure of the Stage-3 panels), About (identity, privacy, validation status), Stage-3 notice | done, TESTED (browser) |
| Docs: `docs/FRONTEND.md`; `docs/API.md` regenerated (`/` now 200); 7 real screenshots in `docs/screenshots/` (Chromium, synthetic analysis, banner visible) | done |
| Video workspace, calibration tool, tactical pitch, heatmaps, passing, possession view, player statistics, reports/export UI, settings UI, HTML report endpoint | **NOT STARTED (Stage 3)** |

### Tests added in Stage 2 (actual results of the final run)
- **JavaScript (Node 22 `node --test`): 42 passed, 0 failed, 0 skipped** (format, kinds/routes/colours/icons, charts, store, API client).
- **Python static/foundation: 22 tests** (`tests/test_frontend_foundation.py`): file structure, exact identity, nav == routes with accessible names, no external URLs, no inline scripts/handlers, no unsafe DOM sinks (with scanner self-check), CSS variables defined, colour parity with `overlay_renderer.py`, kind vocabulary parity with `metric_types.py`, endpoints cited by sections exist in `docs/API.md`, server MIME types / CSP / no-cache, Node unit tests run from Python.
- **Real browser (Playwright + headless Chromium): 23 tests** (`tests/test_browser_foundation.py`): 12 sections without a console error, exact identity, navigation, honest Stage-3 notices, empty / error + retry / server-down / real-detection-unavailable states, unavailable metrics render as an em dash (never zero), stale-selection safety, reload persistence, responsive + keyboard + semantic structure, no external requests, CSP really blocks inline script, XSS payload rendered as text, JSON export downloads, status-bar navigation, screenshot capture.
- **Python total: 372 tests, all OK** (319 earlier + 8 API-doc + 22 foundation + 23 browser). See the final report for skipped tests.

### Defects found in Stage 2 (kept for honesty)
Genuine application defects found by the real-browser tests / screenshots, all fixed:
1. Match picker said "Loading analyses..." forever when there were NO analyses (its change signature did not separate "loading" from "loaded but empty").
2. The Possession KPI did not mark its unavailable state like every other metric (missing `is-unavailable` class / `data-kind`).
3. The SYNTHETIC banner repeated its own sentence; the KPI row wrapped 4 + 2; legend text was cramped; nav links lost their accessible names when the sidebar collapsed.
Test mistakes (not product defects), fixed without weakening security: `page.wait_for_function` evaluates a string and is correctly blocked by our strict CSP (tests now poll with locators; the CSP was NOT relaxed); the DOM-sink scanner read a comment containing the word `innerHTML` (now ignores comments, with a self-check proving it still catches real use); the endpoint-citation check mishandled a glob (`export/*.csv`).

### Final verification pass (Stage 2)
- **Identity audit** over every text file: the four official lines are exact; "Eng. Hasan Hajjar" is always preceded by "Eng."; no misspelling of either name; no ownership/partner wording outside the tests that forbid it. Mohammed Alsaeed is the sole owner and developer; Eng. Hasan Hajjar is the supervisor.
- Match picker label no longer truncates "[SYNTHETIC TEST DATA]" at 1000 px (max width now follows the available space).
- **Skipped tests, exact conditions** (every skip prints its reason; nothing is skipped silently):

| Test(s) | Skipped when | In this environment |
|---|---|---|
| `test_video_processor.test_reference_video_if_present` | the optional local reference clip is absent (it is on a normal machine) | runs here; **1 skip** wherever the clip is missing |
| `tests/test_browser_foundation.py` (23 tests) | Playwright or Chromium is not installed / cannot launch | run here (Chromium usable) |
| Node-based tests in `tests/test_frontend_foundation.py` (4 tests) | Node.js is not installed | run here (Node 22) |
| 6 "real detection unavailable" tests (browser 1, pipeline 1, web API 2, tracking 2) | PyTorch AND Ultralytics ARE installed (the tests assert the *unavailable* behaviour) | run here (not installed) |

### Limitations of the Stage 2 checkpoint
Only Overview and About are functional. All results are SYNTHETIC test data: nothing was verified with a real YOLO model or real footage. Browser tests ran in headless Chromium on Linux (Python 3.12.3); **running on Windows 11 has NOT been tested**. Browser tests skip (with a stated reason) when Playwright or Chromium is not installed; Node-based tests skip when Node.js is missing.

## Phase 6 - Stage 3.1: Backend-frontend integration audit  (COMPLETE: evidence collected on SYNTHETIC data; nothing real-footage)
Read-only audit of the Stage 2 checkpoint (`MATCH_ANALYSIS_AI_phase1-6_STAGE2_CHECKPOINT.zip`, SHA-256 `3eef2193c73c5af9fd1a99b16deabe9fa356f5b9546edb6e8fc244f6bee1b356`, 117 files). **Restoration verified:** the workspace was compared with the checkpoint manifest: 117 identical, 0 modified, 0 missing, 0 extra. The original ZIP was never modified. Raw outputs and reproducible scripts: `docs/evidence/stage31/` (and `/mnt/user-data/outputs/stage31_evidence/`).

**Verified facts (read from the checkpoint source):** 39 routes (all exercised live by `tests/test_api_docs.py`); no HTML report route; backend records `t = round(idx / fps, 3)`; `/frames` limit <= 3000, step <= 1000, no projection parameter; upload checks 411/413/415/507 + 1 MiB streaming; one job at a time (409 busy); `api.js` had 8 endpoints and no upload/XHR helper; store polled every 2500 ms; `sync/geometry/calibration/upload/jobs/video` modules did not exist.

### Measured: API payload sizes (synthetic analysis, 62 frame records, 8 person-records per frame)
| Endpoint | bytes |
|---|---|
| `/frames` (62 records) | 109,093 = 1,759.6 B/record = 227.3 B per person-record |
| stats / insights / possession(18 bins) / passes | 18,227 / 887 / 2,979 / 1,446 |
| heatmap with grid / grid=0 / heatmap.png | 32,326 / 793 / 89,944 |
| trajectory (1 id) / export.json / players.csv / match meta | 4,566 / 25,528 / 867 / 4,846 |

Arithmetic extrapolation (an ASSUMPTION: cost linear in people): 22 people -> 4.88 KB/record: 600-record window 3.00 MB, 3000-record window 15.0 MB, whole 90-min match (135,000 records) 675 MB; 25 person-records -> 5.55 KB/record: 3.41 / 17.0 / 767 MB. **Consequence:** `/frames` must be fetched in windows; a whole-match ball timeline needs `step` sampling or a projection parameter.

### Measured: codecs and seeking in Chromium 157.0.8103.78 (frame-number barcode burned into every frame, 100 frames at 25 fps)
- Uploaded codec metadata: mp4v (OpenCV writer) -> `fmp4`, `browser_playable_hint=False`; H.264 -> `h264` True; VP9/WebM -> `vp90` True.
- **mp4v is NOT playable in Chromium** (readyState 0): a still-frame fallback (`/api/videos/<id>/frame`) is mandatory for such files. H.264 (GOP 30 and all-intra) and VP9 play; `requestVideoFrameCallback` is available.
- Seek target `(frame + offset)/fps`, 38 seeks (5 forward, 6 backward, 20 random, 7 single-step), identical for H.264, all-intra H.264 and VP9:
  - offset 0.5: displayed == requested in **34/38**; all 4 mismatches are FORWARD seeks (requested 0, 10, 30, 61 -> displayed 1, 11, 31, 62).
  - offsets 0.25, 0.1, 0.0: displayed == requested in **38/38**.
  - `rVFC mediaTime` == displayed frame in 37/38 for every offset; the single exception is `('back', 99)` where **no callback fired** (the previous seek had already shown frame 99, so no new frame was presented; the displayed frame was correct).
  - During playback of 20 frames: `mediaTime` == displayed 20/20, consecutive frames 21..40 (none skipped or repeated).
- **Decisions for Stage 3.4:** seek to `(frame + 0.25)/fps`; take the frame to draw from `rVFC mediaTime` (never from the requested time); add a `seeked`-event fallback when no callback fires.

### Measured: variable-frame-rate (VFR) drift, true container PTS (ffprobe, order preserved, nothing sorted) vs the backend time model and OpenCV
| Scenario (synthetic) | frames expected / ffprobe / OpenCV | N/A pts | out-of-order | avg fps (OpenCV) | backend model `idx/fps` vs true PTS: max (ms = frames) / mean ms | OpenCV POS_MSEC vs PTS max ms |
|---|---|---|---|---|---|---|
| random frames removed (seed 3) | 75 / 75 / 75 | 0 | 0 | 18.750 | 360.0 ms = 6.75 frames / 156.8 | 0.0 |
| random frames removed (seed 11) | 60 / 60 / 60 | 0 | 0 | 15.000 | 213.3 ms = 3.20 frames / 83.3 | 0.0 |
| random frames removed (seed 5) | 90 / 90 / 90 | 0 | 0 | 22.500 | 66.7 ms = 1.50 frames / 25.2 | 0.0 |
| one 20-frame burst removed (30..49) | 80 / 80 / 80 | 0 | 0 | 20.000 | 500.0 ms = 10.00 frames / 213.8 | 0.0 |
| single frame removed (50) | 99 / 99 / 99 | 0 | 0 | 24.750 | 19.8 ms = 0.49 frames / 10.0 | 0.0 |
| every 2nd frame removed | 50 / 50 / 50 | 0 | 0 | 12.626 | 39.2 ms = 0.49 frames / 19.6 | 0.0 |
| every 5th frame removed | 80 / 80 / 80 | 0 | 0 | 20.202 | 38.0 ms = 0.77 frames / 13.4 | 0.0 |
| CONTROL: none removed | 100 / 100 / 100 | 0 | 0 | 25.000 | 0.0 ms = 0.00 frames / 0.0 | 0.0 |

- ffprobe PTS was valid and monotonic in all 8 scenarios (no N/A, no out-of-order pairs); OpenCV `POS_MSEC` equals the true PTS in all 8 (max difference shown above).
- The backend model `t = idx/fps` is exact for constant-frame-rate video (CONTROL: 0 ms) but errs by up to **500.0 ms = 10.00 frames** (one 20-frame burst removed (30..49)) on synthetic VFR files. **Consequence:** for VFR sources the overlay must be looked up by TRUE PTS: Stage 3.4 should make the backend record `t` from `CAP_PROP_POS_MSEC` and the frontend should find the nearest record by time instead of `floor(t * fps)`.
- First attempts failed for two reasons that were fixed and re-run (kept in `docs/evidence/stage31/`): the random-drop ffmpeg expression joined terms with `,` instead of `+`; ffprobe CSV lines carry trailing commas and the empty-drop CONTROL produced `select='not()'` (now `select=1`).

### Limitations and untested items
All numbers come from SYNTHETIC test videos and a synthetic analysis (test-only detector): none validates real football footage, real broadcast encodes, real VFR phone videos, rotated videos, or real YOLO output. Browser measurements are Chromium 157.0.8103.78 on Linux only: **Google Chrome, Microsoft Edge and Firefox are untested** (not installed here); Edge/Chrome must be tested on the target Windows 11 machine (Playwright `chrome` / `msedge` channels), Firefox is a non-blocking extra. The `rVFC` no-callback behaviour is observed, its cause is inferred from the seek order.

### Missing functionality confirmed (for Stage 3.2+)
HTML report endpoint (Reports step); upload client, job UI and per-job polling (3.2); calibration tool (3.3); video playback + overlay sync + VFR timestamps (3.4); tactical pitch, heatmaps, passing, possession, player/ball views (3.5-3.7).

## Phase 6 - Stage 3.2: Upload + Jobs UI  (COMPLETE on synthetic path; real YOLO still untested)
Built on the Stage 3.1 audit. Backend routes were already verified; this stage adds the client.

| Deliverable | Status |
|---|---|
| `api.js`: XHR upload with progress, videos list/delete, analyze, job pause/resume/cancel | done |
| `store.js`: videos list, upload state, job actions, refresh matches on analysis complete | done |
| `views/video.js`: dropzone upload, progress, video list, Analyse/Delete, active job card with controls, recent jobs | done |
| `routes.js`: video section points at the real view (no longer the Stage-3 notice) | done |
| Icons: `trash`, `activity` | added |
| CSS for dropzone, progress wrap, video rows, job card | done |
| Tests: JS unit suite 42/42 pass; frontend foundation + browser tests updated for the live video section | done (JS verified here; full Python suite needs opencv in the environment) |

Still not in this stage (at 3.2 close): calibration tool, video playback + overlay, tactical pitch, heatmaps UI, reports HTML.

## Phase 6 - Stage 3.3: Manual pitch calibration tool  (COMPLETE on synthetic path)
| Deliverable | Status |
|---|---|
| `api.js`: pitch landmarks, calibration check, still-frame URL helper | done |
| Calibration UI inside Video Analysis: frame navigator, landmark catalogue, click-to-place, check fit, explanation, projected lines + reprojection overlay | done |
| Save usable fits as analysis anchors; Analyse sends anchors when present | done |
| CSS for canvas stage, landmark list, result panel | done |

Limitations: single-frame anchors in this UI (backend supports multiple); automatic landmark detection still NOT implemented; real-footage calibration accuracy remains UNTESTED.

## Phase 6 - Stage 3.4: Video playback + overlay sync  (COMPLETE on synthetic path)
| Deliverable | Status |
|---|---|
| `frames_cache.js`: windowed `/frames` cache, gap/stale detection (never hold stale overlay) | done |
| `overlay_draw.js`: corner brackets + IDs + ball, colours from `colors.js` | done |
| `synced_player.js`: video element with Range seek, rVFC mediaTime loop, seek offset +0.25/fps, still-frame fallback for non-playable codecs | done |
| Playback panel in Video Analysis when a match with `video_id` is selected | done |
| API helpers: `frames`, `frameAt`, `videoFileUrl` | done |

Limitations: VFR true-PTS recording still uses backend `t = idx/fps` (known Stage 3.1 finding); Firefox/Edge not browser-tested here; real match footage overlay accuracy UNTESTED.

## Phase 6 - Stage 3.5: Interactive tactical pitch  (COMPLETE on synthetic path)
| Deliverable | Status |
|---|---|
| `pitch_draw.js`: top-down pitch surface + calibrated/approximate entities + trails | done |
| `views/tactical.js`: frame scrubber, identity list, click-to-select, trajectory fetch, honest empty/unavailable behaviour | done |
| Routes + tests updated (tactical no longer a Stage-3 notice) | done |

Limitations: no live playback animation on the pitch yet (frame scrub only); positions require calibration anchors or successful propagation; real-footage accuracy UNTESTED.

## Phase 6 - Stage 3.6: Analytics views  (COMPLETE on synthetic path)
| Deliverable | Status |
|---|---|
| `views/heatmaps.js` — team/all heatmap + PNG + zone shares + unavailable honesty | done |
| `views/possession.js` — share donut + timeline bins with gaps | done |
| `views/passing.js` — pass list + completion permanently unavailable | done |
| `views/players.js` — per-track cards (distance/speed/observed) | done |
| API helpers: heatmap, possession, passes | done |

Limitations: heatmap PNG relies on backend renderer; pass network graph not drawn on pitch yet; real-footage metrics UNTESTED.

## Phase 6 - Stage 3.7: Reports + Settings  (COMPLETE on synthetic path)
| Deliverable | Status |
|---|---|
| `views/reports.js` — JSON/CSV/HTML exports + annotated video request/download | done |
| `views/settings.js` — device, tracker, stride, pitch size, approximate toggle | done |
| `GET /api/matches/<id>/report.html` standalone HTML summary | done |
| All Stage 3 sidebar sections now point at real views (notice only if something is truly missing) | done |

## Phase 6 - Stage 3.8: Review corrections to the Stage 3.7 checkpoint  (verified: 380 Python tests OK + 1 skip, 47 JS tests pass)
The Stage 3.7 checkpoint (`MATCH_ANALYSIS_AI_phase1-6_STAGE3_7_CHECKPOINT.zip`) was reviewed by running its full suites. It was labelled COMPLETE for 3.2-3.7, but **the full Python suite had not been run**: 5 of 373 tests failed. Honest correction of those labels: 3.2 was closed with "full Python suite needs opencv" (not run), and 3.4 contained a defect that browser tests would have caught.

| # | Finding | Root cause | Fix |
|---|---|---|---|
| 1 | 3 browser tests failed: `redraw is not defined` | `synced_player.js` called `redraw()` (on video metadata load and on still-image load) but it was never defined. The overlay was only drawn later by the ResizeObserver / a seek | both calls now use `updateOverlay(currentFrame)` |
| 2 | 2 API-doc tests failed: 40 routes vs 39 documented | Stage 3.7 added `GET /matches/<id>/report.html` without exercising/documenting it | route added to `tools/generate_api_docs.py`, docs regenerated (40 / 40 exercised, 23 / 23 error cases, 255 contract fields), expected counts updated |
| 3 | **Stage 3.1 decision not implemented**: record `t` from true PTS | 3.4 kept `t = idx / fps` (documented as a limitation, but it reversed a decision backed by measurement: up to 500 ms = 10 frames wrong on VFR) | backend: `iter_frames(..., pts_ms=)` exposes `CAP_PROP_POS_MSEC` of the yielded frame; records store the true container time; `meta.video.time_source` is `container_pts` / `mixed_pts_and_index` / `frame_index_over_fps` / `unavailable`; a user-forced `fps_override` keeps `idx / fps`; unknown fps still gives `t = null`. Frontend: `FramesCache.frameAtTime()` / `timeOfFrame()` look up records by time and seek to the record's own time (+0.25 frame) when timestamps are stored; falls back to the old model otherwise |
| 4 | Possession timeline `|| 0` fallback | harmless today (backend always sends both shares) but violates the "unknown is never 0" rule if the shape ever changes | a bin whose shares are not both numbers is drawn as a gap |
| 5 | README / FRONTEND.md / DEVLOG headers still said Stage 3.2 / "not started" | not updated after 3.3-3.7 | updated |
| 6 | Browser tests were flaky (pre-existing: 2 of 6 runs failed on the ORIGINAL checkpoint) | test assumed the second analysis is "newest", but match ids sort by second + random suffix, so two analyses created in the same second swap order; one test also waited for the row, not the team name | fixture waits 1.1 s between analyses; XSS test selects the intended match and waits for the payload text. 10 / 10 and 3 / 3 consecutive runs pass |

Tests added: `tests/test_time_model.py` (6; includes a REAL variable-frame-rate file built with ffmpeg: recorded time == ffprobe PTS within 2 ms, and the old `idx/fps` model is > 300 ms off on the same file; skipped with a reason if ffmpeg is missing), `tests/js/frames_cache.test.mjs` (5), `test_html_report_is_safe_labelled_and_honest` (identity lines, SYNTHETIC banner, no script, 404 for unknown match). Final: Python 380 tests, OK, 1 skipped (`test_reference_video_if_present`, clip absent); JS 47 / 47.

Still NOT verified / open: the VFR path was tested with libx264 files in headless Chromium on Linux only; `possession_timeline` bin edges (`start_s` / `end_s`) still use `frame / fps`; `time_source` is not shown in the UI; no real YOLO, real footage, GPU, Windows 11, Edge, Chrome or Firefox testing; settings saved in the UI have a PUT test, but their effect on a started analysis was not re-audited here.

## Phase 6 - Stage 3.8b: corrections found while producing the first set of screenshots  (carried into the Stage 3.9 ZIP; verified by the tests listed there)
The Stage 3.8 ZIP was *reviewed* but was still wrong in four places, found by looking at the real screens: (1) **Player Tracking and Ball Tracking were still placeholder pages** although the 3.7 log said every section had a real view (the old test only looked at sections it assumed unbuilt) - both are now real views (`views/tracking.js`, `views/ball.js`: identities / team assignment / confidence; detection coverage + status timeline); (2) the **Passing Network list was always empty** (the view read `passes.items` but the API sends `passes.passes`) and the network was never drawn - fixed, and the network is now drawn on the pitch (nodes = tracker identities at their average position, arrows = direction, width = pass count); (3) the **Overview still showed "built in Stage 3" cards** (now navigation cards); (4) heatmap zone shares leaked raw 16-digit floats. Browser tests were also made deterministic (match ids sort by second + random suffix). New guard: `test_no_section_is_a_placeholder`, `test_tracking_ball_passing_and_heatmap_views_show_the_real_backend_data`.

## Phase 6 - Stage 3.9: PRE-RUN QUALITY UPGRADE  (verified: 428 Python tests OK + 1 skipped, 47 JS tests pass)
Goal: before analysing anything, tell the user whether this computer can run a REAL analysis and exactly how to fix what is missing. Nothing was removed; no existing API or file name changed (one route and one section were ADDED).

| Area | What was built |
|---|---|
| Pre-run check engine | `src/prerun_check.py`: 8 groups (Application, Python, Dependencies, YOLO model, GPU/CPU, Video processing, Storage, Analysis readiness), each check PASS / WARNING / FAIL with detail + fix + the features it blocks. Probes are injectable. A crashing probe becomes a FAIL entry of that check, never an exception. |
| Rules | GPU absence = WARNING only. Missing PyTorch / Ultralytics / model = blocks REAL analysis only (interface + stored analyses keep working). READY is only reported when every requirement of real analysis is met (READY_WITH_LIMITS when only warnings remain; NOT_READY otherwise). With a TEST-ONLY detector injected, the model requirement is downgraded to a WARNING and the SYNTHETIC label stays. |
| Entry points | `GET /api/prerun[?deep=1]` (route 41, in the API contract + docs), `python app.py --check [--deep]`, `python -m tools.prerun_check [--json] [--deep]` (exit code 1 = NOT_READY), `check_system.bat`, VS Code launch entries, startup summary printed by `app.py`. |
| Dashboard | New section **System Readiness** (`views/readiness.js`): hero state, feature chips, 8 status panels, fix hints, log file + recent problems, *Run check again*, *Deep model check*; same dark tactical theme, responsive (tested at 700 px). |
| Deep model check | optional: loads the weights with Ultralytics, lists the classes, rejects a model without a ball / player class, flags a generic COCO model as limited. |
| Logging & errors | `src/logging_setup.py`: rotating `data/logs/app.log`; refused analyses (`model_missing`), 5xx and unexpected errors are logged; the 500 message names the log file; an unwritable log folder never stops the app. |
| Environment | `requirements.txt` = core only; `requirements-ai.txt` (Ultralytics; PyTorch deliberately not pinned: depends on hardware); `requirements-dev.txt` (Playwright). |
| Docs | `docs/INSTALL_AND_RUN.md` (Windows + VS Code, readiness, video, adding a model), `docs/TROUBLESHOOTING.md`, `docs/STAGE3_9_REPORT.md`, README / FRONTEND / API docs updated. |

**Tests added** (all executed): `tests/test_prerun.py` (46: report shape; missing YOLO weights incl. the app still serving and `/api/analyze` -> 409 `model_missing`; no GPU; every required / optional library missing; old library versions; old Python / 32-bit / no venv; unwritable folders, full disk thresholds, corrupt settings; real OpenCV encode/decode roundtrip + broken codec; deep check against a fake `ultralytics` module; test-detector mode; missing view module detection; requirements files; logging; endpoint + CLI exit codes), a browser test for the System Readiness screen, contract fields for `/api/prerun` (276 fields checked against real responses).

**Not verified in this environment** (stated, not skipped silently): PyTorch and Ultralytics are not installed here, so the CUDA probe and the deep model check were exercised only through simulated probes / a fake `ultralytics` module, never with a real GPU or a real model; Windows 11, VS Code, the `.bat` / `.vscode` files, Edge / Chrome / Firefox, an NVIDIA GPU and real match footage were not available; unwritable folders were simulated with a file in place of a folder (the sandbox runs as a user that ignores permission bits); the disk-space thresholds (200 MB FAIL, 5 GB WARNING) are engineering choices, not measured requirements; minimum library versions in `requirements.txt` are the ones the project always declared - only the versions listed in `docs/INSTALL_AND_RUN.md` were exercised.

## Phase 6 - Stage 4.2-A: detector safety + result provenance  (verified: 452 Python tests OK + 1 skipped, 47 JS tests pass)
First execution batch after the Stage 4.1 audits. Backend only; no new library, no weights touched, no architecture change, no UI change, upload-from-browser flow untouched.

| Change | Why (audit finding) | Where |
|---|---|---|
| A model that is not a football DETECTION model is refused when it is loaded, before any frame is analysed: task other than `detect` (pose / segment / classify / obb) or no player/goalkeeper class -> `WrongModelError` (a `ModelMissingError` subclass: same API code `model_missing`, clear message) | `detector_status()` only checks that the file exists; a pitch-keypoint (pose) model or a ball-only model could be selected as `weights` and fail silently | `src/detector.py` (`check_model_suitability`, `WrongModelError`) |
| Honest warnings when the model has no ball class / no referee class (shown in the analysis warnings) | a model without a ball class makes ball tracking, possession and passes unavailable | `src/detector.py`, `src/analysis_runner.py` |
| Every analysis records the weights file name and the detector input size (`meta.provenance.weights`, `meta.provenance.imgsz`) | `weights_name` was read but never set: `weights: null` was stored with every analysis | `src/detector.py`, `src/analysis_runner.py` |
| New OPTIONAL analysis option `imgsz` (320-1920, multiple of 32; unset = unchanged default 1280) | the detector had a hard-coded 1280 while the supplied player model was trained at 960; the right value must be MEASURED on real footage, so nothing about the default changed | `src/analysis_runner.py`, `src/detector_factory.py`, `src/web/app.py`, `tools/generate_api_docs.py`, `docs/API.md` (regenerated) |
| Test fix: the System Readiness browser test waited for an element that already existed and read the old text (failed 1 run in 4 on the ORIGINAL code too) | pre-existing race, test-only | `tests/test_browser_foundation.py` |

Tests: `tests/test_detector_guards.py` (24: rule for every task / class set, wrapper with fake Ultralytics + PyTorch, factory, option validation, provenance in a stored analysis, API job failure + 400 for bad `imgsz`). Full run on a clean copy: **452 tests OK, 1 skipped** (the missing reference clip), JS 47 / 47; the readiness test passed 12 / 12 consecutive runs after the fix. API docs regenerated by the project's own generator: 41 / 41 routes exercised, 23 / 23 error cases, 276 contract fields, 0 missing.

NOT verified: behaviour with the REAL Ultralytics / the real weights / a GPU (fakes only); the real `.task` attribute of the loaded player model is assumed to be `detect` (the real model must be loaded once on the target machine to confirm); Windows. Observed side effect of the test suite: `test_zz_capture_screenshots...` rewrites `docs/screenshots/*.png` (tracked files) on every full run.

## Stage 4.2A corrective batch — video playback, manual calibration, metric honesty (v0.6.0 preserved)

**Verified in this environment (Linux sandbox, Python 3.12, Flask 3.1.3, Chromium via Playwright, Node 22):**
- Full Python suite: **528 tests run — 524 passed, 0 failed, 0 errors, 4 skipped** for pre-existing optional inputs only (`PITCH_VALIDATION_DIR` unset ×2, `ultralytics` not installed ×1, reference clip absent ×1). **Zero browser tests skipped**: all 26 `test_browser_foundation` tests plus the 3 new browser tests ran in real Chromium and passed. After that run, the single error (a test-only assumption in `test_release_collector_never_packages_models_or_user_data` about relative vs absolute paths from `collect(root)`) was corrected in the test and `tests.test_project_structure` re-run 4/4 OK; documentation-dependent suites (`test_frontend_foundation`, `test_api_docs`, `test_project_structure`, 34 tests) re-run after the doc edits, all OK.
- JS unit tests: **51 / 51 pass** (47 baseline + 4 new in `tests/js/video_utils.test.mjs`; polling test in `tests/js/store.test.mjs` strengthened to assert silent idle polling).
- API docs regenerated by `python -m tools.generate_api_docs`: **43 / 43 routes exercised**, 51 live calls all with expected status, 25 / 25 error cases reproduced, 288 contract fields checked, 0 missing.
- Pre-fix verification (logs saved outside the project tree): the new regression tests failed on the original code for the exact defects they target — `<video>` node replaced (`sameNode=False, t=0, paused=True`), calibration profile endpoint 404, off-grid anchor frame 31 applied at frame 32, heatmap `scope=all` 400, non-object `options` 500.

| Area | Root cause / defect | Fix (no feature removed, no architecture migration, no model replaced) |
|---|---|---|
| Video restarts / loops / flickers after seconds | `<video>` and its container were recreated by `mount()` (`replaceChildren`) whenever store emissions fired (`job`/`jobs` polls emitted unconditionally even when unchanged), resetting `currentTime` to 0 and pausing playback; stale overlay fetches and seek responses could overwrite newer positions; `play()` promise interruptions were treated like media errors | Persistent `playbackHost`/panel and persistent `calImg`/`calCanvas` hosts in `views/video.js`; `playerMountKey` (semantic match + media identity) gates player re-mount only; `store.js` `inFlight` overlap guard and change-only `'job'`/`'jobs'` emission; `SyncedPlayer` built once with `refreshControls()` (never replaces active inputs), `renderSeq`/`seekSeq` tokens, `AbortError` vs real media error distinction, `step()` computed from live `videoEl.currentTime`; calibration canvas redraw never reloads `calImg.src` |
| Manual calibration incomplete / not reusable / coordinate risk | no saved per-video profile API; preview pixels risked mixing with original video pixels; profile load could wipe early clicks; manual anchors replaced by higher-scored old anchor; off-grid anchors applied to a different frame | `ManualCalibrationStore` (`data/manual_calibrations/<vid>.json`, `coordinate_space: "original_video"`, atomic write after full server-side re-validation: strict keys, frame bounds/uniqueness, 4..40 known landmarks, in-image finite coords, `calibrate().usable`); all-or-nothing PUT (`400` leaves previous profile untouched); `GET/PUT /api/videos/<vid>/calibration`; `GET /api/pitch/landmarks` accepts `pitch_length`/`pitch_width` (`q_float`); `/api/analyze` auto-loads saved profile when `options.anchors` omitted (explicit `anchors: []` opts out); UI snaps frame to stride, stores original-pixel coordinates, keeps per-frame drafts, locks input during profile fetch, requires `usable` Check fit before Save; `PitchCalibrator.set_anchor(..., prefer_usable=True)` for manual anchors (never adopts uncalibrated anchor over valid state); runner applies anchors only at exact processed frame and logs skipped anchors with reasons (`applied_frame: null`); degenerate image-side collinearity post-RANSAC also checked (`_line_ratio(Ii) < 0.03`) |
| Stride distorts speed/distance | `TacticalAnalyzer` got `eff_fps` as `fps` but divided source-frame index differences by `eff_fps`, and `max_gap_frames` compared source-frame gaps against 5 samples; moving-average smoothing in sample counts and endpoint padding biased stride runs | `TacticalAnalyzer(..., frame_fps=video_fps)` (`frame_fps` exported/restored in state); time-based gap threshold (`max_gap / fps` seconds of source time); clean-segment splitting on raw positions BEFORE slope fitting (time gaps + raw jumps exceeding `max_speed` after combined endpoint uncertainty allowance, so jumps are isolated not smoothed into plausible slopes); distance integrated from window least-squares slope magnitudes over each segment's own time cells with wider-window standing dead-band; speed from least-squares slope over true `window_s` seconds. Measured 5 m/s run reports 18.0 km/h at strides 1, 2, 4 and 10 and stationary/walking/jogging/ID-switch tests all pass |
| Heatmaps & approximate honesty | heatmap scope `all` missing; approximate heatmaps labelled `measured`; UI did not consistently show approximate gating | `HeatmapGenerator.for_all_players` (`role == "player"` only) and `scope=all`; `Heatmap.to_dict()` returns `kind: low_confidence` when `quality == "approximate"` plus `include_approximate`; heatmaps UI scopes team/player/all with track selector, interval, approximate toggle, `APPROXIMATE` warning chip, stale-response guard and parametrized PNG download link; Tactical view honours `show_approximate_positions` via `visibleTacticalPoints` |
| Packaging could overwrite or leak user data | release builder included `models/` and `data/` files | `tools/package.py` `collect()` never collects `models/` or `data/` contents (also excludes `.part` files); `build()` writes only empty directory placeholders for required `models`/`data/...` folders; structure tests still pass on a clean extract |

**Deliberate non-changes / reverted experiment:** `config.py`, model paths (`models/football_yolo.pt`, `pitch_kpts32_y8s_640_e500_AO.pt`), thresholds, detectors, ownership strings and RTX/CUDA compatibility settings are unchanged. An experiment requiring LOO RMSE to succeed on *every* inlier fold (and changing reason strings) rejected valid high-perspective cameras in existing tests, so it was **reverted** rather than weakening tests. Pitch-keypoint estimation (`src/pitch_keypoint_estimator.py`) remains **unconnected** to the analysis pipeline, as before — manual calibration is deliberately independent of it.

**Still NOT verified here (requires the user's machine):** real YOLO weights, real Ultralytics / PyTorch CUDA execution on an NVIDIA RTX 4050, real match footage (any resolution or duration), Windows 11 / `.bat` / VS Code files, Edge/Chrome/Firefox outside Chromium. Browser tests used locally generated H.264 MP4 clips for real `<video>` playback and a TEST-ONLY synthetic detector (labelled synthetic) for analysis flows.

## Phases remaining
6 Stage 4 full testing + evidence | 7 final packaging



