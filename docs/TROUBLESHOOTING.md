# Troubleshooting

First step, always: **`python app.py --check`** (or dashboard → *System Readiness*). It names the failing component and the fix. Errors are logged to `data/logs/app.log` (the readiness page also shows the last problems).

| Symptom | Likely cause | Fix |
|---|---|---|
| `python` is not recognised | Python not on PATH | reinstall Python 3.12 with "Add python.exe to PATH"; or use `py -3.12 ...` |
| `Activate.ps1 cannot be loaded` | PowerShell execution policy | `Set-ExecutionPolicy -Scope Process Bypass`, then activate again |
| `ModuleNotFoundError: flask / numpy / cv2` | libraries not installed in the active environment | activate `.venv`, then `pip install -r requirements.txt`; in VS Code select the `.venv` interpreter |
| Readiness: **torch** / **ultralytics** FAIL | AI layer not installed | step 6 of `docs/INSTALL_AND_RUN.md` (PyTorch first, then `pip install -r requirements-ai.txt`) |
| Readiness: **Football YOLO weights** FAIL | no model at `models/football_yolo.pt` | copy the model there (exact file name) |
| Deep check: *could not be loaded* | corrupt file, or model from an incompatible Ultralytics version | re-copy the file; `pip install -U ultralytics` |
| Deep check: *no ball class* | the model was not trained for football | use a football model (player / goalkeeper / referee / ball) |
| Everybody is "player" | generic COCO model | expected: it has no goalkeeper / referee classes |
| GPU: WARNING "CPU will be used" although you own an NVIDIA GPU | CPU-only PyTorch build, or driver missing | reinstall PyTorch with the CUDA index URL (step 6) and update the NVIDIA driver; the CPU keeps working meanwhile |
| Analysis is very slow | CPU mode | Settings → raise the default stride; use a short clip; install the CUDA build |
| `409 model_missing` when pressing *Start analysis* | the check above says real analysis is blocked | fix the FAIL items shown in System Readiness |
| Storage: folder FAIL "is not writable" | project in a protected / read-only / synced folder, or a file with the folder's name exists | move the project to e.g. `C:\Projects\...`, or `python app.py --data-dir D:\mai_data` |
| Storage: free space FAIL / WARNING | the data drive is nearly full | free space, or use `--data-dir` on another drive |
| Upload rejected "unsupported format" | extension not in the accepted list | convert to `.mp4` |
| Video marked "limited playback" | the browser cannot play that codec | analysis is unaffected; the overlay is drawn on still frames |
| Port 5000 already in use | another program | `python app.py --port 5001` |
| "settings file was unreadable" | `data/settings.json` is damaged | delete it (defaults return) or re-save in Settings |
| Log file WARNING | `data/logs` not writable | fix permissions; the application keeps running and prints errors to the console |
| Blank page / missing section | an interface file is missing | System Readiness → *Interface files*; re-extract the whole ZIP |
| Video starts, returns to 0 after a few seconds, loops or flickers | fixed in Stage 4.2A: old views re-mounted the player on every job/match store emission or reloaded the calibration JPEG when a point was clicked | confirm you extracted the Stage 4.2A fixed files (especially `static/js/views/video.js`, `static/js/components/synced_player.js`, `static/js/core/store.js`, `static/js/core/video_utils.js`); hard-refresh the browser (`Ctrl+F5`) so the browser cache does not serve an older ES module |
| Video codec plays as still frames / "limited playback" | browser cannot decode the video's codec (e.g. HEVC/H.265 in Chromium-based browsers) | normal limitation: analysis still runs and the overlay is drawn on decoded frames; convert a preview copy to H.264 MP4 if you want live browser playback |
| **Save calibration to this video** button disabled | no *Check fit* run yet, or current fit was rejected | place at least 4 non-collinear landmarks covering the pitch and press **Check fit**; read the status and rejection reasons shown next to the fit |
| Calibration rejected at *Check fit* or *Save* (`400 bad_calibration`) | geometrically inconsistent landmarks, mirrored labels, collinear layout, point outside video frame, wrong pitch dimensions, or frame outside video range | read `reasons` from the fit result; re-click corners/lines in their correct named positions. A failed Save never overwrites a previously saved good profile (saved profile JSON stays unchanged on disk) |
| Saved calibration not applied to a run | analysis options sent explicit `anchors: []`, or saved anchor frames are not on the processed `stride` grid | leave options empty to use the video's saved profile; set the manual calibration frame index to multiples of the stride (the UI snaps it automatically); skipped anchors are listed with their reason in the analysis calibration report |
| Calibration looks wrong after video upload/restart | profile belongs to the specific `video_id` (`data/manual_calibrations/<video_id>.json`); deleting a video also deletes its calibration profile | open Manual pitch calibration on that video to verify landmarks, or re-save a fresh profile. Never hand-edit `anchors` in another coordinate space: saved coordinates are original video pixels |

If something fails that is not in this table: send the last lines of `data/logs/app.log` and the output of `python app.py --check`.
