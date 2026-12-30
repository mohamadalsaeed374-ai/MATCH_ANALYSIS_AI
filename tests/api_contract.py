"""The FRONT-END CONTRACT: every response field the dashboard relies on, grouped by integration point.
Single source of truth: rendered into docs/INTEGRATION.md by tools/generate_api_docs.py AND verified against live responses by
tests/test_api_docs.py, so the documentation cannot drift from what the backend really returns (checked on SYNTHETIC test data)."""

# area -> (title, narrative notes for the front-end developer, [(label, request, [json paths that MUST exist])])
# request: "GET <path with {match} {video} {job} {pid} placeholders>". Path syntax: a.b.c ; list element 0 -> [0]
CONTRACT = {
 "playback": ("Video playback & still-frame fallback", [
    "Play the ORIGINAL upload through `<video src='/api/videos/<id>/file'>`; the endpoint supports HTTP Range, so seeking works.",
    "`browser_playable_hint=false` (or a `<video>` error event) means the browser probably cannot decode it (e.g. OpenCV `mp4v`): fall back to still frames from `/api/videos/<id>/frame?index=N` (JPEG, header `X-Frame-Original-Size: WxH`).",
    "`fps_known=false` means time cannot be mapped to frame numbers: the overlay must say so instead of guessing.",
    "An annotated MP4 is a DOWNLOAD only (mp4v is not browser-playable). Never assume it plays inline."],
  [("video metadata", "GET /api/videos/{video}", ["id", "display_name", "width", "height", "fps", "fps_known", "frame_count", "duration_s", "codec", "browser_playable_hint", "size_bytes", "ext"])]),
 "overlay": ("Canvas overlay synchronised with the video", [
    "Time -> frame: `frame = floor(t * fps_used + 1e-4)` where `fps_used = meta.video.fps_used` (VIDEO fps, not effective fps). Record times are `t = f / fps_used`.",
    "Records exist only at processed frames (`f` is a multiple of `meta.stride`). Use the greatest record with `f <= frame`; if `frame - f >= stride` there is NO tracking for that frame: draw nothing and say so (never hold a stale overlay).",
    "`meta.effective_fps = fps_used / stride` is the rate of the RECORDS, used for playback-speed maths and statistics, not for time->frame mapping.",
    "Fetch records in windows (`/frames?start&end&limit<=3000`) and cache them by `f`. Frames before track confirmation may have fewer people; `ball` may be null.",
    "Colours: see `static/js/core/colors.js` (identical to the Python overlay renderer; a test checks parity)."],
  [("match meta", "GET /api/matches/{match}", ["meta.video.width", "meta.video.height", "meta.video.fps_used", "meta.video.fps_known", "meta.video.display_name", "meta.video.duration_s", "meta.stride", "meta.effective_fps",
                                              "meta.frames_processed", "meta.last_frame_index", "meta.synthetic", "meta.warnings", "meta.team_names", "meta.calibration_frames", "meta.tracker_backend", "meta.provenance.kind", "meta.video_id",
                                              "has_annotated", "teams.assignments", "teams.names", "teams.status"]),
   ("frame records", "GET /api/matches/{match}/frames?start=20&end=22", ["count", "frames[0].f", "frames[0].t", "frames[0].calibration.status", "frames[0].calibration.confidence", "frames[0].camera_reliable", "frames[0].scene_cut",
                                                                          "frames[0].people[0].role", "frames[0].people[0].id", "frames[0].people[0].box", "frames[0].people[0].score", "frames[0].people[0].id_confidence",
                                                                          "frames[0].people[0].ambiguous", "frames[0].people[0].pitch_xy", "frames[0].people[0].status", "frames[0].people[0].uncertainty_m", "frames[0].people[0].team",
                                                                          "frames[0].ball.status", "frames[0].ball.xy", "frames[0].ball.pitch_xy", "frames[0].ball.pitch_status", "frames[0].ball.uncertainty_m", "frames[0].ball.score"]),
   ("single frame", "GET /api/matches/{match}/frame/20", ["f", "t", "gap", "people[0].box", "calibration.status"])]),
 "tactical": ("Tactical pitch & calibration quality", [
    "Positions exist ONLY where `people[].pitch_xy` is non-null. `status` is `calibrated | approximate | unavailable`. Draw approximate positions hollow with an `uncertainty_m` halo; never draw anything for `unavailable`.",
    "The pitch size is `stats.calibration.pitch_m` and is ASSUMED when `pitch_dimensions_assumed=true`: say so.",
    "Ball positions are at best `approximate` (ground-plane projection is wrong while the ball is airborne); a `predicted` ball is not an observation.",
    "Trails come from `/trajectory` and must be broken at gaps (nothing is interpolated by the backend).",
    "Team shape metrics describe VISIBLE players only and are `unavailable` below 5 visible players."],
  [("trajectory", "GET /api/matches/{match}/trajectory?role=player&id={pid}", ["role", "id", "columns", "points[0]", "note"]),
   ("calibration log", "GET /api/matches/{match}/calibration", ["log[0].requested_frame", "log[0].applied_frame", "log[0].adopted", "log[0].result.status", "frames.calibrated", "warnings"])]),
 "calibration": ("Manual landmark calibration tool", [
    "Landmark names come from the catalogue; send clicked positions in ORIGINAL video pixels (scale preview-image clicks by `original / displayed`).",
    "`explanation.details[].level` is one of `info | warning | error | tip`. Show `headline`, every detail, and the quality numbers; never hide why a calibration was rejected or approximate.",
    "`can_measure_distance_and_speed=false` means NO distances or speeds will be computed (approximate or rejected).",
    "Anchors can be persisted per video with PUT `/api/videos/<id>/calibration` (revalidated on the server in original-video pixels, atomic all-or-nothing). Omitting `options.anchors` in `/analyze` uses this saved profile; an explicit list (including []) overrides it.",
    "A manual anchor whose frame is not on the analysis stride grid is skipped and logged (`adopted=false`, `applied_frame=null`, `skip_reason`), never applied to a different frame."],
  [("landmark catalogue", "GET /api/pitch/landmarks", ["pitch_m", "landmarks[0].name", "landmarks[0].label", "landmarks[0].x_m", "landmarks[0].y_m", "landmarks[0].group"]),
   ("saved manual calibration", "GET /api/videos/{video}/calibration", ["video_id", "coordinate_space", "video_width", "video_height", "pitch_length", "pitch_width", "pitch_dimensions_confirmed", "stride", "anchors", "checks", "updated_utc", "load_warning"]),
   ("calibration check", "POST /api/calibration/check", ["result.status", "result.confidence", "result.reasons", "result.warnings", "result.outliers", "result.rejected", "result.allows_metric", "result.n_inliers", "result.n_input",
                                                         "result.rmse_px", "result.loo_rmse_m", "result.spread", "result.pitch_dimensions_assumed", "result.confidence_note",
                                                         "explanation.headline", "explanation.details[0].level", "explanation.details[0].text", "explanation.can_place_positions", "explanation.can_measure_distance_and_speed",
                                                         "explanation.quality.landmarks_used", "explanation.quality.reprojection_error_px", "explanation.quality.cross_validated_error_m", "explanation.quality.pitch_area_covered",
                                                         "reprojection[0].name", "reprojection[0].clicked", "reprojection[0].fitted", "reprojection[0].error_px", "reprojection[0].outlier", "pitch_lines[0][0]"])]),
 "analytics": ("Statistics, heatmaps, passing, possession", [
    "Every statistic is `{kind, value, reason?}`: render `unavailable` (or `value == null`) as an em dash, NEVER as 0, and always show the kind.",
    "Per-player keys are `role:track_id` (e.g. `player:7`). Statistics are per TRACK identity, not per real player.",
    "Heatmap `grid` is `grid[y][x]` (68 rows x 105 columns at 1 m cells, sums to 1). `available=false` means no grid: show `reason`.",
    "Heatmap `scope` supports `team` (`team`), `player` (`role` + `id`) and `all` (all outfield players). `approx=1` opts into approximate positions; such a heatmap has `quality='approximate'` and `kind='low_confidence'`, never `measured`.",
    "Pass direction / progression need the `attack` query (`TEAM_1:1,TEAM_2:-1`); without it they are `unavailable`.",
    "Possession timeline bins with `shares=null` have no assigned time: draw a gap, not 50/50."],
  [("statistics", "GET /api/matches/{match}/stats", ["calibration.frames_processed", "calibration.calibrated_fraction", "calibration.approximate_fraction", "calibration.uncalibrated_fraction", "calibration.pitch_m", "calibration.pitch_dimensions_assumed",
                                                      "tracking.unique_track_identities.value", "tracking.unique_track_identities.kind", "ball.frames", "ball.detection_rate.value", "ball.detection_rate.kind",
                                                      "possession.summary.possession_share.kind", "possession.summary.assigned_fraction", "passes.count.kind", "passes.pass_completion.kind",
                                                      "teams.TEAM_1.heatmap.available", "teams.TEAM_1.shape.kind", "teams.TEAM_1.passing_network.kind", "teams.TEAM_1.pass_direction.kind", "teams.TEAM_1.unique_track_identities.value", "teams.UNKNOWN.unique_track_identities.value",
                                                      "separation.kind", "metric_catalog[0].name", "metric_catalog[0].kind", "legend.measured"]),
   ("player record", "GET /api/matches/{match}/stats", ["players.player:{pid}.role", "players.player:{pid}.track_id", "players.player:{pid}.team", "players.player:{pid}.observed_frames", "players.player:{pid}.calibrated_positions",
                                                         "players.player:{pid}.approximate_positions", "players.player:{pid}.distance_m.kind", "players.player:{pid}.speed.kind", "players.player:{pid}.speed_bands.kind",
                                                         "players.player:{pid}.identity_confidence.kind", "players.player:{pid}.observed_seconds.kind", "players.player:{pid}.identity_note"]),
   ("insights", "GET /api/matches/{match}/insights", ["insights[0].text", "insights[0].kind", "insights[0].source"]),
   ("heatmap", "GET /api/matches/{match}/heatmap?scope=team&team=TEAM_1", ["available", "kind", "quality", "reason", "label", "n_samples", "n_calibrated", "n_approximate_used", "n_excluded_approximate", "n_outside_pitch", "identities",
                                                                              "cell_m", "pitch_m", "pitch_dimensions_assumed", "notes", "peak_xy", "centroid_xy", "max_value", "zones.x_thirds_low_to_high", "zones.y_lanes_low_to_high", "grid[0][0]"]),
   ("passes", "GET /api/matches/{match}/passes", ["passes.count.kind", "passes.passes[0].team", "passes.passes[0].from_id", "passes.passes[0].to_id", "passes.passes[0].start_frame", "passes.passes[0].length_m", "passes.passes[0].kind",
                                                  "passes.passes[0].confidence", "passes.passes[0].flags", "passes.rejected_candidates", "passes.possession_changes", "passes.pass_completion.kind",
                                                  "networks.TEAM_1.kind", "networks.TEAM_1.value.nodes[0].id", "networks.TEAM_1.value.nodes[0].avg_xy", "networks.TEAM_1.value.edges[0].count", "direction.TEAM_1.kind", "include_low_confidence"]),
   ("possession", "GET /api/matches/{match}/possession?bins=4", ["possession.summary.possession_share.kind", "possession.sequences", "possession.notes", "timeline[0].start_frame", "timeline[0].end_frame", "timeline[0].start_s", "timeline[0].shares", "timeline[0].assigned_fraction"])]),
 "jobs": ("Analysis jobs (progress, pause, resume, cancel)", [
    "Poll `GET /api/jobs/<id>` (about every 700 ms) while `state` is `queued|running|paused|cancelling`; terminal states are `complete|cancelled|failed`.",
    "Only ONE job runs at a time (409 `busy`). After a page reload, find the active job through `GET /api/jobs`.",
    "`progress.percent` is null while the total frame count is unknown. `error.hint` is present for `model_missing`.",
    "A cancelled or failed job leaves nothing behind: no partial match is ever listed."],
  [("job", "GET /api/jobs/{job}", ["id", "kind", "state", "stage", "video_id", "match_id", "error", "progress.frames_done", "progress.frames_total", "progress.percent", "progress.frame_index", "progress.processing_fps",
                                    "progress.eta_s", "progress.elapsed_s", "warnings"]),
   ("job list", "GET /api/jobs", ["jobs[0].id", "jobs[0].state"])]),
 "system": ("System status, settings and real-detector honesty", [
    "`real_detection_available=false` -> show `real_detection_message` and `detector.hint` (exact install steps) and disable Start: the backend would answer 409 `model_missing`.",
    "`GET /api/prerun` (Stage 3.9) is the pre-run system check: `overall.state` is READY / READY_WITH_LIMITS / NOT_READY, every check is PASS / WARNING / FAIL with a `fix`; `?deep=1` also loads the YOLO model (slow). It never fails: a crashing probe becomes a FAIL entry.",
    "`test_detector_active=true` means a TEST-ONLY detector is injected: every analysis is flagged `synthetic`; the UI must show a permanent SYNTHETIC banner.",
    "Exact project identity strings are served in `app.identity` (4 lines)."],
  [("system", "GET /api/system", ["app.name", "app.version", "app.identity", "python", "platform", "opencv", "detector.available", "detector.reason", "detector.hint", "detector.gpu.cuda_available", "detector.gpu.device_name",
                                   "real_detection_available", "real_detection_message", "test_detector_active", "test_detector_message", "analysis_possible", "limits.max_upload_bytes", "allowed_extensions", "settings.device"]),
   ("pre-run check", "GET /api/prerun", ["generated_at", "app.name", "app.version", "deep", "overall.state", "overall.ui_available", "overall.summary", "counts.PASS", "counts.WARNING", "counts.FAIL", "groups[0].id", "groups[0].title",
                                           "groups[0].checks[0].id", "groups[0].checks[0].label", "groups[0].checks[0].status", "groups[0].checks[0].detail", "features[0].id", "features[0].status", "features[0].reasons", "log_file", "recent_problems"]),
   ("settings", "GET /api/settings", ["device", "tracker_backend", "default_stride", "pitch_length", "pitch_width", "pitch_dimensions_confirmed", "show_approximate_positions"]),
   ("match list", "GET /api/matches", ["matches[0].id", "matches[0].synthetic", "matches[0].display_name", "matches[0].created_utc", "matches[0].frames_processed", "matches[0].team_names"])]),
 "exports": ("Exports", [
    "JSON/CSV/annotated-MP4 are real downloads (`Content-Disposition: attachment`). Every export carries `data_provenance`; synthetic data is labelled in every row/field. Unavailable values export as EMPTY cells, never 0.",
    "The annotated MP4 is rendered by a job (`POST /annotated`), then downloaded; it is NOT guaranteed to play in a browser."],
  [("json export", "GET /api/matches/{match}/export.json", ["identity.application", "identity.developed_and_owned_by", "identity.supervision", "identity.copyright", "data_provenance", "synthetic_test_data", "notice", "metric_kinds", "match", "statistics", "insights", "passes"])]),
}


def resolve(obj, path):
    """Resolve 'a.b[0].c' (a literal key may contain ':'). Raises KeyError/IndexError/TypeError when the path does not exist."""
    cur = obj
    for part in path.replace("[", ".[").split("."):
        if part == "": continue
        if part.startswith("["):
            cur = cur[int(part[1:-1])]
        else:
            if not isinstance(cur, dict) or part not in cur: raise KeyError(part)
            cur = cur[part]
    return cur
