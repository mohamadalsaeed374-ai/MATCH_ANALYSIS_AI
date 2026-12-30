# MATCH ANALYSIS AI - frontend architecture

Developed & Owned by Mohammed Alsaeed | Supervised by Eng. Hasan Hajjar

Vanilla ES modules, no build step, no external resources (works offline). Served by the Flask app (`src/web/app.py`) from `templates/index.html` and `static/`.
**Status: Stage 3.2-3.7 built (synthetic data only).** Every sidebar section has a real view; `notice.js` remains only as the fallback for a section that is not registered. See `DEVLOG.md` for exact verification status.

## Layout
```
templates/index.html          static shell: sidebar (exact identity), topbar, banner slot, <main id="view">, status bar
static/css/tokens.css         design tokens (colours, radii, spacing, fonts)        layout.css   page grid, sidebar, bars
static/css/components.css     panels, buttons, chips, kind badges, metrics, states   views.css    view-specific styles
static/js/main.js             entry: store -> chrome (match picker, chips, banners, status bar) -> router
static/js/core/               routes (data), dom (safe builder), icons, kinds, colors, format (pure), api, store, router, charts (pure geometry + SVG)
static/js/components/         states (loading/empty/error/unavailable), metric (kind badge + em-dash rule), panel, banners, toast
static/js/views/              overview, about, video (upload, jobs, calibration, synced playback), tracking, ball, tactical, heatmaps, possession, passing, players, reports, settings, readiness (Stage 3.9 pre-run check), notice (fallback only)
```

## Rules the code enforces (and tests check)
1. **Unavailable is an em dash, never zero.** `format.metricDisplay()` turns any record with `kind: unavailable`, `value: null` or a missing record into `—` plus the reason; a REAL zero stays `0`.
2. **Every number shows its evidence level**: MEASURED / ESTIMATED / LOW CONFIDENCE / UNAVAILABLE (`components/metric.js`).
3. **Data reaches the DOM only as text nodes** (`core/dom.js`). `innerHTML`, `eval`, inline scripts and inline handlers are forbidden; the CSP (`script-src 'self'`) enforces it in the browser.
4. **Colours are identical to the Python overlay renderer** (`core/colors.js`; a test compares them).
5. **Only one source of URLs**: `core/api.js` (`endpoints`). Mutating requests always send `X-MAI-Client: 1`.
6. **Stale responses never win**: `core/store.js` ignores answers to an older match selection. The video player also guards async overlay loads and async `currentTime` seeks with monotonic sequence tokens (`renderSeq`, `seekSeq`) inside `components/synced_player.js`, and `views/heatmaps.js` ignores older heatmap responses with `reqSeq`.
7. **Synthetic data is always labelled** (banner, chip, picker label).
8. **The media DOM is persistent (Stage 4.2A invariant).** In `views/video.js`, `playbackHost` (and its parent panel) and the calibration `calImg` / `calCanvas` hosts are created once per view mount and are never passed through `mount()` (which calls `replaceChildren`). `syncPlayer()` re-mounts `SyncedPlayer` only when `playerMountKey({matchId, meta, videoMeta})` (from `core/video_utils.js`) changes — i.e. the selected match or underlying video identity changed, never because an object reference, polling tick or analysis payload changed. Controls in `SyncedPlayer` update their values in place (`refreshControls`) and never rebuild an active slider/number input.
9. **Idle polling is silent.** `store.js` guards against overlapping `startPolling` ticks (`inFlight`) and emits `'job'` / `'jobs'` only when that slice actually changed, so a running job's status polls cannot cause unrelated views to rebuild.
10. **Manual calibration coordinates are ORIGINAL video pixels.** Clicks convert canvas position -> preview image ratio -> original `video_width`/`video_height` via `ratioToVideoPoint`. The server receives `image_width`/`image_height` equal to the original video dimensions on Check fit and Save. Per-frame drafts (`Map` keyed by source frame index, snapped to the stride grid via `snapProcessedFrame`) are kept in memory until Save; while the saved profile is loading (`data-loading="true"`), new clicks are refused with an explanation so a late profile fetch cannot overwrite clicks. Save is enabled only after the current fit passes `usable`; Save PUTs the complete merged anchor list atomically and adopts the server's saved copy only on HTTP success.
11. **Approximate honesty.** Tactical drawing and counts filter `approximate` points/trails when `show_approximate_positions` is off (`visibleTacticalPoints` in `core/pitch_draw.js`). Heatmaps view offers `team`, `player` and `all` scopes plus the include-approximate toggle and displays an explicit `APPROXIMATE` warning chip whenever the response `quality` is `approximate`.

## Adding a section (Stage 3)
Create `static/js/views/<name>.js` exporting `default { mount(root, ctx) -> cleanup? }`, point its entry in `core/routes.js` at it (`stage: 3`), add the endpoint calls to
`core/api.js`, and read shared data from `ctx.store`. The router provides lazy loading, an error boundary and cleanup.

## Tests
```
python -m unittest tests.test_frontend_foundation tests.test_browser_foundation     # static checks + real Chromium (Playwright; skipped if unavailable)
node --test tests/js/*.test.mjs                                                       # pure-logic unit tests
```
Browser tests use a TEST-ONLY synthetic detector; they verify the interface, not football accuracy.
