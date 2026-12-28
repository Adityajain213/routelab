# RouteLab

RouteLab searches CityFlow v2 camera feeds for a vehicle pictured in an uploaded photo. The dashboard shows probable camera sightings, candidate Re-ID and color scores, ground-truth comparison views, and corridor pipeline metrics.

## Run locally

Use Python 3.10 or newer. Install dependencies from the extracted project root.

```powershell
python -m pip install -r requirements.txt
.\Start-RouteLab.ps1 -Dataset "D:\dataset" -Port 8000
```

Open the dashboard at `http://127.0.0.1:8000/app/`. The CityFlow videos and detection text files are external to this archive. Use the CityFlow root containing the `train`, `validation`, and `test` directories. ResNet-50 ImageNet weights must be cached by torchvision or downloadable on first use. The YOLO weights (`yolov8n.pt`) are bundled.

On other platforms, set `CITYFLOW_DATASET_ROOT` and run `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` from the project root. The catalog is rebuilt automatically when `SEARCH_CACHE_VERSION`, dataset root, or time origin changes.

## Configuration and behavior

- `ROUTELAB_CATALOG_EPOCH` sets the offset-aware timestamp for CityFlow's relative offsets. The default is `2026-09-23T10:00:00+05:30`.
- `ROUTELAB_MAX_UPLOAD_BYTES` sets the photo size limit (default 10 MiB).
- Road routing uses OSRM (`https://router.project-osrm.org`) by default or OpenRouteService when `ORS_API_KEY` is set. Set `ROUTELAB_OSRM_URL` to an empty string to disable OSRM and use the straight-line fallback.
- All multi-camera CityFlow annotations are imported into the `ground_truth_routes` SQLite table (`source="cityflow_dataset_gt"`), while curated sample vehicles (`source="cityflow_annotations"`) are held out of transition-graph fitting.
- Successor searches use a per-edge p90-derived forward window with a 90-second floor (`successor_window_seconds = 90`). Next-camera scanning skips frames prior to the previous sighting time (`+0.05 s` and strictly `dt > 0` for all directed camera edges), and `select_directed_successors()` orders downstream cameras by empirical outgoing motion alignment without hard-vetoing branches.
- Candidate scoring combines deep Re-ID cosine similarity (`0.70`) and advisory HSV+Lab color histogram similarity (`0.30`). Start acceptance requires Re-ID `>= 0.55` (start rescue: `reid >= 0.48`, `color >= 0.80`) and continuation requires Re-ID `>= 0.64` (color rescue: `reid >= 0.55`, `color >= 0.85`, `0.65 * reid + 0.35 * color >= 0.66`). Downstream hops also update branch-local per-hop anchor embeddings (`0.70 * query + 0.15 * prev_anchor + 0.15 * accepted_hop`).
- Tight vehicle query crops that fail raw YOLO detection retry with border-padded query crop detection (`QueryImageDetector.detect_padded`).
- The search budget is 1,200 seconds and 4,800 sampled frames, with 240 global / 60 per-camera native-rate (`10 fps`) recovery frames. Identical `(image_hash, starting_camera_id, gt_vehicle_id, cache_version)` queries reuse completed cached results.

## Verify

From the project root, run:

```powershell
python -m unittest discover -s backend/tests -v
```

Tests requiring external CityFlow videos (`test_honda_route.py`, `test_reliability.py::test_vehicle_250_four_frame_sighting_has_independent_recovery_window`, `test_catalog_regressions.py::test_references_match_raw_annotation_first_appearances`) skip automatically when the external video dataset is unavailable. Run against a copy of `backend/data/routelab.sqlite3` if preserving prior query history matters.

## Known limitations and notes

- The shipped `backend/data/routelab.sqlite3` catalog contains `65` cameras, `65` feeds, `206` directed edges (`163` learned + `43` geographic estimates), and `666` ground-truth routes (`646` dataset + `20` curated references).
- Previously completed `v13`–`v16` query rows (including historical `sample 663` failures prior to `v17`) are retained for history display and are not reused as cache hits under `SEARCH_CACHE_VERSION = "v17-order-dir-clean"`.
- `GET /api/v1/queries/{query_id}` persists an expired orphaned `queued`/`running` timeout as `"failed"` in SQLite when no search is active.
- Visual search uses a pretrained ImageNet ResNet-50 backbone (`get_reid_extractor`) without CityFlow-specific fine-tuning, and long multi-camera beam searches may terminate on frame or time budgets (`BUDGET_EXHAUSTED`) depending on hardware throughput.

Camera calibration is in `backend/data/camera_calibration.json`. Search, scoring, and topology defaults are in `backend/app/config.py`.
