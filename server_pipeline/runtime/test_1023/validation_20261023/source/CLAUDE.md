# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository

Single git repo (branches `main` + `color-aware-solver`, remote `origin` = `https://github.com/dimensinger/God-s_EYE.git`). Currently on `color-aware-solver`.

`Vedio_beam_search/` was subtree-merged in May 2026 then its contents were migrated into `core/beam_core/`, `core/engine/`, and `scripts/`. The old directory is now empty (files staged for deletion in working tree). The pre-merge standalone copy at `/Users/tcy/Documents/God_s_EyE/Vedio_beam_search.legacy_repo/` is rollback insurance — do not edit it.

## Setup

```bash
source /opt/anaconda3/etc/profile.d/conda.sh && conda activate cube_visualization
# python 3.11, ultralytics 8.4.48, torch 2.2.2, Apple MPS
```

`data/` (except `.gitkeep`), `models/`, and `*.pt`/`*.onnx`/`*.engine` are gitignored.

## Commands

All run from repo root under `cube_visualization`:

```bash
# Unified entry point: preprocessing → beam search → visualization MP4
python run.py <video_path> [--scramble SCRAMBLE] [--output-dir DIR] [--s0-frame N]
# Skip steps: --skip-preprocess, --skip-beam-search, --skip-visualize
# Human review mode (default on): disable with --no-review

# E2E pipeline benchmark (A→B→C→D, 3 frames)
python test/test_pipeline_benchmark.py

# Module C standalone (color-aware solver)
python test/positionSolve/test_color_aware_solver.py

# Module C simulation regression (24 scenes, 72 trials, target ≥90% pass)
python test/positionSolve/test_pose_simulation.py

# Mask refinement debug tool (4-panel grids)
python test/positionSolve/test_mask_refine_tool.py
```

All scripts run from repo root. `core` is a top-level package — `sys.path` injection adds repo root.

## Architecture: A→B→C→D pipeline

Four modules in fixed linear order, each mutating a `FrameObservation` bus (`core/types.py`). Add a new module by subclassing the ABC in `core/interfaces.py` — never change the bus contract ad-hoc.

```
image → A: YOLODetector        → cube_bbox, centers_2d, corners_2d
       → B: YOLOCubeSegmenter  → cube_mask
       → C: PnPGeometrySolver  → rvec, tvec, axis, theta1_deg, theta2_deg  (calls refine_cube_mask)
       → D: BitboardSynthesizer → colors_array (len 54), cube_state {state_1,2,3, thetas}
```

**Branch context**: on `color-aware-solver` (current branch), Module C calls `solve_pose_color_aware` from `core/modules/geometry_pnp_color.py`. On `main`, it calls `solve_pose_v1` from `core/modules/geometry_pnp.py`. Return shapes are identical — drop-in compatible.

Module C (`geometry_pnp_color.py`) key design:
- Color-driven symmetry breaking: Mahalanobis classification of center keypoints collapses 4×90° ambiguity
- Colored-center PnP replaces SO(3) coarse search
- Three-axis polling: runs LM once per axis ∈ {x,y,z}, each optimizing 2 θ parameters
- Depends on Mahalanobis params from `test/color_analysis/mahal_params.json`

Module D (`bitboard_synthesizer.py`) two stages:
1. Per-facelet k-means k=2 (no palette pre-filtering)
2. Cross-facelet adaptive clustering → 6×6 Hungarian → face→color layout → 6×9 Hungarian

## Key conventions

- **Color IDs**: 0=White, 1=Yellow, 2=Green, 3=Blue, 4=Red, 5=Orange, 7=UNKNOWN
- **Coordinate convention**: +Z=White(U), -Z=Yellow(D), +Y=Red(R), -Y=Orange(L), +X=Green(F), -X=Blue(B). Half-side = 1.5.
- **YOLO class order**: 0=cube, 1=center, 2=vertex. center/vertex boxes are ~12×12px — use their centroids, not boxes.
- **Docstrings**: Chinese (keep the style when editing)
- **`color_extractor.py`** is a dead stub — do not use or "fix"
- **`core.beam_core`** and **`core.engine`** import `core.utils.cube_model`. Renaming `FACE_NORMALS`, `FACELET_TO_FACE`, or the 0–53 facelet ordering will break them.

## Temporal beam-search (core/beam_core, core/engine)

Consumes per-frame `FrameObservation` PKL files and runs beam search over 19-action move sequences (12 face turns + 6 slice moves M/E/S + None) to denoise temporal cube-state estimates.

Key modules:
- `core/engine/cube_state.py`, `core/engine/move_tables.py` — bitboard move engine
- `core/beam_core/beam_search.py` — state expansion + scoring + pruning. Body-frame facelet ranges hardcoded (`FACE_RANGES`, `FACE_START`, `GEO_FACE_OF_CENTER`).
- `core/beam_core/action_space.py` — 19-action space with M/E/S slice move resolution
- `core/beam_core/bidirectional_search.py` — bidirectional C6↔C3 hash collision search
- `core/beam_core/solver.py` — `run_table_search()`: main entry called by `run.py` step 2
- `core/beam_core/cube_solver.py` — Kociemba solver wrapper (fallback when beam search fails)
- `core/beam_core/errors.py` — `ExecutionFailedError`, `TrackingLostError`, `SolutionFailedError`
- `core/beam_core/state_sync.py` — frame↔state alignment via Kabsch
- `core/beam_core/pipeline_runner.py` — batch runner that wraps A→B→C→D per frame
- `core/beam_core/visualizer.py` — `draw_unfolded_net`, `COLOR_BGR` dict, `FACE_NAMES` list

### run.py — unified entry point

`run.py` orchestrates three steps:

1. **`step_preprocess`** — 3-phase adaptive sampling (coarse stride=30 → gap-filling → exhaustive sweep), then A+B in batches and C+D in `ProcessPoolExecutor`. Output: `output/<run>/f{frame_id}_data.pkl` + `frame_index.txt`.

2. **`step_beam_search`** — calls `run_table_search()` with optional human review callback. Theta-based frame reliability gate: `max(|θ₁|,|θ₂|) < 12°` + corner residual vRMS < 25.0.

3. **`step_visualize`** — 3-panel MP4 (video | keypoints/wireframe/net | solution path).

Each PKL contains: `frame_id`, `rvec`, `tvec`, `axis`, `theta1_deg`, `theta2_deg`, `colors_array` (len 54), `centers_2d`, `corners_2d`.

**K matrix convention**: PKL fields were produced with `camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)` derived from actual video resolution at runtime. Any visualization consuming PKL files must use the same K derivation — mismatched K causes wrong projection.

**Note**: `run.py` currently uses `cv2.VideoCapture(video_path, cv2.CAP_AVFOUNDATION)` for video I/O. `core/utils/video_reader.py` provides a PyAV-based `VideoReader` with HLG→SDR conversion for iPhone HEVC 10-bit footage, but it is not yet integrated into `run.py`.

### Scripts (scripts/)

All auxiliary scripts live under `scripts/`. Run from repo root, not from within `scripts/`.

| Script | Purpose |
|--------|---------|
| `scripts/video_final_visualizer.py` | Production 3-panel video (video | keypoints/wireframe/net | solution path) |
| `scripts/video_visualizer.py` | Older demo (58-frame limit, superseded) |
| `scripts/video_simple.py` | Minimal overlay without beam-search annotations |
| `scripts/demo_adaptive_beam.py` | Adaptive beam search entry point |
| `scripts/beam_search_preprocess_batch.py` | Legacy batch preprocessing (hardcoded to `finaltest.MOV`) |
| `scripts/patch_axis_theta.py` | Re-runs Module C on existing PKL to add axis/theta fields |
| `scripts/build_c3_table.py` | Builds C3 BFS table (depth≤3) for backward expansion |
| `scripts/review.py` | Human review callback for `run.py` (interactive frame re-solve) |
| `scripts/rebuild_diagnostics.py` | Regenerate diagnostic JPGs from existing PKL files |
| `scripts/save_frame_data.py` | Dump single-frame PKL from video |
| `scripts/fix_facelet.py` | Facelet color correction utility |

### BFS tables (`models/bfs_tables/`)

Precomputed BFS tables used by bidirectional search:
- `bfs_states.npy` / `bfs_parents.npy` / `bfs_depth.npy` — C6 forward table (depth≤6, ~5.9M states)
- `bfs_c3_states.npy` / `bfs_c3_parents.npy` / `bfs_c3_depth.npy` — C3 backward table (~3K states)
- `bfs_index.pkl` / `bfs_c3_index.pkl` — state→index lookup dicts

### Other directories

- `test_Vedio/` — Single-frame diagnostic scripts for video testing (HLG→SDR verification, facelet area survey, color extraction)
- `Vedio/` — Test footage (currently `test_Vedio/单手.MOV`)
- `archive/` — Historical artifacts from the pre-migration `Vedio_beam_search/` era (diag_scripts, logs, outputs, prompts). Do not edit; reference only.
- `doc/` — Issue notes (e.g., `frame36_issue.md`)

### Test files

- `test/test_pipeline_benchmark.py` — E2E A→B→C→D, 3 frames
- `test/test_e2e_bitboard.py` — Same 3-frame test calling modules manually
- `test/positionSolve/test_color_aware_solver.py` — Module C standalone
- `test/positionSolve/test_pose_simulation.py` — Module C simulation regression (24 scenes, 72 trials)
- `test/single_test/` — Single-frame test scripts
- `test/color_analysis/` — Mahalanobis color params (feeds Module C color-aware + Module D)
- `test/color_separation_study/` — R/O separation study (a*−b* classifier + L* fallback, 96.63% accuracy)

## Video I/O and HLG

`core/utils/video_reader.py` provides a PyAV-based `VideoReader` class with automatic HLG→SDR conversion for iPhone footage (HEVC 10-bit + BT.2020 + HLG). API is compatible with `cv2.VideoCapture` subset: `read()`, `get()`, `set()`, `release()`.

- `_needs_conversion` triggers when `color_trc==18` (HLG) AND `color_primaries==9` (BT.2020) AND 10-bit pixel format
- Conversion: YUV→RGB→float32→BT.2100 HLG EOTF inverse→BT.2020→BT.709 gamut mapping→soft clip→BT.709 OETF→BGR
- SDR video falls through to `frame.to_ndarray(format='bgr24')` — equivalent to cv2

**Current state**: `run.py` and `scripts/` still use `cv2.VideoCapture(video_path, cv2.CAP_AVFOUNDATION)`. On macOS, `CAP_AVFOUNDATION` appears to handle HLG correctly for most footage. `VideoReader` is available but not yet integrated into the production pipeline.

## New modules (not in parent CLAUDE.md)

- `core/modules/classifier_red_orange.py` — a*−b* classifier + L* fallback for R/O disambiguation. 96.63% accuracy (178 samples, 9 video sources). Use when Module D's clustering conflates red with orange.
- `test/color_separation_study/` — Formal R/O separation study (`study_red_orange.py`, `study_round2.py`, `study_Lstar.py`). Outputs: `outputs/report.json`.
