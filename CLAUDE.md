# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
source /opt/anaconda3/etc/profile.d/conda.sh && conda activate cube_visualization
# python 3.11, ultralytics 8.4.48, torch 2.2.2, Apple MPS
```

`data/` (except `.gitkeep`), `models/`, and `*.pt`/`*.onnx`/`*.engine` are gitignored.

## Test commands

All run from repo root under `cube_visualization`:

```bash
# E2E pipeline benchmark (A→B→C→D, 3 frames)
python test/test_pipeline_benchmark.py

# Module C standalone (color-aware solver)
python test/positionSolve/test_color_aware_solver.py

# Module C simulation regression (24 scenes, 72 trials, target ≥90% pass)
python test/positionSolve/test_pose_simulation.py

# Mask refinement debug tool (4-panel grids)
python test/positionSolve/test_mask_refine_tool.py

# Vedio_beam_search — MUST run from within Vedio_beam_search/ (sys.path injection)
cd Vedio_beam_search
python script/init_verify.py              # single-frame validation
python script/video_visualizer.py         # full 58-frame demo MP4
cd ..
```

Vedio_beam_search scripts **must** be run from inside `Vedio_beam_search/` — the `sys.path` injection uses `parents[2]` to reach the perception root.

## Architecture: A→B→C→D pipeline

Four modules in fixed linear order, each mutating a `FrameObservation` bus (`core/types.py`). Add a new module by subclassing the ABC in `core/interfaces.py` — never change the bus contract ad-hoc.

```
image → A: YOLODetector        → cube_bbox, centers_2d, corners_2d
       → B: YOLOCubeSegmenter  → cube_mask
       → C: PnPGeometrySolver  → rvec, tvec, theta1_deg, theta2_deg  (calls refine_cube_mask)
       → D: BitboardSynthesizer → colors_array (len 54), cube_state {state_1,2,3, thetas}
```

**Branch context**: on `color-aware-solver` (current branch), Module C calls `solve_pose_color_aware` from `geometry_pnp_color.py`. On `main`, it calls `solve_pose_v1` from `geometry_pnp.py`. Return shapes are identical — drop-in compatible.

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
- **Vedio_beam_search** imports `core.utils.cube_model` via `sys.path` injection. Renaming `FACE_NORMALS`, `FACELET_TO_FACE`, or the 0–53 facelet ordering will break it.

## Vedio_beam_search — temporal beam-search state estimator

Lives inside this repo at `Vedio_beam_search/` (git subtree, original 3-commit history preserved). Consumes per-frame `FrameObservation` and runs beam search over move sequences.

Key modules:
- `engine/cube_state.py`, `engine/move_tables.py` — bitboard move engine
- `beam_core/beam_search.py` — state expansion + scoring + pruning. Body-frame facelet ranges hardcoded (`FACE_RANGES`, `FACE_START`, `GEO_FACE_OF_CENTER`).
- `beam_core/action_space.py` — **19-action space**: 12 face turns + 6 slice moves (M/E/S) + None. Slice moves auto-resolved to outer-move sequences (+ global rotation metadata for Kabsch alignment).
- `beam_core/bidirectional_search.py` — bidirectional beam search: forward C6 table + backward C3 table, hash collision to exceed 6-step depth limit. Column-on-demand optimization avoids building full (M,54) matrices.
- `beam_core/cube_solver.py` — Kociemba solver wrapper (fallback when beam search fails)
- `beam_core/errors.py` — `ExecutionFailedError`, `TrackingLostError`, `SolutionFailedError`
- `beam_core/state_sync.py` — frame↔state alignment via Kabsch
- `beam_core/pipeline_runner.py` — batch runner that wraps A→B→C→D per frame
- `beam_core/visualizer.py` — `draw_unfolded_net`, `COLOR_BGR` dict, `FACE_NAMES` list

Video: `Vedio_visualization/IMG_1106.MOV` (gitignored, symlinked from legacy repo).

### PKL preprocessing pipeline

`script/beam_search_preprocess.py` is the main entry point for generating per-frame PKL files. It samples frames from `finaltest.MOV` at intervals, runs A→B→C→D, and saves valid observations to `output/test3/f{frame_id}_data.pkl`. Uses `ThreadPoolExecutor(max_workers=2)` to run detector and segmenter in parallel.

Each PKL contains: `frame_id`, `rvec`, `tvec`, `axis`, `theta1_deg`, `theta2_deg`, `colors_array` (len 54), `centers_2d`, `corners_2d`.

**K matrix convention**: All PKL fields (rvec/tvec/keypoints) were produced with `camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)` = `[[1170, 0, 1920], [0, 1170, 1080], [0, 0, 1]]`. Any visualization consuming these PKL files must use the same K matrix and scale 2D results to the display resolution. Mismatched K matrices cause wrong wireframe/keypoint projection.

- `script/video_final_visualizer.py` — production 3-panel video (video + keypoints/wireframe + unfolded net + solution path). Consumes PKL files from `output/test3/`.
- `script/video_visualizer.py` — older 3-panel demo (58-frame limit, replaced by `video_final_visualizer.py` for production).
- `script/patch_axis_theta.py` — utility that re-runs Module C on existing PKL files to add `axis`/`theta1_deg`/`theta2_deg` while preserving `colors_array`/`centers_2d`/`corners_2d`. Passes original `rvec`/`tvec` as initial guess.
- `script/build_c3_table.py` — builds C3 (corner) BFS table (depth≤3, ~3K states) for backward expansion in bidirectional search.

### BFS tables (`output/test2/`)

Precomputed BFS tables used by bidirectional search:
- `bfs_states.npy` / `bfs_parents.npy` / `bfs_depth.npy` — C6 forward table (depth≤6, ~5.9M states)
- `bfs_c3_states.npy` / `bfs_c3_parents.npy` / `bfs_c3_depth.npy` — C3 backward table (depth≤3, ~3K states)
- `bfs_index.pkl` / `bfs_c3_index.pkl` — state→index lookup dicts

### Test files

- `Vedio_beam_search/test/test_bidirectional_perf.py` — bidirectional search performance benchmark (compares v1/v2, scaling tests)
- `Vedio_beam_search/test/bidirectional/test_bidirectional.py` — bidirectional search integration tests

## New modules (not in parent CLAUDE.md)

- `core/modules/classifier_red_orange.py` — a*−b* classifier + L* fallback for R/O disambiguation. 96.63% accuracy (178 samples, 9 video sources). Use when Module D's clustering conflates red with orange.
- `test/color_separation_study/` — formal R/O separation study (`study_red_orange.py`, `study_round2.py`, `study_Lstar.py`). Outputs: `outputs/report.json`.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---




