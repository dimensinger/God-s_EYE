# Latest accepted pipeline

The single production implementation is `extensions/latest/cli.py`, exposed by `python run.py` and its identical alias `python run_latest.py`. Historical Top16 and statistical-color entry behavior is no longer selected by these commands; Git history preserves it.

## Supported configuration

The original acceptance host is Linux x86_64, CPU, at least four available CPU cores, with displayed video frames of **1080×1920**. A macOS ARM64 CPU port is also available; its correctness and timing must be reported separately from Linux (see the Mac section below). Other architectures and image sizes are rejected; there is no baseline fallback. The accepted camera calibration is focal length 14 mm / sensor height 24 mm; pass your actual calibration explicitly when different. Results with different video/calibration are not the original acceptance test.

Stages: L192 FP32 locator → neck_mild 320 keypoints → confidence50 effective observations → complete 8,695,003-member / 317,404-family frozen pose runtime in unwrapped mode → rank-one full5 physical acceptance → deferred 1280 segmentation with centered padding removed → existing CNN colors/angle contract → existing noise-tolerant beam search (width512/depth3). No final-state answer is used to rerank candidates.

## Install environments

The acceptance run uses separate Python 3.12 environments. Install the standalone latest-environment package lists below; the legacy environment requirements are not needed. Exact observed versions are recorded in `requirements-main.txt` and `requirements-pose.txt`; these are an environment record, not a claim that clean installation on every machine has been tested. PyTorch CPU wheels may require the official PyTorch CPU package index. Existing approved environments may be reused.

```sh
python3.12 -m venv .venv-latest-main
python3.12 -m venv .venv-latest-pose
.venv-latest-main/bin/python -m pip install -r extensions/latest/requirements-main.txt
.venv-latest-pose/bin/python -m pip install -r extensions/latest/requirements-pose.txt
```

`threadpoolctl` 3.7.0 is also included unchanged, with its BSD license, because the accepted isolated main environment used this exact module.

## Install external assets

The 33 KB color model is bundled at `models/color/small_color_cnn.onnx`, pinned to the Linux acceptance SHA256 `ac63e9fc86bd0e4e8b262c224315e03a49ca48b0bb104aff5a49ce79dc11f2f3`. The subsequent retrained model remains recoverable from commit 663328e; it is not the accepted default. Both entry names verify the bundled model against `repository_files`; external color copies are not selected. Other model weights, complete candidate arrays, native shared libraries and BFS tables stay external. Obtain the existing accepted project assets from their authorized owner/package; this repository does not download or regenerate them. Place every file at `<asset-root>/<path>` according to `asset_manifest.json`. The manifest lists exact sizes and content checksums. About 2.34 GB is required. `frozen_runtime/...` paths preserve the original project layout; `models/...` contains frontend, segmentation, native diagnostics and search resources. Truncated candidate arrays are rejected.

```sh
.venv-latest-main/bin/python run_latest.py --assets /path/to/assets --check-assets
```

A missing or changed file stops execution before any model loads. Native libraries are the accepted Linux x86_64 binaries; associated pose C++ sources are supplied for inspection. Rebuilt binaries require separate numerical validation and an explicitly reviewed asset manifest change, not bypassing checks.

## Run a new video

```sh
.venv-latest-main/bin/python run_latest.py /path/to/video.MOV \
  --assets /path/to/assets \
  --pose-python .venv-latest-pose/bin/python \
  --scramble "YOUR INITIAL SCRAMBLE" --s0-frame 0 \
  --focal-mm 14 --sensor-h-mm 24 \
  --output output/my-latest-run
```

The initial scramble is mandatory and comes from the caller. No benchmark scramble or expected answer is embedded in defaults. Use a fresh output directory. The optional `--frame-manifest` verifies video bytes and every decoded timestamp when reproducing an exact test. `--check-only` checks host inputs/dependencies but does not establish successful pose inference.

Outputs include `rank0_moves.txt`, `search_result.json`, per-frame data, timing summaries, source identity records and worker logs. A sibling `<output-name>.runtime-*` directory retains the exact resolved configuration, copied frozen source, external-asset links, caches and offline event log. It is created locally at runtime; no machine-specific symlinks are shipped in Git. These outputs can contain video-derived information and local paths; review them before sharing.

The original bbox mask fallback for a genuine segmentation miss is retained and recorded. Missing model files or runtime failures never trigger an old-pipeline fallback. Python network audit checks and official runtime telemetry disable calls are retained; Python checks are not claimed to cover all native networking.

## Mac ARM64 local run

Use Python 3.12 and Xcode command-line tools with **separate** main and pose environments. Their NumPy versions intentionally differ, as in Linux acceptance:

```sh
python3.12 -m venv .venv-latest-mac-main
python3.12 -m venv .venv-latest-mac-pose
.venv-latest-mac-main/bin/python -m pip install -r extensions/latest/requirements-macos-main.txt
.venv-latest-mac-pose/bin/python -m pip install -r extensions/latest/requirements-macos-pose.txt
.venv-latest-mac-main/bin/python scripts/benchmark_latest_macos.py \
  --assets output/latest_original_assets_20261021 \
  --pose-python .venv-latest-mac-pose/bin/python \
  --output output/yyf_macos_new_benchmark --runs 3
```

The 2026-10-21 complete Mac run passed: 527 source frames, 225 accepted observations, 83 raw moves and 54/54 solved, with the unchanged beam512/depth3 configuration. Restoring the color model alone was insufficient; matching main/pose dependency versions was necessary in this comparison. See `test/latest_integration/LINUX_MAC_PARITY_20261021.md`. This supersedes the earlier Python3.11 single-environment 48/54 result, which remains documented rather than relabeled.

The asset directory must contain the original 42 verified files from both supplied packages. On Mac the launcher first verifies these originals, then builds six Mach-O libraries into the fresh runtime directory from checked-in sources, without changing any original binary or array. `macos_build.json` records compiler, flags, source and output hashes. Compilation disables fast-math and floating-point contraction. The existing native polish comparison passed eight cases; full Linux/Mac numerical parity is not claimed.

Mac has no Linux CPU-affinity binding. The metadata records null affinity, requested library thread limits and actual thread counts. OpenCV's GCD build can report the host CPU count despite a four-thread request. This is not a controlled four-core comparison against Linux. Host shared-memory access is needed by OpenMP; a restrictive execution sandbox may reject initialization.

The benchmark runs full fresh-process inference and search serially. It records elapsed time even when replay fails to solve; `status=FAIL` and `correct=false` distinguish accuracy failure from successful execution. The reference is used only after inference for comparison, never to select a candidate. Output caches are new per run; these timings include cold JIT/native construction and are not a persistent-service steady-state benchmark. See `test/latest_integration/MAC_BENCHMARK_PLAN.md` and the dated results for limitations.

## Dependency trace

`cli.py` verifies assets and copies `frozen_runtime` → `tools/run_video_formal.py` uses existing `core` host modules → `tools/inference_backend.py` launches `tools/worker/worker.py` → `new_runtime.py` installs frozen family runtime, angle patches, full5 acceptance and complete assets. A separate diagnostics process uses the existing `extensions/video_top16` matching code. The host installs deferred segmentation and then calls the unchanged temporal search. `asset_manifest.json` records every frozen source file and required external asset. Frozen sources retain their original bytes, including mixed line endings, to preserve identity checks; `.gitattributes` disables automatic newline conversion for these files.
