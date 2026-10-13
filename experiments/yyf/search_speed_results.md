# Pure cached-search speedup

The frozen a568e79 score-ranked search is the reference. Same 263 automatic
observations, beam=512, max_depth=3, steps_per_move=5.0, action_cost=1.0 and fps=60.
No image/model runtime is imported: an import gate forbids torch, onnxruntime,
ultralytics, openvino, colour and av. This work does not restart the blocked
frontend experiment.

The cProfile run identified repeated `max(pool)` scans as the dominant Python
cost: 225,688 max calls, 19.099 profiled seconds, approximately 116 million
lambda/generator invocations. Profiled timings are diagnostic, not speed claims.

Replacing only the pool's worst-rank maintenance with a bounded lazy heap leaves
all rank, score, state deduplication and traversal rules unchanged. Six new tests
include 96 brute-force-oracle comparisons, B512, ties, eviction/reentry and stale
heap compaction; 22 relevant tests pass.

An exclusive-window unprofiled baseline took 17.578838 seconds. Three
heap runs took 9.860703, 10.837266 and 9.976651 seconds (median 9.976651;
1.762x speedup, 43.2% less time against the one same-window baseline). Every one of the 512 candidates,
including complete paths, costs, states and per-observation traces, is identical
to the frozen successful output. The score-rank-zero 87-quarter-turn path still
independently restores all 54 stickers. Only one unprofiled baseline was measured in this window; these are
per-video run durations, not per-frame p95 estimates.

The initial profile's JSON fingerprint check used integer action_cost=1 rather
than the original float1.0, making JSON `0` vs `0.0` hashes differ despite numeric
equality. The benchmark configuration was corrected to exactly match the source;
the subsequent unprofiled baseline and heap runs all pass exact fingerprints.
This harness correction does not alter any search data or scoring.

Measurements exclude table loading, parsing the reference result and output
serialization. Complete benchmarks, hashes and import lists are preserved in the
experiment workspace. No endpoint reward, GT sequence or completion solver was
added. No remote push.

## Exact uint8 validation fast path

The next hotspot was 134,151 calls to `_colors`, mostly validation of already
uint8 replay states. For a correctly shaped unsigned-byte state, `max <= 5` is
equivalent to membership in 0..5. All other dtypes and observation arrays keep
the original membership test; copying and errors are preserved. Thirty tests
pass, including exhaustive 256-byte values in state/observation modes.

A second coordinated window ran heap-only, optimized x3, then
heap-only: 10.413401; 8.269185, 7.928421, 8.482060; 9.861448 seconds. Every run
passes all 512 candidate fingerprints and independent rank-zero 54-cell replay.
The final median is 8.269185 seconds, 2.126x faster (53.0% less time) than the
17.578838-second original baseline. The first heap-only run overlapped a peer
0.706-second geometric check and is excluded from formal speed comparisons.
Against the uncontaminated following heap-only run (9.861448 seconds),
the validation fast path saves a further 16.1%.

For the three final runs, sequential per-observation search-step p95 values
are 49.350, 47.876 and 49.442 ms, n=263 in each run; all observations scored.
These timings exclude cache iteration/alignment and final whole-path replay.
They are not frontend-stage timings. Total search timings include these costs.
The whole-path and per-transition replay checks remain enabled.

No additional parameter tuning was performed. Profiling, repeated benchmark
results and source digests are included in the small incremental delivery.

Timing correction: peer file timestamps put its brief computation at
23:14:36.068–23:14:36.808 UTC, inside the first heap-only run. The final
optimized three runs and the trailing heap-only run occurred afterwards.
The original baseline and first heap benchmark window are unaffected.
