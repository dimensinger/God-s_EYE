# Observation alignment repair

Baseline source: db5d8b33f92b6e23fad4127bef03e3792a4c0c53. Video observations are unchanged: yyf7.5.MOV, original default camera fx=fy=1120, 527 processed frames, 263 accepted frames, CNN colors, no human-review cache.

Untouched full run: solved=false, 64 terminal candidates, last matched frame519; cached reproduction gave58 hits and408 reported skips (legacy double-counting),10.77seconds.

This change rotates all54 sampled stickers from anonymous model-body coordinates into physical Engine coordinates, using only unique observed center orientation; it preserves colors and UNKNOWN observations. Geometry D-row convention is converted once. Cached sigma cannot break orientation ambiguity. Known observed mask is transformed in the same operation; a second mismatched face filter is removed.

First-frame independent check: old mapping6/16 correct; new mapping19/21 correct. Previously retained U/B stickers improve6/16→16/16; five stickers on the face with hidden center are no longer discarded. The two real color mistakes remain unchanged. Synthetic tests cover all24 proper rotations with an independent integer-coordinate expected mapping.

Alignment-only full cached search reached frame209 then exposed the pre-existing NameError in the deep R/O retry (undefined fwd_states_np). Last accepted frame167. This crash is recorded separately and is not repaired in this commit. No solved claim; next iteration fixes that one variable independently.

Run commands and full logs are retained in the isolated task's experiments/run_cached_search.py and logs/{original_captured,alignment_only}.log; original cache is output/baseline_original_full. No manual restoration sequence or final state entered the alignment algorithm.
