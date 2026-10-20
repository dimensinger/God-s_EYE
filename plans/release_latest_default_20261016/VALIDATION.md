# Release validation — 2026-10-16

PASS on a fresh source-copy runtime with the original video decoded from scratch. No previous observations or predicted candidates were reused. Reference moves were opened only after outputs completed and were frozen.

- 527 source frames; 225 accepted observations
- 54/54 solved facelets, independently replayed
- 83 raw moves → 72 normalized moves, exact accepted-reference match
- 527/527 exact matches for raw records, effective records, masks, colors and acceptance decisions versus the accepted four-thread runtime
- Actual segmentation input [1,3,1280,736], CPU execution, four-thread host and worker settings
- All 43 external asset files verified; all 80 frozen source/config files retain original bytes
- Seven lightweight release tests passed; no missing source entries in Git index; whitespace check passed with byte-preservation attributes

Fresh-run wall time was 360.092 seconds, including cold compilation; this is a portability/quality check, not a controlled performance comparison with the previous 321.606-second measurement.

During preparation, cold compilation exposed legacy imports resetting the Numba thread environment to one. The wrapper now restores four after initialization, preserving solver mathematics. A separate attempt was interrupted by the execution service at frame286; its incomplete output is excluded. The final fresh attempt completed without runtime exceptions.

Legacy run.py and core files are unchanged. README recommends run_latest.py. Linux x86_64, portrait1080×1920 is the validated scope; other platforms require separate validation. Installation from a clean package environment was not tested.
