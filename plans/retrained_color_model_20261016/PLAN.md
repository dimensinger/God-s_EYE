# Retrained color CNN publication — 2026-10-16

User authorized replacement of the supplied color ONNX in the existing GitHub default branch and a repeat of the current video test. Publication and video testing are separate stages; publication is not a claim of video success.

1. Verify remote default/head and existing weight/load contracts. Completed: development/current at 0c895577.
2. Validate supplied model: exact seven-class order, RGB+mask preprocessing, N×4×64×64 input, seven outputs, CPU inference. Completed by validation worker; PATCH_AB.json is local evidence.
3. Preserve old external model in a parent commit, then replace with new weight. Share root models/color/small_color_cnn.onnx between legacy and latest entry; latest verifies repository_files and ignores obsolete external color copy. Preserve all unrelated source and thresholds.
4. Run release tests, publish with expected-head non-force update, read back binary and verify SHA256. Pending at document creation.
5. Separate validation worker evaluates fixed difficult patches and reruns the full current landscape video without ground-truth-conditioned changes.

Old SHA256: ac63e9fc86bd0e4e8b262c224315e03a49ca48b0bb104aff5a49ce79dc11f2f3
New SHA256: e8acb7571fcdb345da80d80442e408451b5a207cc191c862b35f7763241f5756
Both 33,641 bytes. Classes: white, yellow, green, blue, red, orange, uncertain. Preprocess: seg-bgr128-rgb-mask-letterbox64-v1.
