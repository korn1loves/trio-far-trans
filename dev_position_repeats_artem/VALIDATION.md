# Validation contract

Local validation is preparation-only: no real model construction, downloads,
forward calls or generation. Tests use synthetic users/assets with a fake backend
whose actual model-call count is zero. Real integration reads only the hash-pinned
June Dev100 reference and original F preparation bundle.

Required checks:

* Original seed-2026 permutation equality for 100 synthetic and real users;
  F2/F3 deterministic bijections, canonical membership/features and prompt
  instruction/non-order parity, generation RNG independence.
* Strict completed-reference checksum, CRC, durable record/inventory/prediction
  integrity, original F design, counts, per-call sampling evidence and scores.
* Independent repeat run/checkpoint identities; canonical fallback on malformed
  outputs/errors; completed replay/restore without calls; uncertain attempts
  rejected; persistence failure prevents generation; model/inference gates.
* Full 100-user × 2-arm synthetic execution with independent checkpoints,
  restoration, paired evaluation, 11 nonempty/89 empty retention, separate and
  combined exports, report/result archive checksums and tamper rejection.
* User-level repeat mean bootstrap equals bootstrap of within-user mean
  differences, not flattened repeated observations; all positions/exposures
  accounted; missing timing/token data do not become zero measurements.
* Every notebook code cell compiles, outputs/counts are unexecuted, approvals
  blank, cache offline, model-loading/generation absent before approval cells.
* Original F, historical sampling/config resolver, durable runtime and frozen B
  regression suites. Preservation audit hashes pre-existing source/artifacts,
  including original F and previous result archives, without parsing official
  outcomes. The audit includes pre-existing `.DS_Store` bytes as well.

The bundle builder requires intended sources committed at HEAD and F/B commits
as ancestors, verifies exact historical dependency bytes and source hashes,
reconstructs prompts/permutations, and validates all artifacts after packaging.
External preservation manifests and handoff reports remain outside git; only
new source, tests and documentation are committed. No push is authorised.

## Executed local checks — 2026-12-15

* Repeats suite with `DEV_POSITION_REPEATS_INTEGRATION=1`: 18 passed,
  followed by the additional real-input bundle roundtrip/tamper test: 1 passed
  (19 new tests total). The roundtrip tests actual complete reference verification,
  both prepared arms and notebook export, and rejects rehashed prompt/permutation
  mutations. Only the test fixture's git-commit prerequisite is mocked.
* Original F with `DEV_F_INTEGRATION=1`: 32 passed, including original
  seed/prompt/feature invariance, audited sampling and 100-user synthetic pair.
* `final_ranker_artem.test_sampling`, `final_ranker_artem.test_runtime`,
  `dev_b_ablation_artem.test_ablation`: 67 discovered, 59 passed, 8 opt-in
  integrations skipped. Official-artifact integration remained disabled.
* Total: **110 passed, 8 skipped**. Zero real model calls or downloads.
* Byte-only current-task baseline: **352 pre-existing files unchanged**,
  manifest SHA-256
  `29b3f19baf5f9f4273690c12ece0137dc4baa24d0d2f5785c2a952560179af18`.
  External manifest: the harness temp directory's `position_repeats_protected.json`.
* Earlier B preservation baseline independently reverified: **317 files
  unchanged**, manifest SHA-256
  `2ad7ad90077b04073a24aad4a931d36d80ffc624a65009452d253a5548fa3add`.
  This includes official reference predictions, hash only:
  `~/Project/FAR_Trans_GSB_Final_433_v2/reference_metrics/predictions.csv`,
  SHA-256 `5a0fe7b60e0a34ee95596a2ba5d8fb2c3884e896e6f12ee3a2a00804dcb8d5e4`.
  No official outcomes were interpreted or used.

Final production packaging is run after committing source so the builder can
verify every bundled source byte against that commit. Handoff artifact hashes
and production bundle verification are reported externally, avoiding circular
source/commit/artifact hashes. No F2/F3 measured results are claimed locally.
