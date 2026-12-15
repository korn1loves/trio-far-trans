# Validation record — Experiment F preparation

Local verification uses the standard library, synthetic generators and the
original hash-verified June Dev C archive. No real local generation or model
download is part of these checks. Official integration is deliberately disabled.

## Commands

```bash
DEV_F_INTEGRATION=1 DEV_E_INTEGRATION=1 FINAL_GSB_INTEGRATION=0 \
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
  dev_position_f_artem.test_f \
  final_ranker_artem.test_sampling final_ranker_artem.test_runtime \
  final_ranker_artem.test_final \
  dev_model_e_artem.test_e dev_model_e_artem.test_generation \
  ranker_artem.test_ranker ranker_artem.test_runtime \
  session3_ranker_artem.test_session3 -v
```

Result: **287 tests discovered; 279 passed; 8 deliberately skipped** in
97.277 seconds. The skips are real-official-data integration checks. All
**32 Experiment F tests passed**, including four actual archived-June checks
and a full 200-request synthetic pair with durable restore. Remaining executed
tests cover the unchanged A/B/C/D/E and shared checkpoint/sampling infrastructure.
All generation in these tests uses no-weight stubs or labelled synthetic
backends; no GPU or real model calls occurred.

## Coverage

* All 100 archived control prompt UTF-8 strings match byte-for-byte; each is
  also present in its archived rendered-chat reference. Pinned tokenizer/chat
  template identity is a GPU startup gate.
* Every archived candidate and prompt attribute is preserved; only candidate
  array order differs. Canonical full features remain immutable across arms.
* Per-user SHA-256 permutations reproduce across processes and global RNG
  states; seed 2026 and generation seed 42 remain independent.
* Both arms use canonical fallback for invalid JSON and inference failures;
  strict validation rejects duplicates, noncandidate IDs, fences and wrong count.
* HistoricalSamplingGenerator executes the real-resolver guard in no-weight
  stubs, checks sampling values in every generate call, and resets seed 42.
  Existing upstream Transformers 4.57.6 resolver regression tests are included.
* Independent run/store/arm identity, concurrent writer rejection, immutable
  checkpoint integrity, durable attempt-before-generation, uncertain-attempt
  blocking, interrupted resume, no-call replay, and full 100×2 synthetic run.
* Paired scores retain 100 users including 89 synthetic empty-truth users;
  original evaluator, agreement, position bins, bootstrap and valid-in-both
  separation are exercised. Export requires both complete runs and frozen truth.
* No official candidate readers, official execution paths, truth loaders,
  dataset evaluators, torch imports or Transformers imports are allowed during
  synthetic inference. Real GPU model loading and inference require explicit
  confirmations. Notebook code is syntax/numbering/gate checked.

## Preservation audit

Before implementation, a hash-only inventory captured **261 pre-existing files**
under the repository and existing `final_gsb_artem`, `session3_inputs`,
`session1_submission`, and `session2_submission` directories. This covers the
existing official candidate archives/bundles, previous experiments and source,
and any prediction files in those trees. Outcomes were not parsed for this audit.
The baseline manifest SHA-256 is
`8c78710a8d2261552dd90ead5b664d70db0f6920b233fa1659a82483e722aabd`.
The pre-existing user modification to `.DS_Store` is excluded and preserved.
No existing A/B/C/D/E file is intentionally edited. The final hash recheck and
Git path review are part of handoff. The full **261-file recheck passed after
the regression run**. Two further external prediction files are covered by a
separate hash-only integrity manifest (official reference predictions and the
external session2 baseline); no outcomes were parsed for development decisions.

## Packaging validation

The builder validates exact member coverage, safe paths, CRC, every source and
artifact SHA-256, both arm experiment identities, frozen permutations, 100
archived control prompts, candidate attributes and June truth counts. The
notebook is copied byte-for-byte from committed source. External ZIP verification
and independent arm extraction/load checks are required at handoff; machine
readable checksums/manifests are included in the transfer.
