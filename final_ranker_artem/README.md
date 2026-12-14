# Official GSB 433-user canonical candidates — Artem Bondarenko

Shared fixed Latest-buy Top-50 input for Sergey and controls A/B/C. Python 3.10+
and the standard library suffice. This package performs no model execution or
official scoring. Synthetic tests use isolated temporary directories.

## Frozen policy

- Protocol `far-trans-gsb-fkn-final-433-v1`; cutoff **2021-09-01 exclusive**;
  evaluation end **2021-10-31 exclusive**, horizon 60 days.
- Preserve all 433 IDs in exact `users.txt` order. Eligibility is latest strictly
  pre-cutoff asset metadata plus at least one strictly pre-cutoff positive close.
- Use all eligible historical Buy events, including history before June 2021.
  Remove exact full-row duplicates and negative transaction IDs. Reused IDs with
  different rows remain. Repeat purchases are allowed; Sell is not a negative.
- Personal latest Buy calendar date descending, then original ISIN ascending;
  fill to 50 by distinct historical buying users over the whole population
  descending, then ISIN ascending, skipping selected IDs. No ID normalization.
- A is the first ten. B and C consume these exact same fifty in the same order.
  Frozen `ranker_artem` candidate objects, builder and C prompt are reused.

Expected ordered-candidate semantic SHA-256:
`dcb9b797568dc5415277376dc3e74f06802e3057ca5c921989f9227c6a9667f7`.
Serialization: UTF-8 compact JSON `[[user_id,[ordered ISINs]],...]` in official
user order, `ensure_ascii=False`, `sort_keys=True`, separators `(',', ':')`.
The protocol/users/source hashes are pinned in `adapter.py`; mismatches fail.

## Reproduce from the repository root

Use the **full implementation commit in `candidate_manifest.json`**. The exporter
requires all implementation files to match that commit. The original C commit is
`d8f25b5df1680de53f61dc0e06e7b9cf2b00e990`; starting HW3 checkpoint is
`3398cd182e5b78a8272fc614ae76a1a3179f5b1c`.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest final_ranker_artem.test_final -v

# Read-only official acceptance checks; no future truth is loaded.
python3 -B -m final_ranker_artem.adapter check \
  --data-dir "$HOME/Project/data/FAR-Trans" \
  --official-package "$HOME/Project/FAR_Trans_GSB_Final_433_v2"

# Create the parent first. Both output paths must be fresh and outside the repo.
python3 -B -m final_ranker_artem.adapter export \
  --data-dir "$HOME/Project/data/FAR-Trans" \
  --official-package "$HOME/Project/FAR_Trans_GSB_Final_433_v2" \
  --output-dir "$HOME/Project/final_gsb_artem/sergey_candidates" \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_GSB433_Canonical_Candidates.zip"

# Independent full reconstruction and directory verification; still no scoring.
python3 -B -m final_ranker_artem.validate \
  --artifact-dir "$HOME/Project/final_gsb_artem/sergey_candidates" \
  --data-dir "$HOME/Project/data/FAR-Trans" \
  --official-package "$HOME/Project/FAR_Trans_GSB_Final_433_v2"

# ZIP CRC, member integrity, protocol, ordered candidates and historical features.
python3 -B -m final_ranker_artem.validate \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_GSB433_Canonical_Candidates.zip"
```

Set `FINAL_GSB_INTEGRATION=1` for the official-data and archived-development-prompt
tests. Defaults use the above local paths; `FINAL_GSB_DATA_DIR`,
`FINAL_GSB_PACKAGE_DIR`, and `FINAL_GSB_C_ARCHIVE` override them. Integration tests
do not read official evaluation labels. Run existing regression suites separately.

## Handoff contents and consumption

The ZIP contains six flat files: CSV, JSONL, manifest, byte-identical official
`protocol.json` and `users.txt`, and this README. CSV header is exactly
`user_id,candidate_rank,ISIN`: 21,650 positions, ranks 1–50. JSONL has 433 user
records with ordered IDs, ranks, original ISINs, as-of names, metadata timestamps,
personal historical Buy counts/dates and global distinct-buyer popularity.

Read IDs as strings. Preserve CSV row order or use `users.txt` plus candidate rank.
Do not regenerate, re-sort, deduplicate across users, or substitute another pool.
`validate.decode_candidate_files` recovers the original immutable `RankerInput`s.
The manifest binds historical features and both file bytes as well as ordered IDs.
Byte/hash checks alone validate internal integrity, not independent source truth;
provide both dataset/package options for full historical reconstruction.

The manifest includes source/code hashes, exact command, full implementation
commit, UTC creation time and acceptance results. Its historical exclusion counts
cover only pre-cutoff rows, unlike the evaluator's whole-source counts. Manifest
does not hash itself; its byte hash and the ZIP hash are returned by verification.
Full source files stay local: only past-only candidate features are shared.

## Stage 3 — official C runtime and Colab T4 bundle

The accepted Stage 2 handoff is immutable. Stage 3 reads its six files directly;
it never invokes `load_past`, `load_official`, the evaluator, baseline metrics,
or any transaction loader. No dataset is required in Colab. `runtime.py` reuses
the original C prompt, Candidate/RankerInput, LocalGenerator, strict native-JSON
validator and `response_or_fallback`. The frozen method is unchanged.

### Build locally, after committing source

```bash
FINAL_GSB_INTEGRATION=1 PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
  final_ranker_artem.test_final final_ranker_artem.test_runtime -v

python3 -B -m final_ranker_artem.bundle build \
  --candidate-dir "$HOME/Project/final_gsb_artem/sergey_candidates" \
  --candidate-archive "$HOME/Project/final_gsb_artem/Artem_GSB433_Canonical_Candidates.zip" \
  --c-archive "$HOME/Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip" \
  --output-dir "$HOME/Project/final_gsb_artem/colab_t4_bundle" \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_GSB433_Colab_T4_Bundle.zip" \
  --notebook-path "$HOME/Project/final_gsb_artem/Artem_GSB433_Colab_T4.ipynb"

python3 -B -m final_ranker_artem.bundle verify \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_GSB433_Colab_T4_Bundle.zip"
```

Build destinations must be fresh. The bundle contains committed source and
frozen dependencies, unchanged candidates, all 433 exact prompts, preparation
manifest, full archived effective generation configuration, notebook and pinned
requirements. It contains no transactions, evaluation truth, reference predictions,
weights, credentials or development result archive. Settings are extracted from
the checksummed completed C archive; all 100 archived prompts are golden-tested.
Full source hashes and the exact implementation commit bind preparation/resume.

### Colab execution — later, explicitly initiated

1. Upload the ZIP to `MyDrive/final_gsb_artem/` and open the separate notebook.
2. Select a Tesla T4 GPU. Run numbered cells 1–3; enter the external ZIP SHA-256
   in cell 2. Bundle contents are checked before importing them.
3. Cell 4 prints environment differences/blockers. Recorded Python is 3.13.16,
   torch 2.14.1+cu130, CUDA runtime 13.0; remaining pins are in requirements.
   Python patch/host differences are reported. Packages and GPU/CUDA configuration
   must match. No automatic torch/CUDA replacement is attempted. If the recorded
   build is unavailable or incompatible with Colab's driver, stop and report it.
   Availability of a suitable recorded wheel has not been verified locally.
4. With a matching torch build, optionally set `INSTALL_PINNED_PACKAGES=True` in
   cell 4. The dry run must succeed. Restart after replacing already imported
   libraries. Do not silently downgrade CUDA or select another wheel/backend.
5. Cell 5 reuses the pinned cache offline, or explicitly enable
   `DOWNLOAD_PINNED_MODEL=True` for the first download on Colab. Model/tokenizer:
   `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
6. Cells 6–7 restore/initialize local state, inspect uncertain requests, load the
   unchanged backend with explicit `torch.float16`, and perform token/memory
   preflight. There is no `generate()` call. All 433 prompts are rendered/tokenized;
   one forward-only longest-fitting prompt measures prefill/KV memory. Decoding
   memory remains unmeasured. Context overflow never shortens a prompt.
7. **Cell 8 is the sole inference gate.** Manually change the empty confirmation
   string to `RUN OFFICIAL GSB433 C`. The delivered Run-all settings stop before
   inference. No separate official-user pilot is run. Seed 42, batch 1, non-thinking,
   greedy, one beam/sequence, 512 new tokens, 8192 total context, no quantization,
   truncation, regeneration or ID repair. Full effective defaults must match C.
8. Cells 9–11 document resume, validate one-method 4,330-row predictions without
   labels, and create a checksum-verified results ZIP on Drive.

### Checkpoint and interruption rules

- Local execution uses `/content/gsb433_c_run`, outside extracted source. Keep
  Drive snapshots and local execution directories separate. Local fsync/atomic
  replacement and an OS flock protect records. A persistent exclusive-mkdir
  writer lock prevents a second cooperating notebook from using the store.
- Every attempt is recorded before generation and published to Drive before
  `generate()` can begin. Each terminal raw response, validation result, served
  Top-10, error/fallback reason and measurements are checksummed and persisted.
- Drive storage uses content-addressed blobs, read-back hashes, immutable snapshot
  inventories and last-written completion markers. Unchanged verified blobs are
  shared across snapshots. Restore rehashes every referenced blob. The immutable
  ledger cannot roll back; a stale local copy must restore latest to a fresh path.
- Completed responses, including fallbacks, are never regenerated. An attempt
  without a durable response is **uncertain**: stop and preserve evidence. There
  is no automatic retry and no fabricated fallback/completion for infrastructure
  interruption. Recoverable errors actually returned by generation use the frozen
  inference-error fallback. A backend RuntimeError stops further users after that
  one recorded fallback; global startup, environment, disk and GPU failures cannot
  produce a mass-fallback submission.
- Incomplete snapshots, corrupted files, changed job/source/settings/prompts,
  backend metadata changes and stale locks block resume. Full backend metadata
  must match within a run, including host fields; a new VM may therefore block.
- After disconnect, repeat cells 1–7, then explicitly initiate cell 8 again. On a
  new VM cell 6 restores latest complete evidence. Never select an older snapshot,
  delete attempts, merge runs, or retry uncertain requests. For a stale Drive lock,
  first stop the old VM, preserve `WRITER_LOCK/owner.json`, then manually remove
  that stale lock directory. This does not resolve an uncertain model attempt.
- Real Drive/FUSE fsync, read-back visibility and exclusive-mkdir behavior are
  unverified until Colab. They must work before proceeding; failed persistence
  stops processing. A physical storage-provider outage cannot be guaranteed away.

### Output provenance and timing

Only a fully terminal 433-user run publishes the one-method predictions and
final manifest/inventory. Keep prompts, rendered prompts, raw/served responses,
attempts, invocation logs, environment reports, fallback/error summary, run state,
configuration and all source/bundle hashes. No official score is computed.

Model loading, summed original generation times, active invocation wall time and
elapsed wall time including resume gaps are labelled separately. Offline preparation,
preflight and final results-ZIP creation are outside inference timing. Cached replay
is not new generation. Failed requests retain available evidence rather than invented
token/time values. Synthetic tests use `TEST ONLY` state, synthetic IDs and a
`TEST ONLY::` method label; they cannot be resumed as official jobs.

## Stage 3 v2 — audited historical sampling (replaces the v1 run instructions)

The archived C source and completed GPU log support sampling via Transformers
4.57.6 model-default overrides, not verified historical greedy. Historical
scores, archived supplied config, candidate inputs, prompts, fallback, seed and
model revision are unchanged. `sampling.py` reconstructs the resolved policy:
`do_sample=True`, `temperature=0.6`, `top_p=0.95`, `top_k=0`, one beam, one
sequence, 512 output tokens, BOS 151643, EOS [151645,151643], PAD 151643.
The original per-request seed reset is retained. The official backend validates
that both the legacy call preview and explicit call preview resolve to the
same complete configuration. A scoped guard verifies the actual resolver inside
each model generation, and cached responses/final outputs require this evidence.
The archived C has no per-request resolved-config trace; this is a reconstruction
supported by logs and the resolver, not proof of every historical call.

Use the existing Stage 3 build command above but choose fresh destinations:
`colab_t4_bundle_v2`, `Artem_GSB433_Colab_T4_Bundle_v2.zip`, and
`Artem_GSB433_Colab_T4_v2.ipynb`. Run the additional `test_sampling` module.
The old v1 ZIP and results remain immutable. The new bundle binds source,
settings and experiment identity; it uses separate `official_c_checkpoints_v2`
and `Artem_GSB433_C_RESULTS_v2.zip` on Drive. Existing pinned C HF cache may be
reused. The old-call resolver preview may emit the historical warning once;
this is a no-generation check. Actual generation explicitly disables defaults.

Cell 8 is still gated; after team confirmation and successful preflight enter
exactly `RUN OFFICIAL GSB433 C SAMPLING`. No official labels, scores, pilots or
parameter tuning are allowed before submission of the frozen official method.
A policy mismatch fails closed with an unresolved durable attempt, not a
fabricated fallback. The original inference-error/fallback handling applies
only to actual documented inference failures. No retry of uncertain attempts.
