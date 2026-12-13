# Matched Dev100 model experiment E — Artem Bondarenko

## Current version: v2 generation-config hotfix

Read `GENERATION_AUDIT.md` before running. Transformers 4.57.6 can replace stored
global-default values with model defaults. C's archived completed-run log also
contains the sampling override warning; historical C greedy decoding is not
established. Its scores/artifacts are preserved, not silently relabelled. E v2
uses explicit per-call kwargs and validates the real resolved config INSIDE
`model.generate` before decoding. A stored object or preview alone is not proof.
The v2 comparison explicitly discloses that archived C and corrected E are not
decoding-matched. Official C needs a separately authorized correction before
any claimed-greedy official execution; this package does not modify that runner.

Use only `Colab_E_v2.ipynb` / the external `_v2` notebook. Restart Python first,
retain Drive and the existing cache, use fresh `_v2` extraction/run/checkpoint
paths, then run a NEW v2 smoke. Never migrate/resume v1 results as v2. The old
smoke is historical memory/validity evidence, not v2 greedy evidence. Its supplied
numbers are preserved in `v1_smoke_user_report.json`, marked user-reported; raw
Colab files are unavailable locally. Cell 3 captures any visible old local/store
files into a separate checksummed diagnostic ZIP without changing them.

**E is prepared, not measured.** The accepted official C code/bundle is unchanged.
Model: `Qwen/Qwen3-4B-Instruct-2507`, model/tokenizer revision
`cdbee75f17c01a7cc42f958dc650907174af0554`, resolved through Hugging Face model API.
Only small JSON metadata/model-card files were fetched locally, never weights.
Pinned metadata byte hashes and native-template hash are in `model_spec.json`.

## Matched comparison

The checksummed completed C archive is authoritative. All 100 users (11 nonempty,
89 empty), 50 candidates each, candidate order/features and unrendered prompt
strings are identical to C. Protocol is June 1–July 1, 2021, hash
`50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417`;
ordered candidates hash
`c22fca226152cc70db201d95b7c9d34c510f15de6b7d635cb6e6b7c003bc19d7`.

June-only evaluation truth is reconstructed from the verified original sources,
with exact-full-row deduplication and negative-ID exclusion. Its frozen hash and
every C per-user/aggregate score must match. Labels outside June are discarded
by date before purchase facts are interpreted. No official cohort/outcomes are
used. `evaluation/development.json` is separate and never opened by inference.
The original unmodified starter nDCG/aggregate functions are the evaluator.

C reference: all-user **0.0316762866212134**, nonempty
**0.2879662420110309**, 83 valid responses, 17 fallbacks, zero inference errors.

## E settings and differences

Tesla T4, explicit FP16, all parameters CUDA, batch 1, seed 42, greedy, no sampling,
one beam/sequence, max 512 new tokens, 8192 total context. No quantization, CPU
offloading, truncation, constrained decoding, regeneration or ID repair. Original
strict validator and canonical Latest-buy first-ten fallback are reused unchanged.

E is natively non-thinking. Its native template has an assistant prefix without
C's empty think-block prefix. Native BOS is 151643 (C's stored pre-resolution
BOS was null, but its log reports resolution to 151643);
native EOS `[151645,151643]` and PAD 151643 agree with C. Published E defaults
are BF16, sampling, temperature 0.7/top-p 0.8/top-k 20. They are explicitly
overridden by matched FP16/greedy settings. Native model context is 262144;
the fixed experiment limit remains 8192. Every effective configuration, template,
architecture and environment difference is saved and reported.
The checkpoint, training revision and native template change together; a result
cannot be attributed solely to parameter count. No improvement is claimed before E runs.

## Build locally after committing

```bash
DEV_E_INTEGRATION=1 PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest dev_model_e_artem.test_e dev_model_e_artem.test_generation -v
python3 -B -m dev_model_e_artem.bundle build \
  --c-archive "$HOME/Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip" \
  --data-dir "$HOME/Project/data/FAR-Trans" \
  --output-dir "$HOME/Project/final_gsb_artem/dev100_e_bundle_v2" \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_Dev100_Qwen4B_Colab_Bundle_v2.zip" \
  --notebook-path "$HOME/Project/final_gsb_artem/Artem_Dev100_Qwen4B_Colab_v2.ipynb"
python3 -B -m dev_model_e_artem.bundle verify \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_Dev100_Qwen4B_Colab_Bundle_v2.zip"
```

Fresh external destinations are required. The bundle contains source, archived
Dev100 inputs, exact E prompts, configuration, isolated June evaluation truth,
C served rankings/scores, notebook and checksum inventory. No raw dataset, model
weights or official candidate artifacts are included. No model/tokenizer loads
occur during preparation. Generic checksummed I/O and snapshots are reused from
Stage 3; its official runner and strict archived environment gate are not called.

## Numbered Colab execution

1. Select T4; inspect GPU/driver and Python.
2. Mount Drive. Use a separate `dev_model_e_artem/` Drive directory, local
   `/content/dev100_e_run_v2`, and `dev100_e_checkpoints_v2`. Never point at C/v1 outputs.
3. Enter the externally supplied ZIP hash and verify/extract the bundle.
4. Preserve Colab's installed CUDA torch. Inspect package versions; if needed,
   explicitly enable guarded pip planning/installation. `--dry-run --report`
   resolves compatibility before installation; plans replacing torch, CUDA,
   NVIDIA or triton packages are rejected. No unavailable C torch build is pinned.
5. Reuse the pinned cache offline at exactly
   `/content/drive/MyDrive/dev_model_e_artem/hf_e_cache`; no new weights download.
6. Restore/initialize the E run, reject uncertain checkpoints, run a CUDA FP16
   probe and require compiled sm_75 support, then load native E in explicit FP16.
7. Tokenize all exact Dev100 prompts with E's native template; do not truncate.
8. Explicitly enable one synthetic smoke generation. No development user is used.
   Measure allocated/reserved GPU peaks and input/output tokens. The smoke uses
   a near-budget synthetic prompt; native EOS can stop before 512 output tokens.
   Failed GPU/environment/persistence checks stop; settings are never weakened.
9. Enter `RUN DEV100 MODEL E V2` to explicitly initiate the 100-user v2 run.
10. Inspect persistent checkpoints and overhead. Each attempt is persisted before
    generation; terminal responses/fallbacks are cached. Completed requests are
    never regenerated. Uncertain interruptions stop without fabricated records.
11. Evaluate only a complete run using the frozen June labels, original scorer
    and all 100 users. Historical C versus corrected E is not decoding-matched.
    Report all/nonempty exact means, validity/fallback/error
    counts, actual model calls, loading/generation/wall/checkpoint times, tokens,
    peak allocated/reserved memory, and paired per-user C/E differences.
12. Export comparison/results. A strict improvement over C is only eligible for
    team review: full official feasibility and team confirmation remain required.
    Ties/failure retain C. This package never starts or switches official inference.

## Persistence, timings and limitations

Checksummed atomic local records, local flock, persistent writer lock,
content-addressed Drive blobs, read-back hashes and completion markers protect
the ledger. Unchanged prompts/config are stored once; hash/stat caches avoid
repeated copying. Snapshot durations are measured, not inferred. Final publication
is excluded from its own timing to avoid self-measurement loops; smoke timing is
reported separately. Active inference time includes checkpoints; elapsed time
also includes resume gaps. Missing measurements are explicitly counted.

On reconnect re-run cells 1–8 (completed smoke is reused), then confirm cell 9.
Restore only latest complete evidence to a fresh directory. Never roll back/delete
attempts. A stale writer lock requires stopping the old VM and preserving owner
evidence before manual removal. Backend changes block pending-user resumption.
Drive/FUSE behavior, actual E T4 compatibility, memory fit and generation speed
remain unverified until Colab. No full official-execution feasibility is claimed.
