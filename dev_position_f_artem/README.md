# Experiment F — candidate order sensitivity

**Artem Bondarenko · Team Trio · development only.** Research question: how
sensitive is zero-shot Qwen reranking to presentation order of an otherwise
identical candidate set? Positional sensitivity is an open empirical question.
Frequency-Recency **B remains the authorised, frozen final benchmark**.

## Matched design

The original completed Dev C ZIP is authoritative, SHA-256
`24a41835a3c6060a4f3426cd7fe8938a51573ce894da1bc183cb098cb931e2a7`.
`dev_model_e_artem.data` is reused read-only to validate archive CRC, manifest,
responses, candidate features, protocol and prompts. It loads the original 100
users, 50 candidates each, 767 eligible assets, cutoff `2021-06-01` exclusive,
and June evaluation window `[2021-06-01, 2021-07-01)`. Truth has 11 nonempty and
89 empty users. No original implementation or artifact is rewritten.

* **C_matched:** archived prompt UTF-8 bytes, exactly, in original canonical order.
* **F_shuffled:** only the `candidate_assets` array order changes. The instruction
  prefix, every candidate attribute, JSON formatting and every other payload
  field are checked for parity. Immutable canonical `RankerInput` objects are
  shared across arms and never reordered.

For user `u`, each zero-based original candidate index `i` receives this key:

```python
sha256(json.dumps(
    ["trio-artem-experiment-f-position-v1", 2026, u, i, original_ISIN],
    ensure_ascii=False, separators=(",", ":")
).encode("utf-8")).digest()
```

Sort all 50 indices by digest ascending, breaking a hypothetical hash tie by
original index. This defines one stable permutation per user, without relying
on Python hashing, PRNG implementations, iteration order or generation RNG.
All 100 permutations are frozen in `prepared/permutations.jsonl` **before
inference**, hashed in the bundle manifest and reconstructed on load. Seed 2026
is independent of generation seed 42 and bootstrap seed 2027. Do not select,
replace or optimise permutations after seeing results.

### Model contract

Reuse **`final_ranker_artem.sampling.HistoricalSamplingGenerator`** directly:

* `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`;
* Tesla T4, explicit `torch.float16`, all parameters on CUDA, no quantisation or
  offloading; batch size 1, non-thinking, identical pinned tokenizer/template;
* seed 42 reset **before every request**; sampling enabled, temperature 0.6,
  top-p 0.95, **top-k 0**, max new tokens 512, total context 8192, one beam and
  one return sequence;
* full resolved generation config and sample mode checked **inside every actual
  `model.generate` call**, with preview and actual resolution evidence retained;
* no regeneration, truncation, JSON extraction, identifier repair or silent retry.

Both arms pass **canonical inputs** to strict output validation and
`response_or_fallback`. Invalid responses and documented inference errors serve
the **original canonical Latest Buy Top-10**, never the shuffled first ten.
Eligibility, ten unique native candidate ISIN strings, raw output, error reason
and fallback status remain auditable. Sampling-contract violations are fatal,
not recoverable fallbacks. Uncertain in-flight attempts block resume.

The environment pins match Official C exactly; the more permissive E environment
policy is not used. Requirements: Python 3.13 (recorded patch 3.13.16),
torch 2.14.1+cu130, CUDA 13.0, transformers 4.57.6, tokenizers 0.22.2,
huggingface-hub 0.36.2, safetensors 0.8.0, numpy 2.4.6. Python patch/host
differences are recorded; package pins, Python major/minor, CUDA, T4 and model
settings are gates. A recorded wheel with T4 `sm_75` support must actually be
available; **local preparation does not establish that**. Stop on blockers.

## Local reproduction: preparation only

From the repository root, after committing intended source:

```bash
DEV_F_INTEGRATION=1 python3 -B -m unittest dev_position_f_artem.test_f -v

python3 -B -m dev_position_f_artem.bundle build \
  --c-archive "$HOME/Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip" \
  --data-dir "$HOME/Project/data/FAR-Trans" \
  --output-dir "$HOME/Project/final_gsb_artem/dev100_position_f_bundle" \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_Dev100_Position_F_Colab_Bundle.zip" \
  --notebook-path "$HOME/Project/final_gsb_artem/Artem_Dev100_Position_F_Colab.ipynb"

python3 -B -m dev_position_f_artem.bundle verify \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_Dev100_Position_F_Colab_Bundle.zip"
```

Fresh external destinations are mandatory. The builder verifies both audited
implementation commits are ancestors, requires every bundled source byte to
match HEAD, and includes source hashes, requirements, original prompts, both
prepared arms, frozen permutations, June-only evaluation, historical failure
evidence and reproduction instructions. Only code/tests/notebook/documentation
are committed; datasets, model weights, caches, predictions and ZIPs stay
external. Build and verify import no ML dependencies and generate no tokens.

## Exact Colab steps (11 numbered cells)

1. Open `Artem_Dev100_Position_F_Colab.ipynb`; choose **T4 GPU**; run cell 1.
2. Upload the bundle to
   `/content/drive/MyDrive/dev_position_f_artem/Artem_Dev100_Position_F_Colab_Bundle.zip`.
   In cell 2 paste the externally supplied ZIP checksum into
   `EXPECTED_BUNDLE_SHA256`. Default cache is the existing
   `/content/drive/MyDrive/final_gsb_artem/hf_cache`; point `HF_HOME` to your
   existing Qwen3-1.7B cache if different, before any HF import.
3. Run cells 2–3. The ZIP is checksum/CRC/inventory validated before imports and
   extracted independently to `/content/position_f_bundle_C_matched` and
   `/content/position_f_bundle_F_shuffled`.
4. Run cell 4. The exact Official-C environment and T4 architecture support must
   pass. Optional pinned package installation is off by default and cannot
   replace torch/CUDA. Do not silently relax the pins to obtain a run.
5. Run cell 5 to locate the pinned **existing cache offline**. It downloads no
   weights. Missing cache is a blocker.
6. Run cell 6 to restore or initialise independent execution directories
   `/content/dev100_position_f_C_matched`, `/content/dev100_position_f_F_shuffled`
   and separate Drive stores `checkpoints_C_matched`, `checkpoints_F_shuffled`.
7. **Only after manual approval**, set `CONFIRM_F` in cell 7 to exactly
   `RUN DEV100 POSITION F MATCHED PAIR`, then run it. This loads cached FP16
   weights once, shares the read-only backend across arms, verifies audited
   sampling, and tokenizes both sets of prompts without generation. Inspect
   preflight and overflow counts. Execution evidence stays in separate trees.
8. Independently set `CONFIRM_INFERENCE` in cell 8 to the same literal and run
   it. This is the first generation cell: 100 C_matched requests, then 100
   F_shuffled requests. Attempt and response boundaries are checkpointed to
   Drive before/after each request. Completed arms are verified and skipped.
9. Run cell 9 to validate both completed runs and inventories.
10. Run cell 10 once to create the full paired June report in a fresh
    `/content/position_f_comparison` directory.
11. Run cell 11 to save the checksum-verified
    `MyDrive/dev_position_f_artem/Artem_Dev100_Position_F_RESULTS.zip` containing
    both arms, raw responses, checkpoint records, predictions and comparison.

On reconnect rerun cells 1–7, then explicitly initiate cell 8. Restore **only the
latest complete** snapshot to a fresh local directory. Never retry a request
whose attempt exists without a durable response, delete attempts, roll back to
an older snapshot or break a writer lock without preserving evidence and
confirming the previous VM is stopped. Incomplete/corrupt snapshots block use.
Google Drive exclusive-writer and durability behavior remains a Colab-side
verification, not something established locally.

## Reporting and interpretation

`comparison.json`, `REPORT.md`, `paired_per_user.csv`, and
`paired_per_user.jsonl` report:

* each arm's original binary nDCG@10 over all 100 and over 11 nonempty users;
  valid responses, fallback count/rate, inference errors, actual versus
  sampling-verified calls, input/output tokens, generation and active wall time;
* paired F-minus-C scores, improved/worsened/tied users, intersection size,
  Jaccard, and **AO@10** rank agreement: mean of prefix intersection/d for
  depths 1..10 (1 iff identical full rankings);
* every selected asset's original/presented one-based position; selection rates
  for bins 1–10, 11–20, 21–30, 31–40, 41–50 with explicit exposures;
* paired user-level percentile bootstrap 95% CI for mean nDCG difference,
  20,000 resamples, seed 2027, separately for all users and nonempty users;
* distinct served/fallback, per-arm genuinely valid, and valid-in-both-arm
  descriptive results. Fallback selections are never labelled genuine LLM
  selections. The primary evaluation retains every user;
* the **first protocol-order failure or ranking change**, with both raw
  responses, fallback reasons, rankings and candidate positions. No cherry-pick.

Historical C (all-user 0.0316762866212134, nonempty 0.2879662420110309;
83 valid/17 fallback) is **contextual evidence**, never the primary control.
Its stored supplied config was pre-resolution; reconstructed historical sampling
is audited, but there is no historical per-call resolved-config trace.

### Concrete real development failure, already available

The first archived Dev C fallback is user `956E17732E5CBE2ADBFF`.
Its native response included real candidates `GRS003003035` (input position 6),
`GRS015003007` (7), `GRS001003037` (17), `GRS427003009` (3),
`GRS434003000` (4) and `GRS495003006` (5), followed by four noncandidate IDs
`GRS000003000` through `GRS000003003`. Strict validation failed with
`ValueError: Ranker must return ten unique IDs from its candidate list`.
The served fallback was canonical positions 1–10. Full unmodified raw response,
candidate order and position mapping are packaged externally in
`evidence/historical_c_failure.json`, backed by the hash-verified completed
archive. This is a **historical invalid-ID failure**, not evidence that order
sensitivity exists. No matched F results exist at preparation time.

### Runtime estimate and remaining limitations

Archived Dev C used 670.49 generation seconds for 100 users (309,584 input and
14,302 output tokens). A simple doubling gives **about 22.4 minutes of generation**
for the pair; budget roughly **30–60 T4 GPU minutes** including loading,
tokenization and per-request Drive checkpoint overhead. This is an extrapolation,
not an F measurement; long outputs, Drive latency or resume gaps can exceed it.

Only one permutation per user is measured, and only 11 users have nonempty
truth; statistical power is limited. Valid-in-both conditioning is descriptive
and may select users. Exact package/T4 compatibility, available existing cache,
actual FP16 model execution, GPU memory, token lengths and Drive persistence
must be verified manually in Colab. No local weights were downloaded or real
generation run. This development ablation cannot causally explain Official433
performance degradation. Do not change B or select alternative permutations
from any outcome. Preparation stops pending manual GPU approval.
