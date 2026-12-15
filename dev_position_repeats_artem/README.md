# Dev100 Experiment F — independent position repeats

**F2 seed 2028; F3 seed 2029. Prepared only. G/H constrained decoding has GPU
priority; separate manual approval is required before loading weights or inference.**

This isolated package extends completed F (`be2f35f`) without editing it.
Frequency-Recency B (`43466d7`) and official `predictions.csv` remain frozen.
No official evaluation outcome is read. No C_matched or F1 rerun is permitted by
the new runtime; both are reference-only. All prior files/results are preserved.

## Frozen design

The completed reference is
`~/Downloads/Artem_Dev100_Position_F_RESULTS.zip`, SHA-256
`ebdc273fccb9c8cc7502e3b0276ecc1328e511bc6f9cfa889b807b75d141bae8`.
The original preparation bundle is
`~/Project/final_gsb_artem/Artem_Dev100_Position_F_Colab_Bundle.zip`, SHA-256
`1bb29dfbb3e189af52479f42b987ae69dea6162a654e6f0f3fa8bb18cbd251cf`.
Both are mandatory local build inputs. If moved, pass their actual paths.
The builder copies the exact original input/evaluation bytes from this verified
bundle; the full raw dataset and official outcomes are unnecessary.

The reference verifier reconstructs original F jobs and checks completed durable
attempt/response records, raw-response strict validation and canonical fallback,
request identities, predictions, inventories, preflight/backend equality, and
per-request resolved sampling evidence. It recomputes June scores:

| Reference arm | All-user nDCG@10 | Valid | Fallback |
|---|---:|---:|---:|
| C_matched | 0.0316762866212134 | 83 | 17 |
| F1 (archived F_shuffled) | 0.013303951780802572 | 74 | 26 |

For each user and original zero-based candidate index, the **unchanged original
algorithm** sorts by `(digest, index)`, with:

```python
sha256(json.dumps(
    ['trio-artem-experiment-f-position-v1', seed, user_id, index, original_ISIN],
    ensure_ascii=False, separators=(',', ':')
).encode('utf-8')).digest()
```

Only `seed` changes: F2=2028, F3=2029. Tests reproduce original F at seed 2026.
All 200 new permutations are frozen and verified before inference. No PRNG,
seed search, permutation replacement or outcome-driven omission is allowed.

Same original June Dev100: 100 users (11 nonempty, 89 empty), 50 candidates each,
candidate attributes, instruction bytes, JSON formatting and chat template.
Only `candidate_assets` array order changes. Canonical inputs stay untouched.
Fallback always serves the **original canonical Latest Buy Top-10**, including
invalid JSON, invalid/duplicate/noncandidate identifiers and documented errors.
No retry, repair, truncation or tuning.

## Model, sampling and environment

Directly reuse the original F execution engine and
`HistoricalSamplingGenerator`, without modifying their code:

* Qwen/Qwen3-1.7B, model **and tokenizer** immutable revision
  `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`;
* Tesla T4, FP16, CUDA-only parameters, no quantization/offloading, batch 1,
  non-thinking, identical tokenizer/template, context 8192;
* `do_sample=True`, `temperature=0.6`, `top_p=0.95`, **`top_k=0`**,
  `max_new_tokens=512`, seed **42 reset per request**, one beam/sequence;
* full generation config preview and **actual resolution inside each
  model.generate**, sample-mode validation, saved per-request evidence;
* original pinned Python 3.13, torch 2.14.1+cu130, CUDA 13.0,
  transformers 4.57.6, tokenizers 0.22.2, huggingface-hub 0.36.2,
  safetensors 0.8.0, numpy 2.4.6. Reuse original F requirements exactly.
  Completed matched F used Python patch 3.13.18, historical C used 3.13.16;
  original F policy records Python patch/host differences and gates major/minor,
  package pins, CUDA and GPU. No environment policy is relaxed here.

## Preparation and tests (CPU only)

```bash
DEV_POSITION_REPEATS_INTEGRATION=1 python3 -B -m unittest dev_position_repeats_artem.test_repeats -v
DEV_F_INTEGRATION=1 python3 -B -m unittest dev_position_f_artem.test_f -v
python3 -B -m unittest final_ranker_artem.test_sampling final_ranker_artem.test_runtime dev_b_ablation_artem.test_ablation -v

# Commit new intended source first; builder requires every source byte at HEAD.
python3 -B -m dev_position_repeats_artem.bundle build \
  --original-bundle "$HOME/Project/final_gsb_artem/Artem_Dev100_Position_F_Colab_Bundle.zip" \
  --reference-archive "$HOME/Downloads/Artem_Dev100_Position_F_RESULTS.zip" \
  --output-dir "$HOME/Project/final_gsb_artem/dev100_position_repeats_bundle" \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_Dev100_Position_Repeats_Colab_Bundle.zip" \
  --notebook-path "$HOME/Project/final_gsb_artem/Artem_Dev100_Position_Repeats_Colab.ipynb"

python3 -B -m dev_position_repeats_artem.bundle verify \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_Dev100_Position_Repeats_Colab_Bundle.zip"
```

The bundle includes committed source hashes, both ancestor checkpoints, original
F dependencies, exact June inputs/truth, frozen F2/F3 prompts/permutations, the
complete immutable reference results and a generated unexecuted notebook.
All destinations must be fresh and external. No ML import, weights or real
generation occurs during build/verify. `notebook.py` is the committed notebook
source; the `.ipynb` is generated into the external bundle and requested path.

## Colab handoff — after separate approval only

Open `Artem_Dev100_Position_Repeats_Colab.ipynb`, choose T4 and execute its
11 numbered cells manually:

1. Inspect runtime and T4.
2. Mount Drive. Upload bundle to
   `MyDrive/dev_position_repeats_artem/Artem_Dev100_Position_Repeats_Colab_Bundle.zip`.
   Paste handoff SHA-256. Existing cache defaults to
   `/content/drive/MyDrive/final_gsb_artem/hf_cache`; point to the existing
   cache if elsewhere, before any HF import. Offline flags are set.
3. Verify external digest, ZIP inventory/checksums/CRC, original references,
   exact inputs/permutations and prompts; extract into separate F2/F3 trees.
4. Validate strict environment, CUDA, T4 and sm_75 wheel support. Optional
   pinned non-torch installation is off and cannot replace torch/CUDA.
5. Locate the immutable cached revision with `local_files_only=True`.
6. Initialize or restore independent `/content/dev100_position_repeats_F2`
   and `..._F3`; Drive stores `checkpoints_F2` and `checkpoints_F3`.
7. Leave `CONFIRM_REPEATS=''` until separately approved after priority G/H.
   Exact approval: `RUN DEV100 POSITION REPEATS F2 F3`. Load one cached FP16
   backend and tokenize prompts without generation. Inspect preflight.
8. Independently enter the same literal in `CONFIRM_INFERENCE`. Fixed default
   order F2 then F3. `RUN_ARMS` can select only F2 or F3 to pause the other.
9. Verify completed arms independently. Pending arms remain pending.
10. Export separate reports for each completed repeat. Once both complete,
    export combined report. Always report every prespecified result.
11. Export separate `..._F2_RESULTS.zip`, `..._F3_RESULTS.zip` and
    `..._COMBINED_RESULTS.zip` to Drive with SHA-256 sidecars. Each contains
    raw responses, ledgers, predictions, comparison and immutable reference.

Every attempt is durably checkpointed before generation and every response
afterward. Completed arms are verified and skipped on resume. **Uncertain
in-flight attempts block resume and must never be retried.** Restore only latest
complete snapshots into fresh local directories. Preserve locks/evidence;
confirm a previous VM is stopped before manually resolving a stale writer lock.
Do not roll back snapshots, delete attempts or overwrite exports. On reconnect
rerun 1–7 then explicitly initiate 8. For report/export reruns select fresh paths.

## Prespecified evaluation

Each arm reports binary nDCG@10 over **all 100** and **11 nonempty** users,
validity/fallback count and rate, genuine-valid descriptive scores, average
generation time and input/output tokens (measurement denominators and missingness
explicit), total original runtime metadata, and served/genuine/fallback-only
candidate-selection distributions at all 50 original/presented positions plus
10-position bins with exposure denominators.

F1, F2 and F3 each have paired differences versus the same archived C_matched,
improved/worsened/tied counts, percentile-bootstrap 95% CIs with 20,000
replicates and seed 2027 for 100 and 11 users, top-10 intersection, Jaccard
and **AO@10** = mean prefix intersection/depth for depths 1..10. Both-valid
conditioning is separately descriptive. Per-user scores, flags, scalar agreement
and each selected asset's original/presented position are exported as JSONL/CSV.

Combined analysis reports mean, population SD (`ddof=0`), sample SD (`ddof=1`),
minimum, maximum and range of the three arm nDCGs for both cohorts. For the
primary repeated-measures comparison, compute each user's **mean of three
served nDCGs minus that user's C_matched nDCG**, then resample paired user rows.
All three repeat values remain together: **100 user samples, never 300**.
There is no fabricated mean ranking. The same procedure is applied to the 11
nonempty users. Seed-level spread is descriptive; three permutations and only
11 informative users limit power. Do not select outcomes or change benchmark B.

## Remaining GPU-side checks

F2/F3 results do not exist yet. Separate manual GPU approval is required after
G/H priority. Exact pinned wheel/T4 compatibility, existing cache completeness,
actual FP16 execution, token lengths/overflow and Drive durability/locks must
be verified in Colab. Local synthetic tests establish code contracts only.
