# Candidate-name ablation D — Artem Bondarenko / Team Trio

HSE LLM4Rec Homework 3, **GSB/AVITO**, Ranker track. Governing shared guide:
`starter/instructions/project_GSB_AVITO.md` (six sessions). RAG and fine-tuning
are optional; Session 3 permits a first controlled experiment for the chosen track.
The current [Homework 3 requirements](https://raw.githubusercontent.com/dryjins/RecSys-LLMs/main/project/far-trans/instructions/homework3.md)
require the main experiment, one focused ablation, failure analysis, personal
hand-worked verification, an individual PDF (at most five pages excluding
references), and an AI-session export preserving code/tool calls/results.

## Question and status

The original main question remains whether zero-shot Qwen reranking adds ordering
value over latest-buy order A and fixed frequency–recency control B. This focused
ablation asks whether informative **candidate names** affect ranking, validity or
binary nDCG@10. It changes only `as_of_name` values to `"unknown"`; the JSON key,
original ISINs, all other supplied features, instructions and serialization remain.

**C was measured on a real T4. D is implemented but NOT RUN with a real model.**
Preparation is not inference; injected-generator artifacts are always **TEST ONLY**.
No D measurement is supplied by this repository before an authorized GPU run.
Original HW2/starter sources and saved outputs are not edited. There is no global
monkey-patching in the implementation.

The original archive's full experiment SHA256 is:
`4055c9e2176b4472fe3defc1aca4df7d58dbc33463f92b2c8acfb42dbe5cfb42`.
The initially supplied expected string was a matching shortened prefix. The archive
SHA256 verified during Phase 2 is:
`24a41835a3c6060a4f3426cd7fe8938a51573ce894da1bc183cb098cb931e2a7`.
The verifier checks the full canonical experiment hash rather than treating the
shortened string as a complete SHA256.

## Modules and integrity

- `ablation.py`: immutable name-only copies, delegation to the original C builder,
  paired prompt assertions and historical-feature/evaluation-label hashes.
- `evidence.py`: read-only ZIP/directory verification without extraction. Checks
  ZIP CRCs, saved checksums, state/manifest equality, code and baseline provenance,
  every durable response, strict validation/fallback, predictions and recomputed
  full-precision aggregate/per-user scores. Computes hashes for all archive members,
  including auxiliary files without original SHA256 declarations.
- `runtime.py`: distinct D identity and output directory, preparation, inference,
  exclusive lock, atomic checksummed per-user responses, safe resume and D scoring.
  Reuses the frozen `LocalGenerator`, strict validator, fallback, scorer and
  checkpoint helpers. The original C runner/finalizer is not called for D.
- `compare.py`: refuses prepared/incomplete/TEST ONLY D evidence through its public
  CLI. After genuine D completion, reports the four original baselines, A, B, C,
  D and paired failure analysis. Diagnostic parsing cannot repair rankings.

Fixed protocol:

```text
100 warm users in saved protocol order; 767 eligible assets; repeat purchases allowed
cutoff exclusive: 2021-06-01; labels: [2021-06-01, 2021-07-01)
candidate policy: latest_buy_top50_popularity_fill, exact original order
protocol: 50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417
ordered candidates: c22fca226152cc70db201d95b7c9d34c510f15de6b7d635cb6e6b7c003bc19d7
```

All 100 users remain, including 89 with empty truth and every fallback. Primary
nDCG@10 averages all 100; the nonempty mean explicitly covers 11 users. Truth is
used only for evaluation, never supplied to a prompt. IDCG uses the full eligible
truth set, not just relevant candidates. Canonical fallback is always A, with no
regeneration, ID repair or parser extraction. Original classical baseline algorithms
retain their own unchanged candidate/retrieval behavior.

`canonical_candidates.jsonl` preserves the original named historical records for
byte comparison with C. `masked_candidates.jsonl` records the D prompt-building
copies, with every name unknown. Neither includes future truth. Names occur only
as unknown in D's actual prompts/rendered prompts. User linkage stays in ignored
outputs, never in the prompt itself or in Git.

## Local checks and safe preparation

Run from the repository root with Python 3.10+ and the standard library only:

```bash
TMPDIR="$PWD/starter/outputs" PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s starter -p 'test_starter.py' -v
TMPDIR="$PWD/starter/outputs" PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s ranker_artem -p 'test_ranker.py' -v
TMPDIR="$PWD/starter/outputs" PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s ranker_artem -p 'test_runtime.py' -v
TMPDIR="$PWD/starter/outputs" PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s session3_ranker_artem -t . -p 'test_*.py' -v

PYTHONDONTWRITEBYTECODE=1 python3 -B -m session3_ranker_artem.runtime verify-c \
  --data-dir "$HOME/Project/data/FAR-Trans" \
  --c-archive "$HOME/Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip"

# Choose an unused directory; prepare imports/loads no tokenizer, torch or model.
PYTHONDONTWRITEBYTECODE=1 python3 -B -m session3_ranker_artem.runtime prepare \
  --data-dir "$HOME/Project/data/FAR-Trans" \
  --c-archive "$HOME/Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip" \
  --output-dir starter/outputs/session3_ranker_artem_d_prepared_01 \
  --device cuda --precision float16
```

Preparation saves protocol, original/masked candidate records, exact prompts,
reference verification (all 114 archive-member hashes), ablation assertions,
protected-HW2 file inventory and run state. It writes no predictions or metrics.
The experiment hash binds original and new code hashes, reference archive and
experiment identities, model/settings, ordered prompts/candidates, non-name features
and an **evaluation-only** truth hash. Prompt/experiment hashes differ from C;
protocol, candidate and non-name feature hashes match.

## Later Colab T4 execution — only after separate inference authorization

Transfer the unchanged HW2 code and baseline's five files, these new source/test/docs
files, the four matching data CSVs, and the original C archive. Keep exact source
bytes, including the original stale README: it is part of C's code provenance.
Record the actual experiment commit when authorized; code content hashes also bind
the currently uncommitted additive implementation.

The **actual measured C environment**, not the old HW2 README's illustrative pins:

| Component | Required value |
|---|---|
| Python | 3.13.16 |
| GPU / precision | Tesla T4 / float16; 15,637,086,208 bytes; compute capability 7.5 |
| CUDA runtime | 13.0 |
| torch | 2.14.1+cu130 |
| transformers | 4.57.6 |
| tokenizers | 0.22.2 |
| huggingface-hub | 0.36.2 |
| safetensors | 0.8.0 |
| numpy | 2.4.6 |

No installation commands are executed or implied by preparation. Reconstruct this
environment on the GPU host before inference. Package/Python preflight rejects
mismatches; the backend also checks exact GPU identity, precision, template hash,
model/tokenizer revisions and the **entire effective generation configuration**
before the first recommendation. Host kernel/CPU differences are explicitly
recorded and printed; they do not silently change model settings. Full backend
metadata must remain identical within one D run for pending-user resumption.

Model/tokenizer: `Qwen/Qwen3-1.7B`, immutable revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Thinking disabled, greedy, seed 42,
batch 1, one beam, 512 maximum new tokens, 8192 total context, no truncation.
Temperature 1.0, top_p 1.0, top_k 0, repetition penalty 1.0, use_cache true.
EOS `[151645,151643]`; pad `151643`. Every effective default is compared with C.
Deterministic torch algorithms remain **not enforced**, matching C.

With a matching environment and the pinned model already cached, run from
`/content/trio-far-trans` (adjust only the explicit input paths):

```bash
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="/content/trio-far-trans/starter/outputs/hf_cache"
DATA="/content/inputs/FAR-Trans"
BASELINE="/content/inputs/session2_baseline"
C="/content/inputs/Trio_Artem_Qwen3_results_COMPLETE.zip"
D="starter/outputs/session3_ranker_artem_d_t4_fp16_01"

python -B -m session3_ranker_artem.runtime prepare \
  --data-dir "$DATA" --baseline-dir "$BASELINE" --c-archive "$C" \
  --output-dir "$D" --device cuda --precision float16

# REAL INFERENCE: future authorized phase only. Cached model, network disabled.
HF_HUB_OFFLINE=1 python -B -m session3_ranker_artem.runtime infer \
  --data-dir "$DATA" --baseline-dir "$BASELINE" --c-archive "$C" \
  --output-dir "$D" --device cuda --precision float16 --resume

# After genuine completion only; comparison also requires a fresh directory.
python -B -m session3_ranker_artem.compare \
  --data-dir "$DATA" --baseline-dir "$BASELINE" --c-archive "$C" \
  --d-output "$D" --output-dir starter/outputs/session3_ranker_artem_cd_comparison_01
```

If the pinned model is absent, a future explicitly authorized first download can
use the same `infer` command **without** `HF_HUB_OFFLINE=1` and **with**
`--allow-download`. Downloads are otherwise disabled by the original backend.
No model download or real inference is authorized in Phase 2.

New experiments require fresh output directories. `--resume` applies only to the
same prepared/incomplete D job. Original C/classical directories are rejected
before taking a writer lock. Invalid/error responses are durably cached and never
retried until valid. Unexpected errors/startup failures/interruptions leave an
INCOMPLETE job, not fabricated 100-user fallback results.

The CLI records atomic checksummed responses after every completed user. Keep the
whole run on persistent storage that supports Linux `flock`, atomic replacement
and fsync, or copy consistent checkpoint snapshots to Drive before terminating a
VM. Local `/content` alone does not survive VM deletion. Direct Drive/FUSE locking
semantics have not been tested; ordinary Python/Colab disconnects can resume while
the VM remains alive. A new VM is resumable only when saved backend metadata and
all protected input/source files still match. Preserve partial evidence and use a
fresh run if the environment changes; do not merge incompatible responses.

Completed runs include seven methods (four baselines, A, B, D), all raw responses,
per-user caches, exact prompts, token counts/timings/memory and environment metadata.
`artifact_inventory.json` hashes all finalized artifacts, including caches,
invocations and manifests; its separate `.sha256` sidecar avoids self-hashing.
Model loading and invocation timing are logged separately; generation totals use
original response times, including on replay. Preparation time is separate and
training is absent. End-to-end timing is labeled by scope, not invented for C.

## Comparison and failure analysis

The comparison produces `comparison.json`, `paired_per_user.jsonl`,
`paired_per_user.csv` and an artifact inventory. It retains full-precision scores;
the console displays four decimals. It includes all eight requested method rows,
paired all/nonempty deltas, all four validity transitions, exact Top-10 equality,
overlap/Jaccard, valid unchanged-vs-A cases, both-valid and all-user win/tie/loss
counts, raw-output duplicate/out-of-candidate diagnostics, inference errors,
fallback rates, tokens/time and all 11 nonempty users.

Duplicate counts distinguish affected responses from extra occurrences;
out-of-candidate counts distinguish affected responses from entries. Malformed JSON
is not substring-extracted for diagnosis. Multiple defects can be counted in one
parseable response. Diagnostic parsing never changes strict evaluation or fallback.
Cases are selected reproducibly as the first matching protocol-order user; absent
categories are null, not fabricated examples. Both-valid diagnostics are secondary,
not substitutes for the fallback-inclusive primary result.

Known fixed-pool coverage: 17/18 relevant user–asset pairs, 10/11 nonempty users with
any relevant candidate. The user at 1-based protocol position 47 has no retrievable
future item and must score zero under either reranker. The 89 empty-truth users
still count for behavior and validity. Equal nDCG does not imply equal rankings.

Interpretation must discuss shorter prompts/token positions, the `unknown`
missingness cue, original ISIN identity knowledge, pretrained post-2021 knowledge,
environment nondeterminism, fallback changes and the small informative subgroup.
The ablation is not a test of identity-free or recency-free recommendation.

For personal verification, choose the first both-valid nonempty case with changed
rankings (or a documented null case), inspect the paired prompts and 50 IDs, mark
relevant Top-10 positions, and hand-compute DCG/IDCG using the full eligible truth.
Record the worksheet and independently compare both scores and their difference
with the saved per-user row. AI-assisted checks do not claim personal verification.

The instructor's provided CBF-candidate LLMRank comparison remains contextual:
published 0.0201 / 0.1827 with 22 fallbacks. It is not the fixed-latest-buy C/D
control and is not remeasured by this package. Final PDF/AI export should distinguish
the earlier real C GPU work, this local implementation/preparation, and future D
inference, with concrete personal contributions and the actual experiment commit.
