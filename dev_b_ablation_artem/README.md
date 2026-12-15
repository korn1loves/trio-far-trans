# Fixed Dev100 component ablations of Frequency-Recency B

Artem Bondarenko · Team Trio · `korn1loves/trio-far-trans`.

This is a development-only **CPU evaluation** of four prespecified methods:

| Method | Score |
|---|---|
| B | Original `0.45F + 0.45R + 0.10P` |
| B1 | Frequency `F` only |
| B2 | Recency `R` only |
| B3 | `0.5F + 0.5R`, without popularity |

No weights or half-life are tuned. The submitted Frequency-Recency **B remains
frozen**; this code makes no replacement-method decision and uses no official
evaluation outcomes. No GPU, LLM or model weights are required or loaded.

## Frozen protocol and reuse

`dev_model_e_artem.data` authenticates the original completed C archive:

```text
~/Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip
SHA-256 24a41835a3c6060a4f3426cd7fe8938a51573ce894da1bc183cb098cb931e2a7
```

It supplies the original 100 users, 50 ordered candidates per user, historical
features and protocol. The cutoff is **2021-06-01 exclusive** and the relevance
window is **[2021-06-01, 2021-07-01)**. The original source-data checksums and
June truth hash are verified. Truth has **11 nonempty and 89 empty users**; all
100 are retained in every method. Repeat purchases remain allowed.

Protocol hash:
`50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417`.

Canonical candidate hash:
`c22fca226152cc70db201d95b7c9d34c510f15de6b7d635cb6e6b7c003bc19d7`.

Features are taken directly from `ranker_artem.ranker.frequency_recency_scores`:

* F = `log1p(personal_buy_count) / log1p(max_count)` over the same user candidates.
* R = `2**(-calendar_day_age/180)` for candidates with personal Buy history;
  otherwise zero. The **180-day half-life is unchanged**.
* P = `log1p(global_distinct_buyers) / log1p(max_buyers)` over the same candidates.
* Zero normalization denominators produce zero. No variant renormalizes features.
* Ties: score descending, **original canonical position ascending**, ISIN ascending.

B reuses the original score arithmetic, and each user ranking is checked against
`ranker.control_b`. Archived B predictions and per-user scores are authenticated
and checked exactly, in addition to the required full-precision aggregate scores:

* All 100 users: **0.03317786607918255**.
* Nonempty 11 users: **0.301616964356205**.

The original `starter.ndcg10` and `starter.aggregate` evaluator is reused. Its
ideal-DCG denominator uses the full eligible June truth, not just relevant assets
inside the candidate set. Empty-truth users have zero scores.

## Paired comparisons

Every method includes per-user `ndcg_at_10`, B score and `difference_vs_b`.
Improved/worsened/tied counts compare exact user scores with B. Original B has
100 ties and a zero self-comparison interval.

The paired percentile bootstrap is reused directly from
`dev_position_f_artem.evaluate.bootstrap`: **20,000 user resamples, seed 2027,
95% confidence, linearly interpolated quantiles**. Each resample draws matched
user differences, preserving the pairing. All-user and nonempty-user intervals
are reported separately; the all-user analysis remains primary. A local RNG
does not mutate global random state. Mean paired differences and differences
of aggregate means are both retained, since floating-point accumulation may
differ in the last bit. Only 11 users have nonempty truth, limiting statistical
power; results are descriptive component ablations, not benchmark selection.

## Tests and actual CPU reproduction

Run from the repository root:

```bash
DEV_B_ABLATION_INTEGRATION=1 python3 -B -m unittest \
  dev_b_ablation_artem.test_ablation -v
```

The real-June integration tests verify exact B aggregate, per-user and Top-10
archive parity; temporal/cohort/candidate identity; and a complete result ZIP
roundtrip. Other tests cover component isolation, 180-day recency, normalization,
zero denominators, canonical ties, full-truth evaluation, all-user retention,
paired bootstrap, no ML/official-pipeline access, preservation auditing and
output/checksum failure conditions. With no integration flag, tests need only
synthetic data and the standard library.

Commit the intended source first: the production runner requires every bundled
source byte to match HEAD and records that implementation commit.

```bash
python3 -B -m dev_b_ablation_artem.evaluate run \
  --c-archive "$HOME/Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip" \
  --data-dir "$HOME/Project/data/FAR-Trans" \
  --output-dir "$HOME/Project/final_gsb_artem/dev100_b_ablations_results" \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_Dev100_B_ABLATIONS_RESULTS.zip"

python3 -B -m dev_b_ablation_artem.evaluate verify \
  --zip-path "$HOME/Project/final_gsb_artem/Artem_Dev100_B_ABLATIONS_RESULTS.zip"
```

All output destinations must be fresh and outside the repository. No existing
experiment or prediction file is overwritten. No tuning options are exposed.

## Output contents

The results ZIP contains:

* `REPORT.md`: full-precision method scores, paired deltas/counts, bootstrap CIs,
  protocol identity, exact B reproduction checks and measured execution time.
* `results/summary.json`: machine-readable metrics, comparisons, method timings,
  shared feature extraction time and CPU/backend metadata.
* `results/per_user.csv` and `.jsonl`: 400 method/user rows, in frozen user order.
* `results/predictions.csv`: 4,000 ranked rows, one Top-10 per user per method.
* `results/feature_scores.jsonl`: original F/R/P, canonical positions, B score
  and each variant score for all 5,000 candidates.
* `inputs/`: original archived candidate/protocol/prompt bytes and their reference
  manifest. `evaluation/`: frozen June-only truth and authenticated archived B
  metrics, predictions and user scores.
* `source/`: the exact committed implementation and reused runtime sources.
* `manifest.json`: protocol, archive, candidate/truth identities, fixed settings,
  commit, source hashes and artifact checksums.
* `checksums.sha256`: every member checksum, including the manifest.

The runner also saves `Artem_Dev100_B_ABLATIONS_RESULTS.zip.sha256` and
`Artem_Dev100_B_ABLATIONS_RESULTS.manifest.json` beside the ZIP. The latter is a
machine-readable receipt including the final ZIP checksum and exact results.
ZIP verification independently reconstructs all four rankings and re-evaluates
all per-user scores without loading the dataset or any official evaluation file.

Execution timing separates shared feature computation, per-method ranking and
scoring, and bootstrap time. Total wall/process CPU time includes source/archive
validation and June-truth loading through exact B parity verification; export
serialization, ZIP creation and post-export checks are excluded and explicitly
labelled. All source, tests and documentation are committed; results, predictions,
datasets and ZIPs remain external. Do not push without a separate instruction.

## Local validation record

The following regression run passed **157 tests, with no skips**, including
all **21 new B-ablation tests** and real archived-June integration:

```bash
DEV_B_ABLATION_INTEGRATION=1 DEV_E_INTEGRATION=1 DEV_F_INTEGRATION=1 \
FINAL_GSB_INTEGRATION=0 PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
  dev_b_ablation_artem.test_ablation ranker_artem.test_ranker \
  ranker_artem.test_runtime dev_model_e_artem.test_e dev_position_f_artem.test_f -v
```

The archived B aggregate, per-user and Top-10 parity checks all passed. A
hash-only preservation inventory of **317 pre-existing files**, including old
sources, experiment artifacts, candidate archives and external prediction files,
was captured before implementation and rechecked after the regression run.
Its manifest SHA-256 is
`2ad7ad90077b04073a24aad4a931d36d80ffc624a65009452d253a5548fa3add`.
No outcomes are parsed by the integrity audit. The pre-existing `.DS_Store`
user modification is preserved and excluded from the commit.
