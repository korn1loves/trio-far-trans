# Matched-quota diagnostic for frozen GSB433 outputs

Retrospective diagnostic that holds C's recorded rank-by-rank repeat/new slot pattern fixed and compares C with a deterministic B-matched control. It is not a deployable policy or a causal estimate.

## Method

- Inputs are the frozen canonical candidate ZIP, A/B evidence ZIP, C results ZIP, official GSB v2 evaluator ZIP, and the local FAR-Trans data directory.
- B is reconstructed over all 50 in-pool candidates with `0.45*F + 0.45*R + 0.10*P`:
  - `F = log1p(personal_historical_buy_count) / log1p(pool maximum)`, or zero when the maximum is zero.
  - `R = 2**(-age_days/180)` from `last_historical_buy_date` to the cutoff, or zero for unseen assets.
  - `P = log1p(global_historical_distinct_buyers) / log1p(pool maximum)`, or zero when the maximum is zero.
  - Ties use canonical candidate rank, then ISIN.
- The reconstruction must match every saved B top-ten position.
- At each C rank, the matched control takes the highest remaining B-ranked candidate in the same repeat/new class. Every user gets ten unique in-pool assets, and the class sequence matches C exactly.
- Construction reads only past-only candidate fields and saved rankings. `design_freeze.json` is written and verified before official truth is loaded.
- New-asset hits and nDCG differences use paired user bootstrap intervals: 20,000 shared resamples, NumPy PCG64 seed 2027, linear 95% quantiles.
- C fallback status is read from the logged `responses.jsonl` flag; it is never inferred from ranking equality.

## Run

From the repository root:

```powershell
python -B far-trans-llm/matched_quota/matched_quota.py run `
  --canonical-zip "path/to/Artem_GSB433_Canonical_Candidates.zip" `
  --ab-zip "path/to/GSB433_AB_Evidence.zip" `
  --c-zip "path/to/Artem_GSB433_C_RESULTS_v2.zip" `
  --official-package-zip "path/to/FAR_Trans_GSB_Final_433_v2.zip" `
  --data-dir "path/to/FAR-Trans" `
  --output-dir "outputs/matched-quota-<run-id>"
```

The output directory must be fresh and under the ignored `outputs/` tree. To inspect or run the stages separately, use `construct` (no truth access) and then `evaluate` (requires the frozen construction and truth inputs).

## Tests

```powershell
python -B -m unittest discover -s far-trans-llm/matched_quota -p "test_*.py" -v
```

Synthetic tests cover score ties, zero F/P denominators, all-repeat and all-new pools, mixed slot patterns, class exhaustion, uniqueness, empty truth, full eligible IDCG, and reproducible shared bootstrap resampling.

## Outputs

- `SUMMARY.md`: aggregate results, cohorts, verification, and caveats.
- `metrics.json`, `checks.json`, and `design_freeze.json`: aggregate metrics, frozen design, and passed checks.
- `hashes.json` and `run_manifest.json`: input/output hashes and run provenance.
- `per_user_metrics.csv` and `per_user_differences.csv`: local per-user records.
- `b_full_ranking.csv`, `b_full_scores.csv`, `b_matched_predictions.csv`, `candidate_classes.csv`, and `fallback_status.csv`: frozen construction data.
- `official_evaluation_*.json`: frozen evaluator outputs.

The analysis is retrospective and conditional on C's recorded outputs. It does not change the submission, tune a model, or use future information during construction.
