# GSB433 benchmark method B reproduction

Supplementary post-experiment reproduction helper for the submitted GSB433
benchmark method B (Frequency–Recency). It does not change the submitted
benchmark, model selection, parameters, predictions, report, or prior results.
No new research experiment or model selection is introduced.

## What is reproduced

- Method: `control_b_frequency_recency`
- Users: 433
- Recommendations: 4,330 (10 per user)
- Mean binary nDCG@10: `0.5259297299063989`
- Predictions SHA-256: `982f0a762cec6b397520227ac42477894cec07597e5b8542068da8461455a455`
- Original source commit: `3398cd182e5b78a8272fc614ae76a1a3179f5b1c`

The helper rebuilds B from the public repository, the authorized FAR-Trans
data and the official course package. It does not require a private team
prediction archive, model weights, a GPU, or network access after the source
checkout, dataset and package are available locally. It constructs candidates
from pre-cutoff history only; the official evaluator reads evaluation labels
after the predictions CSV has been written.

## B versus C

B is the submitted benchmark method: a deterministic Frequency–Recency control
over the eligible universe. It uses pre-cutoff purchase frequency, 180-day
recency and popularity with weights `0.45`, `0.45` and `0.10`.

C is the separate Qwen3-1.7B latest-buy reranking research experiment. C is not
reproduced here, is not used by this helper, and does not affect the submitted
method selection.

## Environment

- CPython 3.11.x; audited with CPython 3.11.9. Python 3.10+ is sufficient for
  the official evaluator.
- Git 2.x, required because the helper verifies the exact source commit.
- Python standard library only. No third-party packages, model artifacts, GPU,
  credentials, or private services are required.

## Required inputs

1. Authorized FAR-Trans data from the University of Glasgow:
   <https://researchdata.gla.ac.uk/1658/>.
   The data directory must contain `transactions.csv`, `asset_information.csv`,
   `customer_information.csv` and `close_prices.csv`.
2. The official course package `FAR_Trans_GSB_Final_433_v2.zip`, extracted.
   The package directory must contain `fkn_final_evaluate.py`, `protocol.json`,
   `users.txt` and `far_trans_starter/`.
   Audited package ZIP SHA-256:
   `2fa82442a28661377ad5742e029357fd8d8e0a9f16c1f9a33f0ec1283a53e43b`.

Neither input is redistributed in this directory. The official evaluator
verifies the dataset and user-list hashes against `protocol.json`.

## Reproduce from a fresh checkout

```bash
git clone --branch encoder/hw3-paraphrase-only \
  https://github.com/korn1loves/trio-far-trans.git
cd trio-far-trans/reproducibility/gsb433

git clone --no-checkout https://github.com/korn1loves/trio-far-trans.git team-source
git -C team-source -c core.autocrlf=false checkout --detach \
  3398cd182e5b78a8272fc614ae76a1a3179f5b1c

python -B rebuild_B.py \
  --repo team-source \
  --data "path/to/FAR-Trans" \
  --kit "path/to/FAR_Trans_GSB_Final_433_v2" \
  --out rebuilt-B
```

Replace the two `path/to/...` placeholders. Use a new `--out` directory for each
run; the helper refuses an existing directory. `team-source` is a temporary
source checkout and is not part of this package.

Expected console output:

```text
Verified B 0.5259297299063989 982f0a762cec6b397520227ac42477894cec07597e5b8542068da8461455a455
```

The helper checks:

- `HEAD` of `team-source` is exactly
  `3398cd182e5b78a8272fc614ae76a1a3179f5b1c`.
- SHA-256 of `ranker_artem/adapter.py`, `ranker_artem/ranker.py` and
  `starter/starter.py` after normalizing CRLF line endings.
- The official protocol, users-file hash, cutoff, user count, eligible universe
  and history-only data load.
- The rebuilt CSV hash, row count and official evaluator result.

The rebuilt file is `rebuilt-B/predictions.csv`; its SHA-256 must be
`982f0a762cec6b397520227ac42477894cec07597e5b8542068da8461455a455`.
The evaluator output is written to `rebuilt-B/evaluation_B.json`.

The same CSV hash was confirmed byte-for-byte against the submitted benchmark
predictions file during the audit. The package does not contain that file or any
raw predictions.

## Direct official evaluation

From the extracted official package directory, score the rebuilt file directly:

```bash
python -B fkn_final_evaluate.py \
  --data-dir "path/to/FAR-Trans" \
  --predictions "path/to/rebuilt-B/predictions.csv"
```

Expected JSON fields include:

```json
"method": "control_b_frequency_recency",
"protocol_sha256": "6bd2b7ef52c4e213f82537c73247e8d920ffcaa8430bff7153015ec23ea764a9",
"predictions_sha256": "982f0a762cec6b397520227ac42477894cec07597e5b8542068da8461455a455",
"metrics": {
  "users": 433,
  "nonempty_truth_users": 433,
  "empty_truth_users": 0,
  "ndcg_at_10": 0.5259297299063989,
  "ndcg_at_10_nonempty": 0.5259297299063989
}
```

## Files

- `rebuild_B.py`: independent replay helper.
- `evaluation_B.json`: aggregate official evaluator result from the audited run.
- `README.md`: this guide.

This directory contains no raw predictions, customer identifiers, datasets,
model weights, caches, credentials or private session logs.
