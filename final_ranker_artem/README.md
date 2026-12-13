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
