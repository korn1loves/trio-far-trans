# trio-far-trans
LLM4Rec HSE — FAR-Trans team project (trio)

## Replay the HW3 single-view comparison

Run from the repository root with Python 3.11.9, the raw data in `../data/FAR-Trans`, and the saved artifacts in `outputs/hw3-prep` and `outputs/hw2-starter-check`. The replay uses the saved Qwen responses and the Python standard library.

```powershell
python -B far-trans-llm/hw2_replay.py score --hw3 --template-only `
  --data-dir ../data/FAR-Trans `
  --starter-reference outputs/hw2-starter-check `
  --asset-inputs outputs/hw3-prep/asset_inputs.json `
  --generation-export outputs/hw3-prep/encoder_v3_generations.json `
  --output-dir outputs/hw3-template-only-replay
```

Use a fresh ignored output directory for each run. `--template-only` adds the template-text-only ranking and writes the paired Qwen-only minus template-only bootstrap to `comparison.json`.
