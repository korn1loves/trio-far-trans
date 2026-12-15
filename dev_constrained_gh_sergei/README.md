# Dev100 Ranker G/H

G uses the prompt from C_matched and H uses the exact F1 permutation (seed
2026). Both use the June Dev100 cohort, the pinned Qwen3-1.7B, and the audited
C sampling configuration. The trie allows exactly ten distinct candidate
ISINs in a JSON array, followed by EOS. The mask acts before the sampling
warpers. It also restricts the punctuation and token paths of the JSON output.

The original output validator still checks served rankings. Inference errors
use the original canonical Latest Buy fallback. A broken token constraint stops
the run and leaves the attempt in its checkpoint. The main four paired
contrasts use served nDCG@10 for all 100 and for the 11 users with labels.
The H−G versus F1−C interaction measures how the order effect changes under
this specific constraint and permutation on the development cohort.

## Prepare

From the repository root:

```bash
python3 -B -m unittest dev_constrained_gh_sergei.test_constraint
python3 -B -m dev_constrained_gh_sergei.experiment prepare \
  --c-archive /path/to/Trio_Artem_Qwen3_results_COMPLETE.zip \
  --f-archive /path/to/Artem_Dev100_Position_F_RESULTS.zip \
  --data-dir /path/to/FAR-Trans \
  --output /outside/repository/Trio_Dev100_GH_Bundle.zip
```

Preparation uses the original June protocol hashes and compares every
reconstructed C/F request byte-for-byte with the completed F archive. The
bundle contains source, Dev100 inputs and evaluation files. The ground-truth
file is read for evaluation after ranking. No official benchmark files or
model weights are packaged.

## Run on T4

Extract the handoff ZIP, put the inner bundle in the notebook's Drive folder,
and open `Trio_Dev100_GH_Colab.ipynb` in the same pinned Tesla T4 environment
as F. Set the cache path if your existing Qwen cache is elsewhere and follow
the notebook cells. The environment and both sets of rendered prompts must
match the saved experiment before inference. The run writes separate durable
G/H checkpoints, raw responses, predictions, and paired metrics to
`Trio_Dev100_GH_RESULTS.zip`.
