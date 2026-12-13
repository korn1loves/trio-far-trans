# Generation resolution audit — E v2 hotfix

## Root cause (Transformers 4.57.6)

Source: https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/utils.py

Full upstream source SHA-256:
`55fd5c50aa785e226afa03e4507b8d27c0328714c0bd048bc60af9e8813a1173`.
Verbatim resolver method SHA-256 (dedented, trailing newline):
`a6e4b5c2ff2f312eb8382546d08a4c0137c831fc3c970b930be9820943a4794d`.
The Apache-2.0 method is preserved in `transformers_4576_resolver.txt` for
no-weights regression tests. Tests execute that upstream resolver, not a rewritten
approximation of the override algorithm; lightweight configuration objects model
the relevant documented GenerationConfig defaults.
Those defaults were also checked against v4.57.6 `configuration_utils.py`
(SHA-256 `d83f2281f939402be1633a29f3c760e29f5d2f284258d8ed99693b873744074b`):
do_sample=false, temperature/top_p=1.0, top_k=50, beams/return sequences=1,
max_new_tokens=null.

`GenerationMixin._prepare_generation_config` deep-copies the supplied config.
With `use_model_defaults=None` and model generation-config version >=4.50.0,
values equal to GLOBAL GenerationConfig defaults can be replaced by MODEL
defaults. Explicit kwargs are applied last. Thus explicitly constructing an
object with `do_sample=False`, temperature/top-p=1 does not protect those values.
Recording `self.generation_config.to_dict()` before `generate()` does not record
the actual resolved configuration. `_sample` alone is not proof of sampling:
Transformers also dispatches greedy search through that method.

## Archived C evidence — results are preserved, not relabelled

Archive: `Trio_Artem_Qwen3_results_COMPLETE.zip`, SHA-256
`24a41835a3c6060a4f3426cd7fe8938a51573ce894da1bc183cb098cb931e2a7`.
Source commit: `d8f25b5df1680de53f61dc0e06e7b9cf2b00e990`.
Actual source call (`ranker_artem/runtime.py:149`):

```python
self.model.generate(**inputs, generation_config=self.generation_config)
```

No explicit `use_model_defaults` or decoding kwargs were passed. Stored metadata
declares greedy, but records the pre-resolution object. No per-response actual
resolved-generation snapshot was saved. The archive's `gpu_inference.log` has
the following warning twice: before an interrupted invocation, and again in the
resumed invocation which completed and printed the final 100-user result:

```text
`generation_config` default values have been modified to match model-specific defaults: {'do_sample': True, 'temperature': 0.6, 'top_p': 0.95, 'bos_token_id': 151643}. If this is not desired, please set these values explicitly.
```

Pinned C native generation JSON:
https://huggingface.co/Qwen/Qwen3-1.7B/raw/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/generation_config.json

Native file SHA-256:
`2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2`.
It declares do_sample=true, temperature=0.6, top_p=0.95, top_k=20,
BOS/PAD=151643, EOS=[151645,151643], version=4.51.0. Under the observed C call,
the resolver reproduces the logged changes; top_k stays 0 because it differs
from the GLOBAL default 50. Seed 42 and repeated-request seeding do not make
sampling into greedy decoding.

**Conclusion:** historical greedy decoding cannot be established; the source,
native defaults and completed-invocation warning provide positive evidence of
model-default sampling. There is no saved per-request resolved-config trace to
independently attest every token call. The archived score 0.0316762866212134,
83 valid / 17 fallback outputs, raw responses, method ID, manifests and bundles
remain untouched historical observations. Do not describe that result as
verified greedy. E v2 versus archived C is not a decoding-matched comparison.
The accepted official C runner inherits the affected call; it must not be used
for a claimed-greedy official run without a separately authorized correction.
No official inference or official evaluation is performed by this audit.

## E v1 synthetic smoke

The user-reported successful T4/FP16 smoke is recorded separately in
`v1_smoke_user_report.json`, explicitly marked not independently verified locally.
It establishes useful memory/validity diagnostics but not greedy behavior: its
warning changes do_sample to true, temperature to 0.7 and top_p to 0.8. Dev100
inference had not started. Raw Colab files are unavailable to this Mac. The v2
notebook captures any visible old local run/store into a separate checksummed
historical diagnostic ZIP and never modifies or resumes that evidence as v2.

## E v2 correction and evidence

`model.generate` receives `use_model_defaults=False` and every frozen decoding
knob as an explicit kwarg, including do_sample=false, temperature/top_p=1,
top_k=0, one beam/sequence and max_new_tokens=512. All other method settings,
candidate/prompt content, model revision, FP16, native token IDs, evaluator and
fallback remain unchanged.

A real-resolver preview is checked before each call. A scoped E-instance-only
hook checks the resolver invoked INSIDE `model.generate`, before decoding
dispatch. Each response records explicit call kwargs, the actual resolved full
configuration, resolver-call count, and `greedy_search` mode. A mismatch stops
execution; the stored object alone is never accepted as proof. Greedy may still
emit a harmless warning that top_k is unused: that is not model-default fallback.

v2 has a fresh identity, local run, persistent store and smoke. Old checkpoints
cannot resume under the new source/config identity. The existing pinned model
cache is reused offline; no weights need downloading again.
