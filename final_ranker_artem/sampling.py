"""Explicit reconstruction of the archived C sampling policy, not a new tuning run.

The historical ranker implementation and archived metadata remain immutable.
Only this official adapter overrides the generation call and attests the actual
Transformers resolver result before decoding. No labels or scores are used.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy

from ranker_artem import runtime as original

POLICY = 'official-c-v2-reconstructed-historical-sampling'
# From the completed archived C invocation warning, with top_k=0 retained by
# Transformers 4.57.6 because it is not the global default (50).
CHANGES = {'do_sample': True, 'temperature': 0.6, 'top_p': 0.95, 'bos_token_id': 151643}
GENERATION = {**original.GENERATION, **CHANGES}
CALL_OVERRIDES = {'use_model_defaults': False, **GENERATION,
                  'eos_token_id': [151645, 151643], 'pad_token_id': 151643}
NATIVE_EXPECTED = {'do_sample': True, 'temperature': 0.6, 'top_p': 0.95,
                   'top_k': 20, 'bos_token_id': 151643, 'pad_token_id': 151643,
                   'eos_token_id': [151645, 151643]}
AUDIT = {'archive_sha256': '24a41835a3c6060a4f3426cd7fe8938a51573ce894da1bc183cb098cb931e2a7',
         'source_commit': 'd8f25b5df1680de53f61dc0e06e7b9cf2b00e990',
         'native_generation_json_sha256': '2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2',
         'evidence': 'Archived completed invocation warning + pinned native defaults + original source + 4.57.6 resolver regression',
         'limitation': 'Historical C has no per-request resolved config trace; reconstructed sampling, not verified historical greedy.'}


class SamplingContractError(Exception):
    """Fatal policy violation: never turn it into a served fallback or retry."""


def require(condition, message):
    if not condition:
        raise SamplingContractError(message)


def expected_resolved(historical_supplied):
    return {**copy.deepcopy(historical_supplied), **CHANGES}


def validate_snapshot(snapshot, expected):
    require(isinstance(snapshot, dict) and snapshot == expected,
            'Full resolved sampling configuration differs from reconstructed historical C')
    for key, value in CALL_OVERRIDES.items():
        if key != 'use_model_defaults':
            require(type(snapshot.get(key)) is type(value) and snapshot[key] == value,
                    f'Wrong resolved sampling parameter: {key}')
    return copy.deepcopy(snapshot)


def validate_config(config, expected):
    result = validate_snapshot(config.to_dict(), expected)
    mode = config.get_generation_mode()
    require(getattr(mode, 'value', mode) == 'sample', 'Resolved generation mode is not sample')
    return result


def preview(model, supplied, expected):
    resolved, _ = model._prepare_generation_config(copy.deepcopy(supplied), **CALL_OVERRIDES)
    return validate_config(resolved, expected)


@contextmanager
def instance_override(obj, name, replacement):
    had = name in obj.__dict__
    prior = obj.__dict__.get(name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        if had:
            setattr(obj, name, prior)
        else:
            delattr(obj, name)


@contextmanager
def checked_generate(model, expected, evidence):
    """Wrap only this model instance, preserving original tokenization/seed/timing.

    The hook verifies the config returned by the real resolver inside generate,
    not merely a preview or the supplied GenerationConfig.
    """
    generate = model.generate
    resolver = model._prepare_generation_config

    def checked_resolver(generation_config, use_model_defaults=None, **kwargs):
        require(use_model_defaults is False, 'Actual generation did not disable native defaults')
        for key, value in CALL_OVERRIDES.items():
            if key != 'use_model_defaults':
                require(type(kwargs.get(key)) is type(value) and kwargs[key] == value,
                        f'Actual generation missing explicit argument: {key}')
        resolved, rest = resolver(generation_config, use_model_defaults=use_model_defaults, **kwargs)
        evidence['resolved_generation_config'] = validate_config(resolved, expected)
        evidence['resolved_generation_mode'] = 'sample'
        evidence['generation_resolution_verified'] = True
        evidence['generation_resolution_stage'] = 'inside model.generate before decoding dispatch'
        evidence['generation_resolver_calls'] += 1
        require(evidence['generation_resolver_calls'] == 1, 'Unexpected multiple resolver calls')
        return resolved, rest

    def explicit_generate(*args, **kwargs):
        require(not (set(kwargs) & set(CALL_OVERRIDES)), 'Unexpected generation override in frozen caller')
        require(evidence['generation_resolver_calls'] == 0, 'Unexpected repeated generation call')
        supplied = kwargs.get('generation_config')
        require(supplied is not None, 'Frozen caller omitted its GenerationConfig')
        evidence['pre_call_resolved_generation_config'] = preview(model, supplied, expected)
        with instance_override(model, '_prepare_generation_config', checked_resolver):
            output = generate(*args, **kwargs, **copy.deepcopy(CALL_OVERRIDES))
        require(evidence['generation_resolver_calls'] == 1, 'Actual generate did not invoke checked resolver')
        return output

    with instance_override(model, 'generate', explicit_generate):
        yield


def verify_evidence(evidence, expected, *, inference_error=None):
    require(evidence.get('generation_policy') == POLICY, 'Missing generation policy evidence')
    require(evidence.get('generation_call_kwargs') == CALL_OVERRIDES, 'Missing explicit sampling kwargs')
    if evidence.get('model_generate_called') is True:
        require(evidence.get('generation_resolution_verified') is True
                and evidence.get('generation_resolver_calls') == 1
                and evidence.get('resolved_generation_mode') == 'sample'
                and evidence.get('generation_resolution_stage') == 'inside model.generate before decoding dispatch',
                'Missing actual sampling resolution evidence')
        validate_snapshot(evidence.get('pre_call_resolved_generation_config'), expected)
        validate_snapshot(evidence.get('resolved_generation_config'), expected)
    else:
        require(evidence.get('model_generate_called') is False and inference_error is not None
                and evidence.get('generation_resolution_verified') is False
                and evidence.get('generation_resolver_calls') == 0,
                'Missing actual generation call or documented pre-generation failure')


class HistoricalSamplingGenerator(original.LocalGenerator):
    def __init__(self, *, historical_supplied, **kwargs):
        super().__init__(**kwargs)
        supplied = self.metadata['effective_generation_config']
        require(supplied == historical_supplied, 'Frozen historical supplied configuration changed')
        native = self.model.generation_config.to_dict()
        for key, value in NATIVE_EXPECTED.items():
            require(type(native.get(key)) is type(value) and native[key] == value,
                    f'Pinned native C config mismatch: {key}')
        self.expected_sampling = expected_resolved(historical_supplied)
        # The exact old call is previewed only (NO generation). Its warning is
        # expected; equality to the explicit sampling preview is a startup gate.
        old, _ = self.model._prepare_generation_config(copy.deepcopy(self.generation_config))
        historical_preview = validate_config(old, self.expected_sampling)
        explicit_preview = preview(self.model, self.generation_config, self.expected_sampling)
        require(historical_preview == explicit_preview, 'Legacy and explicit resolver previews differ')
        self.metadata.update(historical_supplied_generation_config=copy.deepcopy(supplied),
                             effective_generation_config=explicit_preview,
                             historical_call_resolved_preview=historical_preview,
                             generation_policy=POLICY, generation_call_kwargs=copy.deepcopy(CALL_OVERRIDES),
                             native_generation_config=native, historical_sampling_audit=copy.deepcopy(AUDIT))

    def generate(self, prompt):
        evidence = {'generation_policy': POLICY, 'generation_call_kwargs': copy.deepcopy(CALL_OVERRIDES),
                    'generation_resolution_verified': False, 'generation_resolver_calls': 0}
        try:
            with checked_generate(self.model, self.expected_sampling, evidence):
                result = super().generate(prompt)
        except original.GenerationFailure as error:
            error.evidence.update(evidence)
            verify_evidence(error.evidence, self.expected_sampling, inference_error=str(error))
            raise
        result.update(evidence)
        verify_evidence(result, self.expected_sampling)
        return result
