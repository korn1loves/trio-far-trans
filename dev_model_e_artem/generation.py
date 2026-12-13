"""E v2: explicit call overrides plus verification inside the actual HF resolver."""
from __future__ import annotations

import copy
from contextlib import contextmanager

from ranker_artem import adapter as frozen, runtime as original


POLICY = 'v2-explicit-generation-call-overrides'
CALL_OVERRIDES = {'use_model_defaults': False, **original.GENERATION}


def validate_resolved(config, native):
    expected = {**original.GENERATION, **{k: native[k] for k in ('bos_token_id', 'eos_token_id', 'pad_token_id')}}
    for key, value in expected.items():
        actual = getattr(config, key, None)
        if type(actual) is not type(value) or actual != value:
            raise RuntimeError(f'Resolved generation policy mismatch: {key}: {actual!r} != {value!r}')
    mode = config.get_generation_mode()
    mode = getattr(mode, 'value', mode)
    if mode != 'greedy_search':
        raise RuntimeError(f'Resolved generation mode is not greedy_search: {mode}')
    return config.to_dict()


def preview(model, supplied, native):
    resolved, _ = model._prepare_generation_config(copy.deepcopy(supplied), **CALL_OVERRIDES)
    return validate_resolved(resolved, native)


@contextmanager
def verify_actual_resolution(model, evidence, native):
    """Guard the E model instance only; restore it even after errors/interrupts.

    The preview alone is insufficient. This hook observes the result of the
    resolver called FROM model.generate(), before generation-mode dispatch.
    No frozen C method/global or Transformers class is patched.
    """
    resolver = model._prepare_generation_config
    had_instance_method = '_prepare_generation_config' in model.__dict__
    old_instance_method = model.__dict__.get('_prepare_generation_config')

    def checked(generation_config, use_model_defaults=None, **kwargs):
        if use_model_defaults is not False:
            raise RuntimeError('Actual model.generate did not disable model-default overrides')
        for key, value in original.GENERATION.items():
            if type(kwargs.get(key)) is not type(value) or kwargs[key] != value:
                raise RuntimeError(f'Actual model.generate is missing explicit frozen argument: {key}')
        resolved, model_kwargs = resolver(generation_config, use_model_defaults=use_model_defaults, **kwargs)
        snapshot = validate_resolved(resolved, native)
        evidence['resolved_generation_config'] = snapshot
        evidence['resolved_generation_mode'] = 'greedy_search'
        evidence['generation_resolution_verified'] = True
        evidence['generation_resolution_stage'] = 'inside model.generate before decoding dispatch'
        evidence['generation_resolver_calls'] += 1
        return resolved, model_kwargs

    model._prepare_generation_config = checked
    try:
        yield
    finally:
        if had_instance_method:
            model._prepare_generation_config = old_instance_method
        else:
            del model._prepare_generation_config


def verify_evidence(evidence, native):
    frozen.require(evidence.get('generation_call_kwargs') == CALL_OVERRIDES, 'Missing explicit v2 generation call evidence')
    if evidence.get('model_generate_called'):
        frozen.require(evidence.get('generation_resolution_verified') is True
                       and evidence.get('resolved_generation_mode') == 'greedy_search'
                       and evidence.get('generation_resolver_calls', 0) >= 1, 'Missing actual greedy-resolution evidence')
        resolved = evidence.get('resolved_generation_config', {})
        expected = {**original.GENERATION, **{k: native[k] for k in ('bos_token_id', 'eos_token_id', 'pad_token_id')}}
        frozen.require(all(type(resolved.get(k)) is type(v) and resolved[k] == v for k, v in expected.items()),
                       'Cached resolved generation settings changed')
