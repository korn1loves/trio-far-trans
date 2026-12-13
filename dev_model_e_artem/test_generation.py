"""No-weight regression tests executing the verbatim Transformers 4.57.6 resolver."""
from __future__ import annotations

import ast
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from ranker_artem import runtime as original
from . import generation


class Config:
    """Relevant GenerationConfig global defaults; no decoding or model simulation."""
    def __init__(self, **kwargs):
        self.__dict__.update({'do_sample': False, 'temperature': 1.0, 'top_p': 1.0, 'top_k': 50,
                              'num_beams': 1, 'num_return_sequences': 1, 'max_new_tokens': None,
                              'use_cache': True, 'repetition_penalty': 1.0, 'bos_token_id': None,
                              'eos_token_id': None, 'pad_token_id': None, 'decoder_start_token_id': None,
                              'cache_implementation': None, 'output_attentions': False, 'output_hidden_states': False,
                              '_from_model_config': False, 'transformers_version': '4.57.6'})
        self.__dict__.update(kwargs)

    def update(self, **kwargs):
        remaining = {}
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                remaining[key] = value
        return remaining

    def to_dict(self):
        return copy.deepcopy(vars(self))

    def get_generation_mode(self):
        return SimpleNamespace(value='sample' if self.do_sample else 'greedy_search')


class Version:
    def __init__(self, value):
        self.base_version = str(value)
        self.parts = tuple(int(p) for p in self.base_version.split('.'))
    def __ge__(self, other):
        return self.parts >= other.parts


SOURCE = Path(__file__).with_name('transformers_4576_resolver.txt').read_text()
NAMESPACE = {'copy': copy, 'GenerationConfig': Config, 'version': SimpleNamespace(parse=Version), 'logger': Mock()}
exec(compile('from __future__ import annotations\n' + SOURCE, 'upstream_transformers_4576_resolver', 'exec'), NAMESPACE)
RESOLVER = NAMESPACE['_prepare_generation_config']
NATIVE = {'bos_token_id': 151643, 'eos_token_id': [151645, 151643], 'pad_token_id': 151643,
          'do_sample': True, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'transformers_version': '4.51.0'}


class ResolverModel:
    _prepare_generation_config = RESOLVER
    def __init__(self, native=None):
        self.generation_config = Config(**(native or NATIVE))


def supplied():
    return Config(**dict(NATIVE, **original.GENERATION))


class ResolutionRegression(unittest.TestCase):
    def test_upstream_method_is_verbatim_by_hash(self):
        node = next(n for n in ast.parse(SOURCE).body if isinstance(n, ast.FunctionDef))
        code = '\n'.join(SOURCE.splitlines()[node.lineno - 1:node.end_lineno]) + '\n'
        self.assertEqual(hashlib.sha256(code.encode()).hexdigest(),
                         'a6e4b5c2ff2f312eb8382546d08a4c0137c831fc3c970b930be9820943a4794d')

    def test_old_e_stored_false_is_overridden_to_native_sampling(self):
        model, config = ResolverModel(), supplied()
        resolved, _ = model._prepare_generation_config(config)
        self.assertFalse(config.do_sample)  # stored object is misleading, unchanged
        self.assertEqual((resolved.do_sample, resolved.temperature, resolved.top_p, resolved.top_k), (True, 0.7, 0.8, 0))
        self.assertEqual(resolved.get_generation_mode().value, 'sample')

    def test_archived_c_call_reproduces_its_logged_overrides(self):
        native_c = dict(NATIVE, temperature=0.6, top_p=0.95)
        model = ResolverModel(native_c)
        config = Config(**original.GENERATION, eos_token_id=NATIVE['eos_token_id'], pad_token_id=151643)
        resolved, _ = model._prepare_generation_config(config)
        self.assertEqual((resolved.do_sample, resolved.temperature, resolved.top_p, resolved.bos_token_id), (True, 0.6, 0.95, 151643))

    def test_explicit_v2_overrides_resolve_greedy_against_sampling_defaults(self):
        model, config = ResolverModel(), supplied()
        result = generation.preview(model, config, NATIVE)
        self.assertFalse(result['do_sample'])
        self.assertEqual((result['temperature'], result['top_p'], result['top_k']), (1.0, 1.0, 0))
        self.assertEqual(result['eos_token_id'], NATIVE['eos_token_id'])

    def test_actual_inside_generate_resolution_is_checked_and_restored(self):
        model = ResolverModel()
        evidence = {'generation_resolver_calls': 0}
        with generation.verify_actual_resolution(model, evidence, NATIVE):
            model._prepare_generation_config(supplied(), **generation.CALL_OVERRIDES)
        self.assertEqual(evidence['resolved_generation_mode'], 'greedy_search')
        self.assertTrue(evidence['generation_resolution_verified'])
        self.assertNotIn('_prepare_generation_config', model.__dict__)

    def test_guard_rejects_missing_call_overrides_before_dispatch(self):
        for kwargs in ({}, {'use_model_defaults': False}, dict(generation.CALL_OVERRIDES, do_sample=True)):
            model = ResolverModel()
            with self.subTest(kwargs=kwargs), self.assertRaises(RuntimeError):
                with generation.verify_actual_resolution(model, {'generation_resolver_calls': 0}, NATIVE):
                    model._prepare_generation_config(supplied(), **kwargs)
            self.assertNotIn('_prepare_generation_config', model.__dict__)

    def test_guard_catches_resolver_that_changes_sampling_despite_explicit_kwargs(self):
        model = ResolverModel()
        def broken(config, **kwargs):
            resolved, rest = RESOLVER(model, config, **kwargs)
            resolved.do_sample = True
            return resolved, rest
        model._prepare_generation_config = broken
        with self.assertRaisesRegex(RuntimeError, 'do_sample'):
            with generation.verify_actual_resolution(model, {'generation_resolver_calls': 0}, NATIVE):
                model._prepare_generation_config(supplied(), **generation.CALL_OVERRIDES)
        self.assertIs(model._prepare_generation_config, broken)

    def test_preview_object_alone_does_not_satisfy_per_call_evidence(self):
        with self.assertRaises(ValueError):
            generation.verify_evidence({'model_generate_called': True,
                                         'generation_call_kwargs': generation.CALL_OVERRIDES,
                                         'pre_call_resolved_generation_config': generation.preview(ResolverModel(), supplied(), NATIVE)}, NATIVE)


if __name__ == '__main__':
    unittest.main()
