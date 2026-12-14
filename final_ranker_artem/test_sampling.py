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
from . import sampling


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
          'do_sample': True, 'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'transformers_version': '4.51.0'}


class ResolverModel:
    _prepare_generation_config = RESOLVER
    def __init__(self, native=None):
        self.generation_config = Config(**(native or NATIVE))


def supplied():
    return Config(**original.GENERATION, eos_token_id=NATIVE['eos_token_id'], pad_token_id=151643)


class SamplingRegression(unittest.TestCase):
    def test_upstream_method_hash(self):
        node = next(n for n in ast.parse(SOURCE).body if isinstance(n, ast.FunctionDef))
        code = '\n'.join(SOURCE.splitlines()[node.lineno - 1:node.end_lineno]) + '\n'
        self.assertEqual(hashlib.sha256(code.encode()).hexdigest(),
                         'a6e4b5c2ff2f312eb8382546d08a4c0137c831fc3c970b930be9820943a4794d')

    def test_legacy_and_explicit_reconstruct_same_full_config(self):
        model, config = ResolverModel(), supplied()
        legacy, _ = model._prepare_generation_config(config)
        self.assertFalse(config.do_sample)
        expected = sampling.expected_resolved(config.to_dict())
        self.assertEqual(legacy.to_dict(), expected)
        self.assertEqual(sampling.preview(model, config, expected), expected)
        self.assertEqual((legacy.do_sample, legacy.temperature, legacy.top_p, legacy.top_k, legacy.bos_token_id),
                         (True, 0.6, 0.95, 0, 151643))

    def setup_model(self):
        model, config = ResolverModel(), supplied()
        expected = sampling.expected_resolved(config.to_dict())
        evidence = {'generation_policy': sampling.POLICY, 'generation_call_kwargs': sampling.CALL_OVERRIDES,
                    'generation_resolution_verified': False, 'generation_resolver_calls': 0,
                    'model_generate_called': True}
        def generate(**kwargs):
            conf = kwargs.pop('generation_config')
            resolved, rest = model._prepare_generation_config(conf, **kwargs)
            self.assertEqual(rest, {})
            self.assertTrue(resolved.do_sample)
            return 'synthetic output, no decoding'
        model.generate = generate
        return model, config, expected, evidence

    def test_guard_checks_real_resolver_and_restores_instance(self):
        model, config, expected, evidence = self.setup_model()
        old = model.generate
        with sampling.checked_generate(model, expected, evidence):
            self.assertEqual(model.generate(generation_config=config), 'synthetic output, no decoding')
        self.assertIs(model.generate, old)
        self.assertNotIn('_prepare_generation_config', model.__dict__)
        sampling.verify_evidence(evidence, expected)
        self.assertEqual(evidence['resolved_generation_mode'], 'sample')
        self.assertTrue(evidence['generation_resolution_verified'])

    def test_missing_actual_resolver_fails_closed(self):
        model, config, expected, evidence = self.setup_model()
        model.generate = lambda **kwargs: 'no resolver'
        with self.assertRaises(sampling.SamplingContractError):
            with sampling.checked_generate(model, expected, evidence):
                model.generate(generation_config=config)
        self.assertFalse(evidence['generation_resolution_verified'])

    def test_mismatch_inside_generate_fails_before_dispatch(self):
        model, config, expected, evidence = self.setup_model()
        original_resolver = model._prepare_generation_config
        def broken(generation_config, **kwargs):
            resolved, rest = original_resolver(generation_config, **kwargs)
            if '_prepare_generation_config' in model.__dict__ and model._prepare_generation_config is not broken:
                resolved.do_sample = False
            return resolved, rest
        model._prepare_generation_config = broken
        with self.assertRaises(sampling.SamplingContractError):
            with sampling.checked_generate(model, expected, evidence):
                model.generate(generation_config=config)
        self.assertIs(model._prepare_generation_config, broken)
        self.assertFalse(evidence['generation_resolution_verified'])

    def test_tampered_saved_resolution_rejected(self):
        model, config, expected, evidence = self.setup_model()
        with sampling.checked_generate(model, expected, evidence):
            model.generate(generation_config=config)
        evidence['resolved_generation_config']['top_p'] = 1.0
        with self.assertRaises(sampling.SamplingContractError):
            sampling.verify_evidence(evidence, expected)

    def test_policy_error_is_not_a_fallback_exception(self):
        self.assertFalse(issubclass(sampling.SamplingContractError, (ValueError, RuntimeError, TimeoutError)))

    def test_pre_generation_failure_evidence_requires_error(self):
        model, config, expected, evidence = self.setup_model()
        evidence['model_generate_called'] = False
        sampling.verify_evidence(evidence, expected, inference_error='ValueError: context overflow')
        with self.assertRaises(sampling.SamplingContractError):
            sampling.verify_evidence(evidence, expected)


if __name__ == '__main__':
    unittest.main()
