"""Synthetic contracts plus opt-in, label-free official/source evidence checks."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import copy
import csv
from dataclasses import replace
import importlib.machinery
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from ranker_artem import adapter as frozen, ranker
from . import adapter, validate


IDS = ('000000000001', '100974271034', *(f'Asset-{i:04d}' for i in range(2, 64)))
USERS = ('Z-original-User', 'a-original-user')


def write_csv(path, header, values):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(values)


def fixture(root, future_mutation=False):
    metadata = [[isin, f'Original café {isin}', '2021-09-01' if i in (60, 63) else '2020-01-01']
                for i, isin in enumerate(IDS)]
    metadata += [[IDS[0], 'Latest historical name', '2021-08-31'],
                 [IDS[0], 'CHANGED_FUTURE' if future_mutation else 'FUTURE_NAME', '2021-09-01']]
    write_csv(root / 'asset_information.csv', ['ISIN', 'assetName', 'timestamp'], metadata)
    prices = [[isin, '2021-09-01' if i == 61 else '2021-08-31', '0' if i == 62 else '5']
              for i, isin in enumerate(IDS)]
    prices += [[IDS[62], '2021-10-01', '9' if future_mutation else '6']]
    write_csv(root / 'close_prices.csv', ['ISIN', 'timestamp', 'closePrice'], prices)
    write_csv(root / 'customer_information.csv', ['customerID', 'timestamp'],
              [[u, '2020-01-01'] for u in USERS] + [['FUTURE_ONLY', '2021-09-01']])
    rows = [
        [USERS[0], IDS[0], '1', 'Buy', '2005-01-01', '1'],
        [USERS[0], IDS[1], '2', 'Buy', '2021-08-31', '1'],
        [USERS[0], IDS[2], '3', 'Buy', '2021-08-31', '1'],
        [USERS[0], IDS[1], '4', 'Buy', '2021-08-30', '1'],
        [USERS[0], IDS[3], '-1', 'Buy', '2021-08-31', '1'],
        [USERS[0], IDS[4], '5', 'Sell', '2021-08-31', '1'],
        [USERS[1], IDS[9], '6', 'Buy', '2021-08-01', '1'],
        [USERS[0], IDS[60], '7', 'Buy', '2021-08-01', '1'],
        [USERS[0], IDS[61], '8', 'Buy', '2021-08-01', '1'],
        [USERS[0], IDS[62], '9', 'Buy', '2021-08-01', '1'],
        [USERS[0], IDS[5], 'not-an-integer' if future_mutation else '10', 'Buy', '2021-09-01', '1'],
        [USERS[0], IDS[6] if future_mutation else IDS[7], '11', 'Sell' if future_mutation else 'Buy', '2021-10-01', '1'],
    ]
    for buyer in range(3):
        rows.append([f'OUTSIDE-{buyer}', IDS[6], '1', 'Buy', '2021-08-01', '1'])
    for isin in IDS[7:9]:
        for buyer in range(2):
            rows.append([f'OUTSIDE-{buyer}', isin, '12', 'Buy', '2021-08-01', '1'])
    rows.append(list(rows[3]))
    write_csv(root / 'transactions.csv',
              ['customerID', 'ISIN', 'transactionID', 'transactionType', 'timestamp', 'units'], rows)


def protocol_for(users_bytes):
    return {'protocol_id': adapter.PROTOCOL_ID, 'cutoff': adapter.CUTOFF,
            'end_exclusive': '2021-10-31', 'horizon_days': 60, 'users_file': 'users.txt',
            'users_sha256': adapter.sha256_bytes(users_bytes), 'users': 433,
            'eligible_assets': 785, 'cohort': 'warm', 'repeat_allowed': True, 'k': 10,
            'source_sha256': dict(adapter.SOURCE_SHA256)}


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.users = ('\n'.join(f'SYNTHETIC-{i}' for i in range(433)) + '\n').encode()
        self.protocol = json.dumps(protocol_for(self.users)).encode()

    def verify_synthetic(self, protocol=None, users=None):
        with patch.object(adapter, 'PROTOCOL_SHA256', adapter.sha256_bytes(self.protocol)), \
                patch.object(adapter, 'USERS_SHA256', adapter.sha256_bytes(self.users)):
            return adapter.verify_protocol(self.protocol if protocol is None else protocol,
                                           self.users if users is None else users)

    def test_exact_protocol_and_order(self):
        _, users = self.verify_synthetic()
        self.assertEqual(users, tuple(f'SYNTHETIC-{i}' for i in range(433)))

    def test_protocol_hash_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'protocol SHA-256'):
            self.verify_synthetic(protocol=self.protocol + b' ')

    def test_user_hash_and_order_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'users SHA-256'):
            self.verify_synthetic(users=b'\n'.join(reversed(self.users.splitlines())) + b'\n')

    def test_identity_checked_even_when_hash_is_patched(self):
        for key, value in (('protocol_id', 'wrong'), ('cutoff', '2021-06-01'),
                           ('horizon_days', 30), ('repeat_allowed', 1), ('eligible_assets', 767)):
            changed = json.loads(self.protocol)
            changed[key] = value
            data = json.dumps(changed).encode()
            with self.subTest(key=key), patch.object(adapter, 'PROTOCOL_SHA256', adapter.sha256_bytes(data)), \
                    patch.object(adapter, 'USERS_SHA256', adapter.sha256_bytes(self.users)), \
                    self.assertRaisesRegex(ValueError, 'setting mismatch'):
                adapter.verify_protocol(data, self.users)

    def test_source_declarations_cannot_be_substituted(self):
        changed = json.loads(self.protocol)
        changed['source_sha256']['transactions.csv'] = '0' * 64
        data = json.dumps(changed).encode()
        with patch.object(adapter, 'PROTOCOL_SHA256', adapter.sha256_bytes(data)), \
                patch.object(adapter, 'USERS_SHA256', adapter.sha256_bytes(self.users)), \
                self.assertRaisesRegex(ValueError, 'declarations mismatch'):
            adapter.verify_protocol(data, self.users)

    def test_source_file_hash_mismatch(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_sources_') as directory:
            root = Path(directory)
            for name in adapter.SOURCE_SHA256:
                (root / name).write_bytes(b'SYNTHETIC ONLY')
            with self.assertRaisesRegex(ValueError, 'Source SHA-256 mismatch'):
                adapter.verify_sources(root)

    def test_duplicate_empty_and_normalized_users_rejected(self):
        for value in (b'u\nu\n', b'u\n\nv\n', b' u\n', b'u \n', b''):
            with self.subTest(value=value), self.assertRaises(ValueError):
                adapter.parse_users(value)

    def test_identifiers_and_order_are_preserved(self):
        self.assertEqual(adapter.parse_users(b'000001\nMixed-Case\n001\n'), ('000001', 'Mixed-Case', '001'))
        with self.assertRaisesRegex(ValueError, 'count'):
            adapter.parse_users(b'u\n', 433)


class PastPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic_final_policy_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture(self.root)
        self.past = adapter.load_past(self.root, USERS)

    def test_user_order_and_original_identifiers(self):
        self.assertEqual(tuple(self.past.inputs), USERS)
        self.assertIn('000000000001', self.past.inputs[USERS[0]].candidate_ids)
        self.assertIn('100974271034', self.past.inputs[USERS[0]].candidate_ids)

    def test_eligibility_and_exact_cutoff_boundaries(self):
        self.assertEqual(len(self.past.assets), 60)
        for isin in IDS[60:]:
            self.assertNotIn(isin, self.past.assets)
        self.assertEqual(self.past.assets[IDS[0]]['assetName'], 'Latest historical name')
        self.assertNotIn(IDS[5], self.past.history[USERS[0]])
        self.assertTrue(all(t < adapter.CUTOFF for values in self.past.events.values() for t, _, _ in values))

    def test_missing_as_of_customer_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'as-of customer'):
            adapter.load_past(self.root, ('FUTURE_ONLY',))

    def test_duplicate_users_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unique'):
            adapter.load_past(self.root, (USERS[0], USERS[0]))

    def test_full_row_duplicates_and_negative_ids(self):
        self.assertEqual(self.past.history[USERS[0]][IDS[1]], 2)
        self.assertNotIn(IDS[3], self.past.history[USERS[0]])
        self.assertEqual(self.past.historical_exclusions,
                         {'exact_duplicate_rows': 1, 'negative_transaction_id_rows': 1})

    def test_reused_transaction_ids_remain_and_outside_buyers_count(self):
        self.assertEqual(self.past.popularity[IDS[6]], 3)
        self.assertEqual(self.past.history['OUTSIDE-0'][IDS[6]], 1)
        self.assertEqual(self.past.history[USERS[0]][IDS[0]], 1)

    def test_sell_does_not_change_buy_features(self):
        candidate = next(c for c in self.past.inputs[USERS[0]].candidates if c.isin == IDS[4])
        self.assertEqual(candidate.personal_buy_count, 0)
        self.assertIsNone(candidate.last_buy_date)

    def test_full_history_is_not_selection_window(self):
        self.assertEqual(self.past.history[USERS[0]][IDS[0]], 1)
        self.assertEqual(self.past.inputs[USERS[0]].candidates[2].last_buy_date, '2005-01-01')

    def test_recency_and_popularity_ties(self):
        ids = self.past.inputs[USERS[0]].candidate_ids
        self.assertEqual(ids[:3], IDS[1:3] + IDS[:1])
        self.assertEqual(ids[3:6], IDS[6:9])

    def test_over_50_buys_and_cold_user(self):
        uid = USERS[0]
        self.past.events[uid] = [('2021-08-31', isin, 'Buy') for isin in reversed(IDS[:60])]
        self.past.history[uid] = Counter({isin: 1 for isin in IDS[:60]})
        contexts = {u: {'cutoff': adapter.CUTOFF, 'eligible_asset_ids': sorted(self.past.assets)} for u in USERS}
        result = frozen.build_inputs(contexts, self.past.assets, self.past.history, self.past.popularity,
                                     self.past.events, cutoff=adapter.CUTOFF)
        self.assertEqual(result[uid].candidate_ids, tuple(sorted(IDS[:60]))[:50])
        write_csv(self.root / 'transactions.csv',
                  ['customerID', 'ISIN', 'transactionID', 'transactionType', 'timestamp'], [])
        cold = adapter.load_past(self.root, USERS)
        self.assertEqual(cold.inputs[uid].candidate_ids, tuple(sorted(IDS[:60]))[:50])

    def test_future_data_invariance(self):
        before = copy.deepcopy(self.past)
        prompts = {u: ranker.build_prompt(self.past.inputs[u]) for u in USERS}
        fixture(self.root, future_mutation=True)
        after = adapter.load_past(self.root, USERS)
        self.assertEqual(after, before)
        self.assertEqual({u: ranker.build_prompt(after.inputs[u]) for u in USERS}, prompts)

    def test_future_candidate_metadata_is_rejected(self):
        item = self.past.inputs[USERS[0]]
        with self.assertRaisesRegex(ValueError, 'precede cutoff'):
            replace(item, candidates=(replace(item.candidates[0], metadata_timestamp=adapter.CUTOFF), *item.candidates[1:]))

    def test_future_buy_is_rejected(self):
        item = self.past.inputs[USERS[0]]
        with self.assertRaisesRegex(ValueError, 'precede cutoff'):
            replace(item, candidates=(replace(item.candidates[0], last_buy_date=adapter.CUTOFF), *item.candidates[1:]))

    def test_structural_validation_and_abc_order(self):
        checks = validate.validate_inputs(self.past)
        self.assertEqual(checks['identical_abc_candidate_order_users'], 2)
        self.assertEqual(checks['total_candidate_positions'], 100)
        for u in USERS:
            self.assertEqual(ranker.control_a(self.past.inputs[u]), list(self.past.inputs[u].candidate_ids[:10]))

    def test_tampered_past_buy_date_is_rejected(self):
        item = self.past.inputs[USERS[0]]
        self.past.inputs[USERS[0]] = replace(item, candidates=(
            replace(item.candidates[0], last_buy_date='2021-08-29'), *item.candidates[1:]))
        with self.assertRaisesRegex(ValueError, 'Latest Buy date mismatch'):
            validate.validate_inputs(self.past)

    def test_official_acceptance_cannot_accept_fixture(self):
        with self.assertRaisesRegex(ValueError, 'count mismatch'):
            validate.validate_inputs(self.past, official=True)

    def test_order_and_fallback_parity_fail_closed(self):
        reference = {u: {'latest_buy': list(self.past.inputs[u].candidate_ids)} for u in USERS}
        reference[USERS[0]]['latest_buy'].reverse()
        with self.assertRaisesRegex(ValueError, 'candidate order mismatch'):
            validate.validate_inputs(self.past, reference50=reference)
        with self.assertRaisesRegex(ValueError, 'fallback mismatch'):
            validate.validate_inputs(self.past, reference10=reference)

    def test_no_truth_or_score_entry_points_called(self):
        with ExitStack() as stack:
            for obj, name in ((frozen.starter, 'load_data'), (frozen.starter, 'ndcg10'),
                              (frozen.starter, 'aggregate'), (frozen, 'load_experiment'), (ranker, 'evaluate')):
                stack.enter_context(patch.object(obj, name, side_effect=AssertionError(f'Forbidden: {name}')))
            result = adapter.load_past(self.root, USERS)
            validate.validate_inputs(result)
        self.assertNotIn('truth', vars(result))

    def test_frozen_prompt_and_allowlist(self):
        item = self.past.inputs[USERS[0]]
        prompt = ranker.build_prompt(item)
        payload = json.loads(prompt.split('\n', 1)[1])
        self.assertEqual(set(payload), {'cutoff_exclusive', 'repeat_purchases_allowed', 'candidate_assets'})
        self.assertEqual([r['ISIN'] for r in payload['candidate_assets']], list(item.candidate_ids))
        self.assertNotIn(USERS[0], prompt)
        self.assertNotIn('FUTURE_NAME', prompt)
        self.assertIn('Latest historical name', prompt)


class SerializationTests(unittest.TestCase):
    def setUp(self):
        PastPolicyTests.setUp(self)
        self.out = self.root / 'SYNTHETIC_EXPORT_ONLY'
        self.out.mkdir()
        adapter.write_candidate_files(self.out, self.past)
        self.csv = (self.out / 'canonical_candidates.csv').read_bytes()
        self.jsonl = (self.out / 'canonical_candidates.jsonl').read_bytes()

    def decode(self, csv_bytes=None, jsonl_bytes=None):
        return validate.decode_candidate_files(self.csv if csv_bytes is None else csv_bytes,
                                                self.jsonl if jsonl_bytes is None else jsonl_bytes,
                                                USERS, set(self.past.assets), adapter.CUTOFF)

    def test_csv_jsonl_round_trip(self):
        self.assertEqual(self.decode(), self.past.inputs)
        self.assertEqual(self.csv.splitlines()[0], b'user_id,candidate_rank,ISIN')
        self.assertEqual(len(self.csv.splitlines()), 101)
        self.assertEqual(len(self.jsonl.splitlines()), 2)

    def test_reordered_csv_rejected(self):
        lines = self.csv.splitlines()
        lines[1], lines[2] = lines[2], lines[1]
        with self.assertRaisesRegex(ValueError, 'round-trip/order'):
            self.decode(csv_bytes=b'\n'.join(lines) + b'\n')

    def test_reordered_users_rejected(self):
        with self.assertRaisesRegex(ValueError, 'user order'):
            self.decode(jsonl_bytes=b'\n'.join(reversed(self.jsonl.splitlines())))

    def test_tampered_id_rank_feature_and_future_rejected(self):
        for field, value in (('ISIN', 'NOT_ELIGIBLE'), ('candidate_rank', 2),
                             ('personal_historical_buy_count', -1), ('metadata_timestamp', adapter.CUTOFF)):
            records = [json.loads(line) for line in self.jsonl.splitlines()]
            records[0]['candidates'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.decode(jsonl_bytes=b'\n'.join(json.dumps(r).encode() for r in records))

    def test_hidden_unexpected_features_rejected(self):
        records = [json.loads(line) for line in self.jsonl.splitlines()]
        records[0]['evaluation_purchase_count'] = 3
        with self.assertRaisesRegex(ValueError, 'Unexpected'):
            self.decode(jsonl_bytes=b'\n'.join(json.dumps(r).encode() for r in records))

    def test_semantic_hash_binds_both_orders_and_feature_hash_binds_names(self):
        digest = frozen.candidate_list_hash(USERS, self.past.inputs)
        self.assertNotEqual(digest, frozen.candidate_list_hash(tuple(reversed(USERS)), self.past.inputs))
        changed = dict(self.past.inputs)
        item = changed[USERS[0]]
        changed[USERS[0]] = replace(item, candidates=tuple(reversed(item.candidates)))
        self.assertNotEqual(digest, frozen.candidate_list_hash(USERS, changed))
        changed[USERS[0]] = replace(item, candidates=(replace(item.candidates[0], name='Changed'), *item.candidates[1:]))
        self.assertEqual(digest, frozen.candidate_list_hash(USERS, changed))
        self.assertNotEqual(adapter.feature_hash(USERS, self.past.inputs), adapter.feature_hash(USERS, changed))

    def test_existing_serialized_files_are_not_overwritten(self):
        with self.assertRaises(FileExistsError):
            adapter.write_candidate_files(self.out, self.past)


class EntryPointTests(unittest.TestCase):
    def test_help_works_with_ml_and_runtime_modules_blocked(self):
        for module in ('adapter', 'validate'):
            script = ("import sys; sys.modules.update({n:None for n in "
                      "('torch','transformers','ranker_artem.runtime','session3_ranker_artem.runtime')}); "
                      f"from final_ranker_artem import {module}; {module}.main(['--help'])")
            result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True,
                                    cwd=adapter.ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_export_rejects_repo_or_existing_destination_before_loading(self):
        with patch.object(adapter, 'load_official') as load:
            for path in (adapter.ROOT / 'forbidden', adapter.ROOT.parent):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    adapter.export_official('unused', 'unused', path, 'synthetic')
            load.assert_not_called()

    def test_zip_unexpected_member_rejected(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_zip_') as directory:
            path = Path(directory) / 'synthetic.zip'
            with zipfile.ZipFile(path, 'x') as archive:
                archive.writestr('../unexpected', b'SYNTHETIC')
            with self.assertRaisesRegex(ValueError, 'member mismatch'):
                validate.verify_zip(path)


class HandoffIntegrityTests(unittest.TestCase):
    """Official-shaped, explicitly synthetic in-memory data; never official output."""
    @classmethod
    def setUpClass(cls):
        users = tuple(f'SYNTHETIC-HANDOFF-{i}' for i in range(433))
        assets = {f'SYNTHETIC-ASSET-{i:04d}': {'timestamp': '2020-01-01'} for i in range(785)}
        item = frozen.RankerInput(adapter.CUTOFF, tuple(
            frozen.Candidate(isin, 'SYNTHETIC ONLY', '2020-01-01', 0, None, 0)
            for isin in list(assets)[:50]))
        cls.past = adapter.PastData(users, adapter.CUTOFF, assets, {}, {},
                                   {isin: 0 for isin in assets}, {u: item for u in users}, {})
        cls.digest = frozen.candidate_list_hash(users, cls.past.inputs)
        users_bytes = ('\n'.join(users) + '\n').encode()
        protocol_bytes = json.dumps(protocol_for(users_bytes)).encode()
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC_HANDOFF_TEST_') as directory:
            path = Path(directory)
            adapter.write_candidate_files(path, cls.past)
            cls.files = {name: (path / name).read_bytes() for name in
                         ('canonical_candidates.csv', 'canonical_candidates.jsonl')}
        cls.files.update({'protocol.json': protocol_bytes, 'users.txt': users_bytes, 'README.md': b'SYNTHETIC TEST ONLY'})
        cls.protocol_hash, cls.users_hash = adapter.sha256_bytes(protocol_bytes), adapter.sha256_bytes(users_bytes)
        checks = validate.validate_inputs(cls.past)
        checks.update(official_starter_order_parity_users=433, official_latest_buy_top10_parity_users=433,
                      csv_jsonl_round_trip=True)
        manifest = {'schema_version': 1, 'artifact_kind': 'OFFICIAL PAST-ONLY CANDIDATES',
                    'protocol_id': adapter.PROTOCOL_ID, 'protocol_sha256': cls.protocol_hash,
                    'users_sha256': cls.users_hash, 'source_sha256': adapter.SOURCE_SHA256,
                    'cutoff': adapter.CUTOFF, 'horizon_days': 60, 'end_exclusive': '2021-10-31',
                    'repeat_allowed': True, 'candidate_policy': adapter.CANDIDATE_POLICY,
                    'tie_breaking': adapter.TIE_BREAKING, 'user_count': 433, 'eligible_asset_count': 785,
                    'candidate_count_per_user': 50, 'total_candidate_positions': 21650,
                    'ordered_candidate_sha256': cls.digest, 'eligible_asset_ids': sorted(assets),
                    'eligible_asset_ids_sha256': adapter.canonical_hash(sorted(assets)),
                    'historical_input_sha256': adapter.feature_hash(users, cls.past.inputs),
                    'historical_exclusions': {}, 'invocation_command': 'SYNTHETIC TEST ONLY',
                    'created_at_utc': '2026-12-13T00:00:00+00:00', 'validation': checks,
                    'provenance': {'implementation_commit': '1' * 40,
                                   'starting_checkpoint': adapter.STARTING_CHECKPOINT,
                                   'frozen_c_commit': adapter.BASE_C_COMMIT,
                                   'source_sha256': {**{name: '0' * 64 for name in adapter.IMPLEMENTATION_FILES},
                                                     **adapter.FROZEN_SOURCE_SHA256}},
                    'artifact_sha256': {name: adapter.sha256_bytes(value) for name, value in cls.files.items()}}
        cls.files['candidate_manifest.json'] = json.dumps(manifest).encode()

    def setUp(self):
        self.files = dict(type(self).files)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for name, value in (('PROTOCOL_SHA256', self.protocol_hash), ('USERS_SHA256', self.users_hash),
                            ('CANDIDATES_SHA256', self.digest)):
            self.stack.enter_context(patch.object(adapter, name, value))

    def edit_manifest(self, change):
        manifest = json.loads(self.files['candidate_manifest.json'])
        change(manifest)
        self.files['candidate_manifest.json'] = json.dumps(manifest).encode()

    def test_full_integrity_and_reconstruction(self):
        result = validate.validate_artifact_bytes(self.files, expected=self.past)
        self.assertTrue(result['source_data_rebuilt_and_matched'])
        self.assertEqual(result['candidate_positions'], 21650)

    def test_tampered_file_byte_hash_rejected(self):
        self.files['canonical_candidates.csv'] += b'\n'
        with self.assertRaisesRegex(ValueError, 'Artifact SHA-256 mismatch'):
            validate.validate_artifact_bytes(self.files)

    def test_manifest_protocol_identity_tampering_rejected(self):
        self.edit_manifest(lambda m: m.update(cutoff='2021-06-01'))
        with self.assertRaisesRegex(ValueError, 'Manifest identity mismatch'):
            validate.validate_artifact_bytes(self.files)

    def test_consistent_reorder_with_updated_byte_hashes_rejected(self):
        records = [json.loads(line) for line in self.files['canonical_candidates.jsonl'].splitlines()]
        first = records[0]
        first['candidates'].reverse()
        first['candidate_ids'].reverse()
        for rank, candidate in enumerate(first['candidates'], 1):
            candidate['candidate_rank'] = rank
        self.files['canonical_candidates.jsonl'] = b'\n'.join(json.dumps(r).encode() for r in records)
        stream = io.StringIO(newline='')
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['user_id', 'candidate_rank', 'ISIN'])
        writer.writerows((r['user_id'], c['candidate_rank'], c['ISIN']) for r in records for c in r['candidates'])
        self.files['canonical_candidates.csv'] = stream.getvalue().encode()
        self.edit_manifest(lambda m: m['artifact_sha256'].update(
            {name: adapter.sha256_bytes(self.files[name]) for name in
             ('canonical_candidates.csv', 'canonical_candidates.jsonl')}))
        with self.assertRaisesRegex(ValueError, 'Stage 1 candidate hash mismatch'):
            validate.validate_artifact_bytes(self.files)

    def test_feature_tampering_with_updated_byte_hash_rejected(self):
        self.files['canonical_candidates.jsonl'] = self.files['canonical_candidates.jsonl'].replace(
            b'SYNTHETIC ONLY', b'CHANGED FEATURE', 1)
        self.edit_manifest(lambda m: m['artifact_sha256'].update(
            {'canonical_candidates.jsonl': adapter.sha256_bytes(self.files['canonical_candidates.jsonl'])}))
        with self.assertRaisesRegex(ValueError, 'Historical input hash mismatch'):
            validate.validate_artifact_bytes(self.files)

    def test_full_reconstruction_catches_rehashed_feature_tampering(self):
        self.files['canonical_candidates.jsonl'] = self.files['canonical_candidates.jsonl'].replace(
            b'SYNTHETIC ONLY', b'CHANGED FEATURE', 1)
        inputs = validate.decode_candidate_files(self.files['canonical_candidates.csv'],
                                                 self.files['canonical_candidates.jsonl'], self.past.users,
                                                 set(self.past.assets), adapter.CUTOFF)
        self.edit_manifest(lambda m: m.update(
            historical_input_sha256=adapter.feature_hash(self.past.users, inputs),
            artifact_sha256={**m['artifact_sha256'],
                             'canonical_candidates.jsonl': adapter.sha256_bytes(self.files['canonical_candidates.jsonl'])}))
        with self.assertRaisesRegex(ValueError, 'Rebuilt historical candidate inputs mismatch'):
            validate.validate_artifact_bytes(self.files, expected=self.past)

    def test_frozen_source_and_acceptance_tampering_rejected(self):
        self.edit_manifest(lambda m: m['provenance']['source_sha256'].update({'ranker_artem/ranker.py': '0' * 64}))
        with self.assertRaisesRegex(ValueError, 'Frozen C source hash mismatch'):
            validate.validate_artifact_bytes(self.files)
        self.files = dict(type(self).files)
        self.edit_manifest(lambda m: m['validation'].update(evaluation_truth_loaded=True))
        with self.assertRaisesRegex(ValueError, 'Forbidden operation'):
            validate.validate_artifact_bytes(self.files)

    def test_zip_round_trip_crc_and_member_coverage(self):
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC_ZIP_TEST_') as directory:
            path = Path(directory) / 'synthetic.zip'
            with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
                for name, value in self.files.items():
                    archive.writestr(name, value)
            result = validate.verify_zip(path, expected=self.past)
            self.assertTrue(result['zip_crc_valid'])
            self.assertEqual(result['zip_sha256'], frozen.sha256_file(path))

    def test_missing_and_duplicate_zip_members_rejected(self):
        import warnings

        with tempfile.TemporaryDirectory(prefix='SYNTHETIC_BAD_ZIP_') as directory:
            for duplicate in (False, True):
                path = Path(directory) / f'synthetic-{duplicate}.zip'
                with warnings.catch_warnings(), zipfile.ZipFile(path, 'x') as archive:
                    warnings.simplefilter('ignore', UserWarning)
                    for name, value in self.files.items():
                        if duplicate or name != 'README.md':
                            archive.writestr(name, value)
                    if duplicate:
                        archive.writestr('users.txt', self.files['users.txt'])
                with self.assertRaisesRegex(ValueError, 'member mismatch'):
                    validate.verify_zip(path)


@unittest.skipUnless(os.environ.get('FINAL_GSB_INTEGRATION') == '1', 'Set FINAL_GSB_INTEGRATION=1 for local official data')
class OfficialIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Path(os.environ.get('FINAL_GSB_DATA_DIR', Path.home() / 'Project/data/FAR-Trans'))
        cls.package = Path(os.environ.get('FINAL_GSB_PACKAGE_DIR', Path.home() / 'Project/FAR_Trans_GSB_Final_433_v2'))
        original_exec = importlib.machinery.SourceFileLoader.exec_module

        def guarded_exec(loader, module):
            original_exec(loader, module)
            if module.__name__ == 'gsb_official_parity_starter':
                for name in ('load_data', 'ndcg10', 'aggregate'):
                    setattr(module, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError('Official truth/scorer called')))

        with ExitStack() as stack:
            for obj, name in ((frozen.starter, 'load_data'), (frozen.starter, 'ndcg10'),
                              (frozen.starter, 'aggregate'), (frozen, 'load_experiment'), (ranker, 'evaluate')):
                stack.enter_context(patch.object(obj, name, side_effect=AssertionError(f'Forbidden: {name}')))
            stack.enter_context(patch.object(importlib.machinery.SourceFileLoader, 'exec_module', guarded_exec))
            for name in ('torch', 'transformers', 'ranker_artem.runtime', 'session3_ranker_artem.runtime'):
                stack.enter_context(patch.dict(sys.modules, {name: None}))
            cls.past, cls.protocol, cls.protocol_bytes, cls.users_bytes, cls.checks = adapter.load_official(cls.data, cls.package)

    def test_official_acceptance_and_no_truth(self):
        self.assertEqual(len(self.past.users), 433)
        self.assertEqual(len(self.past.assets), 785)
        self.assertEqual(self.checks['total_candidate_positions'], 21650)
        self.assertEqual(self.checks['ordered_candidate_sha256'], adapter.CANDIDATES_SHA256)
        self.assertFalse(self.checks['evaluation_truth_loaded'])
        self.assertNotIn('truth', vars(self.past))

    def test_official_parity_every_user(self):
        self.assertEqual(self.checks['official_starter_order_parity_users'], 433)
        self.assertEqual(self.checks['official_latest_buy_top10_parity_users'], 433)
        self.assertEqual(self.checks['identical_abc_candidate_order_users'], 433)

    def test_stage1_hash_drift_is_rejected(self):
        with patch.object(adapter, 'CANDIDATES_SHA256', '0' * 64), self.assertRaisesRegex(ValueError, 'stop and investigate'):
            reference50 = {u: {'latest_buy': list(self.past.inputs[u].candidate_ids)} for u in self.past.users}
            reference10 = {u: {'latest_buy': ranker.control_a(self.past.inputs[u])} for u in self.past.users}
            validate.validate_inputs(self.past, reference50=reference50, reference10=reference10, official=True)

    def test_frozen_development_archive_prompt_compatibility(self):
        path = Path(os.environ.get('FINAL_GSB_C_ARCHIVE', Path.home() / 'Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip'))
        with zipfile.ZipFile(path) as archive:
            self.assertEqual(archive.read('COMMIT.txt').decode().strip(), adapter.BASE_C_COMMIT)
            records = [json.loads(line) for line in archive.read('qwen_run/canonical_candidates.jsonl').splitlines()]
            requests = [json.loads(line) for line in archive.read('qwen_run/prompts.jsonl').splitlines()]
        self.assertEqual(len(records), 100)
        for record, request in zip(records, requests):
            item = frozen.RankerInput('2021-06-01', tuple(frozen.Candidate(**c) for c in record['candidates']))
            self.assertEqual(record['user_id'], request['user_id'])
            self.assertEqual(ranker.build_prompt(item), request['prompt'])


if __name__ == '__main__':
    unittest.main()
