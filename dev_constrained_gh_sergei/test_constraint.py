import json
import unittest

from .constraint import ConstraintError, RankingConstraint


class CharacterTokenizer:
    all_special_ids = [0, 1]

    def encode(self, text, *, add_special_tokens):
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return ''.join(map(chr, tokens))


class ConstraintTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f'GRS{i:09d}' for i in range(50)]
        self.constraint = RankingConstraint(CharacterTokenizer(), self.ids, [0, 1], 512)

    def follow(self, tokens):
        prefix = []
        for token in tokens:
            self.assertIn(token, self.constraint.allowed(prefix))
            prefix.append(token)
        return prefix

    def test_exactly_ten_and_eos(self):
        for first in range(50):
            rank = (self.ids[first:] + self.ids[:first])[:10]
            prefix = self.follow([ord(c) for c in json.dumps(rank)])
            self.assertEqual(self.constraint.allowed(prefix), [0, 1])
            self.constraint.verify_complete(prefix + [0])

    def test_incomplete_json_cannot_finish(self):
        prefix = self.follow([ord(c) for c in json.dumps(self.ids[:9])[:-1]])
        self.assertNotIn(ord(']'), self.constraint.allowed(prefix))
        self.assertNotIn(0, self.constraint.allowed(prefix))
        with self.assertRaises(ConstraintError):
            self.constraint.verify_complete(prefix + [0])

    def test_duplicate_and_non_candidate_are_excluded(self):
        for invalid in [self.ids[0], 'US0000000000']:
            text = '[' + json.dumps(self.ids[0]) + ', ' + json.dumps(invalid)
            with self.assertRaises(ConstraintError):
                self.constraint.allowed(list(map(ord, text)))

    def test_trailing_content_cannot_start(self):
        text = json.dumps(self.ids[:10])
        with self.assertRaises(ConstraintError):
            self.constraint.allowed(list(map(ord, text + '}')))


if __name__ == '__main__':
    unittest.main()
