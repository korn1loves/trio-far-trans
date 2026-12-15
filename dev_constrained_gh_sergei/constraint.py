"""A token trie for emitting a ten-element JSON array of unique candidate ISINs."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re

POLICY = 'dev100-ten-unique-isin-json-v1'
RANKS = 10


class ConstraintError(Exception):
    """Stop the experiment when the decoder or its contract is broken."""


def require(condition, message):
    if not condition:
        raise ConstraintError(message)


@dataclass
class Node:
    children: dict[int, Node] = field(default_factory=dict)
    candidates: set[str] = field(default_factory=set)
    isin: str | None = None

    def add(self, path, isin):
        node = self
        for token in path:
            require(node.isin is None, 'A candidate token path prefixes another candidate')
            node.candidates.add(isin)
            node = node.children.setdefault(token, Node())
        require(not node.children and node.isin is None, 'Candidate token paths must be unique and prefix-free')
        node.isin = isin
        node.candidates.add(isin)


class RankingConstraint:
    def __init__(self, tokenizer, candidate_ids, eos_ids, budget):
        candidate_ids = tuple(candidate_ids)
        require(len(candidate_ids) == len(set(candidate_ids)) == 50, 'Expected exactly 50 unique candidates')
        require(all(re.fullmatch(r'[A-Z0-9]{12}', isin) for isin in candidate_ids), 'Unexpected ISIN syntax')
        self.eos = tuple(sorted(set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])))
        require(self.eos and all(type(token) is int for token in self.eos), 'Missing EOS IDs')
        forbidden = set(self.eos) | set(tokenizer.all_special_ids)

        def encode(fragment):
            path = tokenizer.encode(fragment, add_special_tokens=False)
            require(path and not set(path) & forbidden, 'Empty or special-token JSON fragment')
            require(tokenizer.decode(path, clean_up_tokenization_spaces=False) == fragment,
                    'JSON fragment does not round-trip under the pinned tokenizer')
            return tuple(path)

        self.roots = (Node(), Node())
        self.closing = encode(']')
        self.paths = {}
        for isin in candidate_ids:
            quoted = json.dumps(isin)
            first, following = encode('[' + quoted), encode(', ' + quoted)
            self.roots[0].add(first, isin)
            self.roots[1].add(following, isin)
            self.paths[isin] = (first, following)
        self.max_tokens = max(len(p[0]) for p in self.paths.values()) + (
            (RANKS - 1) * max(len(p[1]) for p in self.paths.values()) + len(self.closing) + 1
        )
        require(self.max_tokens <= budget, 'Constrained output could exceed the generation budget')

    def allowed(self, suffix):
        seen, node = set(), self.roots[0]
        for offset, token in enumerate(suffix):
            if len(seen) == RANKS:
                tail = tuple(suffix[offset:])
                require(self.closing[:len(tail)] == tail, 'Unexpected tokens after tenth candidate')
                return [self.closing[len(tail)]] if len(tail) < len(self.closing) else list(self.eos)
            child = node.children.get(token)
            require(child is not None and child.candidates - seen, 'Unknown or repeated candidate token')
            node = child
            if node.isin is not None:
                seen.add(node.isin)
                node = self.roots[1]

        if len(seen) == RANKS:
            return [self.closing[0]]
        allowed = sorted(token for token, child in node.children.items() if child.candidates - seen)
        require(allowed, 'Constrained prefix has no legal continuation')
        return allowed

    def callback(self, prompt_length):
        def allowed(batch_id, token_ids):
            require(batch_id == 0 and len(token_ids) >= prompt_length, 'Expected one complete prompt')
            return self.allowed(token_ids[prompt_length:].tolist())

        return allowed

    def verify_complete(self, tokens):
        require(bool(tokens) and tokens[-1] in self.eos and self.allowed(tokens[:-1]) == list(self.eos),
                'Decoder returned without a complete JSON ranking and EOS')
