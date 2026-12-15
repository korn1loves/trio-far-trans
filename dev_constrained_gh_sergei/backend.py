"""Apply the grammar inside the audited C sampling generator."""
from __future__ import annotations

import json

from final_ranker_artem import sampling
from ranker_artem import runtime as original
from .constraint import POLICY, RankingConstraint, require


class ConstrainedGenerator(sampling.HistoricalSamplingGenerator):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.metadata['constraint_policy'] = POLICY
        self.constraints = {}

    def prepare_constraint(self, prompt):
        if prompt not in self.constraints:
            payload = json.loads(prompt.split('\n', 1)[1])
            candidate_ids = [candidate['ISIN'] for candidate in payload['candidate_assets']]
            self.constraints[prompt] = RankingConstraint(
                self.tokenizer, candidate_ids, sampling.CALL_OVERRIDES['eos_token_id'],
                original.GENERATION['max_new_tokens'],
            )
        return self.constraints[prompt]

    def generate(self, prompt):
        grammar = self.prepare_constraint(prompt)
        model_generate = self.model.generate
        used = False

        def constrained_call(*args, **kwargs):
            nonlocal used
            require(not used and 'prefix_allowed_tokens_fn' not in kwargs, 'Contradictory decoder call')
            prompt_length = kwargs['input_ids'].shape[1]
            used = True
            output = model_generate(*args, **kwargs,
                                    prefix_allowed_tokens_fn=grammar.callback(prompt_length))
            grammar.verify_complete(output[0, prompt_length:].tolist())
            return output

        with sampling.instance_override(self.model, 'generate', constrained_call):
            try:
                result = super().generate(prompt)
            except original.GenerationFailure as error:
                error.evidence.update(constraint_policy=POLICY, constraint_applied=used)
                raise
        require(used, 'Model call did not receive the mask')
        result.update(constraint_policy=POLICY, constraint_applied=True)
        return result
