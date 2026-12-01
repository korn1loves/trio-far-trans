"""Lazy PyTorch/Transformers backend for the frozen Qwen selector."""
from dataclasses import dataclass
from time import perf_counter

from .encoder import RecoverableInferenceError

ALPHA_JSON = ('{"alpha": 0.25}', '{"alpha": 0.50}', '{"alpha": 0.75}')


def alpha_trie(tokenizer, eos, budget):
    eos = tuple(eos) if isinstance(eos, (list, tuple)) else (eos,)
    if not eos or any(token is None for token in eos):
        raise ValueError('Missing generation terminator')
    trie = {}
    paths = []
    for literal in ALPHA_JSON:
        path = tuple(tokenizer.encode(literal, add_special_tokens=False))
        if (not path or len(path) + 1 > budget or set(path).intersection(eos)
                or tokenizer.decode(path, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False) != literal):
            raise ValueError('Invalid tokenization of an allowed alpha response')
        paths.append(path)
        for index, token in enumerate(path):
            trie.setdefault(path[:index], set()).add(token)
    if len(set(paths)) != len(ALPHA_JSON) or any(path in trie for path in paths):
        raise ValueError('Allowed alpha responses must have distinct terminal paths')
    for path in paths:
        trie[path] = set(eos)
    return {prefix: sorted(tokens) for prefix, tokens in trie.items()}, paths


def allowed_after_prompt(trie, input_tokens):
    def allowed(batch_id, token_ids):
        return trie[tuple(token_ids[input_tokens:].tolist())]
    return allowed


@dataclass(frozen=True)
class Generation:
    raw: str
    input_tokens: int
    generated_tokens: int
    generation_seconds: float


class GenerationError(RecoverableInferenceError):
    def __init__(self, message, input_tokens=None, generation_seconds=None):
        super().__init__(message)
        self.input_tokens = input_tokens
        self.generation_seconds = generation_seconds


def local_snapshot(config):
    from pathlib import Path

    from transformers.utils import cached_file

    model_config = cached_file(config['model'], 'config.json', revision=config['revision'],
                               local_files_only=True)
    return Path(model_config).parent


def load(config, device, dtype, allow_download, *, decoding="free", expected_paths=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('PyTorch MPS is unavailable')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('PyTorch CUDA is unavailable')

    def synchronize():
        if device == 'mps':
            torch.mps.synchronize()
        elif device == 'cuda':
            torch.cuda.synchronize()

    torch.manual_seed(config['seed'])
    kwargs = {'revision': config['revision'], 'local_files_only': not allow_download,
              'trust_remote_code': False}
    location = local_snapshot(config) if decoding == 'alpha-trie' and not allow_download else config['model']
    tokenizer = AutoTokenizer.from_pretrained(location, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        location, torch_dtype=getattr(torch, dtype), use_safetensors=True, **kwargs)
    model = model.eval().to(device)
    synchronize()
    trie = None
    if decoding == 'alpha-trie':
        trie, paths = alpha_trie(tokenizer, model.generation_config.eos_token_id,
                                 config['max_new_tokens'])
        if [list(path) for path in paths] != expected_paths:
            raise ValueError('Allowed token sequences differ from the run manifest')

    def generate(prompt):
        text = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=config['enable_thinking'])
        inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False).to(device)
        input_tokens = inputs['input_ids'].shape[-1]
        options = {}
        if trie is not None:
            options['prefix_allowed_tokens_fn'] = allowed_after_prompt(trie, input_tokens)
        started = perf_counter()
        try:
            with torch.inference_mode():
                output = model.generate(
                    **inputs, do_sample=config['do_sample'], num_beams=config['num_beams'],
                    max_new_tokens=config['max_new_tokens'], num_return_sequences=1,
                    temperature=None, top_p=None, top_k=None, **options)
            synchronize()
        except RuntimeError as error:
            # Backend/device failures terminate the run. A per-call timeout can use fallback.
            raise RuntimeError(f'Qwen generation stopped: {error}') from error
        except TimeoutError as error:
            raise GenerationError(str(error), input_tokens, perf_counter() - started) from error
        elapsed = perf_counter() - started
        tokens = output[0, input_tokens:].tolist()
        # Remove only the generation terminator. Preserve any other emitted markers.
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        content = tokens[:-1] if tokens and tokens[-1] in eos else tokens
        raw = tokenizer.decode(content, skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)
        if trie is not None and (raw not in ALPHA_JSON or len(content) == len(tokens)):
            raise RuntimeError('Constrained decoding violated the output contract')
        return Generation(raw, input_tokens, len(tokens), elapsed)

    return generate
