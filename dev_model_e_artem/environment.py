"""Colab compatibility inspection and guarded pip planning; never replace torch."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

from ranker_artem import adapter as frozen
from final_ranker_artem import checkpoints as cp, runtime as shared


def versions():
    result = {'python': platform.python_version()}
    for name in ('torch', 'transformers', 'tokenizers', 'huggingface-hub', 'safetensors', 'numpy'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def validate_plan(plan):
    names = [entry['metadata']['name'].lower().replace('_', '-') for entry in plan.get('install', [])]
    frozen.require(not any(n in ('torch', 'pytorch', 'triton') or n.startswith(('nvidia-', 'cuda-')) for n in names),
                   'Dependency plan would install/replace torch, CUDA, NVIDIA or triton; stop')
    return names


def setup(requirements, directory, *, install=False):
    """Called in Colab, not during local preparation. Inspect before installation."""
    directory = Path(directory)
    before = versions()
    frozen.require(before['torch'] is not None, 'Use an existing Colab CUDA torch installation')
    plan_path = directory / 'dependency_plan.json'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--dry-run', '--report', str(plan_path),
                    '-r', str(requirements)], check=True)
    plan = json.loads(plan_path.read_text())
    validate_plan(plan)
    if install:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--report', str(directory / 'dependency_install.json'),
                        '-r', str(requirements)], check=True)
    after = versions()
    frozen.require(after['torch'] == before['torch'], 'Installed torch changed unexpectedly')
    report = {'before': before, 'after': after, 'installation_performed': install,
              'plan_sha256': frozen.sha256_file(plan_path)}
    cp.atomic_json(directory / 'dependency_setup.json', report)
    return report


def check(reference, *, gpu=False):
    current = versions()
    c = reference['backend_metadata']
    old = {'python': c['hardware']['python'], 'torch': c['torch_version'],
           'transformers': c['transformers_version'], **c['optional_dependency_versions']}
    blockers = []
    if current['transformers'] != '4.57.6':
        blockers.append('Install the verified Qwen3-capable transformers==4.57.6 plan first')
    if current['tokenizers'] != '0.22.2' or current['huggingface-hub'] != '0.36.2':
        blockers.append('Pinned tokenizer/hub versions do not match requirements')
    if current['safetensors'] is None or current['numpy'] is None:
        blockers.append('safetensors/numpy required; resolve the guarded dependency plan')
    if current['torch'] is None:
        blockers.append('Colab CUDA torch is absent; no automatic torch installation')
    else:
        try:
            pair = tuple(int(p) for p in current['torch'].split('+')[0].split('.')[:2])
            if not (2, 2) <= pair < (3, 0):
                blockers.append('Require compatible installed torch>=2.2,<3')
        except ValueError:
            blockers.append('Unrecognized torch version')
    report = {'versions': current, 'differences_from_c': shared.differences(old, current), 'blockers': blockers}
    if gpu:
        frozen.require(not blockers, 'Resolve dependency compatibility blockers before GPU/model loading')
        import torch
        from transformers import Qwen3ForCausalLM  # verifies architecture support, loads no weights
        frozen.require(Qwen3ForCausalLM is not None and torch.cuda.is_available(), 'CUDA/Qwen3 unavailable')
        name = torch.cuda.get_device_name()
        capability = list(torch.cuda.get_device_capability())
        arch = torch.cuda.get_arch_list()
        frozen.require('T4' in name and capability == [7, 5] and 'sm_75' in arch,
                       'Require Tesla T4 and a torch wheel compiled for sm_75; do not substitute/offload')
        x = torch.ones((8, 8), device='cuda', dtype=torch.float16)
        frozen.require((x @ x).dtype == torch.float16, 'FP16 CUDA probe failed')
        torch.cuda.synchronize()
        del x
        report['gpu'] = {'name': name, 'capability': capability, 'compiled_architectures': arch,
                         'cuda_runtime': torch.version.cuda,
                         'driver_report': subprocess.check_output(['nvidia-smi'], text=True),
                         'fp16_probe_passed': True}
    return report
