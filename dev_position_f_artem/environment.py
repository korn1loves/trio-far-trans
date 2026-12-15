"""Strict Official-C environment compatibility gates; no relaxed E policy."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from ranker_artem.adapter import require
from final_ranker_artem import runtime as shared


def setup(job, requirements, report_dir, *, install=False):
    report_dir = Path(report_dir)
    report = shared.environment_report(job.reference)
    require(report['versions']['torch'] == job.reference['backend_metadata']['torch_version'],
            'Recorded torch/CUDA build required; no automatic replacement')
    if install:
        plan = report_dir / 'position_f_dependency_plan.json'
        command = [sys.executable, '-m', 'pip', 'install', '--no-deps', '-r', str(requirements)]
        subprocess.run([*command, '--dry-run', '--report', str(plan)], check=True)
        names = [e['metadata']['name'].lower().replace('_', '-') for e in json.loads(plan.read_text()).get('install', [])]
        require(not any(n in ('torch', 'triton') or n.startswith(('nvidia-', 'cuda-')) for n in names),
                'Dependency plan would replace torch/CUDA; stop')
        subprocess.run(command, check=True)
    report = shared.environment_report(job.reference)
    require(not report['blockers'], f"Pinned environment blockers: {report['blockers']}")
    return report


def gpu_check(job):
    report = shared.environment_report(job.reference)
    require(not report['blockers'], f"Pinned environment blockers: {report['blockers']}")
    import torch
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == 'Tesla T4', 'Tesla T4 required')
    require('sm_75' in torch.cuda.get_arch_list(), 'Recorded torch wheel lacks T4 sm_75 support')
    require(torch.version.cuda == job.reference['backend_metadata']['hardware']['cuda_version'], 'Pinned CUDA runtime required')
    return dict(report, gpu='Tesla T4', cuda=torch.version.cuda, architectures=torch.cuda.get_arch_list())
