"""Generate an unexecuted Colab notebook from the frozen F handoff layout."""
from __future__ import annotations

import json
from pathlib import Path


def notebook_bytes():
    original = Path(__file__).resolve().parents[1] / 'dev_position_f_artem/Colab_F.ipynb'
    notebook = json.loads(original.read_bytes())
    notebook['metadata']['colab']['name'] = 'Artem Dev100 Position Repeats F2/F3 — Qwen3-1.7B T4'
    replacements = [('Artem_Dev100_Position_F', 'Artem_Dev100_Position_Repeats'),
                    ('dev_position_f_artem', 'dev_position_repeats_artem'),
                    ('position_f_bundle_', 'position_repeats_bundle_'),
                    ('dev100_position_f_', 'dev100_position_repeats_'),
                    ('position_f_environment', 'position_repeats_environment'),
                    ('RUN DEV100 POSITION F MATCHED PAIR', 'RUN DEV100 POSITION REPEATS F2 F3'),
                    ('CONFIRM_F', 'CONFIRM_REPEATS'), ('C_matched', 'F2'), ('F_shuffled', 'F3')]
    for cell in notebook['cells']:
        text = ''.join(cell['source'])
        for before, after in replacements:
            text = text.replace(before, after)
        cell['source'] = text.splitlines(keepends=True)
        if cell['cell_type'] == 'code':
            cell.update(execution_count=None, outputs=[])
    cells = {c['id']: c for c in notebook['cells']}

    def set_cell(name, text):
        cells[name]['source'] = text.splitlines(keepends=True)

    set_cell('intro', '# Dev100 candidate-order repeats F2/F3\n'
        'Development only. **STOP after preparation until separate manual GPU approval; G/H constrained decoding has higher priority.** '
        'F2 seed 2028 and F3 seed 2029 use the exact original F SHA-256 algorithm. Generation seed 42 resets per request. '
        'C_matched and F1 (seed 2026) are read only from the bundled completed archive, SHA-256 '
        '`ebdc273fccb9c8cc7502e3b0276ecc1328e511bc6f9cfa889b807b75d141bae8`.\n'
        'Only the original June 100 users, 11 nonempty, 50 candidates each. Canonical fallback, no retries/repair/tuning. '
        'Frequency-Recency B and official predictions remain frozen. No official outcomes are included or needed. '
        'Run numbered cells manually. Default approvals are blank.\n')
    # Pins remain in the byte-identical original F requirements file.
    cells['c4']['source'] = ''.join(cells['c4']['source']).replace(
        'dev_position_repeats_artem/requirements-colab.txt', 'dev_position_f_artem/requirements-colab.txt').splitlines(keepends=True)
    cells['c3']['source'] = ''.join(cells['c3']['source']).replace(
        'from dev_position_repeats_artem import bundle, design, runtime, environment, evaluate',
        'from dev_position_repeats_artem import bundle, design, runtime, evaluate\nfrom dev_position_f_artem import environment').splitlines(keepends=True)
    set_cell('h3', '## 3. Verify and extract separate F2/F3 trees\n'
        'Verify the external bundle digest, all member checksums and CRC before importing code. '
        'Then reconstruct every permutation/prompt and fully verify both archived reference arms, durable records, sampling and June scores. '
        'No model is constructed. Existing extracted bytes must match exactly.\n')
    set_cell('h4', '## 4. Validate frozen F environment\n'
        'Python 3.13 (completed matched F patch 3.13.18; original C patch 3.13.16), torch 2.14.1+cu130, CUDA 13.0; '
        'transformers 4.57.6, tokenizers 0.22.2, huggingface-hub 0.36.2, safetensors 0.8.0, numpy 2.4.6. '
        'Package pins, Python major/minor, T4 and sm_75 support are gates; patch/host differences are recorded. '
        'Optional non-torch installation is off and guarded. Do not relax pins.\n')
    set_cell('h7', '## 7. Separate manual GPU approval: load cached FP16 weights and tokenize\n'
        '**G/H constrained decoding has priority. Leave blank until F2/F3 are approved separately.** '
        'Enter `RUN DEV100 POSITION REPEATS F2 F3` only after approval. '
        'One shared read-only backend, separate preflight and checkpoints. No generation here. '
        'Inspect overflow counts; no shortening, retries or tuning. All model/tokenizer/template/package/T4/FP16 checks must pass.\n')
    set_cell('h8', '## 8. Explicit manual inference initiation — F2/F3 only\n'
        'Independent second confirmation. Fixed default order F2 then F3, 100 requests each. '
        'RUN_ARMS may be restricted to one prespecified arm to pause for priority work; the other is retained pending. '
        'Every attempt is durably published before generation and every response afterward. '
        'Seed 42 resets and full resolved sampling is verified inside each actual model.generate. '
        'No C_matched or F1 execution path. Uncertain attempts block resume.\n')
    set_cell('c8', "CONFIRM_INFERENCE = ''\n"
        "assert CONFIRM_REPEATS == CONFIRM_INFERENCE == runtime.CONFIRMATION, 'Separate manual inference approval required; G/H have priority'\n"
        "RUN_ARMS = ('F2', 'F3')\n"
        "assert RUN_ARMS in (('F2',), ('F3',), ARMS)\n"
        "SUMMARIES = {}\n"
        "for arm in RUN_ARMS:\n"
        "    SUMMARIES[arm] = runtime.execute(JOBS[arm], RUNS[arm], STORES[arm], BACKEND, confirmation=CONFIRM_INFERENCE)\n"
        "    print(arm, json.dumps(SUMMARIES[arm], indent=2))\n")
    set_cell('h9', '## 9. Verify completed arms independently\n'
        'Resume by rerunning 1–7 then explicitly approving 8. Completed requests are not regenerated. '
        'Only latest complete snapshots may be restored. Unresolved attempts, corrupt snapshots and writer locks stop progress.\n')
    set_cell('c9', "COMPLETE = []\n"
        "for arm in ARMS:\n"
        "    state, _, _ = runtime.inspect(JOBS[arm], RUNS[arm])\n"
        "    if state['status'] == 'COMPLETE':\n"
        "        state, report, records = runtime.verify_complete(JOBS[arm], RUNS[arm])\n"
        "        COMPLETE.append(arm)\n"
        "        print(arm, len(records), json.dumps(state['summary'], indent=2))\n"
        "    else:\n"
        "        print(arm, 'PENDING; retain checkpoint and report when complete')\n")
    set_cell('h10', '## 10. Separate and combined June-only evaluations\n'
        'Each completed arm is exported against archived C_matched and F1. Combined output requires both F2 and F3. '
        'All 100 and 11 nonempty metrics, validity, paired C differences, bootstrap CIs (20,000; seed 2027), '
        'top-10 intersection/Jaccard/AO@10, position distributions, improved/worsened/tied counts, times and tokens are reported. '
        'Combined output adds mean, both population/sample SDs and range across F1/F2/F3. '
        'For the mean-shuffled comparison, average the three scores within each user before paired user bootstrap. '
        'Never treat the permutations as 300 independent observations. Report all results regardless of outcome.\n')
    set_cell('c10', "COMPARISONS = {}\n"
        "GROUPS = {a: (a,) for a in COMPLETE}\n"
        "if tuple(COMPLETE) == ARMS:\n"
        "    GROUPS['COMBINED'] = ARMS\n"
        "for label, arms in GROUPS.items():\n"
        "    output = Path('/content/position_repeats_comparison_' + label)\n"
        "    assert not output.exists(), 'Preserve existing report; choose a fresh report destination'\n"
        "    result = evaluate.export({a: JOBS[a] for a in arms}, {a: RUNS[a] for a in arms}, EXTRACT['F2'], output)\n"
        "    COMPARISONS[label] = output\n"
        "    print((output / 'REPORT.md').read_text())\n"
        "if 'COMBINED' not in COMPARISONS:\n"
        "    print('Combined analysis PENDING: both prespecified repeats must complete; do not omit a result based on outcome')\n")
    set_cell('h11', '## 11. Separate and combined durable result ZIPs to Drive\n'
        'Each archive contains the relevant new run(s), raw responses, ledgers, all evaluation exports, '
        'June truth and immutable completed reference archive; per-file manifest and ZIP SHA-256 sidecars. '
        'Use fresh paths. Preserve every result. Stop after export; Frequency-Recency B remains frozen.\n')
    set_cell('c11', "for label, comparison in COMPARISONS.items():\n"
        "    arms = GROUPS[label]\n"
        "    destination = DRIVE_ROOT / ('Artem_Dev100_Position_Repeats_' + label + '_RESULTS.zip')\n"
        "    print(json.dumps(evaluate.results_archive({a: JOBS[a] for a in arms}, {a: RUNS[a] for a in arms}, comparison, EXTRACT['F2'], destination), indent=2))\n"
        "print('All prespecified results required; combined report pending until F2 and F3 complete. Final benchmark remains Frequency-Recency B.')\n")
    return (json.dumps(notebook, ensure_ascii=False, indent=1) + '\n').encode('utf-8')
