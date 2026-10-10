"""Reuse only verified identical-input diagnostic outputs in C7 full regression."""
import hashlib, json, shutil
from pathlib import Path
from tools.pose_speedup_v01.common import ROOT, HISTORY, load, dump
from tools.pose_speedup_v01 import pipeline_regression as runner
from tools.pose_speedup_v01.regression import signature
from .run_visibility_prepared import OUT, NAME, source_versions


def main():
    stable, versions = source_versions()
    diag = OUT / 'diag64'; target = OUT / 'development'
    cfg = json.loads((diag / 'config.json').read_text())
    if not json.loads((diag / 'summary.json').read_text())['passed'] or cfg['sources'] != versions:
        raise RuntimeError('Diagnostic source versions or outcome differ')
    data = Path(json.loads((HISTORY / 'execution_inputs.json').read_text())['active_data'])
    records = load(data / 'observations.jsonl')
    lookup = {r['frame_key']: (i, r) for i, r in enumerate(records)}
    diag_obs = {r['frame_key']: r for r in load(HISTORY / 'p1/A11/observations.jsonl')}
    references = runner.reference_rows('development', 'V_J')
    verified = []
    for index, key in enumerate(cfg['frames']):
        src = diag / 'frames' / ('%04d.json' % index)
        row = json.loads(src.read_text(encoding='utf-8'))
        full_index, record = lookup[key]
        if row['frame_key'] != key or diag_obs[key] != record:
            raise RuntimeError('Input identity differs: ' + key)
        if row.get('implementation') != NAME or not row.get('ordered_candidates_identical'):
            raise RuntimeError('Unexpected diagnostic implementation')
        if not all(row['stages'].get(stage, {}).get('state') == 'COMPLETE'
                   for stage in ('inference', 'judge', 'audit')):
            raise RuntimeError('Incomplete diagnostic stages')
        prediction = row['stages']['inference']['result']['prediction']
        if signature(prediction) != signature(references[key]['prediction']):
            raise RuntimeError('Fixed reference differs')
        if row['reference_judge'] != references[key]['judge']:
            raise RuntimeError('Saved reference judgment differs')
        verified.append((src, full_index, key))
    config = dict(variant=NAME, parent='L_exact', fixed_reference='R_work',
        frames=[r['frame_key'] for r in records], sources=versions, workers=6,
        cached_baseline=False, independent_confirmation=False, latency_claim=False)
    if (target / 'config.json').exists():
        if json.loads((target / 'config.json').read_text()) != config:
            raise RuntimeError('Existing full-regression configuration differs')
    else:
        dump(target / 'config.json', config)
    (target / 'frames').mkdir(exist_ok=True)
    manifest = []
    for src, index, key in verified:
        destination = target / 'frames' / ('%04d.json' % index)
        if destination.exists() and destination.read_bytes() != src.read_bytes():
            raise RuntimeError('Never overwrite a different completed frame')
        if not destination.exists():
            shutil.copyfile(src, destination)
        journal = src.with_suffix('.jsonl')
        journal_target = destination.with_suffix('.jsonl')
        if journal.exists():
            if journal_target.exists() and journal_target.read_bytes() != journal.read_bytes():
                raise RuntimeError('Existing journal differs')
            if not journal_target.exists():
                shutil.copyfile(journal, journal_target)
        manifest.append(dict(frame_key=key, source=str(src), target=str(destination),
                             digest=hashlib.sha256(src.read_bytes()).hexdigest()))
    dump(target / 'reuse_manifest.json', dict(reused=len(manifest), rows=manifest,
        observations_identical=True, implementation_identical=True,
        fixed_reference_identical=True, references_used_for_accuracy_only=True,
        solver_rerun=False))
    print(json.dumps(dict(reused=len(manifest), remaining=len(records)-len(manifest))), flush=True)


if __name__ == '__main__':
    main()
