"""Independent durable stages: a new-method error cannot erase a baseline."""
import json
import os
import traceback
from pathlib import Path

class Journal:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events = []
        if self.path.exists():
            with self.path.open(encoding='utf-8') as handle:
                self.events = [json.loads(line) for line in handle if line.strip()]
        self.completed = {e['stage']:e for e in self.events}
        if len(self.completed) != len(self.events):
            raise ValueError('Duplicate stage in checkpoint')

    def call(self, stage, function):
        if stage in self.completed:
            return self.completed[stage]
        try:
            event = dict(stage=stage, state='COMPLETE', result=function())
        except Exception:
            event = dict(stage=stage, state='FAILED', error=traceback.format_exc())
        encoded = json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n'
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        self.events.append(event)
        self.completed[stage] = event
        return event

def paired_stages(journal, baseline_fn, new_fn, judge_fn):
    baseline = journal.call('baseline_prediction', baseline_fn)
    if baseline['state'] == 'COMPLETE':
        journal.call('baseline_judge', lambda: judge_fn(baseline['result']))
    prediction = journal.call('new_prediction', lambda: new_fn(
        baseline.get('result') if baseline['state'] == 'COMPLETE' else None))
    if prediction['state'] == 'COMPLETE':
        journal.call('new_judge', lambda: judge_fn(prediction['result']))
    return dict(journal.completed)
