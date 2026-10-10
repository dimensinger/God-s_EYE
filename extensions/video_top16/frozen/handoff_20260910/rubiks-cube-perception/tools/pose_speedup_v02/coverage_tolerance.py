"""Offline saved-judgment comparison. Missing evidence never counts as zero."""
import math
EPS = 1e-9

def selected(judgment, top1=False, reference=False):
    rows = judgment.get('candidates', [])
    if top1: rows = [c for c in rows if c['rank'] == 1]
    rows = [c for c in rows if c.get('bbox_pass') and c.get('valid', True)]
    if not rows: return None, 'NO_QUALIFIED_CANDIDATE'
    available = [c for c in rows if c.get('min_coverage') is not None]
    if any(not math.isfinite(c['min_coverage']) for c in available):
        return None, 'INVALID_COVERAGE'
    passing = [c for c in available if c['min_coverage'] >= .50-EPS]
    if passing:
        return min(passing, key=lambda c: c['rank']), 'STRICT_PASS'
    if len(available) != len(rows): return None, 'MISSING_COVERAGE'
    return max(available, key=lambda c: (c['min_coverage'], -c['rank'])), 'BELOW_THRESHOLD'

def compare(reference_judge, new_judge, *, top1=False, execution_ok=True):
    if not execution_ok:
        return dict(acceptable=False, reason='EXECUTION_OR_OUTPUT_FAILURE')
    old, old_state = selected(reference_judge, top1=top1, reference=True)
    new, new_state = selected(new_judge, top1=top1)
    out = dict(reference_strict=old_state=='STRICT_PASS', new_strict=new_state=='STRICT_PASS',
        reference_state=old_state, new_state=new_state, top1=top1,
        reference_comparable=old is not None,
        reference_id=old.get('candidate_id') if old else None,
        reference_rank=old.get('rank') if old else None)
    out.update(new_id=new.get('candidate_id') if new else None,
        new_rank=new.get('rank') if new else None,
        reference_coverage=old['min_coverage'] if old else None,
        new_coverage=new['min_coverage'] if new else None,
        drop_percentage_points=100*(old['min_coverage']-new['min_coverage']) if old and new else None)
    if new_state == 'STRICT_PASS':
        return dict(out, acceptable=True, reason='STRICT_PASS')
    if new_state in ('MISSING_COVERAGE','INVALID_COVERAGE'):
        return dict(out, acceptable=None, reason=new_state)
    if old is None:
        return dict(out, acceptable=None, reason='NO_COMPARABLE_REFERENCE', detail=old_state)
    if new_state == 'NO_QUALIFIED_CANDIDATE':
        return dict(out, acceptable=False, reason='NO_NEW_QUALIFIED_CANDIDATE')
    drop = old['min_coverage']-new['min_coverage']
    accepted = drop <= .10+EPS
    return dict(out, acceptable=accepted,
        reason='WITHIN_TOLERANCE' if accepted else 'EXCESS_DROP')
