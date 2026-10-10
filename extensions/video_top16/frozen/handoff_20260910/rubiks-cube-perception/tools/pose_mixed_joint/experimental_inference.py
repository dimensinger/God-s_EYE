"""Observation-only experimental entry; use sequential calls or process isolation."""
from . import online_supplement,plateau_retention
from .balanced_task_order import balanced_order

def solve_frame(record,legacy_config,baseline_call=None):
    old_generate=online_supplement.generate
    old_spread=online_supplement.spread
    def generate(sub,budget):
        if len(sub['vertices_xy'])<4 and len(sub['centers_xy'])>0:
            with balanced_order(): return old_generate(sub,budget)
        return old_generate(sub,budget)
    online_supplement.generate=generate
    online_supplement.spread=plateau_retention.spread
    try:
        result=online_supplement.solve_frame(record,legacy_config,
            variant='M_supplement_U',baseline_call=baseline_call)
        result['variant']='MJP_R1_evidence_balanced'
        result['experimental']=True
        result['threading_contract']='sequential calls per process; not certified thread-safe'
        return result
    finally:
        online_supplement.generate=old_generate
        online_supplement.spread=old_spread
