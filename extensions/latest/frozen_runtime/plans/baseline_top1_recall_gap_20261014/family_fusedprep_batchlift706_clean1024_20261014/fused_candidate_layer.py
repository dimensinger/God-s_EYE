"""Same visited4096 pairs; full/dummy fixed-transform residuals, no new query."""
from types import SimpleNamespace
import time
import numpy as np
from packed_members import PackedMemberArrays
from compiled_residuals import fixed_residuals
from native_two_stage_selection import run_two_stage
from native_pool_heap import admit_streams
from column_hypotheses import ColumnHypotheses
from dummy_matching_v2 import fixed_exact
from fused_prepare import prepare_columns


def prepare_pool(index, streams, obs, kinds, base, ns):
    if not 4 <= len(obs) <= 10:
        from native_candidate_layer import prepare_pool as original_prepare
        return original_prepare(index,streams,obs,kinds,base,ns)
    mem=PackedMemberArrays(base)
    fake=SimpleNamespace(data={'members':index.records['member'],'anchors':index.records['anchors']},member_arrays=mem,capture_shared_trace=False)
    frame=ns['FramePrimitives'](fake,obs,kinds)
    columns,full_ok,dummy_ok,visited_count=prepare_columns(index,streams,frame,base)
    count=len(columns['member']);full_raw=columns['raw_lower_bound'];dummy_raw=columns['dummy_raw_lower_bound']
    def hypotheses(mask,raw):
        return ColumnHypotheses(columns, mask, raw)
    return dict(full_hypotheses=hypotheses(full_ok,full_raw),dummy_factory=lambda:hypotheses(dummy_ok,dummy_raw),
                pool_columns=columns,visited_count=visited_count,pool_truncated=count<visited_count,
                full_valid=int(full_ok.sum()),dummy_valid=int(dummy_ok.sum()),admitted_count=count)


def select_and_fit(index,streams,obs,kinds,base,ns,fitter):
    start=time.perf_counter();prepared=prepare_pool(index,streams,obs,kinds,base,ns)
    prep_ms=(time.perf_counter()-start)*1000
    counters=dict(exact_hungarians=0,exact_ms=0.,fit_ms=0.)
    def exact(h,allow_dummy):
        t=time.perf_counter();xy,ty=base.member_points(h['member'])
        result=fixed_exact(obs,kinds,xy,ty,h['scale'],h['translation'],allow_dummy=allow_dummy)
        counters['exact_hungarians']+=1 if allow_dummy else sum(int(np.any(kinds==k)) for k in (0,1))
        counters['exact_ms']+=(time.perf_counter()-t)*1000
        return result
    def fit_many(requests):
        t=time.perf_counter();before=int(fitter.counts['coherent_fits'])
        result=fitter.fit_many(requests,(.4,1.3),50.,20.)
        assert int(fitter.counts['coherent_fits'])-before==len(requests)
        counters['fit_ms']+=(time.perf_counter()-t)*1000
        return result
    selected=run_two_stage(prepared['full_hypotheses'],prepared['dummy_factory'],
        lambda h:exact(h,False),lambda h:exact(h,True),fit_many,len(obs))
    return dict(selected=selected,pool_columns=prepared['pool_columns'],visited_count=prepared['visited_count'],
                pool_truncated=prepared['pool_truncated'],full_valid=prepared['full_valid'],dummy_valid=prepared['dummy_valid'],
                prep_ms=prep_ms,**counters,total_ms=(time.perf_counter()-start)*1000)
