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


def prepare_pool(index, streams, obs, kinds, base, ns):
    triangles,entries,visited_count=admit_streams(streams,4096)
    mem=PackedMemberArrays(base)
    fake=SimpleNamespace(data={'members':index.records['member'],'anchors':index.records['anchors']},member_arrays=mem,capture_shared_trace=False)
    frame=ns['FramePrimitives'](fake,obs,kinds)
    n=len(obs);count=len(entries)
    members=np.asarray(index.records['member'][entries]);families=np.asarray(base.member_family[members]);anchors=np.asarray(index.records['anchors'][entries])
    scales=np.empty(count); translations=np.empty((count,2));nearest=np.empty((count,n));counts=np.empty((count,2),np.int64)
    for off in range(0,count,256):
        stop=min(off+256,count);points,types=mem.batch(members[off:stop])
        triples=frame.descriptor_values[2][triangles[off:stop]]
        a=points[np.arange(stop-off)[:,None],anchors[off:stop]];b=frame.obs[triples]
        am=a.mean(1);bm=b.mean(1);aa=a-am[:,None]
        scale=np.sum(aa*(b-bm[:,None]),axis=(1,2))/np.maximum(np.sum(aa*aa,axis=(1,2)),1e-12)
        translation=bm-scale[:,None]*am
        scales[off:stop]=scale;translations[off:stop]=translation
        nearest[off:stop]=fixed_residuals(points,types,frame.obs,frame.types,scale,translation)
        counts[off:stop]=np.stack([(types==k).sum(1) for k in (0,1)],axis=1)
    obs_counts=np.array([(kinds==k).sum() for k in (0,1)])
    deficits=np.maximum(obs_counts[None,:]-counts,0).sum(1)
    shift=translations+(scales[:,None]-1)*160
    bounded=(scales>=.4)&(scales<=1.3)&(np.abs(shift).max(1)<=50)
    full_raw=nearest.mean(1)
    sorted_nearest=np.sort(nearest,axis=1)
    # This formulation never subtracts an infinite term from an infinite sum.
    dummy_raw=sorted_nearest[:,:-1].sum(1)/(n-1)
    full_ok=bounded&(deficits==0)&np.isfinite(full_raw)
    dummy_ok=bounded&(deficits<=1)&(n>=5)&np.isfinite(dummy_raw)
    columns=dict(triangle=triangles,entry=entries,member=members,family=families,scale=scales,translation=translations,
                 raw_lower_bound=full_raw,dummy_raw_lower_bound=dummy_raw,bounded=bounded,cardinality=deficits==0,
                 dummy_cardinality=deficits<=1,typed_counts=counts)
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
