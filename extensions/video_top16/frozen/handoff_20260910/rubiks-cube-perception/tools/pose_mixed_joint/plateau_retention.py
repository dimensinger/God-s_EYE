"""Selection-only experiment using already checked candidates; no pose proposals."""
from .portfolio import unique
from .portfolio_cache import spread as original_spread

def fully_saturated(candidates):
    return len(candidates)==16 and all(
        c['point_cost']<=1e-12 and
        c['observation_support']==candidates[0]['observation_support']
        for c in candidates)

def spread(candidates,K,protected=()):
    protected=list(protected)
    if not fully_saturated(protected):
        return original_spread(candidates,K,protected=protected)
    support=protected[0]['observation_support']
    filtered=unique(protected+[c for c in candidates
        if c['observation_support']>=support and c['point_cost']<=1e-12])
    known={c['candidate_id'] for c in protected}
    if all(c['candidate_id'] in known for c in filtered):
        return [{**c,'rank':i+1} for i,c in enumerate(protected)]
    return original_spread(filtered,K,protected=protected)
