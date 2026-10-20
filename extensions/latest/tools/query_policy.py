"""89 fixed confidence50 input policy with explicit original index mapping."""
from copy import deepcopy

POLICIES=('none','confidence50')

def select_query(raw_query,policy='none'):
    if policy not in POLICIES:raise ValueError(policy)
    count=len(raw_query['points'])
    eligible=[i for i,point in enumerate(raw_query['points']) if float(point['confidence'])>=.5]
    applied=policy=='confidence50' and len(eligible)>=4 and len(eligible)<count
    selected=eligible if applied else list(range(count))
    query=deepcopy(raw_query);query['points']=[deepcopy(raw_query['points'][i]) for i in selected]
    removed=[i for i in range(count) if i not in selected]
    return query,dict(policy=policy,threshold=.5 if policy=='confidence50' else None,minimum_remaining_points=4,
        applied=applied,raw_count=count,selected_count=len(selected),selected_to_raw=selected,
        removed_raw_indices=removed,removed_points=[dict(raw_index=i,point=deepcopy(raw_query['points'][i])) for i in removed],
        reason='selected_confidence_at_least_half' if applied else 'unchanged_or_fewer_than_four_eligible',
        index_space='original make_query points order, same as original record order',
        evaluation_observation='unchanged complete original native record',raw_query=deepcopy(raw_query),selected_query=deepcopy(query))

def map_prediction_to_raw(prediction,metadata):
    """Map metadata only. q, rank, original subset cost and model output unchanged."""
    result=deepcopy(prediction);mapping=metadata['selected_to_raw'];raw_count=metadata['raw_count']
    if not metadata['applied']:return result
    def mapped(index):
        if index is None:return None
        if not isinstance(index,int) or not 0<=index<len(mapping):raise ValueError('Unexpected selected observation index: '+repr(index))
        return mapping[index]
    def walk(value):
        if isinstance(value,list):return [walk(item) for item in value]
        if not isinstance(value,dict):return value
        output={}
        for key,item in value.items():
            if key.endswith('observation_indices') and isinstance(item,list):output[key]=[mapped(index) for index in item]
            elif key.endswith('observation_index') and (item is None or isinstance(item,int)):output[key]=mapped(item)
            else:output[key]=walk(item)
        if 'retained_observation_indices' in output:
            retained=output['retained_observation_indices'];excluded=sorted(set(range(raw_count))-set(retained))
            output['excluded_observation_indices']=excluded
            output['excluded_observation_index']=excluded[0] if len(excluded)==1 else None
            output['query_policy_removed_raw_indices']=list(metadata['removed_raw_indices'])
            output['observation_index_space']='raw_query_points'
            if 'strict_all_observed_5px' in output:
                output['strict_all_observed_5px']=bool(output['strict_all_observed_5px'] and not excluded)
        if 'observation_cost' in output:
            output['engine_observation_cost_space']='selected_query_ROI_pixels_original_engine_cost'
        return output
    result=walk(result)
    result['query_policy_index_mapping']=dict(policy=metadata['policy'],selected_to_raw=list(mapping),raw_count=raw_count,
        final_native_cost_uses_complete_raw_observation=True)
    return result
