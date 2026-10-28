"""Evaluate frozen candidate selections with one score cache and honest scope."""
def evaluate_frozen_pool(candidates, diagnostics, score_fn, top_k):
    cache = {}
    def score(candidate):
        # Candidate output is immutable before entering this evaluation layer.
        import json
        key = json.dumps(candidate['output'], sort_keys=True)
        if key not in cache:
            cache[key] = score_fn(candidate['output'])
        return cache[key]

    def firsts(selected):
        native = conservative = None
        evaluated = 0
        for c in selected:
            value = score(c)
            evaluated += 1
            if native is None and value['pass']:
                native = c['rank']
            if conservative is None and value['conservative_pass']:
                conservative = c['rank']
            if native is not None and conservative is not None:
                break
        return {'native_first_rank': native, 'conservative_first_rank': conservative,
                'native_top_k_pass': native is not None and native <= top_k,
                'conservative_top_k_pass': conservative is not None and conservative <= top_k,
                'candidate_count': len(selected), 'evaluated': evaluated,
                'evaluation_scope': 'all' if evaluated == len(selected) else 'first_pass_only'}

    current = firsts(candidates)
    comparison = {name:firsts(values) for name,values in
                  diagnostics.get('selection_comparison',{}).items()}
    pool = diagnostics.get('preselection_candidates')
    prepass, prefirst = None, None
    if pool is not None:
        prepass = current['native_first_rank'] is not None or any(
            result['native_first_rank'] is not None for result in comparison.values())
        if not prepass:
            for c in pool:
                if score(c)['pass']:
                    prepass, prefirst = True, c['pool_index']
                    break
    return {'firsts':current, 'selection_comparison':comparison,
            'preselection_pool_pass':prepass, 'preselection_first_pass_index':prefirst,
            'white_scores_evaluated':len(cache)}
