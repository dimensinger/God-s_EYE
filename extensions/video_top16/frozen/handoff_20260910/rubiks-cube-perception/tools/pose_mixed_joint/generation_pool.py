"""Capture checked candidates without altering the frozen v1 module on disk."""
from . import mixed_initializers as mixed
from .vertex_only import generate_vertex_only
from .candidate_helpers import serialize

def generate_pool(record,*,full_limit=96,kinds=('C3','C2V','C1V')):
    if not len(record['centers_xy']):
        return generate_vertex_only(record,{'full_checks_limit':full_limit})
    saved=mixed._select_bounded_diverse_impl;captured=[]
    def capture(items,*args,**kwargs):
        captured.extend(serialize(item,i+1) for i,item in enumerate(items))
        return saved(items,*args,**kwargs)
    mixed._select_bounded_diverse_impl=capture
    try:
        result=mixed.generate_mixed(record,{'kinds':kinds,'full_checks_limit':full_limit})
    finally: mixed._select_bounded_diverse_impl=saved
    return {**result,'checked_pool':captured}
