"""Same ranking, with batched immutable data gathers for cache misses only."""
import ast
import inspect
import textwrap
import numpy as np


def _rank_packed_members(self,obs,types,families):
    pairs=[]
    missing=[]
    seen=set()
    for family in families:
        for member in sorted(set(map(int,self.slot_reference_members[family]))):
            if not 0<=member<len(self.parameters):continue
            assert int(self.member_family[member])==family
            pairs.append((int(family),member))
            if member not in self.cache and member not in seen:
                missing.append(member);seen.add(member)
    if missing:
        assets=self.packed_assets
        rows=assets.local_rows(np.asarray(missing,dtype=np.int64))
        points=np.asarray(assets.points[rows])
        counts=np.asarray(assets.typed_counts[rows])
        sizes=counts.astype(np.int64).sum(axis=1)
        for i,member in enumerate(missing):
            xy=np.array(points[i,:int(sizes[i])],copy=True)
            ty=np.repeat(np.arange(2),counts[i])
            self.cache[member]=(xy,ty)
    ranked=[]
    score_fn=self._rank_original_typed_score
    for family,member in pairs:
        xy,pt=self.member_points(member)
        score,missing_count=score_fn(obs,types,xy,pt)
        ranked.append((score,missing_count,family,member))
    return ranked


def install(retrieval_carry):
    klass=retrieval_carry.CarriedRetrievedCandidates
    original=klass.__call__
    source=textwrap.dedent(inspect.getsource(original))
    tree=ast.parse(source)
    fn=tree.body[0]
    matches=[i for i,n in enumerate(fn.body) if isinstance(n,ast.If) and ast.unparse(n.test)=="not retrieved['skipped']"]
    if len(matches)!=1:raise AssertionError('Original rank block identity changed')
    i=matches[0];old=fn.body[i]
    expected="""if not retrieved['skipped']:
    for family in retrieved['family_ids']:
        for member in sorted(set(map(int,self.slot_reference_members[family]))):
            if not 0<=member<len(self.parameters):continue
            assert int(self.member_family[member])==family
            xy,pt=self.member_points(member);score,missing=typed_assignment_score(obs,types,xy,pt)
            ranked.append((score,missing,int(family),member))
"""
    if ast.dump(old,include_attributes=False)!=ast.dump(ast.parse(expected).body[0],include_attributes=False):raise AssertionError('Original ranking arithmetic changed')
    fn.body[i]=ast.parse("if not retrieved['skipped']:\n ranked=_rank_packed_members(self,obs,types,retrieved['family_ids'])").body[0]
    ast.fix_missing_locations(tree)
    namespace=dict(original.__globals__);namespace['_rank_packed_members']=_rank_packed_members
    code=compile(tree,__file__,'exec');exec(code,namespace)
    klass._rank_original_typed_score=staticmethod(retrieval_carry.typed_assignment_score)
    klass.__call__=namespace[fn.name]
    return original
