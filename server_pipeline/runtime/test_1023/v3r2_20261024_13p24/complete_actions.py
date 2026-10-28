"""Private symmetric transitions, composed solely from verified outer turns."""
import numpy as np
from pathlib import Path
from core.temporal.beam_core import noise_tolerant_search as ns
ACTIONS=[(m,) for m in ns.BASIC_MOVES]+[('R',"L'"),("R'",'L'),('U',"D'"),("U'",'D'),("F'",'B'),('F',"B'")]
FLICK_ACTIONS=ACTIONS+[(m,m) for m in ('U','D','R','L','F','B')]
PHYSICAL_FLICK_ACTIONS=FLICK_ACTIONS+[('R','R','L','L'),('U','U','D','D'),('F','F','B','B')]
def permutations(actions=ACTIONS):
 out=[]
 for path in actions:
  p=np.arange(54,dtype=np.uint8)
  for move in path:p=p[ns._BASIC_PERMS[move]]
  out.append(p)
 return np.array(out)
class CompleteTable:
 def __init__(self,directory,actions=ACTIONS):
  self.actions=actions
  self.states=np.load(directory/'states.npy',mmap_mode='r');self.parents=np.load(directory/'parents.npy',mmap_mode='r');self.depths=np.load(directory/'depths.npy',mmap_mode='r');self.name='symmetric_outer_pairs_v3r2';self._rows={};self._paths={0:()};self.quarter_turns=np.zeros(len(self.states),np.uint16)
  costs=np.array([len(a) for a in actions],np.uint16)
  for depth in range(1,int(self.depths.max())+1):
   rows=np.flatnonzero(self.depths==depth);self.quarter_turns[rows]=self.quarter_turns[self.parents[rows,0]]+costs[self.parents[rows,1]]
 def rows(self,depth):
  if depth not in self._rows:self._rows[depth]=np.flatnonzero(self.depths<=depth)
  return self._rows[depth]
 def path(self,row):
  if row not in self._paths:
   codes=[];i=row
   while i:parent,action=self.parents[i];codes.append(int(action));i=int(parent)
   moves=tuple(m for code in codes[::-1] for m in self.actions[code]);p=np.arange(54,dtype=np.uint8)
   for m in moves:p=p[ns._BASIC_PERMS[m]]
   assert np.array_equal(p,self.states[row]);assert len(moves)==self.quarter_turns[row];self._paths[row]=moves
  return self._paths[row]
def load(flicks=False,physical=False):
 directory='physical_flick_tables' if physical else ('complete_flick_tables' if flicks else 'complete_tables')
 actions=PHYSICAL_FLICK_ACTIONS if physical else (FLICK_ACTIONS if flicks else ACTIONS)
 t=CompleteTable(Path(__file__).resolve().parent/directory,actions);return ns.TransitionTables(t,t)
