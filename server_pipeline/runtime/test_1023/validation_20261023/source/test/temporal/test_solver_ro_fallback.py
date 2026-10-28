"""A deep color-retry must reuse the loaded forward table, without disk inputs."""
import sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from core.temporal.beam_core import solver
class DeepRetryTests(unittest.TestCase):
 def test_deep_ro_retry_reuses_forward_table(self):
  states=np.arange(54,dtype=np.uint8)[None,:]
  parents=np.array([[-1,-1]],dtype=np.int32);depths=np.array([0],dtype=np.int16)
  target=np.zeros(54,dtype=np.uint8);target[0]=4
  def observation(_directory,_frame,*,ignore_ro=False):
   a=target.copy()
   if ignore_ro:a[0]=7
   return a,list(range(54))
  calls=[]
  def expand(*args):
   calls.append(args)
   return args[0] if len(calls)==4 else []
  def load_array(path):
   return parents if 'parents' in str(path) else depths if 'depth' in str(path) else states
  with patch.object(solver,'load_table',return_value=(states,parents,depths,{})),patch.object(solver,'load_observation',side_effect=observation),patch.object(solver.np,'load',side_effect=load_array),patch.object(solver,'bidirectional_expand',side_effect=expand):
   out=solver.run_table_search(Path('unused'),Path('unused'),'R',0,[42],max_depth=7,steps_per_move_fast=7,steps_per_move_slow=7,fast_threshold=0)
  self.assertEqual(len(calls),4)
  self.assertIs(calls[-1][2],states)
  self.assertEqual((calls[-1][5],calls[-1][9]),(6,1))
  self.assertEqual(calls[-1][1][0],7)
  self.assertEqual(out['last_frame_id'],42)
  self.assertEqual(out['n_hit'],1)
if __name__=='__main__':unittest.main(verbosity=2)
