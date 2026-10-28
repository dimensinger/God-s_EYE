"""验证自由层角、匿名编号、轴翻转和支撑检查。"""
import copy
import unittest
import numpy as np
from extensions.video_top16.candidate_diagnostics import describe, compare, group_candidates, group_layer_count_view_angle

class CandidateDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.base=np.array([[x,y,z] for z in (1.5,-1.5) for x,y in ((-1.5,-1.5),(-1.5,1.5),(1.5,-1.5),(1.5,1.5))]+[[0,0,1.5],[0,0,-1.5],[1.5,0,0],[-1.5,0,0],[0,1.5,0],[0,-1.5,0]])
        self.c=dict(rank=1,observation_cost=0.,axis='z',tvec=[0.,0.,30.])
    def item(self, points=None, slots=(0,1,2,8)):
        return describe(self.c,slots,self.base if points is None else points,self.base,np.eye(3))
    def test_unmatched_point_does_not_constrain_other_layer(self):
        a=self.item(slots=(0,1,2,8,-1))
        self.assertEqual(a['corner_count_per_layer'],[3,0])
        self.assertEqual(a['free_layer_angles'],[False,True])
        self.assertFalse(a['absolute_layer_angles_anchored'])
    def test_free_layer_motion_is_ignored(self):
        a=self.item();pts=self.base.copy();pts[4:8,:2]=pts[4:8,:2]@np.array([[.8,-.6],[.6,.8]])
        self.assertTrue(compare(a,self.item(pts))['same_explanation'])
    def test_supported_layer_motion_is_not_ignored(self):
        a=self.item();pts=self.base.copy();pts[:4,:2]=pts[:4,:2]@np.array([[.8,-.6],[.6,.8]])
        self.assertFalse(compare(a,self.item(pts))['same_explanation'])
    def test_point_permutation_and_axis_flip_are_equivalent(self):
        a=self.item();b=copy.deepcopy(a);b['axis']=[0,0,-1];b['layer_corners']=b['layer_corners'][::-1];b['layer_support_observations']=b['layer_support_observations'][::-1]
        b['layer_corners']=[x[::-1] for x in b['layer_corners']]
        self.assertTrue(compare(a,b)['same_explanation'])
    def test_off_axis_center_and_both_layers(self):
        a=self.item(slots=(0,4,10));self.assertTrue(a['absolute_layer_angles_anchored']);self.assertTrue(a['relative_layer_rotation_supported'])
    def test_different_axis_is_separate(self):
        a=self.item();b=copy.deepcopy(a);b['axis']=[1,0,0]
        self.assertFalse(compare(a,b)['same_explanation'])
    def test_near_zero_same_shape_ignores_axis_and_partition(self):
        a=self.item();a['layer_angles_degrees']=[1.,-5.]
        b=copy.deepcopy(a);b['axis']=[1,0,0]
        b['layer_support_observations']=[[0,2],[1]]
        self.assertTrue(compare(a,b)['same_explanation'])
    def test_near_zero_different_shape_remains_separate(self):
        a=self.item();a['layer_angles_degrees']=[0.,0.]
        b=copy.deepcopy(a);b['axis']=[1,0,0]
        b['layer_corners'][0][0][0]+=1.5
        self.assertFalse(compare(a,b)['same_explanation'])
    def test_large_angles_do_not_use_axis_independent_equivalence(self):
        a=self.item();a['layer_angles_degrees']=[20.,0.]
        b=copy.deepcopy(a);b['axis']=[1,0,0]
        self.assertFalse(compare(a,b)['same_explanation'])
    def test_near_zero_group_uses_fixed_best_cost_anchor(self):
        a=self.item();a['layer_angles_degrees']=[0.,0.]
        items=[a]
        for rank,offset in [(2,.27),(3,-.27),(4,.6)]:
            b=copy.deepcopy(a);b['rank']=rank;b['cost']=rank
            b['translation'][0]+=offset
            for layer in b['layer_corners']:
                for point in layer:point[0]+=offset
            for point in b['centers']:point[0]+=offset
            items.append(b)
        groups=group_candidates(items)['groups']
        self.assertEqual(groups[0]['ranks'],[1,2,3])
        self.assertEqual(groups[1]['ranks'],[4])
    def test_near_zero_overrides_layer_count_and_view_angle(self):
        a=self.item();a['layer_angles_degrees']=[0.,0.]
        b=copy.deepcopy(a);b['rank']=2;b['cost']=1.
        b['axis']=[1.,0.,0.];b['corner_count_per_layer']=[1,1]
        self.assertEqual(group_layer_count_view_angle([a,b])['groups'][0]['ranks'],[1,2])
        b['layer_angles_degrees']=[20.,0.]
        self.assertEqual(len(group_layer_count_view_angle([a,b])['groups']),2)
    def test_view_angle_is_acute_and_axis_sign_invariant(self):
        a=self.item();b=copy.deepcopy(a);b['rank']=2;b['axis']=[0.,0.,-1.]
        d=group_layer_count_view_angle([a,b])
        self.assertEqual(len(d['groups']),1)
        self.assertEqual(d['candidates'][0]['axis_view_angle_deg'],0.)
        self.assertEqual(d['candidates'][1]['axis_view_angle_deg'],0.)

if __name__=='__main__':unittest.main()
