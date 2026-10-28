"""可靠帧门控与生产C兼容入口的边界验证。"""
import unittest
from core.module_c_pose.reliability import assess_pose
from core.module_c_pose.geometry_solver import PnPGeometrySolver
from core.module_c_pose.top16_solver import Top16GeometrySolver

class ReliabilityTests(unittest.TestCase):
    def assess(self, first, second=None):
        groups=[{'best_cost':first}]
        if second is not None:groups.append({'best_cost':second})
        return assess_pose({'candidates':[{'observation_cost':first}]},{'groups':groups})
    def test_default_is_new_solver(self):
        self.assertIs(PnPGeometrySolver,Top16GeometrySolver)
    def test_cost_boundary(self):
        self.assertTrue(self.assess(30)['reliable'])
        self.assertEqual(self.assess(30.01)['reason'],'pose_cost_too_large')
    def test_low_cost_competitors_rejected(self):
        q=self.assess(1,1.1)
        self.assertGreater(q['confusion'],.8)
        self.assertEqual(q['reason'],'pose_explanations_ambiguous')
    def test_high_cost_competitor_does_not_trigger_confusion_gate(self):
        self.assertTrue(self.assess(6,6.1)['reliable'])
    def test_one_explanation_has_zero_confusion(self):
        self.assertEqual(self.assess(1)['confusion'],0)
    def test_empty_and_nonfinite_are_rejected(self):
        self.assertFalse(assess_pose({'candidates':[]},{'groups':[]})['reliable'])
        self.assertFalse(self.assess(float('inf'))['reliable'])
        self.assertFalse(self.assess(float('inf'),1)['reliable'])

if __name__=='__main__':unittest.main()
