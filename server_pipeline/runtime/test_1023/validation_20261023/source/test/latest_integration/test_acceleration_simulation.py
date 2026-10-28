"""用解析排程验证有限缓冲区模拟，防止虚报并行收益。"""
import unittest
from scripts.simulate_pipeline_acceleration import pipeline


class SimulationTests(unittest.TestCase):
    def test_single_frame(self):
        self.assertEqual(pipeline([[2, 3, 4]]), 9)

    def test_balanced(self):
        self.assertEqual(pipeline([[2, 2, 2]]*10), 24)

    def test_slow_consumer(self):
        self.assertEqual(pipeline([[1, 10]]*3, 1), 31)

    def test_buffer_backpressure(self):
        rows = [[1, 10, 1], [1, 1, 1], [1, 1, 1], [10, 1, 1]]
        self.assertEqual(pipeline(rows, 1), 23)
        self.assertEqual(pipeline(rows, 3), 15)

    def test_zero_and_empty(self):
        self.assertEqual(pipeline([[0, 0, 0]]*3), 0)
        self.assertEqual(pipeline([]), 0)

    def test_capacity(self):
        with self.assertRaises(ValueError):
            pipeline([[1]], 0)
