"""有界调度的背压、顺序、异常与取消测试，不加载模型。"""
import queue, threading, time, unittest
from extensions.latest.tools.pipeline_scheduler import BoundedPipeline

class SchedulerTests(unittest.TestCase):
    def scheduler(self):
        s=BoundedPipeline.__new__(BoundedPipeline);s.stop=threading.Event();s.error=None
        s.decoded=queue.Queue(1);s.ready=queue.Queue(1)
        s.metrics=dict(decoded_peak=0,ready_peak=0,decode_queue_block_seconds=0.,pose_queue_block_seconds=0.)
        return s
    def test_backpressure_order_and_eof(self):
        s=self.scheduler()
        def producer():
            for item in [dict(frame=0,accepted=False),dict(frame=1,accepted=True),None]:s.put(s.ready,item,'pose_queue_block_seconds')
        t=threading.Thread(target=producer);t.start();time.sleep(.03)
        self.assertTrue(t.is_alive());self.assertEqual(s.get(s.ready)['frame'],0)
        self.assertEqual(s.get(s.ready)['frame'],1);self.assertIsNone(s.get(s.ready));t.join(1)
        self.assertFalse(t.is_alive());self.assertEqual(s.metrics['ready_peak'],1)
    def test_failure_not_successful_eof(self):
        s=self.scheduler();s.error=ValueError('worker died')
        with self.assertRaises(RuntimeError):s.get(s.ready)
    def test_cancel_unblocks(self):
        s=self.scheduler();s.ready.put(0)
        t=threading.Thread(target=lambda:s.put(s.ready,1,'pose_queue_block_seconds'));t.start();s.stop.set();t.join(1)
        self.assertFalse(t.is_alive())
    def test_rejected_frame_is_not_discarded(self):
        s=self.scheduler();s.put(s.ready,dict(accepted=False),'pose_queue_block_seconds')
        self.assertFalse(s.get(s.ready)['accepted'])
