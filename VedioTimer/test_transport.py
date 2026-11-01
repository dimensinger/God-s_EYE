"""独立回环HTTP联调，不向正在使用的网页注入测试视频。"""
import sys, unittest, threading, json, uuid
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import urllib.request, urllib.error
import cv2,numpy as np
import server

class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.web=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
        cls.phone=server.ThreadingHTTPServer(('127.0.0.1',0),server.PhoneHandler)
        for service in (cls.web,cls.phone):threading.Thread(target=service.serve_forever,daemon=True).start()
        cls.client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    @classmethod
    def tearDownClass(cls):
        for service in (cls.web,cls.phone):service.shutdown();service.server_close()
    def request(self,service,path,data=None,headers=None):
        req=urllib.request.Request(f'http://127.0.0.1:{service.server_port}{path}',data=data,headers=headers or {})
        try:return self.client.open(req,timeout=5)
        except urllib.error.HTTPError as error:return error
    def test_end_to_end_contract(self):
        response=self.request(self.web,'/api/native/pair',b'',{'X-Practice-Request':'1'})
        token=json.load(response)['token']
        jpeg=cv2.imencode('.jpg',np.zeros((72,128,3),np.uint8))[1].tobytes()
        m=dict(version=1,session_id=str(uuid.uuid4()),sequence=1,timestamp_s=1.,width=128,height=72,K=[[100.,0,64.],[0,101.,36.],[0,0,1]],intrinsics_source='avfoundation_sample_buffer',rotation_degrees=0,mirrored=False,lens_id='test',zoom=1.,geometric_distortion_corrected=True)
        headers={'Content-Type':'image/jpeg','X-Frame-Metadata':json.dumps(m)}
        self.assertEqual(self.request(self.phone,'/ingest',jpeg,headers).status,401)
        headers['Authorization']='Bearer '+token
        self.assertEqual(self.request(self.phone,'/ingest',jpeg,headers).status,200)
        self.assertEqual(self.request(self.phone,'/ingest',jpeg,headers).status,400)
        self.assertEqual(self.request(self.phone,'/').status,404)
        frame=self.request(self.web,'/api/native/frame')
        self.assertEqual(frame.read(),jpeg);self.assertEqual(json.loads(frame.headers['X-Frame-Metadata'])['K'],m['K'])
        with patch.object(server.vision,'process',return_value=dict(samples=[],reason='test')) as run:
            req=json.dumps(dict(session_id=m['session_id'],after_sequence=-1)).encode()
            result=json.load(self.request(self.web,'/api/native/observe',req,{'Content-Type':'application/json'}))
            self.assertEqual(result['capture']['sequence'],1)
            np.testing.assert_array_equal(run.call_args.kwargs['camera_K'],m['K'])
            self.assertIsNone(run.call_args.args[1])
            req=json.dumps(dict(session_id=m['session_id'],after_sequence=1)).encode()
            result=json.load(self.request(self.web,'/api/native/observe',req,{'Content-Type':'application/json'}))
            self.assertTrue(result['duplicate']);self.assertEqual(run.call_count,1)
        self.request(self.web,'/api/native/pair',b'',{'X-Practice-Request':'1'})
        self.assertEqual(self.request(self.phone,'/ingest',jpeg,headers).status,401)
        self.assertFalse(json.load(self.request(self.web,'/api/native/status'))['connected'])

if __name__=='__main__':unittest.main()
