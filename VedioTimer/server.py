"""本机网页与独立手机接收端；局域网端口只接受已配对原生帧。"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import argparse,json,threading,time,secrets,socket,io,base64
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse,quote
import cv2
import numpy as np
import segno
from backend.vision import Vision
from backend.native_frames import NativeFrames,decode_frame
from backend.phone_control import ControlChannel,save_upload
vision=Vision();lock=threading.Lock();native=NativeFrames()
pair_lock=threading.Lock();pair_token=secrets.token_urlsafe(24);phone_port=5175;phone_host='127.0.0.1'
control=ControlChannel(lambda: pair_token)

def lan_ipv4():
    """探测本机局域网 IPv4（不产生真实流量）。"""
    probe=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    try:
        probe.connect(('192.0.2.1',80));return probe.getsockname()[0]
    except OSError:return '127.0.0.1'
    finally:probe.close()

class Responses:
    def reply(self,status,data):
        body=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.bytes_reply(status,body,'application/json; charset=utf-8')
    def bytes_reply(self,status,body,content_type,headers=None):
        self.send_response(status);self.send_header('Content-Type',content_type)
        self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)))
        self.send_header('X-Content-Type-Options','nosniff')
        for key,value in (headers or {}).items():self.send_header(key,value)
        self.end_headers()
        try:self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass
    def body(self,limit=4_000_000):
        size=int(self.headers.get('Content-Length','0'))
        if size<=0 or size>limit:raise ValueError('请求体大小不符合限制')
        self.connection.settimeout(15)
        data=self.rfile.read(size)
        if len(data)!=size:raise ValueError('请求体不完整')
        return data

class PhoneHandler(Responses,BaseHTTPRequestHandler):
    """不提供页面/源码/预览；局域网仅允许带令牌的手机上传。"""
    def do_GET(self):self.reply(404,dict(error='接口不存在'))
    def do_POST(self):
        if self.path.startswith('/upload'):return self.handle_upload()
        if self.path!='/ingest':return self.reply(404,dict(error='接口不存在'))
        with pair_lock:
            authorized=secrets.compare_digest(self.headers.get('Authorization',''),f'Bearer {pair_token}')
            generation=pair_token
        if not authorized:return self.reply(401,dict(error='配对码无效，请重新配对'))
        if self.headers.get('Content-Type')!='image/jpeg':return self.reply(400,dict(error='需要JPEG'))
        try:
            raw=self.headers.get('X-Frame-Metadata','')
            if len(raw)>4096:raise ValueError('元数据过大')
            frame=decode_frame(self.body(),json.loads(raw))
            with pair_lock:
                if generation!=pair_token:raise ValueError('配对已更新')
                native.push(frame)
            self.reply(200,dict(ok=True,sequence=frame.metadata['sequence']))
        except (ValueError,TypeError,cv2.error,TimeoutError) as error:self.reply(400,dict(error=str(error)))
    def handle_upload(self):
        """录像归档上传：流式写入 test_sessions/<record_id>/，校验后落盘。"""
        with pair_lock:
            authorized=secrets.compare_digest(self.headers.get('Authorization',''),f'Bearer {pair_token}')
        if not authorized:return self.reply(401,dict(error='配对码无效，请重新配对'))
        params=dict(p.split('=',1) for p in urlparse(self.path).query.split('&') if '=' in p)
        try:
            length=int(self.headers.get('Content-Length','0'))
        except ValueError:length=0
        if length<=0 or length>2_000_000_000:return self.reply(400,dict(error='需要有效 Content-Length'))
        self.connection.settimeout(180)
        try:
            result=save_upload(params.get('record_id',''),params.get('kind',''),self.rfile,length)
        except ValueError as error:return self.reply(400,dict(error=str(error)))
        self.reply(200,result)

class Handler(Responses,SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(HERE),**kwargs)
    def do_GET(self):
        if self.path=='/api/health':return self.reply(200,dict(ok=True,pipeline='Top16 A→B→C→D',segmentation='seg_best_edition3.pt'))
        if self.path=='/api/record/status':return self.reply(200,control.status())
        if self.path=='/api/native/status':return self.reply(200,native.status())
        if self.path=='/api/native/frame':
            frame=native.get()
            if frame is None:return self.reply(409,dict(error='等待iPhone原生帧'))
            return self.bytes_reply(200,frame.jpeg,'image/jpeg',{'X-Frame-Metadata':json.dumps(frame.metadata,separators=(',',':'))})
        return super().do_GET()
    def do_POST(self):
        global pair_token
        origin=self.headers.get('Origin')
        if origin and urlparse(origin).netloc!=self.headers.get('Host'):return self.reply(403,dict(error='拒绝跨域请求'))
        if self.path=='/api/native/pair':
            if self.headers.get('X-Practice-Request')!='1':return self.reply(403,dict(error='需要本机页面配对'))
            with pair_lock:
                pair_token=secrets.token_urlsafe(24);native.reset()
                address=f'http://{lan_ipv4()}:{phone_port}'
                payload=f'godseye://pair?address={quote(address,safe="")}&token={quote(pair_token,safe="")}'
                buffer=io.BytesIO()
                segno.make(payload,error='m').save(buffer,kind='png',scale=8,border=2)
                qr='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()
                response=dict(token=pair_token,port=phone_port,host=socket.gethostname(),lan_enabled=phone_host!='127.0.0.1',address=address,qr=qr)
            return self.reply(200,response)
        record_commands={'/api/record/prepare':'prepare','/api/record/start':'start_record','/api/record/mark':'mark','/api/record/stop':'stop_record'}
        if self.path in record_commands:
            payload={}
            if int(self.headers.get('Content-Length','0'))>0:
                try:payload=json.loads(self.body(4096))
                except ValueError:return self.reply(400,dict(error='无效JSON'))
            if self.path=='/api/record/prepare':
                payload.setdefault('record_id',time.strftime('%Y%m%d_%H%M%S'))
                control.current_record=payload['record_id']
            else:
                if not control.current_record:return self.reply(409,dict(error='请先准备新记录'))
                payload.setdefault('record_id',control.current_record)
            try:
                ack=control.send_command(dict(cmd=record_commands[self.path],**payload))
            except (ConnectionError,TimeoutError,ValueError) as error:return self.reply(409,dict(error=str(error)))
            return self.reply(200,dict(ack=ack))
        native_frame=None
        try:
            if self.path=='/api/observe':
                if self.headers.get('Content-Type')!='image/jpeg':raise ValueError('需要JPEG帧')
                fov=float(self.headers.get('X-Camera-Fov','70'))
                if not np.isfinite(fov) or not 20<=fov<=120:raise ValueError('视场角需在20–120度')
                image=cv2.imdecode(np.frombuffer(self.body(),np.uint8),cv2.IMREAD_COLOR)
                if image is None or max(image.shape[:2])>1920:raise ValueError('无效帧或分辨率过大')
            elif self.path=='/api/native/observe':
                request=json.loads(self.body(2048))
                native_frame=native.get()
                if native_frame is None:return self.reply(409,dict(samples=[],reason='手机画面已中断，请重新连接',reset=True))
                m=native_frame.metadata
                if request.get('session_id')!=m['session_id']:return self.reply(409,dict(samples=[],reason='采集会话已变化，请重新检查',reset=True))
                after=request.get('after_sequence',-1)
                if type(after) is not int:raise ValueError('无效帧序号')
                if m['sequence']<=after:return self.reply(200,dict(samples=[],reason='等待新视频帧',duplicate=True))
                image=native_frame.image;fov=None
            else:return self.reply(404,dict(error='接口不存在'))
        except (ValueError,TypeError,cv2.error,TimeoutError) as error:return self.reply(400,dict(error=str(error)))
        if not lock.acquire(blocking=False):return self.reply(409,dict(error='管线忙，请稍后重试'))
        started=time.perf_counter()
        try:
            result=vision.process(image,fov,camera_K=native_frame.K if native_frame else None)
            result['elapsed_ms']=round((time.perf_counter()-started)*1000)
            if native_frame:
                result['capture']=native_frame.metadata
                result['intrinsics_source']='avfoundation_sample_buffer'
            else:result['intrinsics_source']='estimated_fov'
            self.reply(200,result)
        except Exception as error:
            import traceback;traceback.print_exc()
            self.reply(503,dict(error='视觉管线暂不可用',detail=str(error)[-1200:]))
        finally:lock.release()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=5174)
    parser.add_argument('--host',default='127.0.0.1',help='网页监听地址，默认仅本机')
    parser.add_argument('--phone-port',type=int,default=5175)
    parser.add_argument('--phone-host',default='127.0.0.1',help='手机联网使用0.0.0.0；网页仍仅监听本机')
    args=parser.parse_args();phone_port=args.phone_port;phone_host=args.phone_host
    receiver=ThreadingHTTPServer((phone_host,phone_port),PhoneHandler)
    threading.Thread(target=receiver.serve_forever,daemon=True).start()
    threading.Thread(target=control.listen,args=(phone_host,phone_port+1),daemon=True).start()
    server=ThreadingHTTPServer((args.host,args.port),Handler)
    print(f'练习台：http://{args.host}:{args.port}；手机接收端：{phone_host}:{phone_port}；控制通道：{phone_host}:{phone_port+1}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();receiver.shutdown();receiver.server_close();vision.close()
