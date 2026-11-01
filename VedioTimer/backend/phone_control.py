"""iPhone 控制通道：stdlib WebSocket 服务＋录像指令转发＋录像文件接收。

不引入第三方依赖（websockets/aiohttp 不在项目环境内）。控制协议：
- 手机主动连接 ws://<mac>:<phone_port+1>/ws?token=<配对码>
- Mac→手机：{"seq":N,"cmd":"prepare|start_record|mark|stop_record|query",...}
- 手机→Mac：{"ack":N,"ok":true,...} 或事件 {"event":"record_started|archived",...}
录像文件经 HTTP POST /upload?kind=video|frames|events&record_id=... 流入 test_sessions/。
"""
import hashlib
import json
import secrets
import socket
import threading
import time
from pathlib import Path

WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
UPLOAD_ROOT = Path(__file__).resolve().parents[1] / 'test_sessions'
COMMANDS = {'prepare', 'start_record', 'mark', 'stop_record', 'query'}


class ControlChannel:
    """单连接控制通道：同一时刻只接受一部手机。"""

    def __init__(self, token_getter):
        self.token_getter = token_getter
        self.lock = threading.Lock()
        self.conn = None          # 当前手机连接 socket
        self.send_lock = threading.Lock()
        self.seq = 0
        self.pending = {}         # seq -> threading.Event / ack 结果
        self.events = []          # 手机主动上报的事件
        self.current_record = None
        self.connected_since = None

    # ---------- WebSocket 帧层 ----------
    @staticmethod
    def _recv_exact(conn, size):
        data = b''
        while len(data) < size:
            chunk = conn.recv(size - len(data))
            if not chunk:
                raise ConnectionError('连接已断开')
            data += chunk
        return data

    def _read_frame(self, conn):
        """返回 (opcode, payload)；只支持不拆分的小帧，足够承载 JSON 指令。"""
        head = self._recv_exact(conn, 2)
        opcode = head[0] & 0x0F
        masked = head[1] & 0x80
        length = head[1] & 0x7F
        if length == 126:
            length = int.from_bytes(self._recv_exact(conn, 2), 'big')
        elif length == 127:
            length = int.from_bytes(self._recv_exact(conn, 8), 'big')
        if length > 1_000_000:
            raise ValueError('帧过大')
        mask = self._recv_exact(conn, 4) if masked else b'\x00' * 4
        payload = bytearray(self._recv_exact(conn, length))
        for i in range(length):
            payload[i] ^= mask[i % 4]
        return opcode, bytes(payload)

    def _send_frame(self, conn, payload, opcode=1):
        head = bytes([0x80 | opcode])
        size = len(payload)
        if size < 126:
            head += bytes([size])
        elif size < 65536:
            head += bytes([126]) + size.to_bytes(2, 'big')
        else:
            head += bytes([127]) + size.to_bytes(8, 'big')
        with self.send_lock:
            conn.sendall(head + payload)

    # ---------- 连接生命周期 ----------
    def _handshake(self, conn):
        conn.settimeout(10)
        request = b''
        while b'\r\n\r\n' not in request:
            chunk = conn.recv(4096)
            if not chunk:
                raise ConnectionError('握手失败')
            request += chunk
            if len(request) > 16384:
                raise ValueError('握手请求过大')
        header_text = request.decode('latin1')
        lines = header_text.split('\r\n')
        path = lines[0].split(' ')[1] if lines else ''
        headers = {}
        for line in lines[1:]:
            if ': ' in line:
                key, value = line.split(': ', 1)
                headers[key.lower()] = value
        if not path.startswith('/ws'):
            raise ValueError('未知路径')
        query = path.partition('?')[2]
        token = ''
        for pair in query.split('&'):
            if pair.startswith('token='):
                token = pair[6:]
        if not token or not secrets.compare_digest(token, self.token_getter()):
            conn.sendall(b'HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n')
            raise PermissionError('配对码无效')
        key = headers.get('sec-websocket-key', '')
        if not key or 'upgrade' not in headers.get('connection', '').lower():
            raise ValueError('不是 WebSocket 握手')
        accept = hashlib.sha1((key + WS_GUID).encode()).digest()
        import base64
        response = (b'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n'
                    b'Connection: Upgrade\r\nSec-WebSocket-Accept: ' +
                    base64.b64encode(accept) + b'\r\n\r\n')
        conn.sendall(response)
        conn.settimeout(None)

    def _serve(self, conn):
        try:
            self._handshake(conn)
        except Exception as error:
            import traceback
            print(f'控制通道握手失败：{error!r}', flush=True)
            traceback.print_exc()
            conn.close()
            return
        with self.lock:
            if self.conn is not None:
                try:
                    self._send_frame(self.conn, b'', opcode=8)
                    self.conn.close()
                except OSError:
                    pass
            self.conn = conn
            self.connected_since = time.time()
        try:
            while True:
                opcode, payload = self._read_frame(conn)
                if opcode == 8:
                    break
                if opcode == 9:
                    self._send_frame(conn, payload, opcode=10)
                    continue
                if opcode != 1:
                    continue
                try:
                    message = json.loads(payload)
                except ValueError:
                    continue
                if 'ack' in message:
                    seq = message['ack']
                    event = self.pending.get(seq)
                    if event is not None:
                        event['result'] = message
                        event['event'].set()
                elif message.get('event'):
                    with self.lock:
                        self.events.append({'time': time.time(), **message})
        except (ConnectionError, ValueError, OSError):
            pass
        finally:
            with self.lock:
                if self.conn is conn:
                    self.conn = None
                    self.connected_since = None
            conn.close()

    def listen(self, host, port):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(4)
        while True:
            conn, _ = server.accept()
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    # ---------- 指令发送 ----------
    def send_command(self, command, timeout=12):
        if command.get('cmd') not in COMMANDS:
            raise ValueError('未知指令')
        with self.lock:
            conn = self.conn
        if conn is None:
            raise ConnectionError('手机未连接控制通道')
        with self.lock:
            self.seq += 1
            seq = self.seq
            entry = {'event': threading.Event(), 'result': None}
            self.pending[seq] = entry
        try:
            self._send_frame(conn, json.dumps({'seq': seq, **command}).encode())
        except OSError as error:
            with self.lock:
                self.pending.pop(seq, None)
            raise ConnectionError('发送失败：连接已断开') from error
        if not entry['event'].wait(timeout):
            with self.lock:
                self.pending.pop(seq, None)
            raise TimeoutError(f'手机未在 {timeout} 秒内回执')
        return entry['result']

    def status(self):
        with self.lock:
            return {
                'connected': self.conn is not None,
                'connected_since': self.connected_since,
                'current_record': self.current_record,
                'events': list(self.events[-20:]),
            }


def save_upload(record_id, kind, reader, length):
    """流式保存手机上传的录像文件；返回校验信息。"""
    if kind not in ('video', 'frames', 'events'):
        raise ValueError('未知文件类型')
    if not record_id or not all(c.isalnum() or c in '_-' for c in record_id):
        raise ValueError('非法记录编号')
    names = {'video': 'video.mov', 'frames': 'frames.jsonl', 'events': 'events.json'}
    target_dir = UPLOAD_ROOT / record_id
    target_dir.mkdir(parents=True, exist_ok=True)
    temp = target_dir / (names[kind] + '.part')
    digest = hashlib.sha256()
    remaining = length
    written = 0
    with open(temp, 'wb') as out:
        while remaining > 0:
            chunk = reader.read(min(1 << 20, remaining))
            if not chunk:
                raise ValueError('上传内容不完整')
            out.write(chunk)
            digest.update(chunk)
            written += len(chunk)
            remaining -= len(chunk)
    if written == 0:
        temp.unlink(missing_ok=True)
        raise ValueError('空文件')
    if kind == 'video':
        with open(temp, 'rb') as check:
            head = check.read(16)
        if b'ftyp' not in head:
            temp.unlink(missing_ok=True)
            raise ValueError('不是有效的 MOV 文件')
    target = target_dir / names[kind]
    temp.replace(target)
    return {'ok': True, 'record_id': record_id, 'kind': kind,
            'bytes': written, 'sha256': digest.hexdigest(),
            'path': str(target)}
