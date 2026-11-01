import {activateNative, deactivateNative} from './native-source.js';
import {setCheckTarget, invalidateCheck} from './checker.js';
import {getZoomRange, setCameraZoom} from './camera-zoom.js';
function generateScramble() {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./scramble-worker.js', import.meta.url), {type:'module'});
    const timeout = setTimeout(() => { worker.terminate(); reject(new Error('生成打乱超时')); }, 30000);
    const finish = () => { clearTimeout(timeout); worker.terminate(); };
    worker.onmessage = ({data}) => { finish(); data.error ? reject(new Error(data.error)) : resolve(data); };
    worker.onerror = (error) => { finish(); reject(error); };
    worker.postMessage({});
  });
}
const $ = (id) => document.getElementById(id);
const panel = document.querySelector('.timer-panel');
let phase = 'idle', started = 0, frame = 0, hold = 0, spaceDown = false, scrambleReady = false;
function setPhase(next, hint) {
  phase = next; panel.className = `timer-panel ${next}`; $('timer-hint').textContent = hint;
  $('new-scramble').disabled = !scrambleReady || ['holding','ready','running'].includes(next);
}
function display(ms) {
  const centis = Math.floor(ms / 10), seconds = Math.floor(centis / 100);
  $('time').textContent = `${seconds >= 60 ? Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2,'0') : seconds}.${String(centis % 100).padStart(2,'0')}`;
}
function tick() { display(performance.now() - started); frame = requestAnimationFrame(tick); }
function reset() { clearTimeout(hold); cancelAnimationFrame(frame); spaceDown = false; display(0); setPhase('idle', '按住空格准备'); }
async function newScramble() {
  if (['holding','ready','running'].includes(phase)) return;
  scrambleReady = false; $('new-scramble').disabled = true; setCheckTarget('');
  $('scramble').textContent = '正在生成打乱公式…';
  try { const result = await generateScramble(); $('scramble').textContent = result.scramble; $('scramble').dataset.targetFacelets = result.targetFacelets; setCheckTarget(result.targetFacelets); scrambleReady = true; reset(); }
  catch (error) { $('scramble').textContent = '生成失败，请点击“换一组”重试'; console.error(error); }
  finally { $('new-scramble').disabled = false; }
}
$('new-scramble').onclick = newScramble;
$('reset').onclick = reset;
function editable(target) { return target instanceof Element && !!target.closest('button,select,input,textarea,a,[contenteditable]'); }
window.addEventListener('keydown', (event) => {
  if (event.code !== 'Space' || editable(event.target)) return;
  event.preventDefault();
  if (event.repeat || spaceDown || !scrambleReady) return;
  spaceDown = true;
  if (phase === 'running') { cancelAnimationFrame(frame); display(performance.now()-started); setPhase('stopped','已停止 · 按住空格再次准备'); return; }
  setPhase('holding', '保持按住…');
  hold = setTimeout(() => setPhase('ready','准备好了，松开开始'), 350);
});
window.addEventListener('keyup', (event) => {
  if (event.code !== 'Space' || !spaceDown) return;
  event.preventDefault(); spaceDown = false; clearTimeout(hold);
  if (phase === 'ready') { invalidateCheck('计时已开始；完成练习后请重新检查。'); started = performance.now(); setPhase('running','计时中 · 按空格停止'); tick(); }
  else if (phase === 'holding') setPhase('idle','按住空格准备');
});
// 失去焦点时取消准备，正在计时则保留真实经过时间。
window.addEventListener('blur', () => { spaceDown = false; clearTimeout(hold); if (['holding','ready'].includes(phase)) setPhase('idle','按住空格准备'); });
document.addEventListener('visibilitychange', () => { if (document.hidden) window.dispatchEvent(new Event('blur')); });
// 鼠标操作后让空格继续交给计时器；键盘导航仍保留原生焦点行为。
document.addEventListener('click', (e) => { if (e.detail > 0 && e.target instanceof HTMLElement) e.target.closest('button')?.blur(); });
let stream = null, connecting = false;
async function devices() {
  const list = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
  const selected = stream?.getVideoTracks()[0]?.getSettings().deviceId || $('camera-select').value;
  $('camera-select').replaceChildren(new Option('自动选择摄像头',''), ...list.map((d,i) => new Option(d.label || `摄像头 ${i+1}`,d.deviceId)));
  $('camera-select').value = selected;
}
function stopCamera() {
  invalidateCheck('相机已关闭或切换，请重新开始检查。');
  stream?.getTracks().forEach(t => t.stop()); stream = null;
  $('camera-zoom').disabled = true; $('zoom-value').textContent = '—';
  $('zoom-help').textContent = '连接相机后检测可用变焦范围。';
  $('camera').srcObject = null; $('camera').classList.remove('active'); $('camera-empty').hidden = false;
  $('camera-status').textContent = '未连接'; $('camera-status').className = 'status'; $('connect').textContent = '开启相机';
}
async function connectCamera() {
  if (connecting) return;
  connecting = true; $('connect').disabled = true; $('camera-select').disabled = true;
  const deviceId = $('camera-select').value;
  stopCamera();
  $('connect').textContent = '连接中…';
  $('camera-status').textContent = '等待相机';
  $('camera-help').textContent = '请允许浏览器访问相机；若未出现提示，请检查浏览器的相机权限。';
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('请通过 localhost 或 HTTPS 打开页面。');
    stream = await navigator.mediaDevices.getUserMedia({audio:false,video:{...(deviceId ? {deviceId:{exact:deviceId}} : {}),width:{ideal:1920},height:{ideal:1080},frameRate:{ideal:30}}});
    $('camera').srcObject = stream; await $('camera').play();
    $('camera').classList.add('active'); $('camera-empty').hidden = true;
    const track = stream.getVideoTracks()[0], settings = track.getSettings();
    $('camera-status').textContent = '● 已连接'; $('camera-status').className = 'status live';
    $('connect').textContent = '关闭相机';
    $('camera-help').textContent = `${track.label} · ${settings.width} × ${settings.height} · 仅预览，未录像`;
    track.addEventListener('ended', () => { stopCamera(); $('camera-help').textContent = '相机已断开，请检查连接后重新开启。'; });
    refreshZoom(track);
    await devices();
  } catch (error) {
    stopCamera();
    const messages = {NotAllowedError:'相机访问被拒绝，请在浏览器和 macOS 设置中允许相机权限后重试。',NotFoundError:'未找到摄像头。请连接 iPhone，并开启连续互通相机。',NotReadableError:'无法读取相机，请关闭其他占用相机的应用后重试。',OverconstrainedError:'所选相机不可用，请重新选择。'};
    $('camera-help').textContent = messages[error.name] || error.message;
  } finally { connecting = false; $('connect').disabled = false; $('camera-select').disabled = false; }
}
$('connect').onclick = () => { if (stream) { stopCamera(); $('camera-help').textContent='相机已关闭。'; } else connectCamera(); };
$('camera-select').onchange = () => { $('camera-select').blur(); if (stream) connectCamera(); };
navigator.mediaDevices?.addEventListener('devicechange', () => devices().catch(() => {}));
window.addEventListener('pagehide', stopCamera);
newScramble();

function refreshZoom(track) {
  const range = getZoomRange(track), slider = $('camera-zoom');
  slider.disabled = !range;
  if (!range) {
    $('zoom-value').textContent = '—';
    $('zoom-help').textContent = '当前浏览器或相机未开放变焦。iPhone 可尝试在 Mac 菜单栏的视频控制中调整缩放。';
    return;
  }
  slider.min = range.min; slider.max = range.max; slider.step = range.step;
  const actual = track.getSettings().zoom;
  slider.value = Number.isFinite(actual) ? actual : range.min;
  $('zoom-value').textContent = Number.isFinite(actual) ? actual.toFixed(2) + '×' : '—';
  $('zoom-help').textContent = `可调范围 ${range.min}–${range.max}；松开滑杆应用。倍率按设备报告。`;
}
$('camera-zoom').addEventListener('input', () => { $('zoom-value').textContent = Number($('camera-zoom').value).toFixed(2) + '×'; });
$('camera-zoom').addEventListener('change', async () => {
  const track = stream?.getVideoTracks()[0];
  if (!track) return;
  invalidateCheck('变焦已调整，请更新视场角后重新检查。');
  const requested = Number($('camera-zoom').value);
  $('camera-zoom').disabled = true;
  try {
    await setCameraZoom(track, requested);
    if (stream?.getVideoTracks()[0] === track) { refreshZoom(track); $('zoom-help').textContent = '已应用相机变焦。'; }
  } catch (error) {
    if (stream?.getVideoTracks()[0] === track) { refreshZoom(track); $('zoom-help').textContent = `变焦未确认：${error.message}`; }
  }
});

$('video-source').onchange=()=>{
  stopCamera();
  if($('video-source').value==='native')activateNative();else deactivateNative();
  $('video-source').blur();
};

// 联动录像：Mac 网页 → WebSocket 控制通道 → iPhone 本机录像并自动回传。
async function recordCommand(path, body) {
  const response = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json','X-Practice-Request':'1'}, body: body ? JSON.stringify(body) : undefined});
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `请求失败（${response.status}）`);
  return data;
}
async function runRecordCommand(path, label) {
  $('record-detail').textContent = `${label}…`;
  try {
    const result = await recordCommand(path);
    const ack = result.ack || {};
    if (ack.ok === false) throw new Error(ack.error || '手机拒绝了指令');
    $('record-detail').textContent = `${label}成功${result.record_id ? '：' + result.record_id : ''}${ack.record_id ? '：' + ack.record_id : ''}`;
  } catch (error) { $('record-detail').textContent = `${label}失败：${error.message}`; }
}
$('record-prepare').onclick = () => runRecordCommand('/api/record/prepare', '准备记录');
$('record-start').onclick = () => runRecordCommand('/api/record/start', '开始录像');
$('record-stop').onclick = () => runRecordCommand('/api/record/stop', '停止录像');
async function refreshRecordStatus() {
  try {
    const status = await (await fetch('/api/record/status')).json();
    $('record-status').textContent = status.connected ? '● 手机已连接' : '未连接手机';
    $('record-status').className = 'status' + (status.connected ? ' live' : '');
    const last = (status.events || []).filter(e => e.event === 'archived' || e.event === 'record_started').pop();
    if (last?.event === 'archived') $('record-detail').textContent = `已回传归档：${last.record_id}`;
    else if (last?.event === 'record_started') $('record-detail').textContent = `录像中：${last.record_id}`;
  } catch {}
}
setInterval(refreshRecordStatus, 2500);
refreshRecordStatus();
