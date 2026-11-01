import {nativeSelected, nativeMetadata, nativeFingerprint} from './native-source.js';
import {Evidence} from './evidence.js';
const $=id=>document.getElementById(id);
const palette=['#f9fafc','#f4cf35','#32a878','#397ad8','#df5356','#ed943b','#ddd','#dce3ed'];
const letters='URFDLB', ids={U:0,R:4,F:2,D:1,L:5,B:3};
const slots={U:[1,0],L:[0,1],F:[1,1],R:[2,1],B:[3,1],D:[1,2]};
const evidence=new Evidence();let target=[], active=false, epoch=0, controller=null, interval=null, signature='', lastVideoTime=-1, lastNativeSequence=-1;
function renderNet(element,colors,mismatch=[]) {
  element.replaceChildren();
  for(let f=0;f<6;f++) {
    const face=document.createElement('div');face.className='net-face';
    face.style.gridColumn=slots[letters[f]][0]+1;face.style.gridRow=slots[letters[f]][1]+1;
    for(let j=0;j<9;j++) {
      const i=f*9+j,cell=document.createElement('span'),c=colors[i]??7;
      cell.className='sticker'+(mismatch.includes(i)?' mismatch':'');cell.style.background=palette[c];
      cell.textContent=j===4?letters[f]:c===7?'·':'';
      cell.title=`${letters[f]}${j+1}：${['白','黄','绿','蓝','红','橙','', '未确认'][c]}`;
      face.append(cell);
    }
    element.append(face);
  }
}
function paint() {
  const state=evidence.snapshot(target,performance.now());
  renderNet($('observed-net'),state.colors,state.mismatch);
  $('check-progress').textContent=`${state.covered} / 54 格已确认`;
  $('check-result').textContent=state.confirmed?'视觉检查通过':state.mismatch.length?`${state.mismatch.length} 格与目标不符`:'尚未确认';
  $('check-result').className=state.confirmed?'pass':state.mismatch.length?'conflict':'';
  return state;
}
function stop() { active=false;epoch++;controller?.abort();controller=null;clearTimeout(interval);$('check-toggle').textContent='开始检查'; }
function reset(message='请仅整体转动魔方，逐面展示并停留；每格需要至少3次一致观测。') { stop();lastNativeSequence=-1;lastVideoTime=-1;evidence.reset();paint();$('check-detail').textContent=message; }
export function setCheckTarget(facelets) {
  target=facelets.length===54?[...facelets].map(c=>ids[c]):[];
  renderNet($('target-net'),target);reset();$('check-toggle').disabled=target.length!==54;
}
export function invalidateCheck(message) { reset(message); }
function cameraSignature(video) {
  if(nativeSelected())return nativeFingerprint();
  const track=video.srcObject?.getVideoTracks()[0],s=track?.getSettings();
  return JSON.stringify([s?.deviceId,s?.width,s?.height,s?.zoom,$('camera-fov').value]);
}
async function sample(token) {
  if(!active || token!==epoch)return;
  const video=$('camera');
  const useNative=nativeSelected();
  if(useNative ? !nativeMetadata() : (!video.videoWidth || !video.srcObject?.active)) { reset('请先连接相机，再开始检查。');return; }
  if(cameraSignature(video)!==signature) { reset('相机或变焦已变化，请重新开始检查。');return; }
  if(document.hidden) { reset('页面已切到后台，请重新开始检查。');return; }
  let endpoint,headers,blob;
  if(useNative){
    endpoint='/api/native/observe';headers={'Content-Type':'application/json'};
    blob=JSON.stringify({session_id:nativeMetadata().session_id,after_sequence:lastNativeSequence});
  }else{
    if(video.currentTime===lastVideoTime){interval=setTimeout(()=>sample(token),400);return;}
    lastVideoTime=video.currentTime;
    const canvas=document.createElement('canvas'),scale=Math.min(1,1280/video.videoWidth);
    canvas.width=Math.round(video.videoWidth*scale);canvas.height=Math.round(video.videoHeight*scale);
    canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);
    blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.92));
    endpoint='/api/observe';headers={'Content-Type':'image/jpeg','X-Camera-Fov':$('camera-fov').value};
  }
  if(token!==epoch || !active)return;
  const requestController=new AbortController();controller=requestController;
  const timeout=setTimeout(()=>requestController.abort(),120000);
  try {
    const response=await fetch(endpoint,{method:'POST',headers,body:blob,signal:requestController.signal});
    const data=await response.json();
    if(token!==epoch || !active)return;
    if(cameraSignature(video)!==signature || (!useNative && !video.srcObject?.active)){reset('相机状态已变化，请重新检查。');return;}
    if(data.reset) evidence.reset();
    if(useNative && data.capture){
      if(nativeFingerprint(data.capture)!==signature){reset('采集配置已变化，请重新检查。');return;}
      if(data.capture.sequence<=lastNativeSequence)data.samples=[];
      lastNativeSequence=data.capture.sequence;
    }
    if(!response.ok)throw new Error(data.detail || data.error || data.reason || '检查服务未就绪');
    evidence.add(data.samples || [],performance.now());
    const state=paint();
    $('check-detail').textContent=data.reason || `本帧采纳 ${data.samples.length} 格 · ${(data.elapsed_ms/1000).toFixed(1)} 秒。继续展示未确认的面。`;
    if(state.confirmed) { stop();$('check-detail').textContent='54格均有至少3次一致观测，并与目标相符。修改打乱或转动单层后请重新检查。';return; }
  } catch(error) {
    if(token!==epoch)return;
    stop();$('check-detail').textContent=`检查暂停：${error.name==='AbortError'?'处理超时，请稍后重试':error.message}`;
  } finally {clearTimeout(timeout);}
  if(active && token===epoch)interval=setTimeout(()=>sample(token),400);
}
$('check-toggle').onclick=()=>{
  if(active){stop();$('check-detail').textContent='检查已暂停，点击继续采集。';return;}
  if(!target.length)return;
  if(document.querySelector('.timer-panel.running')){$('check-detail').textContent='请先停止计时，再检查打乱。';return;}
  active=true;epoch++;signature=cameraSignature($('camera'));$('check-toggle').textContent='暂停检查';
  $('check-detail').textContent='正在运行视觉管线；首次加载模型可能较慢…';sample(epoch);
};
$('check-reset').onclick=()=>reset();
$('camera-fov').onchange=()=>reset('视场角已变化，请重新检查。');
window.addEventListener('pagehide',stop);
// 即使暂停也让过期证据撤销通过状态。
setInterval(paint,1000);
renderNet($('target-net'),[]);paint();

window.addEventListener('capture-source-change',()=>reset('原生采集连接或配置已变化，请重新开始检查。'));
