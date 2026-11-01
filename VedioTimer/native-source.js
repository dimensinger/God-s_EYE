const $=id=>document.getElementById(id);
let metadata=null, active=false, timer=null, generation=0, imageURL=null;
export function nativeSelected(){return $('video-source').value==='native';}
export function nativeMetadata(){return metadata;}
export function nativeFingerprint(m=metadata){
  return m ? JSON.stringify(['native',m.session_id,m.lens_id,m.zoom,m.width,m.height,m.geometric_distortion_corrected]) : 'native-disconnected';
}
function clearPreview(){
  metadata=null;$('native-camera').hidden=true;$('native-camera').removeAttribute('src');
  if(imageURL){URL.revokeObjectURL(imageURL);imageURL=null;}
  $('camera-empty').hidden=false;
}
async function poll(token){
  if(!active || token!==generation)return;
  try {
    const response=await fetch('/api/native/frame',{cache:'no-store',signal:AbortSignal.timeout(4000)});
    if(token!==generation)return;
    if(!response.ok){
      const wasConnected=metadata!==null;clearPreview();
      $('camera-status').textContent='等待手机';$('camera-status').className='status';
      $('camera-help').textContent='在iPhone采集App中填写Mac地址与配对码，然后连接。';
      if(wasConnected)window.dispatchEvent(new Event('capture-source-change'));
    }else{
      const m=JSON.parse(response.headers.get('X-Frame-Metadata'));
      const blob=await response.blob();if(token!==generation)return;
      const changed=metadata && nativeFingerprint(m)!==nativeFingerprint(metadata);
      const url=URL.createObjectURL(blob),old=imageURL;
      imageURL=url;$('native-camera').src=url;$('native-camera').hidden=false;$('camera-empty').hidden=true;metadata=m;
      if(old)URL.revokeObjectURL(old);
      $('camera-status').textContent='● 原生相机已连接';$('camera-status').className='status live';
      $('camera-help').textContent=`${m.width} × ${m.height} · 帧 ${m.sequence} · 内参来自同帧附件`;
      $('native-intrinsics').textContent=`fx ${m.K[0][0].toFixed(1)} · fy ${m.K[1][1].toFixed(1)} · cx ${m.K[0][2].toFixed(1)} · cy ${m.K[1][2].toFixed(1)}${m.geometric_distortion_corrected?' · 系统几何校正已启用':' · 未提供畸变校正'}`;
      if(changed)window.dispatchEvent(new Event('capture-source-change'));
    }
  }catch(error){
    if(token!==generation)return;
    const wasConnected=metadata!==null;clearPreview();$('camera-help').textContent='无法连接原生帧接收服务。';
    if(wasConnected)window.dispatchEvent(new Event('capture-source-change'));
  }
  if(active && token===generation)timer=setTimeout(()=>poll(token),125);
}
export function activateNative(){
  active=true;generation++;$('camera').hidden=true;
  $('camera-empty').querySelector('span').textContent='请在 iPhone 采集 App 中连接 Mac';
  $('native-controls').hidden=false;$('browser-controls').hidden=true;$('camera-calibration').hidden=true;
  poll(generation);
}
export function deactivateNative(){
  active=false;generation++;clearTimeout(timer);clearPreview();$('camera').hidden=false;
  $('camera-empty').querySelector('span').textContent='连接 iPhone 后，开启相机预览';
  $('native-controls').hidden=true;$('browser-controls').hidden=false;$('camera-calibration').hidden=false;
}
$('native-pair').onclick=async()=>{
  $('native-pair').disabled=true;
  try{
    const response=await fetch('/api/native/pair',{method:'POST',headers:{'X-Practice-Request':'1'}});
    const data=await response.json();if(!response.ok)throw new Error(data.error);
    clearPreview();window.dispatchEvent(new Event('capture-source-change'));
    $('pair-code').value=data.token;$('pair-fields').hidden=false;
    $('pair-address').textContent=data.address||`http://${data.host}:${data.port}`;
    if(data.qr)$('pair-qr').src=data.qr;
    $('native-pair-help').textContent=data.lan_enabled?'手机与Mac连接同一局域网。地址无法解析时，使用Mac的局域网IP。':'接收端尚未开放局域网；启动后端时加 --phone-host 0.0.0.0。';
  }catch(error){$('native-pair-help').textContent=`配对失败：${error.message}`;}
  finally{$('native-pair').disabled=false;}
};
window.addEventListener('pagehide',deactivateNative);
