// 仅用于回归对照。八帧队列旧实现，不参与任何发行构建。
import {BufferTarget,Output,Mp4OutputFormat,WebMOutputFormat,
  VideoSample,VideoSampleSource,canEncodeVideo} from 'mediabunny'

// 在连接阶段探测，进入观察时就能接收第一帧。不要依赖设备报告的 H.264 profile。
export async function recordingFormat(video,hz){
  const width=video.videoWidth,height=video.videoHeight
  const bitrate=Math.round(Math.min(24e6,Math.max(4e6,width*height*hz*.13)))
  if(globalThis.VideoEncoder&&globalThis.VideoFrame){
    for(const codec of ['avc','vp8']){
      try{
        if(await canEncodeVideo(codec,{width,height,bitrate,latencyMode:'quality'}))return {codec,bitrate}
      }catch{}
    }
  }
  return {codec:null,bitrate}
}

// 只在没有可用的逐帧编码器时使用浏览器录像。优先选择不同于旧 MP4 录制路径的 WebM。
function compatibilityRecorder(stream,bitrate,fail){
  if(!globalThis.MediaRecorder)throw Error('浏览器不支持录像')
  const mimeType=['video/webm;codecs=vp8','video/webm','video/mp4'].find(t=>MediaRecorder.isTypeSupported(t))
  const recorder=new MediaRecorder(stream,{...(mimeType?{mimeType}:{}),videoBitsPerSecond:bitrate})
  const parts=[]
  const done=new Promise(resolve=>{
    recorder.onerror=e=>{fail(e.error||Error('浏览器录像中断'));resolve(null)}
    recorder.ondataavailable=e=>{if(e.data.size)parts.push(e.data)}
    recorder.onstop=()=>resolve(parts.length?new Blob(parts,{type:parts[0].type||recorder.mimeType}):null)
  })
  recorder.start(1000)
  return {push(){},async finish(discard){
    if(recorder.state!=='inactive')recorder.stop()
    return discard?null:done
  }}
}

export function startRecording(stream,{codec,bitrate},hz,fail){
  // 录制使用独立画布。编码器即使保留输入帧，也不再持有相机的原始缓冲。
  let surface=null,context=null;
  function copyForRecording(video){
    const w=video.videoWidth,h=video.videoHeight;
    if(!(w>0&&h>0))throw Error("相机画面尺寸无效");
    if(!surface){
      surface=codec&&typeof OffscreenCanvas==="function"?new OffscreenCanvas(w,h):document.createElement("canvas");
      surface.width=w;surface.height=h;
      context=surface.getContext("2d",{alpha:false});
      if(!context)throw Error("无法创建独立录像画布");
    }
    if(surface.width!==w||surface.height!==h){surface.width=w;surface.height=h}
    context.drawImage(video,0,0,w,h);
    return surface;
  }
  function releaseSurface(){
    if(surface){surface.width=0;surface.height=0}
    context=null;surface=null;
  }
  // 无逐帧编码器时，兼容录制也只接收独立画布的视频轨。
  if(!codec){
    let proxy=null,recorder=null,failed=false,closed=false;
    return {
      push(video){
        if(closed||failed)return;
        try{
          const canvas=copyForRecording(video);
          if(!proxy){
            proxy=canvas.captureStream(hz);
            recorder=compatibilityRecorder(proxy,bitrate,fail);
          }
        }catch(err){failed=true;fail(err)}
      },
      async finish(discard){
        closed=true;
        try{return recorder?await recorder.finish(discard||failed):null}
        finally{proxy?.getTracks().forEach(track=>track.stop());releaseSurface()}
      }
    };
  }
  const mp4=codec==="avc",target=new BufferTarget,output=new Output({target,format:mp4?new Mp4OutputFormat({fastStart:"in-memory"}):new WebMOutputFormat});
  const source=new VideoSampleSource({codec,bitrate,latencyMode:"quality",keyFrameInterval:1,sizeChangeBehavior:"contain"});
  output.addVideoTrack(source);
  let error=false,cancelled=false,pending=0,last=-1;
  function abort(err){if(!error)fail(err);error=true}
  let queue=output.start().catch(abort);
  return {
    push(video,stamp){
      if(error||cancelled||stamp<=last||pending>=8)return;
      let sample;
      // 在同步回调内快照画布，绝不把 video 本身放入异步编码队列。
      try{sample=new VideoSample(copyForRecording(video),{timestamp:last<0?0:stamp,duration:1/hz})}
      catch(err){abort(err);return}
      last=stamp;pending++;
      queue=queue.then(async()=>{
        try{if(!error&&!cancelled)await source.add(sample)}
        finally{sample.close();pending--}
      }).catch(abort);
    },
    async finish(discard){
      cancelled=discard;
      try{
        await queue;
        if(cancelled||error||last<0){await output.cancel();return null}
        await output.finalize();
        return new Blob([target.buffer],{type:mp4?"video/mp4":"video/webm"});
      }finally{releaseSurface()}
    }
  };
}