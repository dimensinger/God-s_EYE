import {zh} from '../core/stored-text.js'
import {platform,queueLimit} from '../core/platform.js'
import {BufferTarget,Output,Mp4OutputFormat,WebMOutputFormat,
  VideoSample,VideoSampleSource,canEncodeVideo} from 'mediabunny'

// 与系统录屏并用时，macOS 的默认 AVC 路径可能长时间等不到 dequeue。
// 逐次连接按实际分辨率探测，先试 CPU 编码，保留 MP4 和原画面尺寸。浏览器有最终决定权。
export async function recordingFormat(video,hz){
  const width=video.videoWidth,height=video.videoHeight
  const bitrate=Math.round(Math.min(24e6,Math.max(4e6,width*height*hz*.13)))
  const choices=platform.encoders
  const formats=[]
  if(globalThis.VideoEncoder&&globalThis.VideoFrame){
    for(const [codec,hardwareAcceleration] of choices){
      const cfg={codec,bitrate,hardwareAcceleration,latencyMode:'quality'}
      try{
        if(await canEncodeVideo(codec,{width,height,bitrate,hardwareAcceleration,latencyMode:cfg.latencyMode})){
          formats.push(cfg)
          if(formats.length===2)break
        }
      }catch{}
    }
  }
  return {formats,bitrate,active:0}
}

// 只在没有可用的逐帧编码器时使用浏览器录像。优先选择不同于旧 MP4 录制路径的 WebM。
function compatibilityRecorder(stream,bitrate,fail){
  if(!globalThis.MediaRecorder)throw Error(zh('rec.unsupported'))
  const mimeType=['video/webm;codecs=vp8','video/webm','video/mp4'].find(t=>MediaRecorder.isTypeSupported(t))
  const recorder=new MediaRecorder(stream,{...(mimeType?{mimeType}:{}),videoBitsPerSecond:bitrate})
  const parts=[]
  const done=new Promise(resolve=>{
    recorder.onerror=e=>{fail(e.error||Error(zh('rec.interrupted')));resolve(null)}
    recorder.ondataavailable=e=>{if(e.data.size)parts.push(e.data)}
    recorder.onstop=()=>resolve(parts.length?new Blob(parts,{type:parts[0].type||recorder.mimeType}):null)
  })
  recorder.start(1000)
  return {push(){},async finish(discard){
    if(recorder.state!=='inactive')recorder.stop()
    return discard?null:done
  }}
}

export function startRecording(stream,format,hz,fail){
  const {codec,bitrate,hardwareAcceleration,latencyMode}=format.formats[format.active]||format
  const stats={codec:codec||'media',preference:hardwareAcceleration,rate:hz,received:0,
    duplicates:0,queued:0,encoded:0,drops:0,peak:0,limit:0,maxAddMs:0,inputGapMs:0,
    width:0,height:0,switched:false}
  // 仅影响当前连接的下一把。同一文件始终只有一条编码轨，不混用不同格式的片段。
  function alternative(){
    if(format.active+1<format.formats.length&&!stats.switched){
      format.active++;stats.switched=true
    }
  }
  // 录制使用独立画布。编码器即使保留输入帧，也不再持有相机的原始缓冲。
  let surface=null,context=null;
  function copyForRecording(video){
    const w=video.videoWidth,h=video.videoHeight;
    if(!(w>0&&h>0))throw Error(zh('rec.badSize'));
    if(!surface){
      surface=codec&&typeof OffscreenCanvas==="function"?new OffscreenCanvas(w,h):document.createElement("canvas");
      surface.width=w;surface.height=h;
      context=surface.getContext("2d",{alpha:false});
      if(!context)throw Error(zh('rec.noCanvas'));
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
  const mp4=codec==='avc',target=new BufferTarget()
  const output=new Output({target,format:mp4?new Mp4OutputFormat({fastStart:'in-memory'}):new WebMOutputFormat()})
  const source=new VideoSampleSource({codec,bitrate,hardwareAcceleration,latencyMode,
    keyFrameInterval:1,sizeChangeBehavior:'contain',onEncodedPacket:()=>{stats.encoded++}})
  output.addVideoTrack(source)
  let error=false,cancelled=false,closed=false,pending=0,last=-1
  function abort(err){
    if(!error&&!cancelled){alternative();fail(err)}
    error=true
  }
  let queue=output.start().catch(abort)
  return {
    stats,
    push(video,stamp){
      if(error||closed)return
      if(!Number.isFinite(stamp)||stamp<=last){stats.duplicates++;return}
      if(last>=0)stats.inputGapMs=Math.max(stats.inputGapMs,Math.round((stamp-last)*1000))
      last=stamp;stats.received++
      if(!stats.limit){
        const w=stats.width=video.videoWidth,h=stats.height=video.videoHeight
        stats.limit=queueLimit(w,h,hz)
      }
      if(pending>=stats.limit){
        stats.drops++
        if(stats.drops>=3)alternative()
        return
      }
      let sample
      // 同步复制到独立画布。排队的帧不引用摄像头或其原始缓冲区，不填充重复帧。
      try{sample=new VideoSample(copyForRecording(video),{timestamp:stats.queued?stamp:0,duration:1/hz})}
      catch(err){abort(err);return}
      stats.queued++
      stats.peak=Math.max(stats.peak,++pending)
      queue=queue.then(async()=>{
        const t=performance.now()
        try{if(!error&&!cancelled)await source.add(sample)}
        finally{
          stats.maxAddMs=Math.max(stats.maxAddMs,Math.round(performance.now()-t))
          sample.close();pending--
        }
      }).catch(abort)
    },
    async finish(discard){
      closed=true;cancelled=discard
      try{
        await queue
        if(cancelled||error||!stats.queued){await output.cancel();return null}
        await output.finalize()
        if(stats.queued-stats.encoded>=3)alternative()
        return new Blob([target.buffer],{type:mp4?'video/mp4':'video/webm'})
      }catch(err){abort(err);return null}
      finally{releaseSurface()}
    }
  }
}
