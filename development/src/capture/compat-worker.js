// Only the review pane requests this silent proxy. Never replace the user's recording.
import {Input, ALL_FORMATS, BlobSource, Output, BufferTarget, WebMOutputFormat, VideoSample, VideoSampleSource} from 'mediabunny'
import {Assets} from '../core/assets.js'
import {codecKey,compatFrames} from './hevc.js'
import {trackHealth} from './video-health.js'
const message='浏览器无法生成兼容预览，可以继续查看手序和模型。'
async function make({file,asset,codec}){
  if(typeof VideoEncoder!=='function'||typeof VideoFrame!=='function')throw Error(message)
  const input=new Input({source:new BlobSource(file),formats:ALL_FORMATS})
  const target=new BufferTarget(),out=new Output({target,format:new WebMOutputFormat()})
  try{
    const track=await input.getPrimaryVideoTrack()
    if(!codec||codecKey(track)!==codec)throw Error('兼容预览与原片编码不符')
    const first=await track.getFirstTimestamp(),length=await track.computeDuration()-first
    if(!(length>0&&length<=600))throw Error('视频时长超出预览限制')
    const health=await trackHealth(track)
    if(!health.usable)throw Error(health.issue)
    const k=Math.min(1,640/Math.max(track.displayWidth,track.displayHeight))
    const W=2*Math.max(1,Math.round(k*track.displayWidth/2)),H=2*Math.max(1,Math.round(k*track.displayHeight/2))
    const canvas=new OffscreenCanvas(W,H),ctx=canvas.getContext('2d',{alpha:false})
    const src=new VideoSampleSource({codec:'vp8',latencyMode:'realtime',hardwareAcceleration:'prefer-software',
      bitrate:800000,keyFrameInterval:1})
    out.addVideoTrack(src)
    await out.start()
    let last=-Infinity,seen=0,notice=-Infinity
    const step=Math.max(1,Math.round(health.hz/25))
    for await(const sample of compatFrames(track,new Assets({[codec+'.wasm']:asset}),health.frames)){
      try{
        const t=Math.max(0,sample.timestamp-first)
        if(t<=last||seen++%step!==0)continue
        last=t
        sample.draw(ctx,0,0,W,H)
        const v=new VideoSample(canvas,{timestamp:t,duration:Math.min(step/health.hz,length-t>0?length-t:step/health.hz)})
        try{await src.add(v)}finally{v.close()}
        if(performance.now()-notice>350){
          notice=performance.now()
          postMessage({progress:Math.min(.99,t/length)})
        }
      }finally{sample.close()}
    }
    await out.finalize()
    if(!target.buffer?.byteLength||last<length-Math.max(.3,2*step/health.hz))throw Error(message)
    return new Blob([target.buffer],{type:'video/webm'})
  }finally{
    if(out.state==='started'||out.state==='pending')await out.cancel().catch(()=>{})
    input.dispose()
  }
}
onmessage=async({data})=>{
  try{postMessage({preview:await make(data)})}
  catch(e){postMessage({error:e?.message||message})}
}
